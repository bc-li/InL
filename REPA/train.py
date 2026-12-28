import argparse
import copy
from copy import deepcopy
import logging
import os
from pathlib import Path
from collections import OrderedDict
import json

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import GradientAccumulationPlugin, ProjectConfiguration, set_seed

from models.sit import SiT_models, InLSiT
from loss import SILoss
from utils import load_encoders, download_model

from dataset import CustomDataset
from diffusers.models import AutoencoderKL
from PIL import Image
import math
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torchvision.utils import make_grid
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision.transforms import Normalize

logger = get_logger(__name__)

CLIP_DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)

def preprocess_raw_image(x, enc_type):
    resolution = x.shape[-1]
    if 'clip' in enc_type:
        x = x / 255.
        x = torch.nn.functional.interpolate(x, 224 * (resolution // 256), mode='bicubic')
        x = Normalize(CLIP_DEFAULT_MEAN, CLIP_DEFAULT_STD)(x)
    elif 'mocov3' in enc_type or 'mae' in enc_type:
        x = x / 255.
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
    elif 'dinov2' in enc_type:
        x = x / 255.
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
        x = torch.nn.functional.interpolate(x, 224 * (resolution // 256), mode='bicubic')
    elif 'dinov1' in enc_type:
        x = x / 255.
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
    elif 'jepa' in enc_type:
        x = x / 255.
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
        x = torch.nn.functional.interpolate(x, 224 * (resolution // 256), mode='bicubic')

    return x


def array2grid(x):
    nrow = round(math.sqrt(x.size(0)))
    x = make_grid(x.clamp(0, 1), nrow=nrow, value_range=(0, 1))
    x = x.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
    return x


@torch.no_grad()
def sample_posterior(moments, latents_scale=1., latents_bias=0.):
    device = moments.device
    
    mean, std = torch.chunk(moments, 2, dim=1)
    z = mean + std * torch.randn_like(mean)
    z = (z * latents_scale + latents_bias) 
    return z 


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        name = name.replace("module.", "")
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


def center_crop_arr(pil_image, image_size):
    """ADM center crop (no horizontal flip, matching REPA's ImageNet preprocessing)."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


#################################################################################
#                                  Training Loop                                #
#################################################################################

def _load_trusted_checkpoint(path):
    """Load a trusted REPA checkpoint safely across PyTorch versions (supports legacy Namespace args)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        if hasattr(torch.serialization, "safe_globals"):
            with torch.serialization.safe_globals([argparse.Namespace]):
                return torch.load(path, map_location="cpu", weights_only=True)
        return torch.load(path, map_location="cpu", weights_only=False)


def main(args):
    if args.data_path is not None and not args.inl:
        raise ValueError("--data-path is only supported with --inl.")
    if args.inl and args.resume_step != 0:
        raise ValueError("--resume-step is not supported with --inl.")
    if not args.inl and args.resume_step < 0:
        raise ValueError("--resume-step must be >= 0.")
    if not args.inl and args.sampling_steps <= 0:
        raise ValueError("--sampling-steps must be > 0.")
    if args.model is None or args.model not in SiT_models:
        raise ValueError(f"--model must be one of {list(SiT_models.keys())}, got {args.model!r}.")
    if args.batch_size <= 0 or args.epochs <= 0 or args.checkpointing_steps <= 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("--batch-size, --epochs, --checkpointing-steps, and --gradient-accumulation-steps must be > 0.")
    lr = args.learning_rate if args.learning_rate is not None else (3e-4 if args.inl else 1e-4)
    max_train_steps = args.max_train_steps if args.max_train_steps is not None else (10_000 if args.inl else 400_000)
    if max_train_steps <= 0:
        raise ValueError("--max-train-steps must be > 0.")

    # set accelerator
    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=logging_dir
        )

    grad_accum_plugin = (
        GradientAccumulationPlugin(
            num_steps=args.gradient_accumulation_steps,
            sync_with_dataloader=False,
        ) if args.inl else None
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=1 if grad_accum_plugin is not None else args.gradient_accumulation_steps,
        gradient_accumulation_plugin=grad_accum_plugin,
        mixed_precision=args.mixed_precision,
        log_with=None if args.report_to == "none" else args.report_to,
        project_config=accelerator_project_config,
    )

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        save_dir = os.path.join(args.output_dir, args.exp_name)
        if args.inl:
            try:
                os.makedirs(save_dir, exist_ok=False)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"Experiment directory {save_dir} already exists; choose a new --exp-name."
                ) from exc
        else:
            os.makedirs(save_dir, exist_ok=True)
        checkpoint_dir = f"{save_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        if args.inl and any(f.endswith(".pt") for f in os.listdir(checkpoint_dir)):
            raise FileExistsError(
                f"Checkpoint directory {checkpoint_dir} already contains checkpoints; choose a new --exp-name."
            )
        args_dict = vars(args)
        # Save to a JSON file
        json_dir = os.path.join(save_dir, "args.json")
        with open(json_dir, 'w') as f:
            json.dump(args_dict, f, indent=4)
        logger = create_logger(save_dir)
        logger.info(f"Experiment directory created at {save_dir}")
    device = accelerator.device
    if torch.backends.mps.is_available():
        accelerator.native_amp = False
    if args.seed is not None:
        set_seed(args.seed + accelerator.process_index)

    # Create model:
    assert args.resolution % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = args.resolution // 8

    block_kwargs = {"fused_attn": args.fused_attn, "qk_norm": args.qk_norm}
    if args.inl:
        encoders, encoder_types, architectures = [], [], []
        backbone = SiT_models[args.model](
            input_size=latent_size,
            num_classes=args.num_classes,
            use_cfg=True,
            z_dims=[],
            encoder_depth=args.encoder_depth,
            **block_kwargs,
        )
        if args.pretrained_ckpt is None:
            assert args.model == "SiT-XL/2" and args.resolution == 256
            if accelerator.is_main_process:
                sd = download_model("last.pt")
            accelerator.wait_for_everyone()
            if not accelerator.is_main_process:
                sd = download_model("last.pt")
        else:
            sd = _load_trusted_checkpoint(args.pretrained_ckpt)
        if isinstance(sd, dict) and "ema" in sd:
            sd = sd["ema"]
        sd = {k: v for k, v in sd.items() if not k.startswith("projectors.")}
        backbone.load_state_dict(sd, strict=True)
        model = InLSiT(
            backbone,
            feature_block=args.feature_block,
            shortcut_block=args.shortcut_block,
            use_shortcuts=True,
        ).to(device)
        ema = None
    else:
        if args.enc_type != None:
            encoders, encoder_types, architectures = load_encoders(
                args.enc_type, device, args.resolution
                )
        else:
            raise NotImplementedError()
        z_dims = [encoder.embed_dim for encoder in encoders] if args.enc_type != 'None' else [0]
        model = SiT_models[args.model](
            input_size=latent_size,
            num_classes=args.num_classes,
            use_cfg = (args.cfg_prob > 0),
            z_dims = z_dims,
            encoder_depth=args.encoder_depth,
            **block_kwargs
        )
        model = model.to(device)
        ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
        requires_grad(ema, False)

    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()
    requires_grad(vae, False)

    latents_scale = torch.tensor(
        [0.18215, 0.18215, 0.18215, 0.18215]
        ).view(1, 4, 1, 1).to(device)
    latents_bias = torch.tensor(
        [0., 0., 0., 0.]
        ).view(1, 4, 1, 1).to(device)

    # create loss function
    loss_fn = SILoss(
        prediction=args.prediction,
        path_type=args.path_type,
        encoders=encoders,
        accelerator=accelerator,
        latents_scale=latents_scale,
        latents_bias=latents_bias,
        weighting=args.weighting
    )
    trainable_params = model.inl_parameters() if args.inl else list(model.parameters())
    if accelerator.is_main_process:
        logger.info(
            f"SiT Parameters: {sum(p.numel() for p in model.parameters()):,} "
            f"(trainable: {sum(p.numel() for p in trainable_params):,})"
        )

    # Setup optimizer (1:1 LR 3e-4 shared across W(t) and temporary shortcuts D1, D2 in InL mode; default 1e-4 otherwise):
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # Setup data:
    use_image_folder = args.data_path is not None
    if use_image_folder:
        transform = transforms.Compose([
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.resolution)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ])
        train_dataset = ImageFolder(args.data_path, transform=transform)
    else:
        train_dataset = CustomDataset(args.data_dir)
    if args.inl:
        denom = accelerator.num_processes * args.gradient_accumulation_steps
        if args.batch_size % denom != 0:
            raise ValueError(
                f"batch_size ({args.batch_size}) must be divisible by num_processes * grad_accum ({denom})."
            )
        local_batch_size = int(args.batch_size // denom)
    else:
        if args.batch_size % accelerator.num_processes != 0:
            raise ValueError(
                f"batch_size ({args.batch_size}) must be divisible by num_processes ({accelerator.num_processes})."
            )
        local_batch_size = int(args.batch_size // accelerator.num_processes)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=local_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    if accelerator.is_main_process:
        data_src = args.data_path if use_image_folder else args.data_dir
        logger.info(f"Dataset contains {len(train_dataset):,} images ({data_src})")

    # Prepare models for training:
    if not args.inl:
        update_ema(ema, model, decay=0)  # Ensure EMA is initialized with synced weights
        ema.eval()  # EMA model should always be in eval mode
    model.train()  # important! Enables embedding dropout for REPA or two-pass training for InLSiT

    # resume:
    global_step = 0
    if not args.inl and args.resume_step > 0:
        ckpt_name = str(args.resume_step).zfill(7) + '.pt'
        ckpt = _load_trusted_checkpoint(
            f'{os.path.join(args.output_dir, args.exp_name)}/checkpoints/{ckpt_name}'
        )
        model.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        optimizer.load_state_dict(ckpt['opt'])
        global_step = ckpt['steps']

    model, optimizer, train_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader
    )
    if len(train_dataloader) == 0:
        raise ValueError("DataLoader is empty; reduce --batch-size or check dataset path.")
    ema_inl = (
        {k: p.detach().float().clone() for k, p in accelerator.unwrap_model(model).named_parameters() if p.requires_grad}
        if args.inl else None
    )

    if accelerator.is_main_process and args.report_to != "none":
        tracker_config = vars(copy.deepcopy(args))
        accelerator.init_trackers(
            project_name="REPA",
            config=tracker_config,
            init_kwargs={
                "wandb": {"name": f"{args.exp_name}"}
            },
        )

    progress_bar = tqdm(
        range(0, max_train_steps),
        initial=global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    def save_checkpoint(step):
        if accelerator.is_main_process:
            raw_model = accelerator.unwrap_model(model)
            if args.inl:
                checkpoint = {
                    "inl": raw_model.inl_state_dict(include_shortcuts=True),
                    "ema_inl": {k: v.detach().cpu() for k, v in ema_inl.items()},
                    "step": step,
                    "config": {
                        "format_version": 1,
                        "backbone_family": "REPA",
                        "model": args.model,
                        "image_size": args.resolution,
                        "path_type": args.path_type,
                        "feature_block": raw_model.feature_block,
                        "shortcut_block": raw_model.shortcut_block,
                    },
                }
            else:
                checkpoint = {
                    "model": raw_model.state_dict(),
                    "ema": ema.state_dict(),
                    "opt": optimizer.state_dict(),
                    "args": vars(args),
                    "steps": step,
                }
            checkpoint_path = f"{checkpoint_dir}/{step:07d}.pt"
            tmp_path = f"{checkpoint_path}.tmp"
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, checkpoint_path)
            logger.info(f"Saved checkpoint to {checkpoint_path}")
        accelerator.wait_for_everyone()

    # Labels to condition the model with (feel free to change):
    if not args.inl and args.report_to == "wandb":
        import wandb
        sample_batch_size = 64 // accelerator.num_processes
        gt_raw_images, gt_xs, _ = next(iter(train_dataloader))
        assert gt_raw_images.shape[-1] == args.resolution
        gt_xs = gt_xs[:sample_batch_size]
        gt_xs = sample_posterior(
            gt_xs.to(device), latents_scale=latents_scale, latents_bias=latents_bias
            )
        ys = torch.randint(1000, size=(sample_batch_size,), device=device)
        ys = ys.to(device)
        n = ys.size(0)
        xT = torch.randn((n, 4, latent_size, latent_size), device=device)

    last_saved_step = global_step
    for epoch in range(args.epochs):
        if global_step >= max_train_steps:
            break
        model.train()
        for batch in train_dataloader:
            if use_image_folder:
                img_batch, y = batch
                img_batch = img_batch.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.no_grad():
                    x = vae.encode(img_batch).latent_dist.sample().mul_(0.18215)
                zs = None
                labels = y
            else:
                raw_image, x, y = batch
                raw_image = raw_image.to(device)
                x = x.squeeze(dim=1).to(device)
                y = y.to(device)
                if args.legacy and not args.inl:
                    drop_ids = torch.rand(y.shape[0], device=y.device) < args.cfg_prob
                    labels = torch.where(drop_ids, args.num_classes, y)
                else:
                    labels = y
                with torch.no_grad():
                    x = sample_posterior(x, latents_scale=latents_scale, latents_bias=latents_bias)
                    if args.inl:
                        zs = None
                    else:
                        zs = []
                        with accelerator.autocast():
                            for encoder, encoder_type, arch in zip(encoders, encoder_types, architectures):
                                raw_image_ = preprocess_raw_image(raw_image, encoder_type)
                                z = encoder.forward_features(raw_image_)
                                if 'mocov3' in encoder_type: z = z[:, 1:]
                                if 'dinov2' in encoder_type: z = z['x_norm_patchtokens']
                                zs.append(z)

            grad_norm = None
            with accelerator.accumulate(model):
                model_kwargs = dict(y=labels)
                loss, proj_loss = loss_fn(model, x, model_kwargs, zs=zs)
                loss_mean = loss.mean()
                proj_loss_mean = proj_loss.mean()
                loss = loss_mean if args.inl else (loss_mean + proj_loss_mean * args.proj_coeff)

                ## optimization
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    raw_model = accelerator.unwrap_model(model)
                    params_to_clip = raw_model.inl_parameters() if args.inl else model.parameters()
                    grad_norm = accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                stepped = accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped
                if stepped:
                    if args.inl:
                        with torch.no_grad():
                            d_eff = min(0.999, (1.0 + global_step) / (10.0 + global_step))
                            for name, param in accelerator.unwrap_model(model).named_parameters():
                                if param.requires_grad:
                                    ema_inl[name].lerp_(param.detach().float(), 1.0 - d_eff)
                    else:
                        update_ema(ema, model)

            if stepped:
                progress_bar.update(1)
                global_step += 1
                if global_step % args.checkpointing_steps == 0 and global_step > 0:
                    save_checkpoint(global_step)
                    last_saved_step = global_step

                if not args.inl and args.report_to == "wandb" and (global_step == 1 or (global_step % args.sampling_steps == 0 and global_step > 0)):
                    from samplers import euler_sampler
                    with torch.no_grad():
                        samples = euler_sampler(
                            model,
                            xT,
                            ys,
                            num_steps=50,
                            cfg_scale=4.0,
                            guidance_low=0.,
                            guidance_high=1.,
                            path_type=args.path_type,
                            heun=False,
                        ).to(torch.float32)
                        samples = vae.decode((samples - latents_bias) / latents_scale).sample
                        gt_samples = vae.decode((gt_xs - latents_bias) / latents_scale).sample
                        samples = (samples + 1) / 2.
                        gt_samples = (gt_samples + 1) / 2.
                    out_samples = accelerator.gather(samples.to(torch.float32))
                    gt_samples = accelerator.gather(gt_samples.to(torch.float32))
                    accelerator.log({"samples": wandb.Image(array2grid(out_samples)),
                                     "gt_samples": wandb.Image(array2grid(gt_samples))})
                    logging.info("Generating EMA samples done.")

                logs = {
                    "loss": accelerator.gather(loss_mean).mean().detach().item(),
                    "proj_loss": accelerator.gather(proj_loss_mean).mean().detach().item(),
                    "grad_norm": accelerator.gather(grad_norm).mean().detach().item() if grad_norm is not None else 0.0,
                }
                progress_bar.set_postfix(**logs)
                if args.report_to != "none":
                    accelerator.log(logs, step=global_step)

                if global_step >= max_train_steps:
                    break
        if global_step >= max_train_steps:
            break

    if args.inl and global_step > last_saved_step:
        save_checkpoint(global_step)
    if args.inl and global_step < max_train_steps and accelerator.is_main_process:
        logger.warning(f"Stopped at step {global_step} before reaching --max-train-steps={max_train_steps}.")

    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...
    
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logger.info("Done!")
    accelerator.end_training()

def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Training")

    # logging:
    parser.add_argument("--output-dir", type=str, default="exps")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--logging-dir", type=str, default="logs")
    parser.add_argument("--report-to", type=str, default="wandb")
    parser.add_argument("--sampling-steps", type=int, default=10000)
    parser.add_argument("--resume-step", type=int, default=0)

    # model
    parser.add_argument("--model", type=str)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--encoder-depth", type=int, default=8)
    parser.add_argument("--fused-attn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--qk-norm",  action=argparse.BooleanOptionalAction, default=False)

    # dataset
    parser.add_argument("--data-dir", type=str, default="../data/imagenet256")
    parser.add_argument("--data-path", type=str, default=None,
                        help="Raw ImageNet train/ ImageFolder (for --inl; encodes with sd-vae-ft-mse, no horizontal flip).")
    parser.add_argument("--resolution", type=int, choices=[256, 512], default=256)
    parser.add_argument("--batch-size", type=int, default=256)

    # precision
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--mixed-precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])

    # optimization
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--checkpointing-steps", type=int, default=50000)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--adam-beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam-beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam-weight-decay", type=float, default=0., help="Weight decay to use.")
    parser.add_argument("--adam-epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max-grad-norm", default=1.0, type=float, help="Max gradient norm.")

    # seed
    parser.add_argument("--seed", type=int, default=0)

    # cpu
    parser.add_argument("--num-workers", type=int, default=4)

    # loss
    parser.add_argument("--path-type", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--prediction", type=str, default="v", choices=["v"]) # currently we only support v-prediction
    parser.add_argument("--cfg-prob", type=float, default=0.1)
    parser.add_argument("--enc-type", type=str, default='dinov2-vit-b')
    parser.add_argument("--proj-coeff", type=float, default=0.5)
    parser.add_argument("--weighting", default="uniform", type=str, help="Max gradient norm.")
    parser.add_argument("--legacy", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--inl", action="store_true",
                        help="Post-train InL (W(t) + temporary shortcuts D1, D2 at 1:1 LR) on frozen REPA-SiT.")
    parser.add_argument("--pretrained-ckpt", type=str, default=None, help="Pretrained REPA backbone checkpoint (default: auto-download last.pt).")
    parser.add_argument("--feature-block", type=int, default=None, help="Deep feature block l (default: 22 for XL/2).")
    parser.add_argument("--shortcut-block", type=int, default=None, help="First temporary shortcut block l1 (default: 16 for XL/2).")

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()
        
    return args

if __name__ == "__main__":
    args = parse_args()
    
    main(args)
