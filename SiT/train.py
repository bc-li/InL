# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
A minimal training script for SiT using PyTorch DDP.
"""
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder
from torchvision import transforms
import numpy as np
from collections import OrderedDict
from PIL import Image
from copy import deepcopy
from glob import glob
from time import time
import argparse
import logging
import os

from models import SiT_models, InLSiT
from download import find_model, load_checkpoint
from transport import create_transport, Sampler
from diffusers.models import AutoencoderKL
from train_utils import parse_transport_args


#################################################################################
#                             Training Helper Functions                         #
#################################################################################

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


def cleanup():
    """
    End DDP training.
    """
    dist.destroy_process_group()


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    if dist.get_rank() == 0:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):
    """
    Trains a new SiT model.
    """
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    if args.global_batch_size <= 0 or args.epochs <= 0 or args.log_every <= 0 or args.ckpt_every <= 0:
        raise ValueError("--global-batch-size, --epochs, --log-every, and --ckpt-every must be positive integers.")
    if not args.inl and args.sample_every <= 0:
        raise ValueError("--sample-every must be a positive integer.")
    max_train_steps = args.max_train_steps if args.max_train_steps is not None else (10_000 if args.inl else 0)
    if args.inl:
        if args.ckpt is not None:
            raise ValueError("--ckpt resume is not supported with --inl; use --pretrained-ckpt for the frozen backbone.")
        if args.path_type != "Linear" or args.prediction != "velocity":
            raise ValueError("InL on SiT requires --path-type Linear --prediction velocity.")
        if max_train_steps <= 0:
            raise ValueError("--max-train-steps must be > 0 for --inl.")
    elif max_train_steps < 0:
        raise ValueError("--max-train-steps must be >= 0.")

    resume_ckpt = None
    resumed_train_steps = 0
    if not args.inl and args.ckpt is not None:
        resume_ckpt = load_checkpoint(args.ckpt)
        saved_args = resume_ckpt.get("args")
        if saved_args is not None:
            saved_dict = vars(saved_args) if not isinstance(saved_args, dict) else saved_args
            for k in ("model", "image_size", "num_classes", "path_type", "prediction", "loss_weight", "train_eps", "sample_eps"):
                if k in saved_dict:
                    setattr(args, k, saved_dict[k])
        if "train_steps" in resume_ckpt:
            resumed_train_steps = int(resume_ckpt["train_steps"])
        else:
            opt_states = resume_ckpt.get("opt", {}).get("state", {})
            step_vals = [
                int(st["step"].item()) if torch.is_tensor(st["step"]) else int(st["step"])
                for st in opt_states.values() if isinstance(st, dict) and "step" in st
            ]
            resumed_train_steps = max(step_vals) if step_vals else 0

    # Setup DDP:
    dist.init_process_group("nccl")
    if args.global_batch_size % dist.get_world_size() != 0:
        raise ValueError("Batch size must be divisible by world size.")
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")
    local_batch_size = int(args.global_batch_size // dist.get_world_size())

    # Setup an experiment folder:
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = args.model.replace("/", "-")  # e.g., SiT-XL/2 --> SiT-XL-2 (for naming folders)
        suffix = "-InL" if args.inl else ""
        while True:
            experiment_name = f"{experiment_index:03d}-{model_string_name}{suffix}-" \
                            f"{args.path_type}-{args.prediction}-{args.loss_weight}"
            experiment_dir = f"{args.results_dir}/{experiment_name}"
            try:
                os.makedirs(experiment_dir, exist_ok=False)
                break
            except FileExistsError:
                experiment_index += 1
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")

        if args.wandb:
            import wandb_utils
            entity = os.environ["ENTITY"]
            project = os.environ["PROJECT"]
            wandb_utils.initialize(args, entity, experiment_name, project)
    else:
        logger = create_logger(None)

    # Create model:
    assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = args.image_size // 8
    use_bf16 = args.bf16 if args.bf16 is not None else bool(args.inl)
    if use_bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bfloat16 requested on unsupported GPU; pass --no-bf16.")
    if args.inl:
        ckpt_path = args.pretrained_ckpt or f"SiT-XL-2-{args.image_size}x{args.image_size}.pt"
        if args.pretrained_ckpt is None:
            assert args.model == "SiT-XL/2" and args.image_size == 256 and args.num_classes == 1000
        if rank == 0:
            state_dict = find_model(ckpt_path)
        dist.barrier()
        if rank != 0:
            state_dict = find_model(ckpt_path)
        patch_size = int(args.model.split("/")[-1])
        learn_sigma = state_dict["final_layer.linear.weight"].shape[0] == 2 * 4 * (patch_size ** 2)
        backbone = SiT_models[args.model](
            input_size=latent_size,
            num_classes=args.num_classes,
            learn_sigma=learn_sigma,
        )
        backbone.load_state_dict(state_dict, strict=True)
        model = InLSiT(
            backbone,
            feature_block=args.feature_block,
            shortcut_block=args.shortcut_block,
            use_shortcuts=True,
        )
        ema = None
    else:
        model = SiT_models[args.model](
            input_size=latent_size,
            num_classes=args.num_classes
        )
        # Note that parameter initialization is done within the SiT constructor
        ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training

    resume_opt_state = None
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
        ema.load_state_dict(resume_ckpt["ema"])
        resume_opt_state = resume_ckpt["opt"]

    if ema is not None:
        requires_grad(ema, False)

    model = DDP(model.to(device), device_ids=[device])
    ema_inl = (
        {k: p.detach().float().clone() for k, p in model.module.named_parameters() if p.requires_grad}
        if args.inl else None
    )
    transport = create_transport(
        args.path_type,
        args.prediction,
        args.loss_weight,
        args.train_eps,
        args.sample_eps
    )  # default: velocity;
    transport_sampler = Sampler(transport)
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device).eval()
    requires_grad(vae, False)
    trainable_params = model.module.inl_parameters() if args.inl else list(model.parameters())
    logger.info(
        f"SiT Parameters: {sum(p.numel() for p in model.parameters()):,} "
        f"(trainable: {sum(p.numel() for p in trainable_params):,})"
    )

    # Setup optimizer (1:1 LR 3e-4 shared across W(t) and temporary shortcuts D1, D2 in InL mode; default 1e-4 for SiT):
    lr = args.lr if args.lr is not None else (3e-4 if args.inl else 1e-4)
    grad_clip = 1.0 if args.inl else 0.0
    opt = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.999), weight_decay=0)
    if resume_opt_state is not None:
        opt.load_state_dict(resume_opt_state)

    # Setup data:
    transform = transforms.Compose([
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])
    dataset = ImageFolder(args.data_path, transform=transform)
    sampler = DistributedSampler(
        dataset,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=True,
        seed=args.global_seed
    )
    loader = DataLoader(
        dataset,
        batch_size=local_batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    if len(loader) == 0:
        raise ValueError("DataLoader is empty; reduce --global-batch-size or check --data-path.")
    logger.info(f"Dataset contains {len(dataset):,} images ({args.data_path})")

    # Prepare models for training:
    if not args.inl:
        if resume_opt_state is None:
            update_ema(ema, model.module, decay=0)  # Ensure EMA is initialized with synced weights
        ema.eval()  # EMA model should always be in eval mode
    model.train()  # important! Enables embedding dropout for SiT or two-pass training for InLSiT

    def save_checkpoint(step):
        if rank == 0:
            if args.inl:
                checkpoint = {
                    "inl": model.module.inl_state_dict(include_shortcuts=True),
                    "ema_inl": {k: v.detach().cpu() for k, v in ema_inl.items()},
                    "step": step,
                    "config": {
                        "format_version": 1,
                        "backbone_family": "SiT",
                        "model": args.model,
                        "image_size": args.image_size,
                        "feature_block": model.module.feature_block,
                        "shortcut_block": model.module.shortcut_block,
                        "path_type": args.path_type,
                        "prediction": args.prediction,
                    },
                }
            else:
                checkpoint = {
                    "model": model.module.state_dict(),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                    "args": vars(args),
                    "train_steps": step,
                }
            checkpoint_path = f"{checkpoint_dir}/{step:07d}.pt"
            tmp_path = f"{checkpoint_path}.tmp"
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, checkpoint_path)
            logger.info(f"Saved checkpoint to {checkpoint_path}")
        dist.barrier()

    # Variables for monitoring/logging purposes:
    train_steps = resumed_train_steps
    last_saved_step = resumed_train_steps
    log_steps = 0
    running_loss = 0
    start_time = time()

    if not args.inl:
        # Labels to condition the model with (feel free to change):
        ys = torch.randint(1000, size=(local_batch_size,), device=device)
        use_cfg = args.cfg_scale > 1.0
        # Create sampling noise:
        n = ys.size(0)
        zs = torch.randn(n, 4, latent_size, latent_size, device=device)

        # Setup classifier-free guidance:
        if use_cfg:
            zs = torch.cat([zs, zs], 0)
            y_null = torch.tensor([1000] * n, device=device)
            ys = torch.cat([ys, y_null], 0)
            sample_model_kwargs = dict(y=ys, cfg_scale=args.cfg_scale)
            model_fn = ema.forward_with_cfg
        else:
            sample_model_kwargs = dict(y=ys)
            model_fn = ema.forward

    logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        if max_train_steps > 0 and train_steps >= max_train_steps:
            break
        sampler.set_epoch(epoch)
        logger.info(f"Beginning epoch {epoch}...")
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            with torch.no_grad():
                # Map input images to latent space + normalize latents:
                x = vae.encode(x).latent_dist.sample().mul_(0.18215)
            model_kwargs = dict(y=y)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss_dict = transport.training_losses(model, x, model_kwargs)
                loss = loss_dict["loss"].mean()
            opt.zero_grad()
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            opt.step()
            if args.inl:
                with torch.no_grad():
                    d_eff = min(0.999, (1.0 + train_steps) / (10.0 + train_steps))
                    for name, param in model.module.named_parameters():
                        if param.requires_grad:
                            ema_inl[name].lerp_(param.detach().float(), 1.0 - d_eff)
            else:
                update_ema(ema, model.module)

            # Log loss values:
            running_loss += loss.item()
            log_steps += 1
            train_steps += 1
            if train_steps % args.log_every == 0:
                # Measure training speed:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                # Reduce loss history over all processes:
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()
                logger.info(f"(step={train_steps:07d}) Train Loss: {avg_loss:.4f}, Train Steps/Sec: {steps_per_sec:.2f}")
                if args.wandb and rank == 0:
                    wandb_utils.log(
                        { "train loss": avg_loss, "train steps/sec": steps_per_sec },
                        step=train_steps
                    )
                # Reset monitoring variables:
                running_loss = 0
                log_steps = 0
                start_time = time()

            # Save SiT checkpoint:
            if train_steps % args.ckpt_every == 0 and train_steps > 0:
                save_checkpoint(train_steps)
                last_saved_step = train_steps
            if max_train_steps > 0 and train_steps >= max_train_steps:
                break

            if not args.inl and train_steps % args.sample_every == 0 and train_steps > 0:
                logger.info("Generating EMA samples...")
                with torch.no_grad():
                    sample_fn = transport_sampler.sample_ode() # default to ode sampling
                    samples = sample_fn(zs, model_fn, **sample_model_kwargs)[-1]
                    dist.barrier()

                    if use_cfg: #remove null samples
                        samples, _ = samples.chunk(2, dim=0)
                    samples = vae.decode(samples / 0.18215).sample
                    out_samples = torch.zeros((args.global_batch_size, 3, args.image_size, args.image_size), device=device)
                    dist.all_gather_into_tensor(out_samples, samples)

                if args.wandb and rank == 0:
                    wandb_utils.log_image(out_samples, train_steps)
                logging.info("Generating EMA samples done.")
        if max_train_steps > 0 and train_steps >= max_train_steps:
            break

    if args.inl and train_steps > last_saved_step:
        save_checkpoint(train_steps)
    if max_train_steps > 0 and train_steps < max_train_steps:
        logger.warning(f"Stopped at step {train_steps} before reaching --max-train-steps={max_train_steps}.")

    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...

    logger.info("Done!")
    cleanup()


if __name__ == "__main__":
    # Default args here will train SiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--model", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=50_000)
    parser.add_argument("--sample-every", type=int, default=10_000)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a custom SiT checkpoint")
    parser.add_argument("--inl", action="store_true",
                        help="Post-train InL (W(t) + temporary shortcuts D1, D2 at 1:1 LR) on frozen SiT.")
    parser.add_argument("--pretrained-ckpt", type=str, default=None, help="Pretrained SiT backbone checkpoint.")
    parser.add_argument("--feature-block", type=int, default=None,
                        help="Deep feature block l (default: 9 for B/2, 19 for L/2, 22 for XL/2).")
    parser.add_argument("--shortcut-block", type=int, default=None,
                        help="First temporary shortcut block l1 (default: 7 for B/2, 14 for L/2, 16 for XL/2).")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 3e-4 for --inl, 1e-4 otherwise).")
    parser.add_argument("--max-train-steps", type=int, default=None, help="Stop after N steps (default: 10000 for --inl).")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None, help="Use bf16 autocast (default: True for --inl).")

    parse_transport_args(parser)
    args = parser.parse_args()
    main(args)
