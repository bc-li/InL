# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Samples a large number of images from a pre-trained SiT model using DDP.
Subsequently saves a .npz file that can be used to compute FID and other
evaluation metrics via the ADM repo: https://github.com/openai/guided-diffusion/tree/main/evaluations

For a simple single-GPU/CPU sampling script, see sample.py.
"""
import torch
import torch.distributed as dist
from models.sit import SiT_models, InLSiT, InLSampler
from diffusers.models import AutoencoderKL
from tqdm import tqdm
import os
import hashlib
from PIL import Image
import numpy as np
import math
import argparse
from samplers import euler_sampler, euler_maruyama_sampler, ab2_sampler
from utils import load_legacy_checkpoints, download_model

def create_npz_from_sample_folder(sample_dir, num=50_000):
    """
    Builds a single .npz file from a folder of .png samples.
    """
    first = np.asarray(Image.open(f"{sample_dir}/{0:06d}.png"), dtype=np.uint8)
    samples = np.empty((num, first.shape[0], first.shape[1], 3), dtype=np.uint8)
    samples[0] = first
    for i in tqdm(range(1, num), desc="Building .npz file from samples"):
        samples[i] = np.asarray(Image.open(f"{sample_dir}/{i:06d}.png"), dtype=np.uint8)
    npz_path = f"{sample_dir}.npz"
    tmp_path = f"{sample_dir}.tmp.npz"
    np.savez(tmp_path, arr_0=samples)
    os.replace(tmp_path, npz_path)
    print(f"Saved .npz file to {npz_path} [shape={samples.shape}].")
    return npz_path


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
    """
    Run sampling.
    """
    torch.backends.cuda.matmul.allow_tf32 = args.tf32  # True: fast but may lead to some small numerical differences
    assert torch.cuda.is_available(), "Sampling with DDP requires at least one GPU. sample.py supports CPU-only usage"
    if args.per_proc_batch_size <= 0 or args.num_fid_samples <= 0:
        raise ValueError("--per-proc-batch-size and --num-fid-samples must be positive integers.")
    torch.set_grad_enabled(False)

    # Setup DDP:cd
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")

    # Load model:
    if args.mode is None:
        args.mode = "sde" if args.inl_ckpt is not None else "ode"
    if args.num_steps is None:
        args.num_steps = 250 if args.inl_ckpt is not None else 50
    min_steps = 2 if args.mode == "sde" else 1
    if args.num_steps < min_steps:
        raise ValueError(f"mode={args.mode} requires --num-steps >= {min_steps}.")
    block_kwargs = {"fused_attn": args.fused_attn, "qk_norm": args.qk_norm}
    latent_size = args.resolution // 8
    z_dims = [] if args.inl_ckpt is not None else [int(z_dim) for z_dim in args.projector_embed_dims.split(',')]
    model = SiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        use_cfg = True,
        z_dims = z_dims,
        encoder_depth=args.encoder_depth,
        **block_kwargs,
    ).to(device)
    # Auto-download a pre-trained model or load a custom SiT checkpoint from train.py:
    ckpt_path = args.ckpt
    if ckpt_path is None:
        args.ckpt = 'SiT-XL-2-256x256.pt'
        assert args.model == 'SiT-XL/2'
        if args.inl_ckpt is None:
            assert len(args.projector_embed_dims.split(',')) == 1
            assert int(args.projector_embed_dims.split(',')[0]) == 768
        if rank == 0:
            state_dict = download_model('last.pt')
        dist.barrier()
        if rank != 0:
            state_dict = download_model('last.pt')
    else:
        raw_ckpt = _load_trusted_checkpoint(ckpt_path)
        state_dict = raw_ckpt["ema"] if (isinstance(raw_ckpt, dict) and "ema" in raw_ckpt) else raw_ckpt
    if args.legacy:
        state_dict = load_legacy_checkpoints(
            state_dict=state_dict, encoder_depth=args.encoder_depth
            )
    if args.inl_ckpt is not None:
        if args.cfg_scale != 1.0:
            raise ValueError("InL eliminates CFG; pass --cfg-scale 1.0.")
        if args.heun:
            raise ValueError("InL cross-step reuse requires 1-NFE/step monotonic sampling (--no-heun).")
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("projectors.")}
    model.load_state_dict(state_dict, strict=True)
    if args.inl_ckpt is not None:
        model = InLSiT.from_checkpoint(
            model, args.inl_ckpt,
            expected_model=args.model, expected_image_size=args.resolution,
            expected_path_type=args.path_type, s_d=args.inl_s_d,
        ).to(device)
    model.eval()  # important!
    folded_weights = None
    if args.inl_ckpt is not None and args.inl_alpha != 0.0:
        if args.mode == "sde":
            schedule_ts = torch.linspace(1.0, 0.04, args.num_steps, dtype=torch.float64)
        else:
            schedule_ts = torch.linspace(1.0, 0.0, args.num_steps + 1, dtype=torch.float64)[:-1]
        folded_weights = model.fold_schedule(schedule_ts, alpha=args.inl_alpha)
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device).eval()
    # Reseed after model/adapter/VAE init so ablations (e.g. s_d=0 vs s_d=1) share identical RNG streams
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    assert args.cfg_scale >= 1.0, "In almost all cases, cfg_scale be >= 1.0"
    using_cfg = (args.cfg_scale > 1.0) and (args.inl_ckpt is None)

    # Create folder to save samples:
    model_string_name = args.model.replace("/", "-")
    if args.inl_ckpt is not None:
        p_abs = os.path.abspath(args.inl_ckpt)
        base_id = os.path.abspath(args.ckpt) if args.ckpt else "default"
        run_sig = (
            f"{p_abs}|{base_id}|{args.per_proc_batch_size}|{args.tf32}|"
            f"{args.encoder_depth}|{args.fused_attn}|{args.qk_norm}|{args.legacy}"
        )
        run_id = hashlib.sha1(run_sig.encode("utf-8")).hexdigest()[:12]
        prec = "bf16" if args.bf16 else "fp32"
        folder_name = (
            f"{model_string_name}-inl-{run_id}-size-{args.resolution}-vae-{args.vae}-"
            f"a{args.inl_alpha}-sd{args.inl_s_d}-{args.mode}-{args.path_type}-"
            f"steps-{args.num_steps}-{prec}-n{args.num_fid_samples}-bs{args.per_proc_batch_size}-"
            f"seed-{args.global_seed}"
        )
    else:
        ckpt_string_name = os.path.basename(args.ckpt).replace(".pt", "") if args.ckpt else "pretrained"
        folder_name = f"{model_string_name}-{ckpt_string_name}-size-{args.resolution}-vae-{args.vae}-" \
                      f"cfg-{args.cfg_scale}-seed-{args.global_seed}-{args.mode}"
    sample_folder_dir = f"{args.sample_dir}/{folder_name}"
    if rank == 0:
        os.makedirs(sample_folder_dir, exist_ok=True)
        print(f"Saving .png samples at {sample_folder_dir}")
    dist.barrier()

    # Figure out how many samples we need to generate on each GPU and how many iterations we need to run:
    n = args.per_proc_batch_size
    global_batch_size = n * dist.get_world_size()
    # To make things evenly-divisible, we'll sample a bit more than we need and then discard the extra samples:
    total_samples = int(math.ceil(args.num_fid_samples / global_batch_size) * global_batch_size)
    if rank == 0:
        print(f"Total number of images that will be sampled: {total_samples}")
        print(f"SiT Parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"projector Parameters: {sum(p.numel() for p in model.projectors.parameters()):,}")
    assert total_samples % dist.get_world_size() == 0, "total_samples must be divisible by world_size"
    samples_needed_this_gpu = int(total_samples // dist.get_world_size())
    assert samples_needed_this_gpu % n == 0, "samples_needed_this_gpu must be divisible by the per-GPU batch size"
    iterations = int(samples_needed_this_gpu // n)
    pbar = range(iterations)
    pbar = tqdm(pbar) if rank == 0 else pbar
    total = 0
    for _ in pbar:
        # Sample inputs:
        z = torch.randn(n, model.in_channels, latent_size, latent_size, device=device)
        y = torch.randint(0, args.num_classes, (n,), device=device)

        # Sample images:
        sample_model = (
            InLSampler(
                model, alpha=args.inl_alpha, s_d=args.inl_s_d,
                use_bf16=args.bf16, folded_weights=folded_weights,
            )
            if args.inl_ckpt is not None else model
        )
        sampling_kwargs = dict(
            model=sample_model,
            latents=z,
            y=y,
            num_steps=args.num_steps,
            heun=args.heun,
            cfg_scale=args.cfg_scale,
            guidance_low=args.guidance_low,
            guidance_high=args.guidance_high,
            path_type=args.path_type,
        )
        with torch.no_grad():
            if args.mode == "sde":
                samples = euler_maruyama_sampler(**sampling_kwargs).to(torch.float32)
            elif args.mode == "ode":
                samples = euler_sampler(**sampling_kwargs).to(torch.float32)
            elif args.mode == "ab2":
                samples = ab2_sampler(**sampling_kwargs).to(torch.float32)
            else:
                raise NotImplementedError()

            latents_scale = torch.tensor(
                [0.18215, 0.18215, 0.18215, 0.18215, ]
                ).view(1, 4, 1, 1).to(device)
            latents_bias = -torch.tensor(
                [0., 0., 0., 0.,]
                ).view(1, 4, 1, 1).to(device)
            samples = vae.decode((samples -  latents_bias) / latents_scale).sample
            samples = (samples + 1) / 2.
            samples = torch.clamp(
                255. * samples, 0, 255
                ).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()

            # Save samples to disk as individual .png files
            for i, sample in enumerate(samples):
                index = i * dist.get_world_size() + rank + total
                Image.fromarray(sample).save(f"{sample_folder_dir}/{index:06d}.png")
        total += global_batch_size

    # Make sure all processes have finished saving their samples before attempting to convert to .npz
    dist.barrier()
    if rank == 0:
        npz_path = create_npz_from_sample_folder(sample_folder_dir, args.num_fid_samples)
        if args.npz_manifest is not None:
            tmp_m = f"{args.npz_manifest}.tmp"
            with open(tmp_m, "w", encoding="utf-8") as f:
                f.write(os.path.abspath(npz_path) + "\n")
            os.replace(tmp_m, args.npz_manifest)
        print("Done.")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # seed
    parser.add_argument("--global-seed", type=int, default=0)

    # precision
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="By default, use TF32 matmuls. This massively accelerates sampling on Ampere GPUs.")

    # logging/saving:
    parser.add_argument("--ckpt", type=str, default=None, help="Optional path to a SiT checkpoint.")
    parser.add_argument("--sample-dir", type=str, default="samples")

    # model
    parser.add_argument("--model", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--encoder-depth", type=int, default=8)
    parser.add_argument("--resolution", type=int, choices=[256, 512], default=256)
    parser.add_argument("--fused-attn", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=False)

    # vae
    parser.add_argument("--vae",  type=str, choices=["ema", "mse"], default="ema")

    # number of samples
    parser.add_argument("--per-proc-batch-size", type=int, default=32)
    parser.add_argument("--num-fid-samples", type=int, default=50_000)

    # sampling related hyperparameters
    parser.add_argument("--mode", type=str, choices=["sde", "ode", "ab2"], default=None,
                        help="Sampling mode (default: sde with --inl-ckpt, ode otherwise).")
    parser.add_argument("--cfg-scale",  type=float, default=1.5)
    parser.add_argument("--projector-embed-dims", type=str, default="768,1024")
    parser.add_argument("--path-type", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--num-steps", type=int, default=None,
                        help="Number of sampling steps (default: 250 with --inl-ckpt, 50 otherwise).")
    parser.add_argument("--heun", action=argparse.BooleanOptionalAction, default=False) # only for ode
    parser.add_argument("--guidance-low", type=float, default=0.)
    parser.add_argument("--guidance-high", type=float, default=1.)

    # will be deprecated
    parser.add_argument("--legacy", action=argparse.BooleanOptionalAction, default=False) # only for ode
    parser.add_argument("--inl-ckpt", type=str, default=None,
                        help="Path to an InL checkpoint (loads W(t) onto frozen backbone; omits temporary shortcuts).")
    parser.add_argument("--inl-alpha", type=float, default=0.90,
                        help="InL inference scale alpha (default: 0.90 for REPA-SiT-XL/2).")
    parser.add_argument("--inl-s-d", type=float, default=0.0,
                        help="Temporary shortcut scale s_D at inference (default: 0.0, omitted).")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False, help="Run InL forward in bfloat16.")
    parser.add_argument("--npz-manifest", type=str, default=None, help="Optional file path to record the generated .npz path.")


    args = parser.parse_args()
    main(args)
