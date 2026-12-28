# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Samples a large number of images from a pre-trained DiT model using DDP.
Subsequently saves a .npz file that can be used to compute FID and other
evaluation metrics via the ADM repo: https://github.com/openai/guided-diffusion/tree/main/evaluations

For a simple single-GPU/CPU sampling script, see sample.py.
"""
import torch
import torch.distributed as dist
from models import DiT_models, InLDiT, InLSampler, default_inl_alpha
from download import find_model
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL
from tqdm import tqdm
import os
import hashlib
from PIL import Image
import numpy as np
import math
import argparse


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


def main(args):
    """
    Run sampling.
    """
    torch.backends.cuda.matmul.allow_tf32 = args.tf32  # True: fast but may lead to some small numerical differences
    assert torch.cuda.is_available(), "Sampling with DDP requires at least one GPU. sample.py supports CPU-only usage"
    torch.set_grad_enabled(False)

    # Setup DDP:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")

    if args.ckpt is None:
        assert args.model == "DiT-XL/2", "Only DiT-XL/2 models are available for auto-download."
        assert args.image_size in [256, 512]
        assert args.num_classes == 1000

    # Load model:
    if args.per_proc_batch_size <= 0 or args.num_fid_samples <= 0:
        raise ValueError("--per-proc-batch-size and --num-fid-samples must be positive integers.")
    if args.num_sampling_steps < 2:
        raise ValueError("DiT sampling requires --num-sampling-steps >= 2.")
    latent_size = args.image_size // 8
    model = DiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes
    ).to(device)
    # Auto-download a pre-trained model or load a custom DiT checkpoint from train.py:
    ckpt_path = args.ckpt or f"DiT-XL-2-{args.image_size}x{args.image_size}.pt"
    if rank == 0:
        state_dict = find_model(ckpt_path)
    dist.barrier()
    if rank != 0:
        state_dict = find_model(ckpt_path)
    model.load_state_dict(state_dict)
    inl_alpha = default_inl_alpha(args.model) if args.inl_alpha is None else args.inl_alpha
    if args.inl_ckpt is not None:
        if args.cfg_scale != 1.0:
            raise ValueError("InL eliminates CFG; pass --cfg-scale 1.0.")
        model = InLDiT.from_checkpoint(
            model, args.inl_ckpt,
            expected_model=args.model, expected_image_size=args.image_size, s_d=args.inl_s_d,
        ).to(device)
    model.eval()  # important!
    diffusion = create_diffusion(str(args.num_sampling_steps))
    folded_weights = (
        model.fold_schedule(list(range(diffusion.num_timesteps))[::-1], alpha=inl_alpha)
        if (args.inl_ckpt is not None and inl_alpha != 0.0) else None
    )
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
        run_sig = f"{p_abs}|{base_id}|{args.per_proc_batch_size}|{args.tf32}"
        run_id = hashlib.sha1(run_sig.encode("utf-8")).hexdigest()[:12]
        prec = "bf16" if args.bf16 else "fp32"
        folder_name = (
            f"{model_string_name}-inl-{run_id}-size-{args.image_size}-vae-{args.vae}-"
            f"a{inl_alpha}-sd{args.inl_s_d}-{args.sampler}-"
            f"steps-{args.num_sampling_steps}-{prec}-n{args.num_fid_samples}-bs{args.per_proc_batch_size}-"
            f"seed-{args.global_seed}"
        )
    else:
        ckpt_string_name = os.path.basename(args.ckpt).replace(".pt", "") if args.ckpt else "pretrained"
        folder_name = f"{model_string_name}-{ckpt_string_name}-size-{args.image_size}-vae-{args.vae}-" \
                      f"cfg-{args.cfg_scale}-seed-{args.global_seed}"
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

        # Setup guidance:
        if args.inl_ckpt is not None:
            model_kwargs = dict(y=y)
            sample_fn = InLSampler(
                model, alpha=inl_alpha, s_d=args.inl_s_d,
                use_bf16=args.bf16, folded_weights=folded_weights,
            )
        elif using_cfg:
            z = torch.cat([z, z], 0)
            y_null = torch.tensor([1000] * n, device=device)
            y = torch.cat([y, y_null], 0)
            model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
            sample_fn = model.forward_with_cfg
        else:
            model_kwargs = dict(y=y)
            sample_fn = model.forward

        # Sample images:
        loop_fn = diffusion.ddim_sample_loop if args.sampler == "ddim" else diffusion.p_sample_loop
        samples = loop_fn(
            sample_fn, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=False, device=device
        )
        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)  # Remove null class samples

        samples = vae.decode(samples / 0.18215).sample
        samples = torch.clamp(127.5 * samples + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()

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
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()), default="DiT-XL/2")
    parser.add_argument("--vae",  type=str, choices=["ema", "mse"], default="ema")
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--per-proc-batch-size", type=int, default=32)
    parser.add_argument("--num-fid-samples", type=int, default=50_000)
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--cfg-scale",  type=float, default=1.5)
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="By default, use TF32 matmuls. This massively accelerates sampling on Ampere GPUs.")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a DiT checkpoint (default: auto-download a pre-trained DiT-XL/2 model).")
    parser.add_argument("--inl-ckpt", type=str, default=None,
                        help="Path to an InL checkpoint (loads W(t) onto frozen backbone; omits temporary shortcuts).")
    parser.add_argument("--inl-alpha", type=float, default=None,
                        help="InL inference scale alpha (default: 0.85 on XL/2, 1.00 on B/2 and L/2).")
    parser.add_argument("--inl-s-d", type=float, default=0.0,
                        help="Temporary shortcut scale s_D at inference (default: 0.0, omitted).")
    parser.add_argument("--sampler", type=str, choices=["ddpm", "ddim"], default="ddpm", help="Sampling algorithm.")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False, help="Run InL forward in bfloat16.")
    parser.add_argument("--npz-manifest", type=str, default=None, help="Optional file path to record the generated .npz path.")
    args = parser.parse_args()
    main(args)
