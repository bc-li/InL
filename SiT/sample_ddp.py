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
from models import SiT_models, InLSiT, InLSampler, default_inl_alpha
from download import find_model
from transport import create_transport, Sampler
from diffusers.models import AutoencoderKL
from train_utils import parse_ode_args, parse_sde_args, parse_transport_args
from tqdm import tqdm
import os
import hashlib
from PIL import Image
import numpy as np
import math
import argparse
import sys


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


def main(mode, args):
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
        assert args.model == "SiT-XL/2", "Only SiT-XL/2 models are available for auto-download."
        assert args.image_size in [256, 512]
        assert args.num_classes == 1000
        assert args.image_size == 256, "512x512 models are not yet available for auto-download." # remove this line when 512x512 models are available

    # Load model:
    ckpt_path = args.ckpt or f"SiT-XL-2-{args.image_size}x{args.image_size}.pt"
    if rank == 0:
        state_dict = find_model(ckpt_path)
    dist.barrier()
    if rank != 0:
        state_dict = find_model(ckpt_path)
    patch_size = int(args.model.split("/")[-1])
    if args.per_proc_batch_size <= 0 or args.num_fid_samples <= 0:
        raise ValueError("--per-proc-batch-size and --num-fid-samples must be positive integers.")
    learn_sigma = state_dict["final_layer.linear.weight"].shape[0] == 2 * 4 * (patch_size ** 2)
    latent_size = args.image_size // 8
    model = SiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        learn_sigma=learn_sigma,
    ).to(device)
    model.load_state_dict(state_dict)
    inl_alpha = (
        default_inl_alpha(args.model, mode=mode, num_sampling_steps=args.num_sampling_steps)
        if args.inl_alpha is None else args.inl_alpha
    )
    if args.inl_ckpt is not None:
        if args.cfg_scale != 1.0:
            raise ValueError("InL eliminates CFG; pass --cfg-scale 1.0.")
        if args.prediction != "velocity" or args.path_type != "Linear":
            raise ValueError("InL on SiT requires --path-type Linear --prediction velocity.")
        if mode == "ODE":
            if args.num_sampling_steps < 1 or args.likelihood or args.reverse:
                raise ValueError(
                    "InL ODE sampling requires --num-sampling-steps >= 1 without --likelihood/--reverse."
                )
            if args.sampling_method not in ("euler", "ab2"):
                raise ValueError(
                    f"InL ODE requires a monotonic 1-NFE/step solver (euler or ab2), got {args.sampling_method}."
                )
        else:
            if args.num_sampling_steps < 2:
                raise ValueError("InL SDE sampling requires --num-sampling-steps >= 2.")
            if args.sampling_method != "Euler" or args.diffusion_form != "sigma" or args.last_step != "Mean":
                raise ValueError(
                    "InL SDE requires --sampling-method Euler --diffusion-form sigma --last-step Mean."
                )
        model = InLSiT.from_checkpoint(
            model, args.inl_ckpt,
            expected_model=args.model, expected_image_size=args.image_size, s_d=args.inl_s_d,
        ).to(device)
    model.eval()  # important!


    transport = create_transport(
        args.path_type,
        args.prediction,
        args.loss_weight,
        args.train_eps,
        args.sample_eps
    )
    sampler = Sampler(transport)
    if mode == "ODE":
        if args.likelihood:
            assert args.cfg_scale == 1, "Likelihood is incompatible with guidance"
            sample_fn = sampler.sample_ode_likelihood(
                sampling_method=args.sampling_method,
                num_steps=args.num_sampling_steps,
                atol=args.atol,
                rtol=args.rtol,
            )
        else:
            # torchdiffeq Euler takes len(t)-1 steps; add 1 grid point for exact N NFEs in InL mode
            ode_steps = (
                args.num_sampling_steps + 1
                if (args.inl_ckpt is not None and args.sampling_method == "euler")
                else args.num_sampling_steps
            )
            sample_fn = sampler.sample_ode(
                sampling_method=args.sampling_method,
                num_steps=ode_steps,
                atol=args.atol,
                rtol=args.rtol,
                reverse=args.reverse
            )
    elif mode == "SDE":
        if not math.isfinite(args.diffusion_norm) or args.diffusion_norm < 0.0:
            raise ValueError(f"--diffusion-norm must be finite and >= 0, got {args.diffusion_norm}.")
        if args.last_step is not None and (
            not math.isfinite(args.last_step_size) or not (1e-5 <= args.last_step_size < 1.0)
        ):
            raise ValueError(
                f"--last-step-size must be finite in [1e-5, 1) when --last-step is set, got {args.last_step_size}."
            )
        sample_fn = sampler.sample_sde(
            sampling_method=args.sampling_method,
            diffusion_form=args.diffusion_form,
            diffusion_norm=args.diffusion_norm,
            last_step=args.last_step,
            last_step_size=args.last_step_size,
            num_steps=args.num_sampling_steps,
        )
    folded_weights = None
    if args.inl_ckpt is not None and inl_alpha != 0.0:
        if mode == "ODE":
            t0, t1 = transport.check_interval(
                args.train_eps, args.sample_eps, sde=False, eval=True, reverse=args.reverse, last_step_size=0.0,
            )
            schedule_ts = torch.linspace(t0, t1, args.num_sampling_steps + 1)[:-1]
        else:
            t0, t1 = transport.check_interval(
                args.train_eps, args.sample_eps, diffusion_form=args.diffusion_form,
                sde=True, eval=True, reverse=False, last_step_size=args.last_step_size,
            )
            schedule_ts = torch.cat([torch.linspace(t0, t1, args.num_sampling_steps), torch.tensor([t1])])
        folded_weights = model.fold_schedule(schedule_ts, alpha=inl_alpha)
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
        extra = (
            f"{args.diffusion_form}|{args.diffusion_norm}|{args.last_step}|{args.last_step_size}"
            if mode == "SDE" else f"{args.atol}|{args.rtol}"
        )
        run_sig = f"{p_abs}|{base_id}|{args.per_proc_batch_size}|{args.tf32}|{extra}"
        run_id = hashlib.sha1(run_sig.encode("utf-8")).hexdigest()[:12]
        prec = "bf16" if args.bf16 else "fp32"
        folder_name = (
            f"{model_string_name}-inl-{run_id}-size-{args.image_size}-vae-{args.vae}-"
            f"a{inl_alpha}-sd{args.inl_s_d}-{mode}-{args.sampling_method}-"
            f"steps-{args.num_sampling_steps}-{prec}-n{args.num_fid_samples}-bs{args.per_proc_batch_size}-"
            f"seed-{args.global_seed}"
        )
    else:
        ckpt_string_name = os.path.basename(args.ckpt).replace(".pt", "") if args.ckpt else "pretrained"
        if mode == "ODE":
            folder_name = f"{model_string_name}-{ckpt_string_name}-" \
                      f"cfg-{args.cfg_scale}-{args.per_proc_batch_size}-"\
                      f"{mode}-{args.num_sampling_steps}-{args.sampling_method}"
        elif mode == "SDE":
            folder_name = f"{model_string_name}-{ckpt_string_name}-" \
                        f"cfg-{args.cfg_scale}-{args.per_proc_batch_size}-"\
                        f"{mode}-{args.num_sampling_steps}-{args.sampling_method}-"\
                        f"{args.diffusion_form}-{args.last_step}-{args.last_step_size}"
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

    for i in pbar:
        # Sample inputs:
        z = torch.randn(n, model.in_channels, latent_size, latent_size, device=device)
        y = torch.randint(0, args.num_classes, (n,), device=device)

        # Setup guidance:
        if args.inl_ckpt is not None:
            model_kwargs = dict(y=y)
            model_fn = InLSampler(
                model, alpha=inl_alpha, s_d=args.inl_s_d,
                use_bf16=args.bf16, folded_weights=folded_weights,
            )
        elif using_cfg:
            z = torch.cat([z, z], 0)
            y_null = torch.tensor([1000] * n, device=device)
            y = torch.cat([y, y_null], 0)
            model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
            model_fn = model.forward_with_cfg
        else:
            model_kwargs = dict(y=y)
            model_fn = model.forward

        samples = sample_fn(z, model_fn, **model_kwargs)[-1]
        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)  # Remove null class samples

        samples = vae.decode(samples / 0.18215).sample
        samples = torch.clamp(127.5 * samples + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()

        # Save samples to disk as individual .png files
        for i, sample in enumerate(samples):
            index = i * dist.get_world_size() + rank + total
            Image.fromarray(sample).save(f"{sample_folder_dir}/{index:06d}.png")
        total += global_batch_size
        dist.barrier()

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

    if len(sys.argv) < 2:
        print("Usage: program.py <mode> [options]")
        sys.exit(1)
    
    mode = sys.argv[1]
    
    assert mode[:2] != "--", "Usage: program.py <mode> [options]"
    assert mode in ["ODE", "SDE"], "Invalid mode. Please choose 'ODE' or 'SDE'"

    parser.add_argument("--model", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--vae",  type=str, choices=["ema", "mse"], default="ema")
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--per-proc-batch-size", type=int, default=4)
    parser.add_argument("--num-fid-samples", type=int, default=50_000)
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--cfg-scale",  type=float, default=1.0)
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="By default, use TF32 matmuls. This massively accelerates sampling on Ampere GPUs.")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a SiT checkpoint (default: auto-download a pre-trained SiT-XL/2 model).")
    parser.add_argument("--inl-ckpt", type=str, default=None,
                        help="Path to an InL checkpoint (loads W(t) onto frozen backbone; omits temporary shortcuts).")
    parser.add_argument("--inl-alpha", type=float, default=None,
                        help="InL inference scale alpha (default: 0.85 on XL/2 SDE, 1.00 on B/2, L/2, or <=64-step ODE).")
    parser.add_argument("--inl-s-d", type=float, default=0.0,
                        help="Temporary shortcut scale s_D at inference (default: 0.0, omitted).")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False, help="Run InL forward in bfloat16.")
    parser.add_argument("--npz-manifest", type=str, default=None, help="Optional file path to record the generated .npz path.")

    parse_transport_args(parser)
    if mode == "ODE":
        parse_ode_args(parser)
        # Further processing for ODE
    elif mode == "SDE":
        parse_sde_args(parser)
        # Further processing for SDE

    args = parser.parse_args(sys.argv[2:])
    main(mode, args)
