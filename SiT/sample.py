# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Sample new images from a pre-trained SiT.
"""
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torchvision.utils import save_image
from diffusers.models import AutoencoderKL
from download import find_model
from models import SiT_models, InLSiT, InLSampler, default_inl_alpha
from train_utils import parse_ode_args, parse_sde_args, parse_transport_args
from transport import create_transport, Sampler
import argparse
import math
import sys
from time import time


def main(mode, args):
    # Setup PyTorch:
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.ckpt is None:
        assert args.model == "SiT-XL/2", "Only SiT-XL/2 models are available for auto-download."
        assert args.image_size in [256, 512]
        assert args.num_classes == 1000
        assert args.image_size == 256, "512x512 models are not yet available for auto-download." # remove this line when 512x512 models are available

    # Load model:
    ckpt_path = args.ckpt or f"SiT-XL-2-{args.image_size}x{args.image_size}.pt"
    state_dict = find_model(ckpt_path)
    patch_size = int(args.model.split("/")[-1])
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

    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device).eval()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # Labels to condition the model with (feel free to change):
    class_labels = [207, 360, 387, 974, 88, 979, 417, 279]

    # Create sampling noise:
    n = len(class_labels)
    z = torch.randn(n, 4, latent_size, latent_size, device=device)
    y = torch.tensor(class_labels, device=device)

    # Sample images:
    start_time = time()
    if args.inl_ckpt is not None:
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
        model_fn = InLSampler(
            model, alpha=inl_alpha, s_d=args.inl_s_d, use_bf16=args.bf16, timesteps=schedule_ts,
        )
        samples = sample_fn(z, model_fn, y=y)[-1]
    else:
        z = torch.cat([z, z], 0)
        y_null = torch.tensor([1000] * n, device=device)
        y = torch.cat([y, y_null], 0)
        model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
        samples = sample_fn(z, model.forward_with_cfg, **model_kwargs)[-1]
        samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
    samples = vae.decode(samples / 0.18215).sample
    print(f"Sampling took {time() - start_time:.2f} seconds.")

    # Save and display images:
    save_image(samples, "sample.png", nrow=4, normalize=True, value_range=(-1, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    if len(sys.argv) < 2:
        print("Usage: program.py <mode> [options]")
        sys.exit(1)
    
    mode = sys.argv[1]

    assert mode[:2] != "--", "Usage: program.py <mode> [options]"
    assert mode in ["ODE", "SDE"], "Invalid mode. Please choose 'ODE' or 'SDE'"
    
    parser.add_argument("--model", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="mse")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a SiT checkpoint (default: auto-download a pre-trained SiT-XL/2 model).")
    parser.add_argument("--inl-ckpt", type=str, default=None,
                        help="Path to an InL checkpoint (loads W(t) onto frozen backbone; omits temporary shortcuts).")
    parser.add_argument("--inl-alpha", type=float, default=None,
                        help="InL inference scale alpha (default: 0.85 on XL/2 SDE, 1.00 on B/2, L/2, or <=64-step ODE).")
    parser.add_argument("--inl-s-d", type=float, default=0.0,
                        help="Temporary shortcut scale s_D at inference (default: 0.0, omitted).")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False, help="Run InL forward in bfloat16.")

    parse_transport_args(parser)
    if mode == "ODE":
        parse_ode_args(parser)
        # Further processing for ODE
    elif mode == "SDE":
        parse_sde_args(parser)
        # Further processing for SDE

    args = parser.parse_args(sys.argv[2:])
    main(mode, args)
