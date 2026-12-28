#!/usr/bin/env python3
"""DDP post-training of Input Linear Layer (InL) on frozen FLUX.2-klein-base-4B.

Paper configuration (Table 7):
  - Frozen FLUX.2-klein-base-4B backbone (5 double + 20 single = 25 blocks, d = 3072)
  - Feature block l = 20, temporary upper-half shortcuts (l1, l) = (14, 20) on image tokens only
  - Timestep modulation bottleneck width 256, zero initialization on W, bottleneck output, D1, D2
  - 0% text dropout, shifted logit-normal timestep distribution (mu = 0.80, sigma = 1.0)
  - AdamW(0.9, 0.999), constant 1:1 LR = 3e-4, weight_decay = 0, grad_clip = 1.0, EMA = 0.999, bf16
  - Global batch size 64, 6,000 steps (~2.1 hours on 4x H100 GPUs)
"""

import argparse
import contextlib
import datetime
from glob import glob
import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from diffusers import Flux2KleinPipeline

from models import DEFAULT_FLUX2_MODEL_ID, InLFlux2
from preencode import verify_npy_file


def main():
    parser = argparse.ArgumentParser(description="Post-train InL on frozen FLUX.2-klein-base-4B.")
    parser.add_argument("--latents-dir", type=str, required=True,
                        help="Directory containing pre-encoded latents.npy and captions.json.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_FLUX2_MODEL_ID,
                        help="HuggingFace model ID or local path for FLUX.2-klein-base-4B.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--feature-block", type=int, default=20,
                        help="Sequential deep feature block l (default: 20 of 25).")
    parser.add_argument("--shortcut-block", type=int, default=14,
                        help="Sequential first temporary shortcut block l1 (default: 14 of 25).")
    parser.add_argument("--bottleneck-dim", type=int, default=256,
                        help="Timestep modulation MLP bottleneck width (default: 256).")
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Constant 1:1 learning rate shared across W(t), D1, and D2 (default: 3e-4).")
    parser.add_argument("--max-train-steps", type=int, default=6000)
    parser.add_argument("--ckpt-every", type=int, default=2000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--timestep-mu", type=float, default=0.80,
                        help="Shifted logit-normal mean mu (default: 0.80).")
    parser.add_argument("--timestep-sigma", type=float, default=1.0,
                        help="Shifted logit-normal std sigma (default: 1.0).")
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable gradient checkpointing on frozen backbone blocks (default: True).")
    args = parser.parse_args()

    if args.global_batch_size <= 0 or args.micro_batch_size <= 0 or args.max_train_steps <= 0:
        raise ValueError("--global-batch-size, --micro-batch-size, and --max-train-steps must be > 0.")

    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=20))
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.global_batch_size % world != 0:
        raise ValueError(f"--global-batch-size ({args.global_batch_size}) must be divisible by world_size ({world}).")
    local_bs = args.global_batch_size // world
    if local_bs % args.micro_batch_size != 0:
        raise ValueError(f"Per-rank batch size ({local_bs}) must be divisible by --micro-batch-size ({args.micro_batch_size}).")
    accum_steps = local_bs // args.micro_batch_size

    ckpt_dir = None
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)
        exp_idx = len(glob(f"{args.results_dir}/*"))
        while True:
            exp_dir = f"{args.results_dir}/{exp_idx:03d}-FLUX2-klein-base-4B-InL"
            try:
                os.makedirs(exp_dir, exist_ok=False)
                break
            except FileExistsError:
                exp_idx += 1
        ckpt_dir = os.path.join(exp_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        print(f"Experiment directory created at {exp_dir}", flush=True)
    bcast = [ckpt_dir]
    dist.broadcast_object_list(bcast, src=0)
    ckpt_dir = bcast[0]

    lat_path = os.path.join(args.latents_dir, "latents.npy")
    cap_path = os.path.join(args.latents_dir, "captions.json")
    if not os.path.isfile(lat_path) or not os.path.isfile(cap_path):
        raise FileNotFoundError(f"Missing latents.npy or captions.json in {args.latents_dir}")
    with open(cap_path, "r", encoding="utf-8") as cf:
        captions_all = json.load(cf)
    num_images = len(captions_all)
    expected_tokens = (args.image_size // 16) * (args.image_size // 16)
    verify_npy_file(lat_path, expected_shape=(num_images, expected_tokens, 128), expected_dtype=np.float16)
    latents_mm = np.load(lat_path, mmap_mode="r")

    # Load frozen FLUX.2-klein-base-4B transformer and Qwen3 text encoder in bf16 (no VAE needed during training)
    pipe = Flux2KleinPipeline.from_pretrained(args.model_id, vae=None, torch_dtype=torch.bfloat16)
    pipe.text_encoder.to(device).eval().requires_grad_(False)
    transformer = pipe.transformer.to(device)
    if args.grad_ckpt:
        transformer.enable_gradient_checkpointing()

    grid_hw = args.image_size // 16
    dummy_4d = torch.zeros((1, 128, grid_hw, grid_hw), device=device, dtype=torch.bfloat16)
    img_ids_const = pipe._prepare_latent_ids(dummy_4d).to(device)
    with torch.no_grad():
        _, txt_ids_const = pipe.encode_prompt(prompt=[""], device=device, max_sequence_length=args.max_seq_len)

    torch.manual_seed(args.global_seed)
    torch.cuda.manual_seed_all(args.global_seed)
    model = InLFlux2(
        transformer,
        feature_block=args.feature_block,
        shortcut_block=args.shortcut_block,
        bottleneck_dim=args.bottleneck_dim,
        use_shortcuts=True,
    ).to(device)
    for _, mod in model.inl_modules():
        mod.float()

    trainable_params = model.inl_parameters()
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    ddp = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    ema_inl = {k: p.detach().float().clone() for k, p in model.named_parameters() if p.requires_grad}

    if rank == 0:
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in trainable_params)
        print(
            f"FLUX.2 Parameters: {total_p:,} (trainable InL + shortcuts: {train_p:,}) | "
            f"dataset: {num_images:,} images | steps: {args.max_train_steps} | 1:1 LR: {args.lr:g}",
            flush=True,
        )

    rng = np.random.default_rng(args.global_seed + 1000 + rank)
    torch.manual_seed(args.global_seed * world + rank)
    torch.cuda.manual_seed(args.global_seed * world + rank)

    def save_checkpoint(step: int):
        if rank == 0:
            payload = {
                "inl": model.inl_state_dict(include_shortcuts=True),
                "ema_inl": {k: v.detach().cpu() for k, v in ema_inl.items()},
                "step": step,
                "config": {
                    "format_version": 1,
                    "backbone_family": "FLUX2",
                    "model": "FLUX.2-klein-base-4B",
                    "image_size": int(args.image_size),
                    "feature_block": model.feature_block,
                    "shortcut_block": model.shortcut_block,
                    "bottleneck_dim": model.bottleneck_dim,
                    "timestep_mu": float(args.timestep_mu),
                    "timestep_sigma": float(args.timestep_sigma),
                    "max_seq_len": int(args.max_seq_len),
                },
            }
            out_p = os.path.join(ckpt_dir, f"{step:07d}.pt")
            tmp_p = f"{out_p}.tmp"
            torch.save(payload, tmp_p)
            os.replace(tmp_p, out_p)
            print(f"Saved checkpoint to {out_p}", flush=True)
        dist.barrier()

    loss_acc = torch.zeros((), device=device)
    log_steps = 0
    t_log = time.time()
    last_saved = 0

    for step in range(1, args.max_train_steps + 1):
        opt.zero_grad(set_to_none=True)
        for i in range(accum_steps):
            idx = rng.integers(0, num_images, size=args.micro_batch_size)
            x0 = torch.from_numpy(np.ascontiguousarray(latents_mm[idx])).to(
                device, dtype=torch.bfloat16, non_blocking=True
            )
            prompts = [captions_all[j][int(rng.integers(0, len(captions_all[j])))] for j in idx]
            with torch.no_grad():
                p_emb, _ = pipe.encode_prompt(prompt=prompts, device=device, max_sequence_length=args.max_seq_len)
                p_emb = p_emb.to(torch.bfloat16)

            sync_ctx = contextlib.nullcontext() if (i == accum_steps - 1) else ddp.no_sync()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    loss = ddp.module.training_loss(
                        x0, p_emb, img_ids_const, txt_ids_const,
                        timestep_mu=args.timestep_mu, timestep_sigma=args.timestep_sigma,
                    ) / accum_steps
                loss.backward()
            loss_acc += loss.detach()

        for p_tr in trainable_params:
            if p_tr.grad is not None:
                dist.all_reduce(p_tr.grad, op=dist.ReduceOp.AVG)

        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        opt.step()

        with torch.no_grad():
            d_eff = min(float(args.ema_decay), (1.0 + step) / (10.0 + step))
            for name, param in model.named_parameters():
                if param.requires_grad:
                    ema_inl[name].lerp_(param.detach().float(), 1.0 - d_eff)

        log_steps += 1
        if step % args.log_every == 0 or step == args.max_train_steps:
            dist.all_reduce(loss_acc, op=dist.ReduceOp.SUM)
            avg_loss = loss_acc.item() / world / log_steps
            steps_per_sec = log_steps / max(1e-6, time.time() - t_log)
            if rank == 0:
                print(
                    f"(step={step:07d}) Train Loss: {avg_loss:.5f}, Train Steps/Sec: {steps_per_sec:.2f}",
                    flush=True,
                )
            loss_acc.zero_()
            log_steps = 0
            t_log = time.time()

        if step % args.ckpt_every == 0:
            save_checkpoint(step)
            last_saved = step

    if args.max_train_steps > last_saved:
        save_checkpoint(args.max_train_steps)
    if rank == 0:
        print("Done!", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
