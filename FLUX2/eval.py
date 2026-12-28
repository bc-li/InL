#!/usr/bin/env python3
"""DDP zero-shot text-to-image evaluator for InL on frozen FLUX.2-klein-base-4B.

Supports zero-shot generation on:
  - `coco_val2017` (5,000 MS-COCO val2017 captions -> PNG folder + `.npz` archive for ADM FID/sFID/IS/P/R)
  - `geneval`      (553 prompts x 4 seeds = 2,212 images in official GenEval directory layout)
  - `dpg_bench`    (1,065 prompts in official DPG-Bench directory layout)
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from diffusers import Flux2KleinPipeline

from models import (
    DEFAULT_FLUX2_MODEL_ID,
    InLFlux2,
    build_flux2_timesteps,
    decode_flux2_latents_uint8,
    sample_flux2,
)


def default_flux2_inl_alpha(bench: str, num_sampling_steps: int) -> float:
    """Default InL inference scale alpha across FLUX.2 benchmarks and step counts."""
    if num_sampling_steps <= 16:
        return 0.50
    if bench in ("geneval", "dpg_bench"):
        return 0.65
    return 0.35


def create_npz_from_sample_folder(sample_dir: str, num: int) -> str:
    first = np.asarray(Image.open(f"{sample_dir}/{0:06d}.png"), dtype=np.uint8)
    samples = np.empty((num, first.shape[0], first.shape[1], 3), dtype=np.uint8)
    samples[0] = first
    for i in range(1, num):
        samples[i] = np.asarray(Image.open(f"{sample_dir}/{i:06d}.png"), dtype=np.uint8)
    npz_path = f"{sample_dir}.npz"
    tmp_path = f"{sample_dir}.tmp.npz"
    np.savez(tmp_path, arr_0=samples)
    os.replace(tmp_path, npz_path)
    print(f"Saved .npz file to {npz_path} [shape={samples.shape}].", flush=True)
    return npz_path


def load_benchmark_prompts(bench: str, coco_captions_json: str, geneval_jsonl: str, dpg_csv: str, max_n: int = 0):
    if bench == "coco_val2017":
        if not coco_captions_json or not os.path.isfile(coco_captions_json):
            raise FileNotFoundError("Pass --coco-captions-json pointing to captions_val2017.json.")
        with open(coco_captions_json, "r", encoding="utf-8") as f:
            ann = json.load(f)
        id_to_cap = {}
        for c in ann["annotations"]:
            img_id = int(c["image_id"])
            if img_id not in id_to_cap:
                id_to_cap[img_id] = c["caption"].strip()
        items = [
            {"idx": i, "id": f"{i:06d}", "image_id": img_id, "prompt": id_to_cap[img_id]}
            for i, img_id in enumerate(sorted(id_to_cap.keys()))
        ]
    elif bench == "geneval":
        if not geneval_jsonl or not os.path.isfile(geneval_jsonl):
            raise FileNotFoundError("Pass --geneval-jsonl pointing to GenEval evaluation_metadata.jsonl.")
        items = []
        with open(geneval_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    meta = json.loads(line)
                    idx = len(items)
                    items.append({"idx": idx, "id": f"{idx:05d}", "prompt": meta["prompt"], "meta": meta})
    elif bench == "dpg_bench":
        if not dpg_csv or not os.path.isfile(dpg_csv):
            raise FileNotFoundError("Pass --dpg-csv pointing to dpg_bench.csv.")
        prompts = {}
        with open(dpg_csv, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = row["item_id"].strip()
                prompt = row["text"].strip()
                prompts.setdefault(key, prompt)
        items = [{"idx": i, "id": key, "prompt": prompt} for i, (key, prompt) in enumerate(prompts.items())]
    else:
        raise ValueError(f"Unsupported benchmark: {bench}")
    if max_n > 0:
        items = items[:max_n]
    return items


def main():
    parser = argparse.ArgumentParser(description="Evaluate FLUX.2-klein-base-4B with InL on zero-shot T2I benchmarks.")
    parser.add_argument("--bench", choices=["coco_val2017", "geneval", "dpg_bench"], default="coco_val2017")
    parser.add_argument("--model-id", type=str, default=DEFAULT_FLUX2_MODEL_ID,
                        help="HuggingFace model ID or local path for FLUX.2-klein-base-4B.")
    parser.add_argument("--inl-ckpt", type=str, default=None,
                        help="Path to a trained InL FLUX.2 checkpoint (.pt).")
    parser.add_argument("--inl-alpha", type=float, default=None,
                        help="InL inference scale alpha (default: 0.35 on coco_val2017, 0.65 on geneval/dpg_bench, 0.50 at 16 steps).")
    parser.add_argument("--inl-s-d", type=float, default=0.0,
                        help="Temporary shortcut scale s_D at inference (default: 0.0, omitted).")
    parser.add_argument("--cfg-scale", type=float, default=1.0,
                        help="CFG scale when running baseline without --inl-ckpt (default: 1.0).")
    parser.add_argument("--num-sampling-steps", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--per-proc-batch-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-prompts", type=int, default=0)
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--coco-captions-json", type=str, default="",
                        help="Path to MS-COCO annotations/captions_val2017.json.")
    parser.add_argument("--geneval-jsonl", type=str, default="",
                        help="Path to GenEval evaluation_metadata.jsonl.")
    parser.add_argument("--dpg-csv", type=str, default="",
                        help="Path to DPG-Bench dpg_bench.csv.")
    parser.add_argument("--npz-manifest", type=str, default=None)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    items = load_benchmark_prompts(
        args.bench, args.coco_captions_json, args.geneval_jsonl, args.dpg_csv, args.max_prompts
    )
    num_per_prompt = 4 if args.bench == "geneval" else 1

    inl_alpha = (
        default_flux2_inl_alpha(args.bench, args.num_sampling_steps)
        if args.inl_alpha is None else args.inl_alpha
    )
    if args.inl_ckpt is not None:
        if args.cfg_scale != 1.0:
            raise ValueError("InL eliminates CFG; pass --cfg-scale 1.0.")
        run_id = hashlib.sha1(os.path.abspath(args.inl_ckpt).encode("utf-8")).hexdigest()[:12]
        tag = f"FLUX2-inl-{run_id}-{args.bench}-a{inl_alpha}-sd{args.inl_s_d}-steps{args.num_sampling_steps}-seed{args.seed}"
    else:
        tag = f"FLUX2-baseline-{args.bench}-cfg{args.cfg_scale}-steps{args.num_sampling_steps}-seed{args.seed}"
    out_dir = os.path.join(args.sample_dir, tag)
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        if args.bench == "geneval":
            os.makedirs(os.path.join(out_dir, "geneval_out"), exist_ok=True)
        elif args.bench == "dpg_bench":
            os.makedirs(os.path.join(out_dir, "dpg_images"), exist_ok=True)
    dist.barrier()

    pipe = Flux2KleinPipeline.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device)
    pipe.transformer.eval()
    pipe.text_encoder.eval()
    pipe.vae.eval()

    inl_model = None
    folded_weights = None
    if args.inl_ckpt is not None:
        inl_model = InLFlux2.from_checkpoint(
            pipe.transformer,
            args.inl_ckpt,
            expected_image_size=args.image_size,
            s_d=args.inl_s_d,
        ).to(device).eval()
        if inl_alpha != 0.0:
            img_seq_len = (args.image_size // 16) * (args.image_size // 16)
            sched_t = build_flux2_timesteps(pipe.scheduler, args.num_sampling_steps, img_seq_len, device)
            folded_weights = inl_model.fold_schedule(
                [float(t.item()) / 1000.0 for t in sched_t], alpha=inl_alpha
            )

    neg_1, neg_ids = None, None
    if inl_model is None and args.cfg_scale > 1.0:
        neg_1, neg_ids = pipe.encode_prompt(prompt=[""], device=device, max_sequence_length=args.max_seq_len)
        neg_1 = neg_1.to(torch.bfloat16)

    n_prompts = len(items)
    s_r = (rank * n_prompts) // world
    e_r = ((rank + 1) * n_prompts) // world
    my_records = []
    for rec in items[s_r:e_r]:
        for k in range(num_per_prompt):
            sample_rec = dict(rec)
            sample_rec["sample_idx"] = k
            sample_rec["sample_seed"] = int(args.seed) + int(rec["idx"]) + int(k) * 100_000
            my_records.append(sample_rec)

    num_ch_lat = pipe.transformer.config.in_channels // 4
    t0 = time.time()
    for st_i in range(0, len(my_records), args.per_proc_batch_size):
        batch = my_records[st_i : st_i + args.per_proc_batch_size]
        prompts = [b["prompt"] for b in batch]
        bsz = len(prompts)
        p_emb, txt_ids = pipe.encode_prompt(prompt=prompts, device=device, max_sequence_length=args.max_seq_len)
        p_emb = p_emb.to(torch.bfloat16)
        neg_emb = neg_1.expand(bsz, -1, -1) if neg_1 is not None else None
        gens = [torch.Generator(device=device).manual_seed(b["sample_seed"]) for b in batch]
        init_lat, lat_ids = pipe.prepare_latents(
            batch_size=bsz,
            num_latents_channels=num_ch_lat,
            height=args.image_size,
            width=args.image_size,
            dtype=torch.bfloat16,
            device=device,
            generator=gens,
        )
        fin_lat, _ = sample_flux2(
            pipe=pipe,
            model=inl_model,
            prompt_embeds=p_emb,
            text_ids=txt_ids,
            init_latents=init_lat,
            latent_ids=lat_ids,
            num_steps=args.num_sampling_steps,
            alpha=inl_alpha,
            s_d=args.inl_s_d,
            cfg_scale=args.cfg_scale,
            neg_prompt_embeds=neg_emb,
            neg_text_ids=neg_ids,
            folded_weights=folded_weights,
        )
        imgs_u8 = decode_flux2_latents_uint8(pipe, fin_lat, lat_ids, height=args.image_size, width=args.image_size)
        for img_arr, rec in zip(imgs_u8, batch):
            if args.bench == "coco_val2017":
                Image.fromarray(img_arr).save(os.path.join(out_dir, f"{rec['idx']:06d}.png"))
            elif args.bench == "geneval":
                pdir = os.path.join(out_dir, "geneval_out", rec["id"])
                sdir = os.path.join(pdir, "samples")
                os.makedirs(sdir, exist_ok=True)
                Image.fromarray(img_arr).save(os.path.join(sdir, f"{rec['sample_idx']:05d}.png"))
                if rec["sample_idx"] == 0:
                    meta_p = os.path.join(pdir, "metadata.jsonl")
                    with open(meta_p + ".tmp", "w", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec["meta"]) + "\n")
                    os.replace(meta_p + ".tmp", meta_p)
            elif args.bench == "dpg_bench":
                Image.fromarray(img_arr).save(os.path.join(out_dir, "dpg_images", f"{rec['id']}.png"))

    dist.barrier()
    if rank == 0:
        print(f"Generated {n_prompts * num_per_prompt} images at {out_dir} in {time.time() - t0:.1f}s.", flush=True)
        if args.bench == "coco_val2017":
            npz_path = create_npz_from_sample_folder(out_dir, n_prompts)
            if args.npz_manifest is not None:
                tmp_m = f"{args.npz_manifest}.tmp"
                with open(tmp_m, "w", encoding="utf-8") as f:
                    f.write(os.path.abspath(npz_path) + "\n")
                os.replace(tmp_m, args.npz_manifest)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
