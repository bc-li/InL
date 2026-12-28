#!/usr/bin/env python3
"""Single-GPU sampling with Input Linear Layer (InL) on frozen FLUX.2-klein-base-4B."""

import argparse
from PIL import Image
import numpy as np
import torch
from diffusers import Flux2KleinPipeline

from models import DEFAULT_FLUX2_MODEL_ID, InLFlux2, decode_flux2_latents_uint8, sample_flux2


DEFAULT_PROMPTS = [
    "A cupcake with pink frosting topped with a candy yellow star.",
    "Two gray elephants standing next to each other on a road.",
    "Glasses of wine, salad and french bread on a wooden table.",
    "A purple flower is in a watering can on the window sill.",
]


def main():
    parser = argparse.ArgumentParser(description="Sample images from FLUX.2-klein-base-4B with InL.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_FLUX2_MODEL_ID,
                        help="HuggingFace model ID or local path for FLUX.2-klein-base-4B.")
    parser.add_argument("--inl-ckpt", type=str, default=None,
                        help="Path to an InL checkpoint (omits temporary shortcuts at inference).")
    parser.add_argument("--inl-alpha", type=float, default=0.65,
                        help="InL inference scale alpha (default: 0.65; paper settings: 0.35, 0.50, or 0.65).")
    parser.add_argument("--inl-s-d", type=float, default=0.0,
                        help="Temporary shortcut scale s_D at inference (default: 0.0, omitted).")
    parser.add_argument("--cfg-scale", type=float, default=1.0,
                        help="CFG scale when running without --inl-ckpt (default: 1.0).")
    parser.add_argument("--num-sampling-steps", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompt", type=str, action="append", default=None,
                        help="Text prompt(s) to generate (repeatable; uses 4 sample prompts if omitted).")
    parser.add_argument("--output", type=str, default="sample.png")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prompts = args.prompt if args.prompt else DEFAULT_PROMPTS

    pipe = Flux2KleinPipeline.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device)
    pipe.transformer.eval()
    pipe.text_encoder.eval()
    pipe.vae.eval()

    inl_model = None
    if args.inl_ckpt is not None:
        if args.cfg_scale != 1.0:
            raise ValueError("InL eliminates CFG; pass --cfg-scale 1.0.")
        inl_model = InLFlux2.from_checkpoint(
            pipe.transformer,
            args.inl_ckpt,
            expected_image_size=args.image_size,
            s_d=args.inl_s_d,
        ).to(device).eval()

    p_emb, txt_ids = pipe.encode_prompt(prompt=prompts, device=device, max_sequence_length=args.max_seq_len)
    p_emb = p_emb.to(torch.bfloat16)

    neg_emb, neg_ids = None, None
    if inl_model is None and args.cfg_scale > 1.0:
        neg_1, neg_ids = pipe.encode_prompt(prompt=[""], device=device, max_sequence_length=args.max_seq_len)
        neg_emb = neg_1.to(torch.bfloat16).expand(len(prompts), -1, -1)

    num_ch_lat = pipe.transformer.config.in_channels // 4
    gens = [torch.Generator(device=device).manual_seed(args.seed + i) for i in range(len(prompts))]
    init_lat, lat_ids = pipe.prepare_latents(
        batch_size=len(prompts),
        num_latents_channels=num_ch_lat,
        height=args.image_size,
        width=args.image_size,
        dtype=torch.bfloat16,
        device=device,
        generator=gens,
    )

    latents, nfe = sample_flux2(
        pipe=pipe,
        model=inl_model,
        prompt_embeds=p_emb,
        text_ids=txt_ids,
        init_latents=init_lat,
        latent_ids=lat_ids,
        num_steps=args.num_sampling_steps,
        alpha=args.inl_alpha,
        s_d=args.inl_s_d,
        cfg_scale=args.cfg_scale,
        neg_prompt_embeds=neg_emb,
        neg_text_ids=neg_ids,
    )
    imgs_u8 = decode_flux2_latents_uint8(pipe, latents, lat_ids, height=args.image_size, width=args.image_size)

    cols = min(2, len(imgs_u8))
    rows = []
    h, w, c = imgs_u8[0].shape
    for i in range(0, len(imgs_u8), cols):
        row_imgs = list(imgs_u8[i : i + cols])
        while len(row_imgs) < cols:
            row_imgs.append(np.zeros((h, w, c), dtype=np.uint8))
        rows.append(np.concatenate(row_imgs, axis=1))
    grid = np.concatenate(rows, axis=0)
    Image.fromarray(grid).save(args.output)
    print(f"Saved {len(imgs_u8)} image(s) ({nfe} NFE) to {args.output}")


if __name__ == "__main__":
    main()
