#!/usr/bin/env python3
"""Pre-encode 512x512 photographs into packed FLUX.2-klein-base-4B VAE latents for InL post-training.

Supports either:
  1. CC12M WebDataset (.tar) shards (`--tar-dir`) filtered for real photographs with minimum side >= 512,
     aspect ratio <= 2.0, and no stock watermarks or synthetic overlays (74,321 photographs in the paper), or
  2. A JSON image-caption manifest (`--manifest-json`, list of `{"image": "/path/to/img.jpg", "captions": [...]}`).

Outputs `latents.npy` (float16, [N, 1024, 128]), `captions.json`, `image_ids.json`, and `meta.json`.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import io
import json
import os
import re
import shutil
import tarfile
import time
import urllib.parse

import numpy as np
from numpy.lib import format as npfmt
from PIL import Image

from models import DEFAULT_FLUX2_MODEL_ID


LATENT_CACHE_VERSION = "inl_flux2_latents_v1"
CC12M_FILTER_VERSION = "cc12m_clean_v2.3"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")

SAFE_STOCK_HOSTS = (
    "stockholm", "woodstock", "stockton", "stockport", "livestock", "birkenstock",
)

BLOCKED_HOST_SUBSTRS = (
    "shutterstock", "gettyimages", "getty.", "alamy", "123rf", "dreamstime",
    "depositphotos", "istock", "fotostock", "agefotostock", "robertharding",
    "photocase", "rawpixel", "storyblocks", "videoblocks", "audioblocks",
    "graphicstock", "envato", "graphicriver", "themeforest", "pond5",
    "westend61", "plainpicture", "masterfile", "superstock", "sciencephoto",
    "naturepl.", "rexfeatures", "corbis", "fotolia", "dissolve.com",
    "zenfolio", "photoshelter", "colourbox", "picxy.com", "creativemarket",
    "freepik", "vecteezy", "pngtree", "cleanpng", "kisspng", "pngimg",
    "clipart", "flaticon", "icons8", "iconfinder", "thenounproject",
    "canva.com", "piktochart", "venngage", "wixstatic.com",
    "alibaba", "alicdn", "aliexpress", "taobao", "tmall", "1688.com",
    "media-amazon.com", "images-amazon.com", "ssl-images-amazon",
    "ebayimg.com", "ebaystatic.com", "walmartimages.com", "etsystatic.com",
    "cdn.shopify.com", "artprintimages", "allposters", "fineartamerica",
    "redbubble", "zazzle", "cafepress", "society6", "displate",
    "slideplayer", "slideshare", "slideserve", "scribd", "researchgate.net",
    "imgflip", "quickmeme", "memegenerator", "knowyourmeme", "9gag",
    "deviantart", "artstation", "behance.net", "dribbble.com",
)

BLOCKED_URL_PATH_SUBSTRS = (
    "shutterstock", "graphicstock", "istock", "gettyimages", "alamy",
    "dreamstime", "depositphotos", "123rf", "bigstock", "vectorstock",
    "stock-photo", "stock_photo", "stockphoto", "stock-image", "stock_image",
    "stock-vector", "stock-illustration", "watermark", "/image/preview/",
    "over-white-background", "on-white-background", "white-background",
    "isolated-on-white", "isolated_on_white", "clipart", "clip-art",
    "infographic", "screenshot", "screen-shot", "mockup", "mock-up",
    "movie-poster", "film-poster", "greeting-card", "book-cover",
    "oil-painting", "acrylic-painting", "watercolor", "collage",
)

CAPTION_REJECT_RE = re.compile(
    r"(?:"
    r"\bthe\s+description\b|\bdescription\s+(?:for|of)\s+this\b|"
    r"\b(?:this|the)\s+(?:image|picture|photo|photograph)\s+(?:shows|depicts|is|features)\b|"
    r"\bcannot\s+determine\b|\bunable\s+to\s+describe\b|"
    r"\b(?:white|plain|solid|blank|transparent|seamless|isolated|neutral|flat)\s+background\b|"
    r"\bwhite\s+backdrop\b|\bisolated\s+on\b|\bcut[-\s]?out\b|"
    r"\bvideo\s*games?\b|\bgameplay\b|\bscreen\s*shots?\b|\buser\s+interface\b|"
    r"\bweb\s*pages?\b|\bwebsites?\b|\bbrowsers?\b|\bmobile\s+app\b|"
    r"\bcartoon\w*\b|\banime\b|\bmanga\b|\bcomics?\b|\bclip\s*art\b|\bsketches?\b|"
    r"\bline\s+art\b|\bdrawing\s+of\b|\bwatercolor\b|\boil\s+painting\b|\bpaintings?\b|"
    r"\bdigital\s+art\b|\bvectors?\b|\b3d\b|\bcgi\b|\billustrations?\b|\bpixel\s+art\b|"
    r"\bdiagrams?\b|\bcharts?\b|\bgraphs?\b|\binfographics?\b|\bschematics?\b|\bmap\s+of\b|"
    r"\bpresentation\s+slide\b|\bbook\s+cover\b|\balbum\s+cover\b|\bmagazine\s+cover\b|"
    r"\bposters?\b|\bflyers?\b|\bbrochures?\b|\bbanners?\b|\badvertisements?\b|"
    r"\bmemes?\b|\btemplates?\b|\bmock[-\s]?ups?\b|\bcollages?\b|\bsplit[-\s]screen\b|"
    r"\bwatermarks?\b|\bwatermarked\b|\bshutterstock\b|\bgetty\b|\balamy\b|\bstock\s+photo\b|"
    r"\btexts?\b|\bcaptions?\b|\bsubtitles?\b|\bheadlines?\b|\boverlays?\b|\boverlaid\b|"
    r"\btypography\b|\blogos?\b|\btrademark\b"
    r")",
    re.IGNORECASE,
)


def verify_npy_file(path: str, expected_shape=None, expected_dtype=None):
    """Verify .npy header (shape, C-order, dtype) and exact file byte length."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing .npy file: {path}")
    file_size = os.path.getsize(path)
    with open(path, "rb") as fp:
        ver = npfmt.read_magic(fp)
        if ver == (1, 0):
            sh, fo, dt = npfmt.read_array_header_1_0(fp)
        elif ver == (2, 0):
            sh, fo, dt = npfmt.read_array_header_2_0(fp)
        else:
            raise ValueError(f"Unsupported .npy version {ver} in {path}")
        header_end = fp.tell()
    if fo:
        raise ValueError(f"Fortran-order .npy not supported: {path}")
    data_bytes = int(np.prod(sh)) * dt.itemsize
    if file_size != header_end + data_bytes:
        raise ValueError(
            f"Corrupt .npy size in {path}: expected {header_end + data_bytes} bytes, got {file_size}"
        )
    if expected_shape is not None and tuple(sh) != tuple(expected_shape):
        raise ValueError(f"Shape mismatch in {path}: expected {expected_shape}, got {sh}")
    if expected_dtype is not None and dt != np.dtype(expected_dtype):
        raise ValueError(f"Dtype mismatch in {path}: expected {expected_dtype}, got {dt}")
    return tuple(sh), dt, header_end, data_bytes


def stream_npy_shards(shard_paths: list[str], out_npy: str, chunk_bytes: int = 16 * 1024 * 1024):
    """Stream-concatenate per-rank .npy shards into a single C-order .npy archive."""
    total_n, tail_shape, dtype, offsets = 0, None, None, []
    for sp in shard_paths:
        sh, dt, header_end, data_bytes = verify_npy_file(sp)
        if tail_shape is None:
            tail_shape, dtype = sh[1:], dt
        elif sh[1:] != tail_shape or dt != dtype:
            raise ValueError(f"Shard shape/dtype mismatch in {sp}")
        offsets.append((sp, header_end, data_bytes))
        total_n += int(sh[0])

    out_shape = (total_n, *tail_shape)
    with open(out_npy, "wb") as fout:
        npfmt.write_array_header_2_0(
            fout,
            {
                "descr": npfmt.dtype_to_descr(dtype),
                "fortran_order": False,
                "shape": out_shape,
            },
        )
        for sp, off, nbytes in offsets:
            with open(sp, "rb") as fp:
                fp.seek(off)
                rem = nbytes
                while rem > 0:
                    buf = fp.read(min(chunk_bytes, rem))
                    if not buf:
                        raise EOFError(f"Truncated shard: {sp}")
                    fout.write(buf)
                    rem -= len(buf)
    verify_npy_file(out_npy, expected_shape=out_shape, expected_dtype=dtype)
    return out_shape


def clean_prompt(raw) -> str:
    if raw is None:
        return ""
    s = " ".join(str(raw).replace("\x00", " ").split()).strip()
    if len(s) < 20 or len(s) > 1500 or s.endswith(":") or len(s.split()) < 4:
        return ""
    return s


def check_url_cleanliness(url: str) -> bool:
    if not url:
        return True
    ul = url.lower()
    try:
        host = urllib.parse.urlsplit(ul).netloc.split(":", 1)[0]
        if host.startswith("www."):
            host = host[4:]
    except Exception:
        host = ""
    if "stock" in host and not any(safe in host for safe in SAFE_STOCK_HOSTS):
        return False
    if "wallpaper" in host:
        return False
    if any(sub in host for sub in BLOCKED_HOST_SUBSTRS):
        return False
    if any(sub in ul for sub in BLOCKED_URL_PATH_SUBSTRS):
        return False
    return True


def crop_resize_u8(pil_img: Image.Image, size: int = 512) -> np.ndarray:
    img = pil_img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    crop = img.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)
    return np.asarray(crop, dtype=np.uint8)


def check_pixel_cleanliness(arr: np.ndarray) -> bool:
    """Fast vectorized check rejecting white frames, studio cutouts, letterboxes, and flat graphics."""
    if arr.shape[0] != 512 or arr.shape[1] != 512:
        arr = np.asarray(Image.fromarray(arr).resize((512, 512), Image.BICUBIC), dtype=np.uint8)
    arr_i = arr.astype(np.int16)
    dx = np.abs(arr_i[:, 1:, :] - arr_i[:, :-1, :]).max(axis=2)
    dy = np.abs(arr_i[1:, :, :] - arr_i[:-1, :, :]).max(axis=2)
    grad = np.zeros((512, 512), dtype=np.int16)
    grad[:, :-1] = np.maximum(grad[:, :-1], dx)
    grad[:-1, :] = np.maximum(grad[:-1, :], dy)
    min_c = arr.min(axis=2)
    max_c = arr.max(axis=2)
    sat = max_c - min_c

    fw = (min_c >= 244) & (sat <= 12) & (grad <= 4)
    if (float(fw[:6, :].mean()) >= 0.80 and float(fw[-6:, :].mean()) >= 0.80) or (
        float(fw[:, :6].mean()) >= 0.80 and float(fw[:, -6:].mean()) >= 0.80
    ):
        return False
    if float(fw.mean()) >= 0.18 and float(fw[256:, :].mean()) >= 0.13:
        return False
    fb = (max_c <= 10) & (grad <= 2)
    if (float(fb[:10, :].mean()) >= 0.92 and float(fb[-10:, :].mean()) >= 0.92) or (
        float(fb[:, :10].mean()) >= 0.92 and float(fb[:, -10:].mean()) >= 0.92
    ):
        return False
    if float(((grad == 0) & (max_c >= 35) & (min_c <= 242)).mean()) >= 0.34:
        return False
    return True


def iter_tar_candidates(
    tar_paths: list[str],
    rank: int,
    world: int,
    size: int,
    min_res: int,
    max_aspect_ratio: float,
    max_images: int = 0,
):
    import torch

    global_idx = 0
    yielded = 0
    for tp in tar_paths:
        cur_stem = None
        cur_img, cur_txt, cur_json = None, None, None

        def _flush():
            nonlocal global_idx, yielded
            if cur_stem is None or not cur_img:
                return None
            jd = None
            url = ""
            if cur_json:
                try:
                    jd = json.loads(cur_json.decode("utf-8", errors="replace"))
                    url = str(jd.get("url") or "") if isinstance(jd, dict) else ""
                except Exception:
                    jd = None
            cap = ""
            if isinstance(jd, dict):
                for k in ("nemotron_caption", "recaption", "coco_caption", "vlm_caption", "prompt", "caption"):
                    if isinstance(jd.get(k), str):
                        cap = clean_prompt(jd[k])
                        if cap:
                            break
            if not cap and cur_txt:
                cap = clean_prompt(cur_txt.decode("utf-8", errors="replace"))
            if not cap or not check_url_cleanliness(url) or CAPTION_REJECT_RE.search(cap):
                return None
            idx_this = global_idx
            global_idx += 1
            if (idx_this % world) != rank:
                return None
            try:
                with Image.open(io.BytesIO(cur_img)) as im:
                    w, h = im.size
                    if min(w, h) < min_res or max(w, h) > max_aspect_ratio * min(w, h):
                        return None
                    arr_u8 = crop_resize_u8(im, size=size)
                if not check_pixel_cleanliness(arr_u8):
                    return None
                t_img = torch.from_numpy(arr_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)
                yielded += 1
                return t_img, [cap]
            except Exception:
                return None

        with open(tp, "rb", buffering=1024 * 1024) as raw_fp:
            with tarfile.open(fileobj=raw_fp, mode="r|", bufsize=1024 * 1024) as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    stem, ext = os.path.splitext(os.path.basename(member.name))
                    ext_l = ext.lower()
                    if ext_l not in IMG_EXTS and ext_l not in (".json", ".txt"):
                        continue
                    if cur_stem is not None and stem != cur_stem:
                        res = _flush()
                        cur_img, cur_txt, cur_json = None, None, None
                        if res is not None:
                            yield res
                            if max_images > 0 and yielded * world >= max_images:
                                return
                    cur_stem = stem
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    payload = fobj.read()
                    if ext_l in IMG_EXTS:
                        cur_img = payload
                    elif ext_l == ".txt":
                        cur_txt = payload
                    elif ext_l == ".json":
                        cur_json = payload
                res = _flush()
                if res is not None:
                    yield res
                    if max_images > 0 and yielded * world >= max_images:
                        return


def iter_manifest_candidates(manifest_json: str, rank: int, world: int, size: int):
    import torch

    with open(manifest_json, "r", encoding="utf-8") as f:
        records = json.load(f)
    for idx, rec in enumerate(records):
        if (idx % world) != rank:
            continue
        img_path = rec["image"]
        caps = rec.get("captions") or ([rec["caption"]] if "caption" in rec else [])
        caps = [str(c).strip() for c in caps if str(c).strip()]
        if not caps:
            continue
        with Image.open(img_path) as im:
            arr_u8 = crop_resize_u8(im, size=size)
        t_img = torch.from_numpy(arr_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        yield t_img, caps


def main():
    parser = argparse.ArgumentParser(description="Pre-encode 512x512 images into FLUX.2 VAE latents.")
    parser.add_argument("--tar-dir", type=str, default=None, help="Directory of CC12M WebDataset .tar shards.")
    parser.add_argument("--manifest-json", type=str, default=None, help="JSON list of {'image': path, 'captions': [...]}.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for latents.npy and captions.json.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_FLUX2_MODEL_ID,
                        help="HuggingFace model ID or local directory for FLUX.2-klein-base-4B.")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--min-res", type=int, default=512)
    parser.add_argument("--max-aspect-ratio", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()

    if bool(args.tar_dir) == bool(args.manifest_json):
        raise ValueError("Specify exactly one of --tar-dir or --manifest-json.")

    import torch
    import torch.distributed as dist
    from diffusers import Flux2KleinPipeline

    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local_rank = 0, 1, 0
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
    if ddp:
        dist.barrier()

    pipe = Flux2KleinPipeline.from_pretrained(
        args.model_id, transformer=None, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16
    ).to(device)
    pipe.vae.eval()
    gen = torch.Generator(device=device).manual_seed(2026 + rank)

    dummy = torch.zeros((1, 3, args.size, args.size), device=device, dtype=torch.bfloat16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lat0 = pipe._pack_latents(pipe._encode_vae_image(dummy, gen))
        tail_shape = tuple(int(d) for d in lat0.shape[1:])

    raw_part = os.path.join(args.out_dir, f".raw_r{rank}.bin")
    npy_part = os.path.join(args.out_dir, f".part_r{rank}.npy")
    cap_part = os.path.join(args.out_dir, f".caps_r{rank}.json")

    if args.tar_dir:
        tfiles = sorted(glob.glob(os.path.join(args.tar_dir, "*.tar")))
        if not tfiles:
            raise FileNotFoundError(f"No .tar shards found in {args.tar_dir}")
        stream = iter_tar_candidates(
            tfiles, rank, world, args.size, args.min_res, args.max_aspect_ratio, args.max_images
        )
    else:
        stream = iter_manifest_candidates(args.manifest_json, rank, world, args.size)

    t0 = time.time()
    local_caps: list[list[str]] = []
    batch_imgs: list[torch.Tensor] = []

    try:
        with open(raw_part, "wb") as rfp:
            for t_img, caps in stream:
                batch_imgs.append(t_img)
                local_caps.append(caps)
                if len(batch_imgs) == args.batch_size:
                    imgs_t = torch.stack(batch_imgs, dim=0).to(device, dtype=torch.bfloat16, non_blocking=True)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        lat = pipe._pack_latents(pipe._encode_vae_image(imgs_t, gen))
                    rfp.write(memoryview(np.ascontiguousarray(lat.half().cpu().numpy())))
                    batch_imgs.clear()
            if batch_imgs:
                imgs_t = torch.stack(batch_imgs, dim=0).to(device, dtype=torch.bfloat16, non_blocking=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    lat = pipe._pack_latents(pipe._encode_vae_image(imgs_t, gen))
                rfp.write(memoryview(np.ascontiguousarray(lat.half().cpu().numpy())))
                batch_imgs.clear()

        n_local = len(local_caps)
        with open(npy_part, "wb") as nfp, open(raw_part, "rb") as rfp:
            npfmt.write_array_header_2_0(
                nfp,
                {
                    "descr": npfmt.dtype_to_descr(np.dtype(np.float16)),
                    "fortran_order": False,
                    "shape": (n_local, *tail_shape),
                },
            )
            shutil.copyfileobj(rfp, nfp, length=16 * 1024 * 1024)
        os.remove(raw_part)
        verify_npy_file(npy_part, expected_shape=(n_local, *tail_shape), expected_dtype=np.float16)
        with open(cap_part, "w", encoding="utf-8") as cfp:
            json.dump(local_caps, cfp)

        if ddp:
            dist.barrier()

        if rank == 0:
            parts = [os.path.join(args.out_dir, f".part_r{r}.npy") for r in range(world)]
            all_caps: list[list[str]] = []
            for r in range(world):
                cp = os.path.join(args.out_dir, f".caps_r{r}.json")
                with open(cp, "r", encoding="utf-8") as cfp:
                    all_caps.extend(json.load(cfp))
                os.remove(cp)

            total_n = len(all_caps)
            if total_n <= 0:
                raise RuntimeError("Zero qualifying images were encoded.")
            out_lat = os.path.join(args.out_dir, "latents.npy")
            sh = stream_npy_shards(parts, out_lat + ".tmp.npy")
            os.replace(out_lat + ".tmp.npy", out_lat)
            for pp in parts:
                if os.path.exists(pp):
                    os.remove(pp)

            with open(os.path.join(args.out_dir, "captions.json"), "w", encoding="utf-8") as cf:
                json.dump(all_caps, cf)
            with open(os.path.join(args.out_dir, "image_ids.json"), "w", encoding="utf-8") as idf:
                json.dump(list(range(total_n)), idf)
            meta = {
                "version": LATENT_CACHE_VERSION,
                "num_images": total_n,
                "size": int(args.size),
                "latent_shape": list(sh),
                "dtype": "float16",
                "filter_version": CC12M_FILTER_VERSION if args.tar_dir else "manifest",
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as mf:
                json.dump(meta, mf, indent=2)
            print(
                f"Saved {total_n:,} FLUX.2 latents {sh} to {args.out_dir} in {time.time() - t0:.1f}s.",
                flush=True,
            )
        if ddp:
            dist.barrier()
    finally:
        for tmp_p in (raw_part, npy_part, cap_part):
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass
        if ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
