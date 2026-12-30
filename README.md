# Eliminating Classifier-Free Guidance in Diffusion Transformers with One Linear Layer

**[Bocheng Li](mailto:bcli@mail.ustc.edu.cn)**<sup>1,2</sup>, **[Linli Xu](mailto:linlixu@ustc.edu.cn)**<sup>1,2,*</sup>  
<sup>1</sup>University of Science and Technology of China &emsp; <sup>2</sup>State Key Laboratory of Cognitive Intelligence

[[Paper](https://arxiv.org/abs/2612.44509)] &nbsp; [[Project Page](https://bc-li.github.io/InL/)] &nbsp; [[Checkpoints](https://huggingface.co/amezzz/InL)] &nbsp; [[BibTeX](#bibtex)]

Official PyTorch implementation of **Input Linear Layer (InL)**.

<p align="center">
  <img src="assets/teaser.png" width="56%" alt="ImageNet-256 generation without guidance"/>
</p>
<p align="center">
  <em>ImageNet 256×256 generation without guidance. Adding one input linear layer (InL) to a frozen Diffusion Transformer lowers unguided FID across model sizes and reaches 1.32 FID on REPA-SiT-XL/2 in 2 post-training epochs.</em>
</p>

## Overview

**InL** eliminates Classifier-Free Guidance (CFG) on a frozen Diffusion Transformer under its unchanged denoising mean squared error (MSE) loss. At inference, one time-modulated input linear layer $W(t) \in \mathbb{R}^{d \times d}$ projects cached previous-step deep features back to the first block so $N$-step sampling runs in $N$ function evaluations (NFE). During post-training, two upper-half linear layers $(D_1, D_2)$ act as temporary shortcuts under MSE and are discarded at inference so the update from $W(t)$ takes effect without guidance.

<p align="center">
  <img src="assets/method.png" width="100%" alt="InL method overview"/>
</p>
<p align="center">
  <em>(a) Direct MSE post-training of W(t) holds predictions near the conditional mean μ<sub>c</sub>. (b) Post-training W(t) extracts normalized deep features without gradients and pairs W(t) with two temporary upper-half shortcuts (D<sub>1</sub>, D<sub>2</sub>). (c) Inference removes (D<sub>1</sub>, D<sub>2</sub>) and feeds scaled previous-step features αW(t)h̄<sub>k−1</sub> to the input without guidance.</em>
</p>

```python
# run(h, t, y, a, b): frozen blocks a+1..b
# W(t, h_bar): time-modulated d x d input linear layer
# D1, D2:      temporary d x d linear layers at l1, l
def train_step(x_t, t, y, v_gt):        # post-training
    with torch.no_grad():               # feature pass
        h_bar = ln(run(embed(x_t), t, y, 0, l))
    h = embed(x_t) + W(t, h_bar)        # InL input layer
    h = run(h, t, y, 0, l1) + D1(h_bar) # shortcut 1
    h = run(h, t, y, l1, l) + D2(h_bar) # shortcut 2
    v = head(run(h, t, y, l, L), t, y)
    return mse_loss(v, v_gt)            # 0% dropout

def sample(z, y, grid, alpha):          # inference w/o CFG
    x, h_bar = z, 0                     # D1, D2 removed
    for t, t_next in grid:              # N steps = N NFE
        h_l = run(embed(x) + alpha * W(t, h_bar),
                  t, y, 0, l)
        v = head(run(h_l, t, y, l, L), t, y)
        x, h_bar = solver_step(x, v, t, t_next), ln(h_l)
    return x
```

On any fixed $N$-step schedule $\lbrace t_k \rbrace_{k=1}^N$, channel modulations $(g(t_k), s(t_k))$ fold offline into $W_k = \mathrm{diag}(\mathbf{1} + s(t_k)) W \mathrm{diag}(\mathbf{1} + g(t_k))$ so each step evaluates one $d \times d$ matrix multiply (`+0.29%` FLOPs per step on XL/2).

## Main Results

### ImageNet 256×256 Generation

Evaluated over 50,000 fixed-seed samples on frozen Diffusion Transformers (`2` post-training epochs = `10K` steps at batch size `256` on `4× H100` GPUs). Latency measures single-H100 `bf16` denoising time (`ms/img`) for 250-step sampling (`250`-step DDPM on DiT-XL/2 and `250`-step SDE on SiT and REPA).

| Backbone | Method | Train Ep. | Train. Params | Infer. Params | NFE | ms/img | FID ↓ | sFID ↓ | IS ↑ | Prec. ↑ | Rec. ↑ | FD<sub>DINOv2</sub> ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SiT-B/2** | CFG ($w=1.5$) | 0 | 0.0M | 130M | 500 | 65.2 | 9.79 | 5.01 | 123.2 | 0.74 | 0.55 | 418.8 |
| | Unguided | 0 | 0.0M | 130M | 250 | 32.7 | 28.06 | 6.39 | 54.0 | 0.57 | **0.65** | 640.3 |
| | **InL** | +2.0 | 2.1M | 131M | 250 | 36.5 | **12.21** | **6.08** | **93.5** | **0.69** | 0.58 | **381.4** |
| **SiT-L/2** | CFG ($w=1.5$) | 0 | 0.0M | 458M | 500 | 191.2 | 3.54 | 4.60 | 204.7 | 0.82 | 0.54 | 183.1 |
| | Unguided | 0 | 0.0M | 458M | 250 | 95.6 | 13.66 | **5.19** | 91.8 | 0.66 | **0.65** | 360.2 |
| | **InL** | +2.0 | 3.5M | 460M | 250 | 99.9 | **5.05** | 5.93 | **162.5** | **0.78** | 0.55 | **157.3** |
| **DiT-XL/2** | CFG ($w=1.5$) | 0 | 0.0M | 675M | 500 | 283.3 | 2.16 | 4.59 | 279.4 | 0.83 | 0.58 | 74.4 |
| | Unguided | 0 | 0.0M | 675M | 250 | 141.6 | 9.36 | 6.79 | 124.1 | 0.67 | **0.67** | 205.6 |
| | **InL** | +2.0 | 4.4M | 677M | 250 | 143.0 | **1.76** | **3.96** | **220.3** | **0.77** | 0.64 | **64.0** |
| **SiT-XL/2** | CFG ($w=1.5$) | 0 | 0.0M | 675M | 500 | 284.1 | 1.96 | 4.47 | 270.6 | 0.82 | 0.59 | 90.1 |
| | Unguided | 0 | 0.0M | 675M | 250 | 142.5 | 8.54 | 6.19 | 131.8 | 0.69 | **0.67** | 225.2 |
| | **InL** | +2.0 | 4.4M | 677M | 250 | 144.5 | **1.90** | **4.09** | **233.4** | **0.80** | 0.61 | **80.4** |
| **REPA-SiT-XL/2** | Interval CFG ($w=1.8$) | 0 | 0.0M | 675M | 422 | 237.6 | 1.30 | 4.62 | 307.1 | 0.79 | 0.65 | 53.8 |
| | Unguided | 0 | 0.0M | 675M | 250 | 140.0 | 5.80 | 5.67 | 156.7 | 0.70 | **0.68** | 143.0 |
| | **InL** | +2.0 | 4.4M | 677M | 250 | 143.1 | **1.32** | **4.04** | **252.5** | **0.78** | 0.66 | **46.5** |

### Zero-Shot Text-to-Image Generation on FLUX.2-klein-base-4B

Post-trained on `74,321` CC12M photographs (`512×512`, `0%` text dropout, `6K` steps at batch size `64`, `2.1` hours on `4× H100` GPUs) with the `3.88B` FLUX.2-klein-base-4B backbone frozen (`3.89B` with InL), and evaluated zero-shot without guidance on MS-COCO `val2017` (`5,000` prompts), GenEval, and DPG-Bench.

| Method | Steps / NFE | Cost | FID ↓ | FD<sub>DINOv2</sub> ↓ | Prec. ↑ | Rec. ↑ | CLIP ↑ | HPSv2.1 ↑ | GenEval ↑ | DPG ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CFG ($w=4.0$, equal NFE) | 16 / 32 | 1.00× | 27.65 | 295.6 | 0.72 | 0.44 | 0.382 | 28.00 | – | – |
| CFG ($w=4.0$, equal steps) | 32 / 64 | 1.97× | 27.09 | 291.5 | 0.73 | 0.45 | 0.382 | 28.26 | 0.748 | 85.35 |
| Unguided ($w=1.0$) | 32 / 32 | 1.00× | 23.20 | 341.6 | 0.52 | **0.68** | 0.339 | 21.20 | 0.390 | 76.52 |
| LoRA-$r32$ (0% drop, unmerged) | 32 / 32 | 1.34× | 21.56 | 295.7 | 0.57 | 0.64 | 0.331 | 21.47 | 0.351 | 75.05 |
| InL (no shortcuts, $\alpha=0.50$) | 32 / 32 | 1.02× | 20.16 | 279.8 | 0.61 | 0.63 | 0.342 | 22.48 | 0.397 | 77.29 |
| **InL** (16 steps, $\alpha=0.50$) | 16 / 16 | 0.52× | 19.51 | 241.9 | 0.69 | 0.55 | 0.356 | 24.57 | – | – |
| **InL** ($\alpha=0.35$) | 32 / 32 | 1.01× | **18.16** | 232.4 | 0.67 | 0.60 | 0.357 | 24.61 | – | – |
| **InL** ($\alpha=0.50$) | 32 / 32 | 1.01× | 19.10 | **229.5** | 0.71 | 0.56 | **0.358** | 25.37 | 0.530 | 80.71 |
| **InL** ($\alpha=0.65$) | 32 / 32 | 1.01× | 20.35 | 235.7 | **0.72** | 0.53 | **0.358** | **25.83** | **0.537** | **81.03** |

## Installation

Python $\ge 3.10$ and PyTorch $\ge 2.1$ with CUDA (`bf16` recommended):

```bash
pip install torch torchvision timm diffusers accelerate transformers torchdiffeq numpy pillow tqdm
```

Pretrained backbone weights:

- **DiT-XL/2** and **REPA-SiT-XL/2** download automatically when `PRETRAINED_CKPT` is omitted, or accept a local checkpoint via `PRETRAINED_CKPT=/path/to/ckpt.pt`.
- **SiT-B/2, SiT-L/2, SiT-XL/2**: official checkpoints are hosted on Hugging Face ([nyu-visionx/SiT-collections](https://huggingface.co/nyu-visionx/SiT-collections)). Pass `PRETRAINED_CKPT=/path/to/SiT-XL-2-256x256.pt`.
- **FLUX.2-klein-base-4B**: loaded via `diffusers` from [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) (or a local snapshot passed to `MODEL_ID`).

## Post-Training

All backbones remain frozen and train with identical default settings under the original denoising MSE loss (2 epochs on ImageNet-1K, 6K steps on CC12M for FLUX.2-klein-base-4B):

```bash
# SiT-XL/2 (or set MODEL=SiT-B/2 / MODEL=SiT-L/2 with matching PRETRAINED_CKPT)
DATA_PATH=/path/to/imagenet/train PRETRAINED_CKPT=/path/to/SiT-XL-2-256x256.pt \
NGPUS=4 bash scripts/train_sit.sh

# REPA-SiT-XL/2 (raw ImageNet train/ via DATA_PATH, or precomputed REPA latents via DATA_DIR)
DATA_PATH=/path/to/imagenet/train NGPUS=4 bash scripts/train_repa.sh

# DiT-XL/2
DATA_PATH=/path/to/imagenet/train NGPUS=4 bash scripts/train_dit.sh

# FLUX.2-klein-base-4B (pre-encode 512x512 CC12M WebDataset shards, then post-train)
torchrun --nnodes=1 --nproc_per_node=4 FLUX2/preencode.py \
    --tar-dir /path/to/cc12m_shards --out-dir /path/to/cc12m_latents
LATENTS_DIR=/path/to/cc12m_latents NGPUS=4 bash scripts/train_flux2.sh
```

## Sampling

Generate qualitative image grids on a single GPU without guidance (pretrained inference-only InL checkpoints for all six backbones are available on [Hugging Face](https://huggingface.co/amezzz/InL)):

```bash
# DiT-XL/2 (saves DiT/sample.png)
(cd DiT && python sample.py --vae ema --bf16 \
    --inl-ckpt results/000-DiT-XL-2-InL/checkpoints/0010000.pt)

# SiT-XL/2 (saves SiT/sample.png)
(cd SiT && python sample.py SDE --vae ema --bf16 \
    --inl-ckpt results/000-SiT-XL-2-InL-Linear-velocity-None/checkpoints/0010000.pt)

# FLUX.2-klein-base-4B (saves FLUX2/sample.png)
(cd FLUX2 && python sample.py \
    --inl-ckpt results/000-FLUX2-klein-base-4B-InL/checkpoints/0006000.pt)
```

## Evaluation

Generate 50,000 ImageNet 256×256 samples (optional `ADM_EVALUATOR` and `ADM_REF_NPZ` from [openai/guided-diffusion](https://github.com/openai/guided-diffusion/tree/main/evaluations) compute FID, sFID, IS, Precision, and Recall automatically) or evaluate zero-shot text-to-image benchmarks:

```bash
# DiT-XL/2 (250-step DDPM)
INL_CKPT=DiT/results/000-DiT-XL-2-InL/checkpoints/0010000.pt NGPUS=4 bash scripts/eval_dit.sh

# SiT-XL/2 (250-step SDE; set MODEL=SiT-B/2 or MODEL=SiT-L/2 for smaller backbones)
INL_CKPT=SiT/results/000-SiT-XL-2-InL-Linear-velocity-None/checkpoints/0010000.pt NGPUS=4 bash scripts/eval_sit.sh

# SiT-XL/2 few-step deterministic AB2 (64 NFE -> 1.94 FID)
INL_CKPT=SiT/results/000-SiT-XL-2-InL-Linear-velocity-None/checkpoints/0010000.pt NGPUS=4 MODE=ODE STEPS=64 bash scripts/eval_sit.sh

# REPA-SiT-XL/2 (250-step SDE)
INL_CKPT=REPA/exps/inl-repa-xl2/checkpoints/0010000.pt NGPUS=4 bash scripts/eval_repa.sh

# FLUX.2-klein-base-4B zero-shot MS-COCO val2017 (also supports BENCH=geneval or dpg_bench)
INL_CKPT=FLUX2/results/000-FLUX2-klein-base-4B-InL/checkpoints/0006000.pt \
COCO_CAPTIONS_JSON=/path/to/coco/annotations/captions_val2017.json \
NGPUS=4 BENCH=coco_val2017 bash scripts/eval_flux2.sh
```

## Acknowledgements

This repository builds directly upon the official open-source implementations of **DiT** ([facebookresearch/DiT](https://github.com/facebookresearch/DiT)), **SiT** ([willisma/SiT](https://github.com/willisma/SiT)), **REPA** ([sihyun-yu/REPA](https://github.com/sihyun-yu/REPA)), and **FLUX.2** ([black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)). Commit `6cb6d01` preserves the unmodified upstream `DiT`, `SiT`, and `REPA` source trees. Inspect the `InL` model diff via `git diff 6cb6d01 -- DiT/ SiT/ REPA/`. All `InL` additions are released under the [MIT License](LICENSE), and bundled upstream directories remain under their respective licenses.

## BibTeX

```bibtex
@article{li2026inl,
  title   = {Eliminating Classifier-Free Guidance in Diffusion Transformers with One Linear Layer},
  author  = {Li, Bocheng and Xu, Linli},
  journal = {arXiv preprint arXiv:2612.44509},
  year    = {2026}
}
```
