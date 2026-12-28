# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


#################################################################################
#                                 Core SiT Model                                #
#################################################################################

class SiTBlock(nn.Module):
    """
    A SiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of SiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class SiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        learn_sigma=True,
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            SiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in SiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y):
        """
        Forward pass of SiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N,) tensor of class labels
        """
        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        t = self.t_embedder(t)                   # (N, D)
        y = self.y_embedder(y, self.training)    # (N, D)
        c = t + y                                # (N, D)
        for block in self.blocks:
            x = block(x, c)                      # (N, T, D)
        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                   # (N, out_channels, H, W)
        if self.learn_sigma:
            x, _ = x.chunk(2, dim=1)
        return x

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass of SiT, but also batches the unconSiTional forward pass for classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        # eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)


def default_inl_alpha(model_name, mode="SDE", num_sampling_steps=250):
    """Default inference scale alpha across SiT model sizes and ODE/SDE step counts."""
    if model_name and (model_name.startswith("SiT-B/") or model_name.startswith("SiT-L/")):
        return 1.00
    if mode == "ODE" and num_sampling_steps <= 64:
        return 1.00
    return 0.85


class InLSiT(nn.Module):
    """Input Linear Layer (InL) on a frozen SiT backbone: time-modulated input linear layer W(t)
    paired with two upper-half temporary linear shortcuts (D1, D2) during post-training.
    """
    def __init__(self, backbone, feature_block=None, shortcut_block=None, use_shortcuts=True):
        super().__init__()
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.backbone.eval()

        depth = len(self.backbone.blocks)
        hidden_size = self.backbone.pos_embed.shape[-1]
        self.feature_block = int(round(depth * 22.0 / 28.0)) if feature_block is None else int(feature_block)
        self.shortcut_block = (
            max(1, min(self.feature_block - 1, int(round(self.feature_block * 16.0 / 22.0))))
            if shortcut_block is None else int(shortcut_block)
        )
        if not (1 <= self.shortcut_block < self.feature_block <= depth):
            raise ValueError(
                f"Require 1 <= shortcut_block ({self.shortcut_block}) < feature_block ({self.feature_block}) <= depth ({depth})"
            )

        # Input linear layer W(t) = diag(1 + s(t)) W diag(1 + g(t))
        self.W = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.zeros_(self.W.weight)
        self.w_tmod = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.SiLU(),
            nn.Linear(128, 2 * hidden_size),
        )
        nn.init.zeros_(self.w_tmod[2].weight)
        nn.init.zeros_(self.w_tmod[2].bias)

        # Upper-half temporary shortcuts (D1 at shortcut_block, D2 at feature_block), removed at inference
        if use_shortcuts:
            self.D1 = nn.Linear(hidden_size, hidden_size, bias=False)
            self.D2 = nn.Linear(hidden_size, hidden_size, bias=False)
            nn.init.zeros_(self.D1.weight)
            nn.init.zeros_(self.D2.weight)
        else:
            self.D1 = None
            self.D2 = None

    @property
    def in_channels(self):
        return self.backbone.in_channels

    @property
    def out_channels(self):
        return self.backbone.out_channels

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def inl_modules(self):
        mods = [("W", self.W), ("w_tmod", self.w_tmod)]
        if self.D1 is not None:
            mods.append(("D1", self.D1))
        if self.D2 is not None:
            mods.append(("D2", self.D2))
        return mods

    def inl_parameters(self):
        return [p for _, m in self.inl_modules() for p in m.parameters()]

    def inl_state_dict(self, include_shortcuts=True):
        state = {}
        for name, mod in self.inl_modules():
            if not include_shortcuts and name in ("D1", "D2"):
                continue
            for k, v in mod.state_dict().items():
                state[f"{name}.{k}"] = v.detach().cpu()
        return state

    @classmethod
    def from_checkpoint(cls, backbone, ckpt_path, expected_model=None, expected_image_size=None, s_d=0.0):
        """Wrap a frozen SiT backbone and load InL weights (omits temporary shortcuts D1, D2 when s_d == 0)."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict):
            raise ValueError(f"Invalid InL checkpoint at {ckpt_path}: expected a dict.")
        cfg = ckpt.get("config")
        if not isinstance(cfg, dict) or type(cfg.get("format_version")) is not int or cfg.get("format_version") != 1:
            raise ValueError(f"InL checkpoint {ckpt_path} is missing a valid v1 'config' header.")
        if cfg.get("backbone_family") != "SiT":
            raise ValueError(
                f"Checkpoint backbone_family={cfg.get('backbone_family')!r} does not match 'SiT'."
            )
        if expected_model is not None and cfg.get("model") != expected_model:
            raise ValueError(
                f"Checkpoint model={cfg.get('model')!r} does not match expected {expected_model!r}."
            )
        ckpt_size = cfg.get("image_size")
        if type(ckpt_size) is not int or ckpt_size <= 0:
            raise ValueError(f"Checkpoint image_size={ckpt_size!r} must be a positive int.")
        if expected_image_size is not None and ckpt_size != int(expected_image_size):
            raise ValueError(
                f"Checkpoint image_size={ckpt_size!r} does not match expected {expected_image_size}."
            )
        if cfg.get("path_type") != "Linear" or cfg.get("prediction") != "velocity":
            raise ValueError(
                f"Incompatible SiT transport config in {ckpt_path}: "
                f"path_type={cfg.get('path_type')!r}, prediction={cfg.get('prediction')!r} "
                f"(expected 'Linear' and 'velocity')."
            )
        feature_block = cfg.get("feature_block")
        shortcut_block = cfg.get("shortcut_block")
        if type(feature_block) is not int or type(shortcut_block) is not int:
            raise ValueError(
                f"Checkpoint must define integer feature_block and shortcut_block, got {feature_block!r}, {shortcut_block!r}."
            )
        keep_shortcuts = float(s_d) != 0.0
        wrapper = cls(
            backbone,
            feature_block=feature_block,
            shortcut_block=shortcut_block,
            use_shortcuts=keep_shortcuts,
        )
        state = ckpt.get("ema_inl")
        if state is None:
            state = ckpt.get("inl")
        if not isinstance(state, dict):
            raise ValueError(f"InL checkpoint {ckpt_path} is missing 'ema_inl'/'inl' weights.")
        bad_backbone = [k for k in state if k.startswith("backbone.")]
        if bad_backbone:
            raise ValueError(f"InL checkpoint must not contain backbone weights: {bad_backbone[:5]}")
        if not keep_shortcuts:
            state = {k: v for k, v in state.items() if k not in ("D1.weight", "D2.weight")}
        expected_keys = set(wrapper.inl_state_dict(include_shortcuts=keep_shortcuts).keys())
        missing = sorted(expected_keys - set(state.keys()))
        unexpected = sorted(set(state.keys()) - expected_keys)
        if missing or unexpected:
            raise ValueError(
                f"InL checkpoint key mismatch: missing={missing}, unexpected={unexpected}"
            )
        for name, mod in wrapper.inl_modules():
            prefix = f"{name}."
            sub_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            mod.load_state_dict(sub_state, strict=True)
        return wrapper

    @torch.no_grad()
    def fold_weight(self, t_scalar, alpha=1.0):
        """Fold (g(t_k), s(t_k)) and scale alpha offline into W_k = alpha * diag(1 + s(t_k)) W diag(1 + g(t_k))."""
        device = self.W.weight.device
        w_dtype = self.W.weight.dtype
        mlp_dtype = self.backbone.t_embedder.mlp[0].weight.dtype
        t_tensor = torch.as_tensor(t_scalar, device=device, dtype=mlp_dtype).reshape(1)
        t_emb = self.backbone.t_embedder(t_tensor).to(w_dtype)
        g_in, s_out = self.w_tmod(F.silu(t_emb)).chunk(2, dim=-1)
        w_k = (1.0 + s_out.squeeze(0)).unsqueeze(1) * self.W.weight * (1.0 + g_in.squeeze(0)).unsqueeze(0)
        return w_k if float(alpha) == 1.0 else (float(alpha) * w_k)

    @torch.no_grad()
    def fold_schedule(self, timesteps, alpha=1.0):
        """Precompute folded d x d matrices {W_k} offline across a fixed sampling schedule {t_k}."""
        return {
            round(float(t_k.item() if torch.is_tensor(t_k) else t_k), 8): self.fold_weight(t_k, alpha=alpha)
            for t_k in timesteps
        }

    def project(self, h_bar, t_emb, alpha=1.0):
        g_in, s_out = self.w_tmod(F.silu(t_emb)).chunk(2, dim=-1)
        out = (1.0 + s_out.unsqueeze(1)) * self.W((1.0 + g_in.unsqueeze(1)) * h_bar)
        return out if alpha == 1.0 else (alpha * out)

    def forward_step(self, x, t, y, h_bar=None, alpha=1.0, s_d=0.0, stop_at_feature=False, folded_w=None):
        b = self.backbone
        x = b.x_embedder(x) + b.pos_embed
        t_emb = b.t_embedder(t)
        if h_bar is not None and (folded_w is not None or alpha != 0.0):
            if folded_w is not None:
                x = x + F.linear(h_bar, folded_w.to(dtype=h_bar.dtype))
            else:
                x = x + self.project(h_bar, t_emb, alpha=alpha)
        c = t_emb + b.y_embedder(y, False)
        h_bar_next = None
        for i, block in enumerate(b.blocks):
            x = block(x, c)
            if h_bar is not None and s_d != 0.0 and self.D1 is not None and (i + 1) == self.shortcut_block:
                x = x + s_d * self.D1(h_bar)
            if (i + 1) == self.feature_block:
                h_bar_next = F.layer_norm(x, (x.shape[-1],), eps=1e-6)
                if stop_at_feature:
                    return h_bar_next
                if h_bar is not None and s_d != 0.0 and self.D2 is not None:
                    x = x + s_d * self.D2(h_bar)
        x = b.unpatchify(b.final_layer(x, c))
        if b.learn_sigma:
            x, _ = x.chunk(2, dim=1)
        return x, h_bar_next

    def forward(self, x, t, y):
        if not self.training:
            return self.forward_step(x, t, y, h_bar=None, s_d=0.0, stop_at_feature=False)[0]
        with torch.no_grad():
            if x.is_cuda and torch.is_autocast_enabled():
                amp_dtype = (
                    torch.get_autocast_dtype("cuda")
                    if hasattr(torch, "get_autocast_dtype")
                    else torch.get_autocast_gpu_dtype()
                )
                with torch.amp.autocast("cuda", enabled=True, dtype=amp_dtype, cache_enabled=False):
                    h_bar = self.forward_step(x, t, y, h_bar=None, s_d=0.0, stop_at_feature=True)
            else:
                h_bar = self.forward_step(x, t, y, h_bar=None, s_d=0.0, stop_at_feature=True)
        out, _ = self.forward_step(x, t, y, h_bar=h_bar, alpha=1.0, s_d=1.0, stop_at_feature=False)
        return out


class InLSampler:
    """Guidance-free sampler reusing cached previous-step normalized deep features through W(t).
    Folds (g(t_k), s(t_k)) offline into W_k across fixed sampling schedules (N steps = N NFE).
    """
    def __init__(self, model, alpha=0.85, s_d=0.0, use_bf16=False, timesteps=None, folded_weights=None):
        self.model = model
        self.alpha = float(alpha)
        self.s_d = float(s_d)
        self.use_bf16 = bool(use_bf16)
        self.h_bar = None
        if folded_weights is not None:
            self.folded_weights = folded_weights
        elif timesteps is not None and self.alpha != 0.0:
            self.folded_weights = self.model.fold_schedule(timesteps, alpha=self.alpha)
        else:
            self.folded_weights = {}

    def reset(self):
        self.h_bar = None

    def _get_folded_weight(self, t):
        if self.alpha == 0.0:
            return None
        t0 = t.reshape(-1)[0]
        if t.numel() > 1 and not bool(torch.all(t == t0)):
            return None
        key = round(float(t0.item()), 8)
        w_k = self.folded_weights.get(key)
        if w_k is None:
            w_k = self.model.fold_weight(t0, alpha=self.alpha)
            self.folded_weights[key] = w_k
        return w_k

    @torch.no_grad()
    def __call__(self, x, t, y):
        folded_w = None if self.h_bar is None else self._get_folded_weight(t)
        if self.use_bf16 and x.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out, self.h_bar = self.model.forward_step(
                    x, t, y, h_bar=self.h_bar, alpha=self.alpha,
                    s_d=self.s_d, stop_at_feature=False, folded_w=folded_w,
                )
            return out.float()
        out, self.h_bar = self.model.forward_step(
            x, t, y, h_bar=self.h_bar, alpha=self.alpha,
            s_d=self.s_d, stop_at_feature=False, folded_w=folded_w,
        )
        return out


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


#################################################################################
#                                   SiT Configs                                  #
#################################################################################

def SiT_XL_2(**kwargs):
    return SiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def SiT_XL_4(**kwargs):
    return SiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

def SiT_XL_8(**kwargs):
    return SiT(depth=28, hidden_size=1152, patch_size=8, num_heads=16, **kwargs)

def SiT_L_2(**kwargs):
    return SiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def SiT_L_4(**kwargs):
    return SiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

def SiT_L_8(**kwargs):
    return SiT(depth=24, hidden_size=1024, patch_size=8, num_heads=16, **kwargs)

def SiT_B_2(**kwargs):
    return SiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def SiT_B_4(**kwargs):
    return SiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)

def SiT_B_8(**kwargs):
    return SiT(depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs)

def SiT_S_2(**kwargs):
    return SiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def SiT_S_4(**kwargs):
    return SiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

def SiT_S_8(**kwargs):
    return SiT(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)


SiT_models = {
    'SiT-XL/2': SiT_XL_2,  'SiT-XL/4': SiT_XL_4,  'SiT-XL/8': SiT_XL_8,
    'SiT-L/2':  SiT_L_2,   'SiT-L/4':  SiT_L_4,   'SiT-L/8':  SiT_L_8,
    'SiT-B/2':  SiT_B_2,   'SiT-B/4':  SiT_B_4,   'SiT-B/8':  SiT_B_8,
    'SiT-S/2':  SiT_S_2,   'SiT-S/4':  SiT_S_4,   'SiT-S/8':  SiT_S_8,
}
