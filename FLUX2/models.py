"""Input Linear Layer (InL) wrapper and guidance-free Euler sampler for frozen FLUX.2-klein-base-4B."""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


DEFAULT_FLUX2_MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"


class InLFlux2(nn.Module):
    """Input Linear Layer (InL) on a frozen FLUX.2 Transformer backbone.

    Extracts normalized deep image features at sequential block `feature_block` (default: 20 of 25),
    projects cached previous-step features into image tokens before the first block via W(t),
    and attaches two upper-half temporary linear shortcuts (D1, D2) at (shortcut_block, feature_block)
    (default: (14, 20)) during post-training while leaving the text token stream unmodified.
    """

    def __init__(
        self,
        transformer: nn.Module,
        feature_block: int | None = None,
        shortcut_block: int | None = None,
        bottleneck_dim: int = 256,
        use_shortcuts: bool = True,
    ):
        super().__init__()
        self.transformer = transformer
        self.transformer.requires_grad_(False)
        self.transformer.eval()

        num_double = len(self.transformer.transformer_blocks)
        num_single = len(self.transformer.single_transformer_blocks)
        total_blocks = num_double + num_single

        self.dim = int(self.transformer.inner_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.feature_block = 20 if feature_block is None else int(feature_block)
        self.shortcut_block = 14 if shortcut_block is None else int(shortcut_block)

        if not (num_double < self.shortcut_block < self.feature_block <= total_blocks):
            raise ValueError(
                f"Require {num_double} < shortcut_block ({self.shortcut_block}) "
                f"< feature_block ({self.feature_block}) <= total_blocks ({total_blocks}) "
                f"so both shortcuts act on single-stream image tokens."
            )
        self._shortcut_single_idx = self.shortcut_block - num_double - 1
        self._feature_single_idx = self.feature_block - num_double - 1

        # Input linear layer W(t) = diag(1 + s(t)) W diag(1 + g(t))
        self.W = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.zeros_(self.W.weight)
        self.w_tmod = nn.Sequential(
            nn.Linear(self.dim, self.bottleneck_dim),
            nn.SiLU(),
            nn.Linear(self.bottleneck_dim, 2 * self.dim),
        )
        nn.init.zeros_(self.w_tmod[2].weight)
        nn.init.zeros_(self.w_tmod[2].bias)

        # Upper-half temporary shortcuts (D1 at shortcut_block, D2 at feature_block), removed at inference
        if use_shortcuts:
            self.D1 = nn.Linear(self.dim, self.dim, bias=False)
            self.D2 = nn.Linear(self.dim, self.dim, bias=False)
            nn.init.zeros_(self.D1.weight)
            nn.init.zeros_(self.D2.weight)
        else:
            self.D1 = None
            self.D2 = None

    def train(self, mode: bool = True):
        super().train(mode)
        self.transformer.eval()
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

    def inl_state_dict(self, include_shortcuts: bool = True):
        state = {}
        for name, mod in self.inl_modules():
            if not include_shortcuts and name in ("D1", "D2"):
                continue
            for k, v in mod.state_dict().items():
                state[f"{name}.{k}"] = v.detach().cpu()
        return state

    @classmethod
    def from_checkpoint(
        cls,
        transformer: nn.Module,
        ckpt_path: str,
        expected_image_size: int | None = None,
        s_d: float = 0.0,
    ):
        """Wrap a frozen FLUX.2 Transformer and load InL weights (omits D1, D2 when s_d == 0)."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict):
            raise ValueError(f"Invalid InL checkpoint at {ckpt_path}: expected a dict.")
        cfg = ckpt.get("config")
        if not isinstance(cfg, dict) or type(cfg.get("format_version")) is not int or cfg.get("format_version") != 1:
            raise ValueError(f"InL checkpoint {ckpt_path} is missing a valid v1 'config' header.")
        if cfg.get("backbone_family") != "FLUX2":
            raise ValueError(
                f"Checkpoint backbone_family={cfg.get('backbone_family')!r} does not match 'FLUX2'."
            )
        ckpt_size = cfg.get("image_size")
        if type(ckpt_size) is not int or ckpt_size <= 0:
            raise ValueError(f"Checkpoint image_size={ckpt_size!r} must be a positive int.")
        if expected_image_size is not None and ckpt_size != int(expected_image_size):
            raise ValueError(
                f"Checkpoint image_size={ckpt_size!r} does not match expected {expected_image_size}."
            )
        feature_block = cfg.get("feature_block")
        shortcut_block = cfg.get("shortcut_block")
        bottleneck_dim = cfg.get("bottleneck_dim", 256)
        if type(feature_block) is not int or type(shortcut_block) is not int:
            raise ValueError(
                f"Checkpoint must define integer feature_block and shortcut_block, got {feature_block!r}, {shortcut_block!r}."
            )
        keep_shortcuts = float(s_d) != 0.0
        wrapper = cls(
            transformer,
            feature_block=feature_block,
            shortcut_block=shortcut_block,
            bottleneck_dim=int(bottleneck_dim),
            use_shortcuts=keep_shortcuts,
        )
        state = ckpt.get("ema_inl")
        if state is None:
            state = ckpt.get("inl")
        if not isinstance(state, dict):
            raise ValueError(f"InL checkpoint {ckpt_path} is missing 'ema_inl'/'inl' weights.")
        bad_backbone = [k for k in state if k.startswith("transformer.")]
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

    def _layer_norm(self, h: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(h.float(), (self.dim,), eps=1e-6).to(h.dtype)

    @torch.no_grad()
    def fold_weight(self, t_scalar, alpha: float = 1.0) -> torch.Tensor:
        """Fold (g(t_k), s(t_k)) and scale alpha offline into W_k = alpha * diag(1 + s(t_k)) W diag(1 + g(t_k))."""
        device = self.W.weight.device
        w_dtype = self.W.weight.dtype
        tr_dtype = next(self.transformer.parameters()).dtype
        t_scaled = torch.as_tensor(t_scalar, device=device, dtype=tr_dtype).reshape(1) * 1000.0
        temb = self.transformer.time_guidance_embed(t_scaled, None).to(w_dtype)
        g_in, s_out = self.w_tmod(F.silu(temb)).chunk(2, dim=-1)
        w_k = (1.0 + s_out.squeeze(0)).unsqueeze(1) * self.W.weight * (1.0 + g_in.squeeze(0)).unsqueeze(0)
        return w_k if float(alpha) == 1.0 else (float(alpha) * w_k)

    @torch.no_grad()
    def fold_schedule(self, timesteps, alpha: float = 1.0) -> dict[float, torch.Tensor]:
        """Precompute folded d x d matrices {W_k} offline across normalized schedule {t_k in [0, 1]}."""
        return {
            round(float(t_k.item() if torch.is_tensor(t_k) else t_k), 8): self.fold_weight(t_k, alpha=alpha)
            for t_k in timesteps
        }

    def project(self, h_bar: torch.Tensor, temb: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        w_dtype = self.W.weight.dtype
        g_in, s_out = self.w_tmod(F.silu(temb.to(w_dtype))).chunk(2, dim=-1)
        h_mod = (1.0 + g_in.unsqueeze(1)) * h_bar.to(w_dtype)
        out = (1.0 + s_out.unsqueeze(1)) * self.W(h_mod)
        return out if alpha == 1.0 else (alpha * out)

    def forward_step(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        h_bar: torch.Tensor | None = None,
        alpha: float = 1.0,
        s_d: float = 0.0,
        stop_at_feature: bool = False,
        folded_w: torch.Tensor | None = None,
    ):
        """Run FLUX.2 forward pass on image and text tokens, modifying only the image token stream."""
        tr = self.transformer
        num_txt_tokens = encoder_hidden_states.shape[1]

        t_scaled = timestep.to(hidden_states.dtype) * 1000.0
        temb = tr.time_guidance_embed(t_scaled, None)
        double_mod_img = tr.double_stream_modulation_img(temb)
        double_mod_txt = tr.double_stream_modulation_txt(temb)
        single_mod = tr.single_stream_modulation(temb)

        h_img = tr.x_embedder(hidden_states)
        h_txt = tr.context_embedder(encoder_hidden_states)

        if h_bar is not None and (folded_w is not None or alpha != 0.0):
            if folded_w is not None:
                delta_w = F.linear(h_bar.to(folded_w.dtype), folded_w).to(h_img.dtype)
            else:
                delta_w = self.project(h_bar, temb, alpha=alpha).to(h_img.dtype)
            h_img = h_img + delta_w

        if img_ids.ndim == 3:
            img_ids = img_ids[0]
        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]
        img_rope = tr.pos_embed(img_ids)
        txt_rope = tr.pos_embed(txt_ids)
        concat_rope = (
            torch.cat([txt_rope[0], img_rope[0]], dim=0),
            torch.cat([txt_rope[1], img_rope[1]], dim=0),
        )

        # Double-stream blocks
        for block in tr.transformer_blocks:
            if torch.is_grad_enabled() and getattr(tr, "gradient_checkpointing", False):
                h_txt, h_img = tr._gradient_checkpointing_func(
                    block, h_img, h_txt, double_mod_img, double_mod_txt, concat_rope, None
                )
            else:
                h_txt, h_img = block(
                    hidden_states=h_img,
                    encoder_hidden_states=h_txt,
                    temb_mod_img=double_mod_img,
                    temb_mod_txt=double_mod_txt,
                    image_rotary_emb=concat_rope,
                    joint_attention_kwargs=None,
                )

        h_all = torch.cat([h_txt, h_img], dim=1)
        h_bar_next = None

        # Single-stream blocks (shortcuts and feature extraction act only on image tokens)
        for idx, block in enumerate(tr.single_transformer_blocks):
            if torch.is_grad_enabled() and getattr(tr, "gradient_checkpointing", False):
                h_all = tr._gradient_checkpointing_func(block, h_all, None, single_mod, concat_rope, None)
            else:
                h_all = block(
                    hidden_states=h_all,
                    encoder_hidden_states=None,
                    temb_mod=single_mod,
                    image_rotary_emb=concat_rope,
                    joint_attention_kwargs=None,
                )

            if idx == self._shortcut_single_idx and s_d != 0.0 and h_bar is not None and self.D1 is not None:
                d1_out = self.D1(h_bar.to(self.D1.weight.dtype)).to(h_all.dtype)
                h_all = torch.cat([h_all[:, :num_txt_tokens], h_all[:, num_txt_tokens:] + s_d * d1_out], dim=1)

            if idx == self._feature_single_idx:
                h_bar_next = self._layer_norm(h_all[:, num_txt_tokens:])
                if stop_at_feature:
                    return h_bar_next
                if s_d != 0.0 and h_bar is not None and self.D2 is not None:
                    d2_out = self.D2(h_bar.to(self.D2.weight.dtype)).to(h_all.dtype)
                    h_all = torch.cat([h_all[:, :num_txt_tokens], h_all[:, num_txt_tokens:] + s_d * d2_out], dim=1)

        h_img_final = h_all[:, num_txt_tokens:]
        h_img_final = tr.norm_out(h_img_final, temb)
        vel = tr.proj_out(h_img_final)
        return vel, h_bar_next

    def training_loss(
        self,
        x0_packed: torch.Tensor,
        prompt_embeds: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        timestep_mu: float = 0.80,
        timestep_sigma: float = 1.0,
    ) -> torch.Tensor:
        """Flow-matching velocity MSE post-training with 0% text dropout and temporary shortcuts (s_D = 1)."""
        batch_size = x0_packed.shape[0]
        device = x0_packed.device

        # Shifted logit-normal timestep sampling (mu = 0.80, sigma = 1.0)
        u = torch.sigmoid(torch.randn(batch_size, device=device) * float(timestep_sigma) + float(timestep_mu))
        sigma = u.clamp(1e-4, 1.0 - 1e-4)
        noise = torch.randn_like(x0_packed)
        xt = (1.0 - sigma.view(batch_size, 1, 1)) * x0_packed + sigma.view(batch_size, 1, 1) * noise
        target = noise - x0_packed

        with torch.no_grad():
            h_bar = self.forward_step(
                xt, prompt_embeds, sigma, img_ids, txt_ids,
                h_bar=None, s_d=0.0, stop_at_feature=True,
            )

        vel_pred, _ = self.forward_step(
            xt, prompt_embeds, sigma, img_ids, txt_ids,
            h_bar=h_bar, alpha=1.0, s_d=1.0, stop_at_feature=False,
        )
        return F.mse_loss(vel_pred.float(), target.float())


def build_flux2_timesteps(scheduler, num_steps: int, image_seq_len: int, device: torch.device):
    """Build official resolution-shifted FLUX.2 Euler schedule."""
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps

    sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
    if hasattr(scheduler.config, "use_flow_sigmas") and scheduler.config.use_flow_sigmas:
        sigmas = None
    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_steps)
    timesteps, _ = retrieve_timesteps(scheduler, num_steps, device, sigmas=sigmas, mu=mu)
    if hasattr(scheduler, "set_begin_index"):
        scheduler.set_begin_index(0)
    return timesteps


@torch.no_grad()
def sample_flux2(
    pipe,
    model: InLFlux2 | None,
    prompt_embeds: torch.Tensor,
    text_ids: torch.Tensor,
    init_latents: torch.Tensor,
    latent_ids: torch.Tensor,
    num_steps: int = 32,
    alpha: float = 0.50,
    s_d: float = 0.0,
    cfg_scale: float = 1.0,
    neg_prompt_embeds: torch.Tensor | None = None,
    neg_text_ids: torch.Tensor | None = None,
    folded_weights: dict[float, torch.Tensor] | None = None,
):
    """Sample FLUX.2 latents on the resolution-shifted Euler schedule.

    When `model` is provided, runs guidance-free InL sampling in N NFE with cached previous-step
    normalized deep features (h_bar_0 = 0) and offline-folded matrices W_k.
    """
    scheduler = copy.deepcopy(pipe.scheduler)
    device = init_latents.device
    latents = init_latents.clone()
    timesteps = build_flux2_timesteps(scheduler, num_steps, latents.shape[1], device)
    tr = pipe.transformer
    dtype = tr.dtype

    if model is not None and folded_weights is None and alpha != 0.0:
        folded_weights = model.fold_schedule([float(t.item()) / 1000.0 for t in timesteps], alpha=alpha)

    h_bar = None
    nfe = 0

    for t in timesteps:
        t_norm = float(t.item()) / 1000.0
        t_batch = t.expand(latents.shape[0]).to(dtype) / 1000.0
        x_in = latents.to(dtype)

        if model is not None:
            w_k = None
            if h_bar is not None and alpha != 0.0 and folded_weights is not None:
                w_k = folded_weights.get(round(t_norm, 8))
            vel, h_bar = model.forward_step(
                x_in, prompt_embeds, t_batch, latent_ids, text_ids,
                h_bar=h_bar, alpha=alpha, s_d=s_d, stop_at_feature=False, folded_w=w_k,
            )
            nfe += 1
        elif cfg_scale > 1.0:
            if neg_prompt_embeds is None or neg_text_ids is None:
                raise ValueError("neg_prompt_embeds and neg_text_ids are required when cfg_scale > 1.0.")
            vc = tr(
                hidden_states=x_in, timestep=t_batch, guidance=None,
                encoder_hidden_states=prompt_embeds, txt_ids=text_ids, img_ids=latent_ids, return_dict=False,
            )[0]
            vu = tr(
                hidden_states=x_in, timestep=t_batch, guidance=None,
                encoder_hidden_states=neg_prompt_embeds, txt_ids=neg_text_ids, img_ids=latent_ids, return_dict=False,
            )[0]
            vel = vu + cfg_scale * (vc - vu)
            nfe += 2
        else:
            vel = tr(
                hidden_states=x_in, timestep=t_batch, guidance=None,
                encoder_hidden_states=prompt_embeds, txt_ids=text_ids, img_ids=latent_ids, return_dict=False,
            )[0]
            nfe += 1

        latents = scheduler.step(vel, t, latents, return_dict=False)[0]

    return latents, nfe


@torch.no_grad()
def decode_flux2_latents_uint8(
    pipe,
    packed_latents: torch.Tensor,
    latent_ids: torch.Tensor,
    height: int = 512,
    width: int = 512,
    vae_chunk: int = 25,
) -> np.ndarray:
    """Unpack, batch-norm denormalize, and decode FLUX.2 latents to NHWC uint8 RGB images."""
    lh = 2 * (height // (pipe.vae_scale_factor * 2))
    lw = 2 * (width // (pipe.vae_scale_factor * 2))
    lat = pipe._unpack_latents_with_ids(packed_latents, latent_ids, lh // 2, lw // 2)
    bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
    bn_std = torch.sqrt(
        pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps
    ).to(lat.device, lat.dtype)
    lat = lat * bn_std + bn_mean
    lat = pipe._unpatchify_latents(lat).to(pipe.vae.dtype)
    imgs = torch.cat(
        [pipe.vae.decode(chunk, return_dict=False)[0] for chunk in lat.split(max(1, int(vae_chunk)))],
        dim=0,
    )
    imgs = (imgs.float().clamp(-1.0, 1.0) + 1.0) * 127.5
    return imgs.permute(0, 2, 3, 1).round().to(torch.uint8).cpu().numpy()
