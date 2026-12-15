"""Stage 2 model: PaliGemma-3B 201-bin HL-Gauss distributional value function V_phi(o_t, l).

Warm-starts the VLM prefix backbone (SigLIP-400M + Gemma-2B, width=2048) directly from an
OpenPI PyTorch pi0.5 checkpoint (e.g. Stage B 30k), discards the Gemma action expert to save
VRAM and DDP bandwidth, and predicts a 201-bin categorical distribution over normalized stage
returns in [-1.0, 0.0] trained with HL-Gauss cross-entropy (RLinf RECAP / pi*0.6).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .returns import NUM_BINS, SIGMA_RATIO, V_MAX, V_MIN

logger = logging.getLogger(__name__)


def make_att_2d_masks(pad_masks: Tensor, att_masks: Tensor) -> Tensor:
    """Prefix-LM 2D attention masks matching OpenPI `pi0_pytorch.make_att_2d_masks`."""
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


def hl_gauss_probs_torch(
    targets: Tensor,
    *,
    num_bins: int = NUM_BINS,
    vmin: float = V_MIN,
    vmax: float = V_MAX,
    sigma_ratio: float = SIGMA_RATIO,
) -> Tensor:
    """Exact Gaussian CDF projection of scalar targets onto `num_bins` over `[vmin, vmax]`."""
    vals = torch.clamp(targets.to(dtype=torch.float32), vmin, vmax)
    edges = torch.linspace(vmin, vmax, num_bins + 1, device=vals.device, dtype=torch.float32)
    bin_width = (vmax - vmin) / num_bins
    sigma = sigma_ratio * bin_width
    denom = math.sqrt(2.0) * sigma
    cdf = 0.5 * (1.0 + torch.erf((edges[None, :] - vals[:, None]) / denom))
    probs = torch.clamp(cdf[:, 1:] - cdf[:, :-1], min=0.0)
    total = probs.sum(dim=-1, keepdim=True)
    return torch.where(total > 1e-12, probs / total.clamp(min=1e-12), torch.full_like(probs, 1.0 / num_bins))


def hl_gauss_ce_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    num_bins: int = NUM_BINS,
    vmin: float = V_MIN,
    vmax: float = V_MAX,
    sigma_ratio: float = SIGMA_RATIO,
) -> Tensor:
    """HL-Gauss distributional cross-entropy loss (scalar mean over batch)."""
    target_probs = hl_gauss_probs_torch(targets, num_bins=num_bins, vmin=vmin, vmax=vmax, sigma_ratio=sigma_ratio)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


def expected_value_torch(
    logits: Tensor,
    *,
    num_bins: int = NUM_BINS,
    vmin: float = V_MIN,
    vmax: float = V_MAX,
) -> Tensor:
    """Compute expected scalar value E[V] in [vmin, vmax] from categorical logits `[..., num_bins]`."""
    edges = torch.linspace(vmin, vmax, num_bins + 1, device=logits.device, dtype=torch.float32)
    centers = 0.5 * (edges[:-1] + edges[1:])
    probs = F.softmax(logits.float(), dim=-1)
    return (probs * centers).sum(dim=-1)


def _build_paligemma_backbone(paligemma_variant: str = 'gemma_2b', precision: str = 'bfloat16'):
    """Construct the exact OpenPI PaliGemma backbone without keeping the action expert."""
    import openpi.models.gemma as _gemma
    from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel

    vlm_cfg = _gemma.get_config(paligemma_variant)
    # Minimal dummy expert config only to reuse OpenPI's exact HF PaliGemma config & precision casting.
    expert_cfg = _gemma.get_config('gemma_300m')
    wrapper = PaliGemmaWithExpertModel(
        vlm_cfg,
        expert_cfg,
        use_adarms=[False, False],
        precision=precision,
    )
    paligemma = wrapper.paligemma
    # Remove unused language-modeling head so DDP has zero unused parameters while preserving embed_tokens.
    # Make sure embed_tokens owns a standalone Parameter before dropping the tied lm_head alias.
    embed_param = paligemma.language_model.embed_tokens.weight
    if getattr(paligemma, 'lm_head', None) is not None:
        paligemma.lm_head = None
    # Verify embed_tokens weight survived untying
    assert paligemma.language_model.embed_tokens.weight is embed_param
    return paligemma, int(vlm_cfg.width)


def load_paligemma_from_pi05_safetensors(paligemma: nn.Module, checkpoint_path: str | Path) -> dict[str, int]:
    """Load `paligemma_with_expert.paligemma.*` weights from a pi0.5 `model.safetensors`."""
    from safetensors import safe_open

    ckpt = Path(checkpoint_path)
    if ckpt.is_dir():
        ckpt = ckpt / 'model.safetensors'
    if not ckpt.is_file():
        raise FileNotFoundError(f'找不到 pi0.5 权重文件：{ckpt}')

    prefix = 'paligemma_with_expert.paligemma.'
    state_dict: dict[str, Tensor] = {}
    with safe_open(str(ckpt), framework='pt', device='cpu') as f:
        for key in f.keys():
            if not key.startswith(prefix):
                continue
            sub_key = key[len(prefix):]
            if sub_key == 'lm_head.weight':
                # In OpenPI safetensors, tied embed_tokens.weight is serialized under lm_head.weight.
                state_dict['model.language_model.embed_tokens.weight'] = f.get_tensor(key)
            else:
                state_dict[sub_key] = f.get_tensor(key)

    missing, unexpected = paligemma.load_state_dict(state_dict, strict=False)
    # Expect zero missing keys and zero unexpected keys after remapping tied lm_head -> embed_tokens.
    if missing:
        raise RuntimeError(f'PaliGemma 权重加载缺失关键参数 ({len(missing)}): {missing[:10]}')
    if unexpected:
        logger.warning('忽略非 Value Backbone 键 (%d): %s', len(unexpected), unexpected[:5])
    return {'loaded_tensors': len(state_dict), 'unexpected': len(unexpected)}


class PaliGemmaValueModel(nn.Module):
    """Distributional VLM critic V_phi(images, state_and_prompt) -> 201-bin logits over [-1, 0]."""

    def __init__(
        self,
        *,
        paligemma_variant: str = 'gemma_2b',
        precision: str = 'bfloat16',
        num_bins: int = NUM_BINS,
        vmin: float = V_MIN,
        vmax: float = V_MAX,
        sigma_ratio: float = SIGMA_RATIO,
        freeze_vision: bool = False,
    ):
        super().__init__()
        self.paligemma_variant = paligemma_variant
        self.precision = precision
        self.num_bins = int(num_bins)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.sigma_ratio = float(sigma_ratio)

        self.paligemma, self.hidden_dim = _build_paligemma_backbone(paligemma_variant, precision)
        self.value_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.num_bins),
        )
        # Keep value head in fp32 for sharp categorical logits
        self.value_head.to(dtype=torch.float32)

        # Register bin centers buffer for fast expected-value readout
        edges = torch.linspace(self.vmin, self.vmax, self.num_bins + 1, dtype=torch.float32)
        self.register_buffer('bin_centers', 0.5 * (edges[:-1] + edges[1:]), persistent=False)

        self.gradient_checkpointing_enabled = False
        if freeze_vision:
            for p in self.paligemma.model.vision_tower.parameters():
                p.requires_grad_(False)

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing_enabled = True
        lm = self.paligemma.language_model
        vt = self.paligemma.model.vision_tower
        if hasattr(lm, 'gradient_checkpointing_enable'):
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        else:
            lm.gradient_checkpointing = True
        if hasattr(vt, 'gradient_checkpointing_enable'):
            vt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        else:
            vt.gradient_checkpointing = True

    def load_from_pi05(self, checkpoint_path: str | Path) -> dict[str, int]:
        return load_paligemma_from_pi05_safetensors(self.paligemma, checkpoint_path)

    def _apply_checkpoint(self, func, *args):
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False
            )
        return func(*args)

    def _embed_prefix(
        self,
        images: list[Tensor],
        image_masks: list[Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        embs = []
        pad_masks = []
        att_masks = []

        for img, img_mask in zip(images, image_masks, strict=True):
            img_emb = self._apply_checkpoint(self.paligemma.model.get_image_features, img)
            bsize, num_img_embs = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        def _embed_lang(tokens: Tensor) -> Tensor:
            emb = self.paligemma.language_model.embed_tokens(tokens)
            return emb * math.sqrt(emb.shape[-1])

        lang_emb = self._apply_checkpoint(_embed_lang, lang_tokens)
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        prefix_embs = torch.cat(embs, dim=1)
        prefix_pad_masks = torch.cat(pad_masks, dim=1)
        att_t = torch.tensor(att_masks, dtype=torch.bool, device=prefix_pad_masks.device)
        prefix_att_masks = att_t[None, :].expand(prefix_pad_masks.shape[0], len(att_masks))
        return prefix_embs, prefix_pad_masks, prefix_att_masks

    def forward(
        self,
        images: dict[str, Tensor],
        image_masks: dict[str, Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
        *,
        augment: bool = False,
    ) -> Tensor:
        """Forward pass returning `[B, num_bins]` fp32 value logits.

        Expects `images` dict keyed by `('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb')`
        in `[-1, 1]` float32 (`[B, 3, 224, 224]` or `[B, 224, 224, 3]`).
        """
        from openpi.models_pytorch import preprocessing_pytorch as _prep

        class _Obs:
            pass

        obs = _Obs()
        obs.images = images
        obs.image_masks = image_masks
        obs.state = torch.zeros((lang_tokens.shape[0], 1), device=lang_tokens.device, dtype=torch.float32)
        obs.tokenized_prompt = lang_tokens
        obs.tokenized_prompt_mask = lang_masks
        obs.token_ar_mask = None
        obs.token_loss_mask = None

        proc = _prep.preprocess_observation_pytorch(obs, train=augment)
        img_list = list(proc.images.values())
        mask_list = list(proc.image_masks.values())

        # Ensure CHW for SigLIP VisionTower (OpenPI's preprocessing keeps CHW if input was CHW)
        img_list = [img.permute(0, 3, 1, 2) if img.shape[1] != 3 and img.shape[-1] == 3 else img for img in img_list]

        prefix_embs, prefix_pad_masks, prefix_att_masks = self._embed_prefix(
            img_list, mask_list, proc.tokenized_prompt, proc.tokenized_prompt_mask
        )

        # Match backbone dtype (bfloat16 when precision='bfloat16')
        layer0_dtype = self.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        if prefix_embs.dtype != layer0_dtype:
            prefix_embs = prefix_embs.to(dtype=layer0_dtype)

        att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        att_4d = torch.where(att_2d[:, None, :, :], 0.0, -2.3819763e38)
        position_ids = torch.cumsum(prefix_pad_masks.long(), dim=1) - 1
        position_ids = position_ids.clamp(min=0)

        self.paligemma.language_model.config._attn_implementation = 'eager'  # noqa: SLF001
        outputs = self.paligemma.language_model.forward(
            inputs_embeds=prefix_embs,
            attention_mask=att_4d,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
            adarms_cond=None,
        )
        hidden = outputs.last_hidden_state  # [B, T, hidden_dim]
        last_valid = (prefix_pad_masks.long().sum(dim=1) - 1).clamp(min=0)
        batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
        pooled = hidden[batch_idx, last_valid].float()
        return self.value_head(pooled)

    def compute_loss(
        self,
        images: dict[str, Tensor],
        image_masks: dict[str, Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
        return_targets: Tensor,
        *,
        augment: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(ce_loss, pred_values, logits)`."""
        logits = self.forward(images, image_masks, lang_tokens, lang_masks, augment=augment)
        loss = hl_gauss_ce_loss(
            logits, return_targets,
            num_bins=self.num_bins, vmin=self.vmin, vmax=self.vmax, sigma_ratio=self.sigma_ratio,
        )
        with torch.no_grad():
            probs = F.softmax(logits.float(), dim=-1)
            pred_v = (probs * self.bin_centers.to(logits.device)).sum(dim=-1)
        return loss, pred_v, logits

    @torch.no_grad()
    def predict_value(
        self,
        images: dict[str, Tensor],
        image_masks: dict[str, Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
    ) -> Tensor:
        logits = self.forward(images, image_masks, lang_tokens, lang_masks, augment=False)
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.bin_centers.to(logits.device)).sum(dim=-1)


def save_value_checkpoint(path: str | Path, model: PaliGemmaValueModel, metadata: dict[str, Any]):
    """Save PaliGemmaValueModel weights + config/eval metadata cleanly (handles DDP-wrapped models)."""
    raw = model.module if hasattr(model, 'module') else model
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'config': {
            'paligemma_variant': raw.paligemma_variant,
            'precision': raw.precision,
            'num_bins': raw.num_bins,
            'vmin': raw.vmin,
            'vmax': raw.vmax,
            'sigma_ratio': raw.sigma_ratio,
        },
        'metadata': metadata,
        'state_dict': raw.state_dict(),
    }
    tmp = out.with_suffix(out.suffix + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(out)


def load_value_checkpoint(path: str | Path, device: str | torch.device = 'cuda') -> tuple[PaliGemmaValueModel, dict]:
    """Load a saved PaliGemmaValueModel checkpoint onto `device`."""
    payload = torch.load(str(path), map_location='cpu', weights_only=False)
    cfg = payload['config']
    model = PaliGemmaValueModel(**cfg)
    model.load_state_dict(payload['state_dict'], strict=True)
    model.to(device)
    model.eval()
    return model, payload.get('metadata', {})
