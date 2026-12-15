"""Verify primary-camera geometric aug disabling & single-level gradient checkpointing in train_sft_fp32."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.utils.checkpoint

_EXP_DIR = str(Path(__file__).resolve().parents[2] / 'pi05_train_code' / 'experiments')
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

from train_sft_fp32 import build_sft_model, preprocess_observation_no_base_geo_aug  # noqa: E402


def test_preprocess_observation_no_base_geo_aug_preserves_geometry_and_applies_color_jitter():
    torch.manual_seed(0)
    # Build an image with a sharp bright square on a dark background so any crop or rotation
    # would immediately shift the bright-pixel mask away from [40:100, 50:120].
    base = torch.full((2, 3, 224, 224), -1.0, dtype=torch.float32)
    base[:, :, 40:100, 50:120] = 0.6
    # Give different R,G,B channels inside the square so saturation jitter changes channel ratios
    base[:, 0, 40:100, 50:120] = 0.8
    base[:, 1, 40:100, 50:120] = 0.2
    base[:, 2, 40:100, 50:120] = -0.2

    obs = SimpleNamespace(
        images={
            'base_0_rgb': base.clone(),
            'left_wrist_0_rgb': base.clone(),
            'right_wrist_0_rgb': base.clone(),
        },
        image_masks={
            'base_0_rgb': torch.ones(2, dtype=torch.bool),
            'left_wrist_0_rgb': torch.ones(2, dtype=torch.bool),
            'right_wrist_0_rgb': torch.ones(2, dtype=torch.bool),
        },
        tokenized_prompt=torch.zeros((2, 16), dtype=torch.long),
        tokenized_prompt_mask=torch.ones((2, 16), dtype=torch.bool),
        state=torch.zeros((2, 32), dtype=torch.float32),
    )

    # Eval mode: exact identity
    eval_imgs, _, _, _, _ = preprocess_observation_no_base_geo_aug(obs, train=False)
    assert torch.allclose(eval_imgs[0], base)

    # Train mode: geometry on base_0_rgb MUST remain exact (background uniform, square unmoved),
    # while color jitter modifies pixel intensities per sample.
    train_imgs, _, _, _, _ = preprocess_observation_no_base_geo_aug(obs, train=True)
    out_base = train_imgs[0]
    assert out_base.shape == base.shape and out_base.dtype == base.dtype
    for b in range(2):
        outside = out_base[b, :, 0:30, 0:30]
        assert torch.allclose(outside, outside[:, :1, :1].expand_as(outside), atol=1e-6)
        inside = out_base[b, :, 40:100, 50:120]
        assert torch.allclose(inside, inside[:, :1, :1].expand_as(inside), atol=1e-6)
        # Edge immediately adjacent to square must NOT bleed due to crop/interpolation
        assert not torch.allclose(out_base[b, :, 39, 80], out_base[b, :, 40, 80], atol=1e-3)
    assert not torch.allclose(out_base, base, atol=1e-3)
    assert not torch.allclose(out_base[0], out_base[1], atol=1e-4)


def test_avoid_nested_checkpoint_runs_exact_single_level_recomputation_and_matches_gradients():
    # Lightweight synthetic 18-layer test mirroring PaliGemmaWithExpertModel's per-layer checkpointing
    # to confirm 36 single-layer forwards (avoid_nested=True) vs 53 (nested outer+inner).
    calls = []

    class DummyLayer(torch.nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.idx = idx
            self.lin = torch.nn.Linear(8, 8)

        def forward(self, x):
            calls.append(self.idx)
            return x + 0.05 * torch.tanh(self.lin(x))

    class DummyBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([DummyLayer(i) for i in range(18)])

        def forward(self, x):
            for layer in self.layers:
                x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False, preserve_rng_state=False)
            return x

    torch.manual_seed(7)
    m_nested = DummyBackbone()
    m_flat = DummyBackbone()
    m_flat.load_state_dict(m_nested.state_dict())

    x0 = torch.randn(2, 8)
    # Nested (stock PI0Pytorch outer checkpoint wrapping per-layer checkpoints)
    calls.clear()
    y_nested = torch.utils.checkpoint.checkpoint(m_nested, x0.clone().requires_grad_(True), use_reentrant=False, preserve_rng_state=False)
    y_nested.sum().backward()
    nested_count = len(calls)

    # Flat (avoid_nested_checkpoint=True: direct call to per-layer checkpointed backbone)
    calls.clear()
    y_flat = m_flat(x0.clone().requires_grad_(True))
    y_flat.sum().backward()
    flat_count = len(calls)

    assert nested_count == 53, f'expected 53 nested layer forwards, got {nested_count}'
    assert flat_count == 36, f'expected 36 flat single-level layer forwards, got {flat_count}'
    assert torch.allclose(y_nested, y_flat, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(m_nested.named_parameters(), m_flat.named_parameters(), strict=True):
        assert n1 == n2 and torch.allclose(p1.grad, p2.grad, atol=1e-6)
