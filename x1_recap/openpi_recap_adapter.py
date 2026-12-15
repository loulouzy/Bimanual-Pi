"""Stage 4 OpenPI sidecar adapter for RECAP advantage-conditioned pi0.5 policy training.

Installs cleanly beside OpenPI without modifying any OpenPI source files. Reads per-frame
binary advantage labels (+1 / -1) from ``recap_advantage_lookup.npy`` via global ``index``,
applies RLinf/pi*0.6 Classifier-Free Guidance (CFG) unconditional dropout (``uncond_prob=0.10``),
and injects ``Advantage: positive. `` / ``Advantage: negative. `` into the task prompt before
OpenPI's ``TokenizePrompt`` step.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np

from .returns import format_advantage_prompt

# Process-local caches keep the frozen dataclass tiny and fork/pickle-safe for PyTorch DataLoader workers.
_ADV_LOOKUP_CACHE: dict[str, np.ndarray] = {}
_RNG_BY_PID: dict[int, np.random.Generator] = {}


def _load_advantage_lookup(path: str) -> np.ndarray:
    arr = _ADV_LOOKUP_CACHE.get(path)
    if arr is None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f'找不到 RECAP 优势查表文件：{p}')
        arr = np.load(str(p), mmap_mode='r')
        _ADV_LOOKUP_CACHE[path] = arr
    return arr


def _worker_rng(seed: int | None = None) -> np.random.Generator:
    pid = os.getpid()
    rng = _RNG_BY_PID.get(pid)
    if rng is None:
        rng = np.random.default_rng(seed)
        _RNG_BY_PID[pid] = rng
    return rng


@dataclass(frozen=True)
class X1RecapInputs:
    """OpenPI input transform matching X1Inputs plus dynamic RECAP advantage conditioning."""

    dimension: int = 14
    advantage_lookup_path: str | None = None
    uncond_prob: float = 0.10

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data.get('state', data.get('observation.state')), dtype=np.float32)
        if state.shape[-1] != self.dimension:
            raise ValueError(f'X1 state dimension mismatch: got {state.shape[-1]}, expected {self.dimension}')

        images = data.get('images', {})
        result: dict = {'state': state, 'image': {}, 'image_mask': {}}
        for target, name in (
            ('base_0_rgb', 'front'),
            ('left_wrist_0_rgb', 'left'),
            ('right_wrist_0_rgb', 'right'),
        ):
            image = np.asarray(images[name] if name in images else data['observation.images.' + name])
            if image.ndim != 3:
                raise ValueError('X1 image must have three dimensions')
            if image.shape[0] == 3:
                image = image.transpose(1, 2, 0)
            if np.issubdtype(image.dtype, np.floating):
                image = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
            result['image'][target] = image
            result['image_mask'][target] = np.True_

        actions = data.get('actions', data.get('action'))
        if actions is not None:
            actions = np.asarray(actions, dtype=np.float32)
            if actions.shape[-1] != self.dimension:
                raise ValueError(f'X1 action dimension mismatch: got {actions.shape[-1]}, expected {self.dimension}')
            result['actions'] = actions

        if 'prompt' in data:
            prompt = data['prompt']
            if not isinstance(prompt, str):
                prompt = str(prompt.item() if hasattr(prompt, 'item') else prompt)
            if self.advantage_lookup_path is not None and 'index' in data:
                raw_idx = data['index']
                idx = int(raw_idx.item() if hasattr(raw_idx, 'item') else raw_idx)
                lookup = _load_advantage_lookup(self.advantage_lookup_path)
                if idx < 0 or idx >= len(lookup):
                    raise IndexError(f'RECAP advantage index {idx} out of range [0, {len(lookup)})')
                adv = int(lookup[idx])
                if self.uncond_prob > 0.0 and _worker_rng().random() < self.uncond_prob:
                    indicator = 0
                else:
                    indicator = adv
                prompt = format_advantage_prompt(prompt, indicator)
            result['prompt'] = prompt
        return result


@dataclass(frozen=True)
class X1RecapOutputs:
    dimension: int = 14

    def __call__(self, data: dict) -> dict:
        return {'actions': np.asarray(data['actions'])[..., :self.dimension]}


@dataclass(frozen=True)
class X1RecapTransformFactory:
    dimension: int = 14
    advantage_lookup_path: str | None = None
    uncond_prob: float = 0.10

    def __call__(self, model):
        from openpi import transforms
        return transforms.Group(
            inputs=[X1RecapInputs(self.dimension, self.advantage_lookup_path, self.uncond_prob)],
            outputs=[X1RecapOutputs(self.dimension)],
        )
