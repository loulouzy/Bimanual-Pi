"""Shared LeRobot v2.1 PyTorch Dataset + episode-stratified split for Stage 2 & Stage 3 RECAP."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from .returns import strip_advantage_prefix

CAMERA_MAP = (
    ('base_0_rgb', 'observation.images.front'),
    ('left_wrist_0_rgb', 'observation.images.left'),
    ('right_wrist_0_rgb', 'observation.images.right'),
)


def load_or_compute_state_quantiles(
    dataset_root: Path,
    norm_stats_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(q01, q99)` float32 arrays of shape `(14,)` for OpenPI pi0.5 discrete state input."""
    if norm_stats_path is not None and Path(norm_stats_path).is_file():
        payload = json.loads(Path(norm_stats_path).read_text(encoding='utf-8'))
        st = payload['norm_stats']['state']
        return np.asarray(st['q01'], dtype=np.float32), np.asarray(st['q99'], dtype=np.float32)

    states = []
    for pq_path in sorted(Path(dataset_root).glob('data/chunk-*/*.parquet')):
        col = pq.read_table(pq_path, columns=['observation.state'])['observation.state'].to_pylist()
        states.append(np.asarray(col, dtype=np.float32))
    if not states:
        raise FileNotFoundError(f'数据集缺少 parquet 数据：{dataset_root}')
    all_states = np.concatenate(states, axis=0)
    q01 = np.quantile(all_states, 0.01, axis=0).astype(np.float32)
    q99 = np.quantile(all_states, 0.99, axis=0).astype(np.float32)
    return q01, q99


def normalize_state_quantile(state: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """Exact OpenPI pi0.5 quantile normalization into [-1, 1]."""
    d = state.shape[-1]
    return (state - q01[..., :d]) / (q99[..., :d] - q01[..., :d] + 1e-6) * 2.0 - 1.0


def stratified_episode_split(
    frame_rows: list[dict],
    *,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Split episodes (zero frame leakage) stratified by `(source_type, worst_quality)`.

    Returns `(train_indices, val_indices, train_episodes, val_episodes)` where indices are
    `global_index` frame indices into the canonical dataset.
    """
    ep_frames: dict[int, list[int]] = defaultdict(list)
    ep_source: dict[int, str] = {}
    ep_qualities: dict[int, set[str]] = defaultdict(set)

    for row in frame_rows:
        ep = int(row['episode_index'])
        ep_frames[ep].append(int(row['global_index']))
        ep_source[ep] = str(row['source_type'])
        ep_qualities[ep].add(str(row['quality']))

    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for ep in sorted(ep_frames):
        qs = ep_qualities[ep]
        worst = 'failure' if 'failure' in qs else ('suboptimal' if 'suboptimal' in qs else 'success')
        buckets[(ep_source[ep], worst)].append(ep)

    rng = np.random.default_rng(seed)
    train_eps: list[int] = []
    val_eps: list[int] = []
    for key in sorted(buckets):
        eps = list(buckets[key])
        rng.shuffle(eps)
        if len(eps) <= 1 or val_ratio <= 0.0:
            train_eps.extend(eps)
            continue
        n_val = max(1, int(round(len(eps) * val_ratio)))
        n_val = min(n_val, len(eps) - 1)
        val_eps.extend(eps[:n_val])
        train_eps.extend(eps[n_val:])

    train_eps.sort()
    val_eps.sort()
    train_indices = [idx for ep in train_eps for idx in ep_frames[ep]]
    val_indices = [idx for ep in val_eps for idx in ep_frames[ep]]
    return train_indices, val_indices, train_eps, val_eps


class RecapValueDataset(Dataset):
    """Map-style dataset yielding `(images, image_masks, lang_tokens, lang_masks, return_target, meta)`."""

    def __init__(
        self,
        dataset_root: Path,
        repo_id: str,
        indices: list[int],
        *,
        q01: np.ndarray,
        q99: np.ndarray,
        max_token_len: int = 200,
    ):
        self.dataset_root = Path(dataset_root).resolve()
        self.repo_id = repo_id
        self.indices = np.asarray(indices, dtype=np.int64)
        self.q01 = np.asarray(q01, dtype=np.float32)
        self.q99 = np.asarray(q99, dtype=np.float32)
        self.max_token_len = int(max_token_len)

        tbl = pq.read_table(self.dataset_root / 'recap_frames.parquet')
        self.return_targets = tbl['return_target'].to_numpy(zero_copy_only=False).astype(np.float32)
        self.prompts = [strip_advantage_prefix(p) for p in tbl['prompt'].to_pylist()]
        self.qualities = tbl['quality'].to_pylist()
        self.stages = tbl['stage'].to_pylist()

        # Lazy-init per worker process so forked/spawned DataLoader workers own independent video decoders & tokenizers.
        self._lerobot = None
        self._tokenizer = None

    def _ensure_init(self):
        if self._lerobot is None:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
            self._lerobot = LeRobotDataset(repo_id=self.repo_id, root=self.dataset_root)
        if self._tokenizer is None:
            from openpi.models.tokenizer import PaligemmaTokenizer
            self._tokenizer = PaligemmaTokenizer(self.max_token_len)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item_idx: int) -> dict:
        self._ensure_init()
        gidx = int(self.indices[item_idx])
        sample = self._lerobot[gidx]

        images: dict[str, torch.Tensor] = {}
        image_masks: dict[str, torch.Tensor] = {}
        for out_key, src_key in CAMERA_MAP:
            img = sample[src_key]
            if not isinstance(img, torch.Tensor):
                img = torch.as_tensor(img)
            if img.ndim == 3 and img.shape[-1] == 3 and img.shape[0] != 3:
                img = img.permute(2, 0, 1)
            if img.dtype == torch.uint8:
                img = img.to(torch.float32) / 255.0 * 2.0 - 1.0
            else:
                img = img.to(torch.float32) * 2.0 - 1.0
            images[out_key] = img
            image_masks[out_key] = torch.tensor(True, dtype=torch.bool)

        state = sample['observation.state']
        if isinstance(state, torch.Tensor):
            state_np = state.detach().cpu().numpy().astype(np.float32)
        else:
            state_np = np.asarray(state, dtype=np.float32)
        norm_state = normalize_state_quantile(state_np, self.q01, self.q99)
        tokens, token_mask = self._tokenizer.tokenize(self.prompts[gidx], norm_state)

        return {
            'global_index': gidx,
            'images': images,
            'image_masks': image_masks,
            'lang_tokens': torch.as_tensor(tokens, dtype=torch.long),
            'lang_masks': torch.as_tensor(token_mask, dtype=torch.bool),
            'return_target': torch.tensor(float(self.return_targets[gidx]), dtype=torch.float32),
            'quality': self.qualities[gidx],
            'stage': self.stages[gidx],
        }
