"""Frame-level episode store and delay-aware sliding-window replay buffer for offline and online EXPO-FT."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .networks import C, RIGHT

MAX_DELAY = 8
WINDOW = C + MAX_DELAY  # 18 rows: covers arrival delays 0..8 plus a 10-row execution chunk.
DEFAULT_TRAIN_DELAYS = (0, 4, 5, 6)
DEFAULT_GAMMA = 0.99


@dataclass
class EpisodeStats:
    name: str
    source: str
    success: bool
    nodes: int
    transitions: int
    terminals: int


class ReplayBuffer:
    """In-memory replay buffer indexed over v2 episode archives (demos, rollouts, online attempts)."""

    def __init__(
        self,
        *,
        train_delays: tuple[int, ...] = DEFAULT_TRAIN_DELAYS,
        gamma: float = DEFAULT_GAMMA,
        max_gap: int = 18,
    ):
        self.train_delays = tuple(int(d) for d in train_delays)
        self.gamma = float(gamma)
        self.max_gap = int(max_gap)
        self.episodes: list[dict] = []
        self.stats: list[EpisodeStats] = []
        # Flat transition index table: rows of (ep_id, i, d, j, d_next, reward, discount, success_ep)
        self._ep_ids: list[int] = []
        self._i: list[int] = []
        self._d: list[int] = []
        self._j: list[int] = []
        self._d_next: list[int] = []
        self._reward: list[float] = []
        self._discount: list[float] = []
        self._success_ep: list[bool] = []
        self._online_indices: list[int] = []
        self._offline_indices: list[int] = []

    def __len__(self) -> int:
        return len(self._ep_ids)

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def num_success_episodes(self) -> int:
        return sum(1 for s in self.stats if s.success)

    @property
    def num_failure_episodes(self) -> int:
        return sum(1 for s in self.stats if not s.success)

    @property
    def num_online_episodes(self) -> int:
        return sum(1 for s in self.stats if s.source == "online")

    def add_episode(
        self,
        *,
        name: str,
        index: np.ndarray,
        front: np.ndarray,
        right: np.ndarray,
        state: np.ndarray,
        base: np.ndarray,
        action_window: np.ndarray,
        valid_window: np.ndarray,
        success: bool,
        end: int,
        source: str = "demo",
    ) -> EpisodeStats:
        index = np.asarray(index, dtype=np.int32)
        front = np.asarray(front, dtype=np.uint8)
        right = np.asarray(right, dtype=np.uint8)
        state = np.asarray(state, dtype=np.float32)
        base = np.asarray(base, dtype=np.float32)
        action_window = np.asarray(action_window, dtype=np.float32)
        valid_window = np.asarray(valid_window, dtype=np.int32)
        end = int(end)
        success = bool(success)

        k = len(index)
        if k == 0:
            stat = EpisodeStats(name, source, success, 0, 0, 0)
            self.stats.append(stat)
            return stat
        w = base.shape[2]
        if (
            front.shape[0] != k
            or right.shape[0] != k
            or state.shape != (k, 14)
            or base.ndim != 4
            or base.shape[0] != k
            or base.shape[3] != 7
            or action_window.shape != (k, w, 7)
        ):
            raise ValueError(f"Malformed episode arrays for {name}")

        ep_id = len(self.episodes)
        self.episodes.append(
            {
                "name": name,
                "source": source,
                "index": index,
                "front": front,
                "right": right,
                "state": state,
                "base": base,
                "action_window": action_window,
                "valid_window": valid_window,
                "success": success,
                "end": end,
            }
        )

        added = 0
        terminals = 0
        for i in range(k):
            t_i = int(index[i])
            for d in self.train_delays:
                if d + C > w or d >= int(valid_window[i]):
                    continue
                t_exec = t_i + d
                if t_exec > end:
                    continue
                terminal = t_exec + C >= end
                if terminal:
                    j = i
                    d_next = d
                    reward = 1.0 if success else 0.0
                    discount = 0.0
                    terminals += 1
                else:
                    t_target = t_exec + C
                    # Prefer a subsequent observation node whose delayed window aligns exactly
                    # with t_target = t_exec + C (gap == C).
                    best_j = None
                    best_d_next = 0
                    best_cost = None
                    for cand_j in range(i + 1, k):
                        t_j = int(index[cand_j])
                        if t_j > t_target:
                            break
                        dn = t_target - t_j
                        if dn <= MAX_DELAY and dn + C <= w and dn < int(valid_window[cand_j]):
                            cost = abs(dn - d)
                            if best_cost is None or cost < best_cost:
                                best_j, best_d_next, best_cost = cand_j, dn, cost
                    if best_j is not None:
                        j = best_j
                        d_next = best_d_next
                        gap = C
                    else:
                        # Fallback for sparse online/rollout nodes: advance to earliest next obs within max_gap.
                        cand_j = i + 1
                        while cand_j < k and int(index[cand_j]) <= t_exec:
                            cand_j += 1
                        if cand_j >= k:
                            continue
                        gap = int(index[cand_j]) - t_exec
                        if gap <= 0 or gap > self.max_gap:
                            continue
                        j = cand_j
                        d_next = 0
                    reward = 0.0
                    discount = self.gamma**gap
                t_idx = len(self._ep_ids)
                self._ep_ids.append(ep_id)
                self._i.append(i)
                self._d.append(d)
                self._j.append(j)
                self._d_next.append(d_next)
                self._reward.append(reward)
                self._discount.append(discount)
                self._success_ep.append(success)
                if source == "online":
                    self._online_indices.append(t_idx)
                else:
                    self._offline_indices.append(t_idx)
                added += 1

        stat = EpisodeStats(name, source, success, k, added, terminals)
        self.stats.append(stat)
        return stat

    def load_file(self, path: Path, *, source_override: str | None = None) -> EpisodeStats:
        with np.load(path, allow_pickle=False) as archive:
            source = (
                source_override
                if source_override is not None
                else (
                    str(archive["source"])
                    if "source" in archive.files
                    else ("demo" if path.stem.startswith("episode_") else "rollout")
                )
            )
            return self.add_episode(
                name=path.stem,
                index=archive["index"],
                front=archive["front"],
                right=archive["right"],
                state=archive["state"],
                base=archive["base"],
                action_window=archive["action_window"],
                valid_window=archive["valid_window"],
                success=bool(archive["success"]),
                end=int(archive["end"]),
                source=source,
            )

    def load_directory(self, root: Path, *, exclude: set[str] | frozenset[str] = frozenset()) -> list[EpisodeStats]:
        loaded = []
        for path in sorted(Path(root).glob("*.npz")):
            if path.stem in exclude:
                continue
            loaded.append(self.load_file(path))
        return loaded

    def compute_normalization(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute per-dimension state mean/std and relative action-chunk scale."""
        if not len(self):
            raise ValueError("Cannot compute normalization on an empty ReplayBuffer")
        states = np.concatenate([ep["state"] for ep in self.episodes], axis=0)
        state_mean = states.mean(axis=0).astype(np.float32)
        state_std = np.maximum(states.std(axis=0), 0.05).astype(np.float32)

        deltas = []
        for ep_id, i, d in zip(self._ep_ids, self._i, self._d):
            ep = self.episodes[ep_id]
            s_r = ep["state"][i, RIGHT]
            a_win = ep["action_window"][i, d : d + C]
            deltas.append(a_win - s_r[None, :])
        deltas_arr = np.stack(deltas, axis=0)  # [M, C, 7]
        # Scale by p90(|delta|) so both small joint motions and gripper transitions sit around O(1).
        delta_scale = np.maximum(np.percentile(np.abs(deltas_arr), 90, axis=(0, 1)), 0.02).astype(
            np.float32
        )
        return state_mean, state_std, delta_scale

    def sample(
        self,
        batch_size: int,
        device,
        *,
        rng: np.random.Generator | None = None,
        online_ratio: float | None = None,
    ) -> dict[str, torch.Tensor]:
        n = len(self)
        if n == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer")
        draw = (lambda hi, sz: np.random.randint(0, hi, size=sz)) if rng is None else (
            lambda hi, sz: rng.integers(0, hi, size=sz)
        )
        if (
            online_ratio is not None
            and 0.0 < online_ratio < 1.0
            and self._online_indices
            and self._offline_indices
        ):
            n_on = max(1, min(batch_size - 1, int(round(batch_size * online_ratio))))
            n_off = batch_size - n_on
            on_arr = np.asarray(self._online_indices, dtype=np.int64)
            off_arr = np.asarray(self._offline_indices, dtype=np.int64)
            idxs = np.concatenate(
                (on_arr[draw(len(on_arr), n_on)], off_arr[draw(len(off_arr), n_off)])
            )
        else:
            idxs = draw(n, batch_size)

        front = np.empty((batch_size, 224, 224, 3), dtype=np.uint8)
        right = np.empty((batch_size, 224, 224, 3), dtype=np.uint8)
        next_front = np.empty((batch_size, 224, 224, 3), dtype=np.uint8)
        next_right = np.empty((batch_size, 224, 224, 3), dtype=np.uint8)
        state = np.empty((batch_size, 14), dtype=np.float32)
        next_state = np.empty((batch_size, 14), dtype=np.float32)
        delay = np.empty((batch_size,), dtype=np.float32)
        next_delay = np.empty((batch_size,), dtype=np.float32)
        num_cands = self.episodes[0]["base"].shape[1]
        base = np.empty((batch_size, num_cands, C, 7), dtype=np.float32)
        next_base = np.empty((batch_size, num_cands, C, 7), dtype=np.float32)
        action = np.empty((batch_size, C, 7), dtype=np.float32)
        reward = np.empty((batch_size,), dtype=np.float32)
        discount = np.empty((batch_size,), dtype=np.float32)
        success_ep = np.empty((batch_size,), dtype=np.bool_)

        for row, t_idx in enumerate(idxs):
            ep = self.episodes[self._ep_ids[t_idx]]
            i = self._i[t_idx]
            d = self._d[t_idx]
            j = self._j[t_idx]
            dn = self._d_next[t_idx]
            front[row] = ep["front"][i]
            right[row] = ep["right"][i]
            next_front[row] = ep["front"][j]
            next_right[row] = ep["right"][j]
            state[row] = ep["state"][i]
            next_state[row] = ep["state"][j]
            delay[row] = d
            next_delay[row] = dn
            base[row] = ep["base"][i, :, d : d + C]
            next_base[row] = ep["base"][j, :, dn : dn + C]
            action[row] = ep["action_window"][i, d : d + C]
            reward[row] = self._reward[t_idx]
            discount[row] = self._discount[t_idx]
            success_ep[row] = self._success_ep[t_idx]

        return {
            "front": torch.from_numpy(front).to(device, non_blocking=True),
            "right": torch.from_numpy(right).to(device, non_blocking=True),
            "next_front": torch.from_numpy(next_front).to(device, non_blocking=True),
            "next_right": torch.from_numpy(next_right).to(device, non_blocking=True),
            "state": torch.from_numpy(state).to(device, non_blocking=True),
            "next_state": torch.from_numpy(next_state).to(device, non_blocking=True),
            "delay": torch.from_numpy(delay).to(device, non_blocking=True),
            "next_delay": torch.from_numpy(next_delay).to(device, non_blocking=True),
            "base": torch.from_numpy(base).to(device, non_blocking=True),
            "next_base": torch.from_numpy(next_base).to(device, non_blocking=True),
            "action": torch.from_numpy(action).to(device, non_blocking=True),
            "reward": torch.from_numpy(reward).to(device, non_blocking=True),
            "discount": torch.from_numpy(discount).to(device, non_blocking=True),
            "success_ep": torch.from_numpy(success_ep).to(device, non_blocking=True),
        }


def save_episode_archive(
    path: Path,
    *,
    index: np.ndarray,
    front: np.ndarray,
    right: np.ndarray,
    state: np.ndarray,
    base: np.ndarray,
    action_window: np.ndarray,
    valid_window: np.ndarray,
    success: bool,
    end: int,
    source: str,
) -> Path:
    """Atomically write a v2 episode archive to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        version=np.int32(2),
        index=np.asarray(index, dtype=np.int32),
        front=np.asarray(front, dtype=np.uint8),
        right=np.asarray(right, dtype=np.uint8),
        state=np.asarray(state, dtype=np.float32),
        base=np.asarray(base, dtype=np.float32),
        action_window=np.asarray(action_window, dtype=np.float32),
        valid_window=np.asarray(valid_window, dtype=np.int32),
        success=np.bool_(success),
        end=np.int32(end),
        source=np.str_(source),
    )
    tmp.replace(path)
    return path
