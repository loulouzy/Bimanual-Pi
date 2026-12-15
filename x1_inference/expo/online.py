"""Experimental online episode recording, replay ingestion, and reset-period EXPO-FT trainer.

Design summary (optional experimental module):
- Seeds the replay buffer with verified offline demos/rollouts (``offline_ratio=0``).
- Appends each real-robot grasp_soda_and_cup attempt (success or timeout/failure) atomically to disk and memory.
- Runs ``num_updates`` macro updates (each ``utd_ratio=20`` critic steps + 1 actor/temp step) during
  the human reset window so training never competes with control-loop latency.
- Keeps conservative CQL regularization active until real failure episodes enter the buffer, then
  transitions smoothly to pure online EXPO-FT REDQ + SAC.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .learner import HOLDOUT, ExpoLearner, LearnerConfig
from .networks import C
from .replay import WINDOW, ReplayBuffer, save_episode_archive
from .reward import GraspReward


def resize_rgb_224(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = arr.transpose(1, 2, 0)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[:2] != (224, 224):
        arr = cv2.resize(arr, (224, 224), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(arr)


@dataclass
class OnlineConfig:
    warmup_online_episodes: int = 10
    min_failure_episodes_for_pure_rl: int = 3
    updates_per_episode: int = 10
    utd_ratio: int = 10
    online_batch_ratio: float = 0.5
    offline_cql_weight: float = 0.5
    online_cql_weight: float = 0.10
    offline_anchor_weight: float = 0.005
    online_anchor_weight: float = 0.0
    snapshot_every: int = 10
    allow_updates_from_warmstart: bool = True


class OnlineEpisodeRecorder:
    """Collect one live right-arm grasp_soda_and_cup attempt and export a v2 replay episode archive."""

    def __init__(self, *, fps: int = 30, reward_detector: GraspReward | None = None):
        self.fps = int(fps)
        self.reward = reward_detector or GraspReward()
        self.nodes: list[dict] = []
        self.commands: list[tuple[float, np.ndarray]] = []
        self.start_s: float | None = None
        self.end_s: float | None = None
        self.outcome_reason: str | None = None

    def observe_feedback(self, stamp_s: float, right_state_7: np.ndarray) -> str | None:
        reason = self.reward.observe(float(stamp_s), np.asarray(right_state_7, dtype=np.float64))
        if self.start_s is None and self.reward.start is not None:
            self.start_s = float(self.reward.start)
        if reason is not None and self.outcome_reason is None:
            self.outcome_reason = reason
            self.end_s = float(stamp_s)
        return reason

    def record_decision(
        self,
        stamp_s: float,
        front_rgb: np.ndarray,
        right_rgb: np.ndarray,
        state_14: np.ndarray,
        candidates_n_50_14: np.ndarray,
    ):
        cand = np.asarray(candidates_n_50_14, dtype=np.float32)
        if cand.ndim != 3 or cand.shape[1] < WINDOW or cand.shape[2] != 14:
            raise ValueError(f"Expected candidates [N, >= {WINDOW}, 14], got {cand.shape}")
        self.nodes.append(
            {
                "stamp_s": float(stamp_s),
                "front": resize_rgb_224(front_rgb),
                "right": resize_rgb_224(right_rgb),
                "state": np.asarray(state_14, dtype=np.float32).reshape(14),
                "base": np.ascontiguousarray(cand[:, :WINDOW, 7:14]),
            }
        )

    def record_command(self, stamp_s: float, target_right_7: np.ndarray):
        self.commands.append((float(stamp_s), np.asarray(target_right_7, dtype=np.float32).reshape(7)))

    def finalize(
        self,
        output_path: Path,
        *,
        manual_success: bool | None = None,
        end_s: float | None = None,
    ) -> dict | None:
        if self.outcome_reason is None:
            self.outcome_reason = self.reward.finish()
        success = (
            bool(manual_success)
            if manual_success is not None
            else (self.outcome_reason == "held_in_pose")
        )
        if self.start_s is None:
            if not self.nodes:
                return None
            self.start_s = self.nodes[0]["stamp_s"]
        final_s = float(
            end_s
            if end_s is not None
            else (self.end_s if self.end_s is not None else max(n["stamp_s"] for n in self.nodes))
        )
        if not self.commands:
            return None

        cmd_times = np.array([c[0] for c in self.commands], dtype=np.float64)
        cmd_vals = np.stack([c[1] for c in self.commands], axis=0)
        order = np.argsort(cmd_times)
        cmd_times = cmd_times[order]
        cmd_vals = cmd_vals[order]

        end_idx = max(0, int(round((final_s - self.start_s) * self.fps)))
        indices, fronts, rights, states, bases, act_wins, valids = [], [], [], [], [], [], []
        dt = 1.0 / self.fps
        for node in self.nodes:
            ts = node["stamp_s"]
            if ts < self.start_s - 0.5 * dt or ts > final_s + 0.5 * dt:
                continue
            grid = ts + np.arange(WINDOW, dtype=np.float64) * dt
            in_bounds = grid <= final_s + 0.5 * dt
            if not np.any(in_bounds):
                continue
            grid_valid = grid[in_bounds]
            pos = np.searchsorted(cmd_times, grid_valid, side="left")
            if pos[-1] >= len(cmd_times) or np.max(cmd_times[pos] - grid_valid) > 0.15:
                continue
            valid_len = len(pos)
            chunk = cmd_vals[pos]
            if valid_len < WINDOW:
                chunk = np.pad(chunk, ((0, WINDOW - valid_len), (0, 0)), mode="edge")
            indices.append(max(0, int(round((ts - self.start_s) * self.fps))))
            fronts.append(node["front"])
            rights.append(node["right"])
            states.append(node["state"])
            bases.append(node["base"])
            act_wins.append(chunk)
            valids.append(valid_len)

        if len(indices) < 2:
            return None

        saved = save_episode_archive(
            output_path,
            index=np.asarray(indices, dtype=np.int32),
            front=np.stack(fronts, axis=0),
            right=np.stack(rights, axis=0),
            state=np.stack(states, axis=0),
            base=np.stack(bases, axis=0),
            action_window=np.stack(act_wins, axis=0),
            valid_window=np.asarray(valids, dtype=np.int32),
            success=success,
            end=end_idx,
            source="online",
        )
        return {
            "path": str(saved),
            "nodes": len(indices),
            "success": success,
            "reason": self.outcome_reason,
            "end": end_idx,
        }


class OnlineExpoTrainer:
    """Manages replay buffer + reset-period updates + atomic weight publication for E4/E5."""

    def __init__(
        self,
        *,
        work_dir: Path,
        encoder_weights: Path,
        offline_replay_dir: Path | None = None,
        warmstart_artifact: Path | None = None,
        learner_config: LearnerConfig | None = None,
        online_config: OnlineConfig | None = None,
        device: str = "cuda",
        exclude_offline: set[str] | frozenset[str] = HOLDOUT,
    ):
        self.work_dir = Path(work_dir)
        self.episodes_dir = self.work_dir / "online_episodes"
        self.snapshots_dir = self.work_dir / "snapshots"
        self.artifact_path = self.work_dir / "editor.pt"
        self.log_path = self.work_dir / "online_log.jsonl"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self.online_cfg = online_config or OnlineConfig()
        self.learner_cfg = learner_config or LearnerConfig()
        self.buffer = ReplayBuffer(
            train_delays=self.learner_cfg.train_delays,
            gamma=self.learner_cfg.gamma,
        )
        self._loaded_names: set[str] = set()
        if offline_replay_dir is not None and Path(offline_replay_dir).is_dir():
            for st in self.buffer.load_directory(Path(offline_replay_dir), exclude=exclude_offline):
                self._loaded_names.add(st.name)
        # Restore any previously saved online episodes on resume.
        for ep_file in sorted(self.episodes_dir.glob("*.npz")):
            if ep_file.stem not in self._loaded_names:
                st = self.buffer.load_file(ep_file, source_override="online")
                self._loaded_names.add(st.name)

        self.learner = ExpoLearner(encoder_weights, self.learner_cfg, device=device)
        if warmstart_artifact is not None and Path(warmstart_artifact).is_file():
            self.learner.load(Path(warmstart_artifact), override_beta=self.learner_cfg.beta)
            self._warmstarted = True
        else:
            if len(self.buffer):
                self.learner.fit_normalization(self.buffer)
            self._warmstarted = False

        self.episode_outcomes: list[bool] = [
            s.success for s in self.buffer.stats if s.source == "online"
        ]

    def current_regularization(self) -> tuple[float, float, str]:
        """Keep CQL active until real failure trajectories enter the buffer, then switch to pure EXPO-FT."""
        ready_pure = (
            self.buffer.num_online_episodes >= self.online_cfg.warmup_online_episodes
            and self.buffer.num_failure_episodes >= self.online_cfg.min_failure_episodes_for_pure_rl
        )
        if ready_pure:
            return (
                self.online_cfg.online_cql_weight,
                self.online_cfg.online_anchor_weight,
                "pure_online_expo_ft",
            )
        return (
            self.online_cfg.offline_cql_weight,
            self.online_cfg.offline_anchor_weight,
            "conservative_cql_guarded",
        )

    def can_update(self) -> bool:
        if len(self.buffer) < self.learner_cfg.batch_size:
            return False
        if self._warmstarted and self.online_cfg.allow_updates_from_warmstart:
            return True
        return self.buffer.num_online_episodes >= self.online_cfg.warmup_online_episodes

    def status(self) -> dict:
        cql_w, anchor_w, regime = self.current_regularization()
        recent = self.episode_outcomes[-20:]
        return {
            "work_dir": str(self.work_dir),
            "buffer_transitions": len(self.buffer),
            "total_episodes": self.buffer.num_episodes,
            "online_episodes": self.buffer.num_online_episodes,
            "success_episodes": self.buffer.num_success_episodes,
            "failure_episodes": self.buffer.num_failure_episodes,
            "rolling_20_success_rate": float(np.mean(recent)) if recent else None,
            "regime": regime,
            "cql_weight": cql_w,
            "anchor_weight": anchor_w,
            "can_update": self.can_update(),
            "critic_steps": self.learner.critic_steps,
            "actor_steps": self.learner.actor_steps,
        }

    def on_episode_end(self, episode_archive: Path, *, publish_to: Path | None = None) -> dict:
        """Ingest one completed episode archive and run reset-period gradient updates."""
        t0 = time.perf_counter()
        episode_archive = Path(episode_archive)
        if episode_archive.stem in self._loaded_names:
            stat = next(s for s in self.buffer.stats if s.name == episode_archive.stem)
        else:
            stat = self.buffer.load_file(episode_archive, source_override="online")
            self._loaded_names.add(stat.name)
            self.episode_outcomes.append(stat.success)

        cql_w, anchor_w, regime = self.current_regularization()
        did_update = False
        metrics: dict[str, float] = {}
        if self.can_update():
            metrics = self.learner.update(
                self.buffer,
                num_updates=self.online_cfg.updates_per_episode,
                utd_ratio=self.online_cfg.utd_ratio,
                cql_weight=cql_w,
                anchor_weight=anchor_w,
                online_ratio=self.online_cfg.online_batch_ratio,
            )
            did_update = True
            self.learner.save(
                self.artifact_path,
                extra={
                    "online_episodes": self.buffer.num_online_episodes,
                    "regime": regime,
                    "online_config": asdict(self.online_cfg),
                },
            )
            if publish_to is not None and Path(publish_to).resolve() != self.artifact_path.resolve():
                self.learner.save(Path(publish_to))
            if (
                self.online_cfg.snapshot_every > 0
                and self.buffer.num_online_episodes % self.online_cfg.snapshot_every == 0
            ):
                snap = self.snapshots_dir / f"ep_{self.buffer.num_online_episodes:04d}.pt"
                self.learner.save(snap)

        recent = self.episode_outcomes[-20:]
        record = {
            "timestamp": time.time(),
            "episode": stat.name,
            "success": stat.success,
            "transitions_added": stat.transitions,
            "buffer_transitions": len(self.buffer),
            "online_episodes": self.buffer.num_online_episodes,
            "success_episodes": self.buffer.num_success_episodes,
            "failure_episodes": self.buffer.num_failure_episodes,
            "rolling_20_success_rate": float(np.mean(recent)) if recent else 0.0,
            "regime": regime,
            "did_update": did_update,
            "critic_steps": self.learner.critic_steps,
            "actor_steps": self.learner.actor_steps,
            "update_seconds": round(time.perf_counter() - t0, 3),
            "metrics": metrics,
        }
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def ingest_rollout_dir(
    rollout_dir: Path,
    output_path: Path,
    *,
    policy_infer=None,
    manual_success: bool | None = None,
    stage: str = "grasp_soda_and_cup",
    fps: int = 30,
) -> dict | None:
    """Convert one completed X1 ``RolloutRecorder`` directory into a v2 online episode archive.

    Reads measured telemetry from ``samples.jsonl`` and decision frames from ``events.jsonl`` /
    ``observations/``. If ``expo_candidates`` events already contain ``right_window`` (``[N, 18, 7]``),
    uses them directly; otherwise queries ``policy_infer(obs)`` to obtain 4-way VLA candidates.
    """
    from .data import read_jsonl
    from .reward import detect

    rollout_dir = Path(rollout_dir)
    meta = json.loads((rollout_dir / "rollout.json").read_text(encoding="utf-8"))
    events = read_jsonl(rollout_dir / "events.jsonl")

    def _matches_stage(ev: dict) -> bool:
        prompt = str(ev.get("prompt", "")).lower()
        if ev.get("stage") == stage or stage in prompt:
            return True
        return stage == "grasp_soda_and_cup" and "grasp the soda water" in prompt

    obs_events = [e for e in events if e.get("kind") == "policy_observation" and _matches_stage(e)]
    if len(obs_events) < 2:
        return None
    t0 = min(int(e["observation_stamp_ns"]) for e in obs_events)
    t1 = max(int(e["observation_stamp_ns"]) for e in obs_events) + int(2.0e9)

    streams = {k: [] for k in ("arm_state/right", "gripper_state/right")}
    with (rollout_dir / "samples.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not any(key in line[:130] for key in streams):
                continue
            sample = json.loads(line)["sample"]
            ts = int(sample["aligned_timestamp_ns"])
            if t0 - 250_000_000 <= ts <= t1 and sample["stream"] in streams:
                streams[sample["stream"]].append((ts, sample["position"]))

    times = np.arange(t0, t1, round(1e9 / fps), dtype=np.int64)
    if len(times) < 2:
        return None
    arrays = []
    for items in streams.values():
        if not items:
            return None
        items.sort()
        ts = np.array([v[0] for v in items], dtype=np.int64)
        pos = np.array([v[1] for v in items], dtype=np.float64)
        idx = np.searchsorted(ts, times, "right") - 1
        arr = pos[np.clip(idx, 0, len(pos) - 1)]
        arr[(idx < 0) | (times - ts[np.clip(idx, 0, len(ts) - 1)] > 250_000_000)] = np.nan
        arrays.append(arr)
    full_open = float(meta["collection_config"]["x1_gripper_full_open"])
    right_meas = np.column_stack((arrays[0], arrays[1] / full_open))
    rel_s = (times - t0) / 1e9
    outcome = detect(rel_s, right_meas)
    if outcome.start is None:
        if manual_success is None:
            return None
        start_idx = 0
        end_idx = len(rel_s) - 1
    else:
        start_idx = outcome.start
        end_idx = outcome.end
    success = outcome.success if manual_success is None else bool(manual_success)

    logged_windows = {}
    for ev in events:
        if ev.get("kind") == "expo_candidates" and "right_window" in ev:
            logged_windows[ev["request_id"]] = np.asarray(ev["right_window"], dtype=np.float32)
    if not logged_windows and policy_infer is None:
        raise ValueError(
            f"Rollout {rollout_dir.name} 未记录任何 18 行 right_window 候选，请先开启 EXPO 实机录制"
        )

    accepted = {
        (a["request_id"], a["step_index"])
        for a in events
        if a.get("kind") == "action_response" and "right" in a.get("response", {}).get("applied", {})
    }
    commands = [
        a
        for a in events
        if a.get("kind") == "action_request" and (a["request_id"], a["step_index"]) in accepted
    ]
    if not commands:
        return None
    cmd_stamps = np.array([int(a["time_ns"]) for a in commands], dtype=np.int64)
    terminal_s = float(rel_s[end_idx])
    start_s = float(rel_s[start_idx])

    def _load_obs(ev):
        from x1_inference.rollout import load_observation

        loaded = load_observation(rollout_dir, ev)
        if "images" in loaded:
            return loaded
        return {
            "state": loaded["state"],
            "prompt": ev.get("prompt", ""),
            "images": {
                "front": loaded["image_front"],
                "left": loaded["image_left"],
                "right": loaded["image_right"],
            },
        }

    indices, fronts, rights, states, bases, act_wins, valids = [], [], [], [], [], [], []
    prev_i = -100
    for ev in obs_events:
        ts = int(ev["observation_stamp_ns"])
        t = (ts - t0) / 1e9
        i = int(round(t * fps))
        if t < start_s or t > terminal_s or i <= prev_i:
            continue
        grid = ts + np.arange(WINDOW, dtype=np.float64) * (1e9 / fps)
        grid = grid[grid <= t0 + terminal_s * 1e9 + 0.5e9 / fps]
        if not len(grid):
            continue
        pos = np.searchsorted(cmd_stamps, grid)
        if pos[-1] >= len(cmd_stamps) or np.max(cmd_stamps[pos] - grid) > 0.15e9:
            continue
        obs = _load_obs(ev)
        rid = ev.get("request_id")
        if rid in logged_windows:
            cand = logged_windows[rid][:, :WINDOW, :]
        elif policy_infer is not None:
            cand = policy_infer(dict(obs, expo_samples=4))["expo_candidates"][:, :WINDOW, 7:14]
        else:
            # Skip dropped/superseded in-flight requests (e.g., rtc_drop on sub-prompt change).
            continue
        chunk = np.array([commands[j]["target"]["right"] for j in pos], dtype=np.float32)
        n = len(chunk)
        if n < WINDOW:
            chunk = np.pad(chunk, ((0, WINDOW - n), (0, 0)), mode="edge")
        indices.append(i)
        fronts.append(resize_rgb_224(obs["images"]["front"]))
        rights.append(resize_rgb_224(obs["images"]["right"]))
        states.append(np.asarray(obs["state"], dtype=np.float32))
        bases.append(np.asarray(cand, dtype=np.float32))
        act_wins.append(chunk)
        valids.append(n)
        prev_i = i

    if len(indices) < 2:
        return None
    saved = save_episode_archive(
        output_path,
        index=np.asarray(indices, dtype=np.int32),
        front=np.stack(fronts, axis=0),
        right=np.stack(rights, axis=0),
        state=np.stack(states, axis=0),
        base=np.stack(bases, axis=0),
        action_window=np.stack(act_wins, axis=0),
        valid_window=np.asarray(valids, dtype=np.int32),
        success=success,
        end=int(end_idx),
        source="online",
    )
    return {
        "path": str(saved),
        "nodes": len(indices),
        "success": success,
        "reason": outcome.reason if manual_success is None else f"manual_{'success' if success else 'fail'}",
        "end": int(end_idx),
    }


def _main():
    import argparse

    parser = argparse.ArgumentParser(description="E4/E5 online EXPO-FT reset-period trainer.")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--offline-replay", type=Path, default=None)
    parser.add_argument("--warmstart", type=Path, default=None)
    parser.add_argument("--publish-to", type=Path, default=None)
    parser.add_argument("--episode", type=Path, default=None, help="New episode .npz to ingest and train on.")
    parser.add_argument("--rollout-dir", type=Path, default=None, help="Completed RolloutRecorder directory to ingest.")
    parser.add_argument(
        "--manual-outcome",
        choices=("auto", "success", "fail"),
        default="auto",
        help="Override reward outcome for --rollout-dir.",
    )
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--utd", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    trainer = OnlineExpoTrainer(
        work_dir=args.work_dir,
        encoder_weights=args.encoder,
        offline_replay_dir=args.offline_replay,
        warmstart_artifact=args.warmstart,
        online_config=OnlineConfig(updates_per_episode=args.updates, utd_ratio=args.utd),
        device=args.device,
    )
    episode_path = args.episode
    ingest_info = None
    if args.rollout_dir is not None:
        manual = None if args.manual_outcome == "auto" else (args.manual_outcome == "success")
        out_npz = trainer.episodes_dir / f"{args.rollout_dir.name}.npz"
        ingest_info = ingest_rollout_dir(args.rollout_dir, out_npz, manual_success=manual)
        if ingest_info is None:
            raise ValueError(f"无法从 {args.rollout_dir.name} 提取有效 grasp_soda_and_cup 抓取杯子回合（至少需要 2 个决策窗口）")
        episode_path = Path(ingest_info["path"])
    if episode_path is not None:
        result = trainer.on_episode_end(episode_path, publish_to=args.publish_to)
        if ingest_info is not None:
            result["ingest"] = ingest_info
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(trainer.status(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
