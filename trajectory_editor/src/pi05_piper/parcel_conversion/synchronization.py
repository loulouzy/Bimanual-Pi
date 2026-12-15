"""Construct the shared 30 Hz timeline for robot and camera streams."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pi05_piper.parcel_conversion.mcap_io import McapStreams
from pi05_piper.parcel_conversion.schema import CAMERA_TOPICS


class InvalidSynchronizationError(RuntimeError):
    """Raised when a camera sample is farther from the target clock than allowed."""


@dataclass(frozen=True)
class CameraAlignment:
    source_count: int
    selected_count: int
    median_gap_ms: float
    max_gap_ms: float


@dataclass(frozen=True)
class SynchronizedEpisode:
    target_times: np.ndarray
    states: np.ndarray
    camera_indices: dict[str, np.ndarray]
    camera_alignment: dict[str, CameraAlignment]

    @property
    def frame_count(self) -> int:
        return int(len(self.target_times))


def interpolate(times: np.ndarray, values: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    origin = int(times[0])
    source_seconds = (times - origin) / 1e9
    target_seconds = (target_times - origin) / 1e9
    output = np.column_stack(
        [
            np.interp(target_seconds, source_seconds, values[:, dimension])
            for dimension in range(values.shape[1])
        ]
    )
    return output.astype(np.float32)


def nearest_indices(times: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if len(times) < 2:
        raise RuntimeError("At least two camera frames are required")
    right = np.searchsorted(times, targets)
    right = np.clip(right, 1, len(times) - 1)
    left = right - 1
    choose_left = np.abs(targets - times[left]) <= np.abs(times[right] - targets)
    return np.where(choose_left, left, right)


def synchronize_streams(streams: McapStreams, fps: int) -> SynchronizedEpisode:
    if fps <= 0:
        raise ValueError("fps must be positive")
    all_times = list(streams.joint_times.values()) + list(streams.camera_times.values())
    start = max(int(times[0]) for times in all_times)
    end = min(int(times[-1]) for times in all_times)
    if end <= start:
        raise RuntimeError("streams have no overlapping time interval")

    nominal_frame_count = int(np.floor((end - start) * fps / 1_000_000_000)) + 1
    offsets = np.rint(
        np.arange(nominal_frame_count, dtype=np.float64) * 1_000_000_000 / fps
    ).astype(np.int64)
    target_times = start + offsets
    target_times = target_times[target_times <= end]
    if len(target_times) < 2:
        raise RuntimeError("fewer than two synchronized frames")

    left = interpolate(streams.joint_times["left"], streams.joint_values["left"], target_times)
    right = interpolate(
        streams.joint_times["right"], streams.joint_values["right"], target_times
    )
    states = np.concatenate([left, right], axis=1).astype(np.float32)

    camera_indices: dict[str, np.ndarray] = {}
    camera_alignment: dict[str, CameraAlignment] = {}
    for key in CAMERA_TOPICS:
        indices = nearest_indices(streams.camera_times[key], target_times)
        gaps_ms = np.abs(streams.camera_times[key][indices] - target_times) / 1e6
        camera_indices[key] = indices
        camera_alignment[key] = CameraAlignment(
            source_count=len(streams.camera_times[key]),
            selected_count=len(indices),
            median_gap_ms=float(np.median(gaps_ms)),
            max_gap_ms=float(gaps_ms.max()),
        )
    return SynchronizedEpisode(
        target_times=target_times,
        states=states,
        camera_indices=camera_indices,
        camera_alignment=camera_alignment,
    )


def validate_camera_alignment(
    episode_dir: Path, synchronized: SynchronizedEpisode, max_camera_gap_ms: float
) -> None:
    if max_camera_gap_ms <= 0:
        raise ValueError("max_camera_gap_ms must be positive")
    for key, alignment in synchronized.camera_alignment.items():
        if alignment.max_gap_ms > max_camera_gap_ms:
            raise InvalidSynchronizationError(
                f"{episode_dir}: {key} maximum timestamp gap "
                f"{alignment.max_gap_ms:.2f} ms exceeds {max_camera_gap_ms:.2f} ms"
            )
