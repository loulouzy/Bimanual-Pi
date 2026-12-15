"""LeRobot dataset lifecycle and frame writing for parcel-flip MCAP data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

from pi05_piper.parcel_conversion.mcap_io import decode_raw_image, find_mcap, read_mcap
from pi05_piper.parcel_conversion.schema import (
    CAMERA_TOPICS,
    DEFAULT_IMAGE_SHAPE,
    ROBOT_TYPE,
    lerobot_features,
)
from pi05_piper.parcel_conversion.synchronization import (
    InvalidSynchronizationError,
    synchronize_streams,
    validate_camera_alignment,
)


@dataclass(frozen=True)
class ConversionSummary:
    output: Path
    selected_episodes: int
    saved_episodes: int
    skipped_episodes: int
    total_episodes: int
    total_frames: int


def select_episode_dirs(
    input_root: Path, episode_name: str | None, limit: int | None
) -> list[Path]:
    episode_dirs = sorted(path for path in input_root.glob("episode_*") if path.is_dir())
    if episode_name:
        episode_dirs = [path for path in episode_dirs if path.name == episode_name]
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        episode_dirs = episode_dirs[:limit]
    if not episode_dirs:
        raise RuntimeError("No episodes selected")
    return episode_dirs


def prepare_output(output: Path, *, append: bool, overwrite: bool) -> None:
    if append and overwrite:
        raise ValueError("--append cannot be combined with --overwrite")
    if output.exists():
        if append:
            if not (output / "meta" / "info.json").is_file():
                raise RuntimeError(f"Append target is not a LeRobot dataset: {output}")
        elif not overwrite:
            raise RuntimeError(f"Output exists: {output}")
        else:
            shutil.rmtree(output)
    elif append:
        raise RuntimeError(f"Append target does not exist: {output}")


def open_dataset(output: Path, repo_id: str, fps: int, append: bool):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    features = lerobot_features()
    if append:
        dataset = LeRobotDataset(repo_id=repo_id, root=output, video_backend="pyav")
        if dataset.meta.fps != fps:
            raise RuntimeError(f"FPS mismatch: dataset={dataset.meta.fps}, requested={fps}")
        for key, expected in features.items():
            actual = dataset.meta.features.get(key)
            if actual is None:
                raise RuntimeError(f"Append target is missing feature: {key}")
            if actual["dtype"] != expected["dtype"] or list(actual["shape"]) != list(
                expected["shape"]
            ):
                raise RuntimeError(
                    f"Append target feature mismatch for {key}: actual={actual}, expected={expected}"
                )
        dataset.start_image_writer(num_threads=4)
        return dataset
    return LeRobotDataset.create(
        repo_id=repo_id,
        root=output,
        fps=fps,
        robot_type=ROBOT_TYPE,
        features=features,
        use_videos=True,
        image_writer_threads=4,
    )


def convert_episode(dataset, episode_dir: Path, task: str, fps: int, max_camera_gap_ms: float) -> int:
    mcap_path = find_mcap(episode_dir)
    print(f"\nReading: {mcap_path}", flush=True)
    streams = read_mcap(mcap_path)
    for key, spec in streams.camera_specs.items():
        actual_shape = (spec.height, spec.width, 3)
        if actual_shape != DEFAULT_IMAGE_SHAPE:
            raise RuntimeError(
                f"{episode_dir}: {key} image shape {actual_shape} does not match "
                f"dataset shape {DEFAULT_IMAGE_SHAPE}"
            )

    synchronized = synchronize_streams(streams, fps)
    for key, alignment in synchronized.camera_alignment.items():
        print(
            f"{key}: source={alignment.source_count}, selected={alignment.selected_count}, "
            f"median_gap={alignment.median_gap_ms:.2f} ms, "
            f"max_gap={alignment.max_gap_ms:.2f} ms",
            flush=True,
        )
    validate_camera_alignment(episode_dir, synchronized, max_camera_gap_ms)

    # OpenPI reads action[t:t+action_horizon]. The current parcel collection
    # records puppet joint state only, so the demonstrated absolute action at
    # frame t is intentionally identical to observation.state at frame t.
    actions = synchronized.states.copy()
    image_cache = {}
    cached_index = {key: -1 for key in CAMERA_TOPICS}
    for frame_index in range(synchronized.frame_count):
        frame = {
            "observation.state": synchronized.states[frame_index],
            "action": actions[frame_index],
            "task": task,
        }
        for key in CAMERA_TOPICS:
            source_index = int(synchronized.camera_indices[key][frame_index])
            if cached_index[key] != source_index:
                image_cache[key] = decode_raw_image(
                    streams.camera_data[key][source_index], streams.camera_specs[key]
                )
                cached_index[key] = source_index
            frame[key] = image_cache[key]
        dataset.add_frame(frame)
        if frame_index % 300 == 0:
            print(f"Added frame {frame_index}/{synchronized.frame_count}", flush=True)

    dataset.save_episode()
    print(
        f"Saved {episode_dir.name}: {synchronized.frame_count} frames, "
        f"{synchronized.frame_count / fps:.3f} seconds",
        flush=True,
    )
    return synchronized.frame_count


def convert_dataset(
    *,
    input_root: Path,
    output: Path,
    repo_id: str,
    fps: int,
    task: str | None,
    max_camera_gap_ms: float,
    append: bool = False,
    overwrite: bool = False,
    skip_invalid_sync: bool = False,
    episode_name: str | None = None,
    limit: int | None = None,
) -> ConversionSummary:
    if fps <= 0:
        raise ValueError("fps must be positive")
    if max_camera_gap_ms <= 0:
        raise ValueError("max_camera_gap_ms must be positive")
    episode_dirs = select_episode_dirs(input_root, episode_name, limit)
    from pi05_piper.task_labels import episode_prompt
    prompts = {episode: task.strip() if task is not None else episode_prompt(episode)
               for episode in episode_dirs}
    if any(not prompt for prompt in prompts.values()):
        raise ValueError("Empty task prompt is not allowed")
    prepare_output(output, append=append, overwrite=overwrite)
    dataset = open_dataset(output, repo_id, fps, append)
    saved = 0
    skipped = 0
    try:
        for index, episode_dir in enumerate(episode_dirs, start=1):
            print(f"\nEpisode {index}/{len(episode_dirs)}: {episode_dir.name}", flush=True)
            try:
                convert_episode(dataset, episode_dir, prompts[episode_dir], fps, max_camera_gap_ms)
                saved += 1
            except InvalidSynchronizationError as error:
                buffer_is_empty = (
                    dataset.episode_buffer is None or dataset.episode_buffer["size"] == 0
                )
                if skip_invalid_sync and buffer_is_empty:
                    print(f"Skipped invalid sync: {error}", flush=True)
                    if dataset.episode_buffer is not None:
                        dataset.clear_episode_buffer()
                    skipped += 1
                    continue
                raise
    finally:
        dataset.stop_image_writer()

    return ConversionSummary(
        output=output,
        selected_episodes=len(episode_dirs),
        saved_episodes=saved,
        skipped_episodes=skipped,
        total_episodes=dataset.num_episodes,
        total_frames=dataset.num_frames,
    )
