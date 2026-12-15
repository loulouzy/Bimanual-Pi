"""Read the required ROS 2 streams from one parcel-flip MCAP."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pi05_piper.parcel_conversion.schema import CAMERA_TOPICS, JOINT_TOPICS


@dataclass(frozen=True)
class ImageSpec:
    height: int
    width: int
    encoding: str
    step: int


@dataclass(frozen=True)
class McapStreams:
    joint_times: dict[str, np.ndarray]
    joint_values: dict[str, np.ndarray]
    camera_times: dict[str, np.ndarray]
    camera_data: dict[str, list[bytes]]
    camera_specs: dict[str, ImageSpec]


def message_timestamp_ns(message: Any, decoded: Any) -> int:
    """Prefer the ROS acquisition timestamp and fall back to MCAP log time."""

    header = getattr(decoded, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is not None:
        timestamp = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        if timestamp > 0:
            return timestamp
    return int(message.log_time)


def sort_and_deduplicate(times, values):
    """Stable-sort samples and retain the first value for duplicate timestamps."""

    times = np.asarray(times, dtype=np.int64)
    order = np.argsort(times, kind="stable")
    times = times[order]
    if isinstance(values, np.ndarray):
        values = values[order]
    else:
        values = [values[index] for index in order]

    unique_times, unique_indices = np.unique(times, return_index=True)
    if isinstance(values, np.ndarray):
        values = values[unique_indices]
    else:
        values = [values[index] for index in unique_indices]
    return unique_times, values


def find_mcap(episode_dir: Path) -> Path:
    """Resolve bag/bag_0.mcap, or the only MCAP in bag/ as a fallback."""

    expected = episode_dir / "bag" / "bag_0.mcap"
    if expected.is_file():
        return expected
    candidates = sorted((episode_dir / "bag").glob("*.mcap"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"{episode_dir}: expected exactly one MCAP under bag/, found {len(candidates)}"
        )
    return candidates[0]


def read_mcap(path: Path) -> McapStreams:
    """Decode only the five streams required by the parcel converter."""

    # Imported lazily so schema and synchronization tests do not require the
    # ROS MCAP runtime.
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    joint_times: dict[str, list[int]] = defaultdict(list)
    joint_values: dict[str, list[np.ndarray]] = defaultdict(list)
    camera_times: dict[str, list[int]] = defaultdict(list)
    camera_data: dict[str, list[bytes]] = defaultdict(list)
    camera_specs: dict[str, ImageSpec] = {}

    joint_topic_map = {topic: key for key, topic in JOINT_TOPICS.items()}
    camera_topic_map = {topic: key for key, topic in CAMERA_TOPICS.items()}
    required_topics = set(joint_topic_map) | set(camera_topic_map)

    with path.open("rb") as file:
        reader = make_reader(file, decoder_factories=[DecoderFactory()])
        for _, channel, message, decoded in reader.iter_decoded_messages(
            topics=sorted(required_topics), log_time_order=True
        ):
            topic = channel.topic
            timestamp = message_timestamp_ns(message, decoded)
            if topic in joint_topic_map:
                key = joint_topic_map[topic]
                position = np.asarray(decoded.position, dtype=np.float64)
                if position.shape != (7,):
                    raise RuntimeError(f"{topic}: expected seven positions, got {position.shape}")
                joint_times[key].append(timestamp)
                joint_values[key].append(position)
            elif topic in camera_topic_map:
                key = camera_topic_map[topic]
                spec = ImageSpec(
                    height=int(decoded.height),
                    width=int(decoded.width),
                    encoding=str(decoded.encoding).lower(),
                    step=int(decoded.step),
                )
                if key not in camera_specs:
                    camera_specs[key] = spec
                elif camera_specs[key] != spec:
                    raise RuntimeError(
                        f"{topic}: image format changed from {camera_specs[key]} to {spec}"
                    )
                camera_times[key].append(timestamp)
                camera_data[key].append(bytes(decoded.data))

    sorted_joint_times: dict[str, np.ndarray] = {}
    sorted_joint_values: dict[str, np.ndarray] = {}
    for key, topic in JOINT_TOPICS.items():
        if not joint_times[key]:
            raise RuntimeError(f"Missing required topic: {topic}")
        values = np.stack(joint_values[key])
        sorted_joint_times[key], sorted_joint_values[key] = sort_and_deduplicate(
            joint_times[key], values
        )

    sorted_camera_times: dict[str, np.ndarray] = {}
    sorted_camera_data: dict[str, list[bytes]] = {}
    for key, topic in CAMERA_TOPICS.items():
        if not camera_times[key]:
            raise RuntimeError(f"Missing required topic: {topic}")
        sorted_camera_times[key], sorted_camera_data[key] = sort_and_deduplicate(
            camera_times[key], camera_data[key]
        )

    return McapStreams(
        joint_times=sorted_joint_times,
        joint_values=sorted_joint_values,
        camera_times=sorted_camera_times,
        camera_data=sorted_camera_data,
        camera_specs=camera_specs,
    )


def decode_raw_image(data: bytes, spec: ImageSpec) -> np.ndarray:
    """Decode a ROS raw rgb8/bgr8 image, respecting padded row steps."""

    if spec.encoding not in {"rgb8", "bgr8"}:
        raise RuntimeError(
            f"Unsupported image encoding: {spec.encoding}; expected rgb8 or bgr8"
        )
    expected_size = spec.height * spec.step
    if len(data) != expected_size:
        raise RuntimeError(
            f"Image byte count {len(data)} does not match height*step={expected_size}"
        )
    rows = np.frombuffer(data, dtype=np.uint8).reshape(spec.height, spec.step)
    image = rows[:, : spec.width * 3].reshape(spec.height, spec.width, 3)
    if spec.encoding == "bgr8":
        image = image[:, :, ::-1]
    return np.ascontiguousarray(image)
