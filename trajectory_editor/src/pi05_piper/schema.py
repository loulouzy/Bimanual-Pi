"""Canonical data and action schema shared by collection, training, and inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final
import json

import numpy as np


MODEL_ACTION_DIM: Final = 32
ACTION_DIM: Final = 14
ACTION_HORIZON: Final = 50
EEF_DIM: Final = 14

ARM_JOINT_NAMES: Final[tuple[str, ...]] = (
    "joint0",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
)
JOINT_NAMES: Final[tuple[str, ...]] = (
    *(f"left_{name}" for name in ARM_JOINT_NAMES),
    "left_gripper",
    *(f"right_{name}" for name in ARM_JOINT_NAMES),
    "right_gripper",
)
EEF_NAMES: Final[tuple[str, ...]] = (
    "left_x",
    "left_y",
    "left_z",
    "left_qx",
    "left_qy",
    "left_qz",
    "left_qw",
    "right_x",
    "right_y",
    "right_z",
    "right_qx",
    "right_qy",
    "right_qz",
    "right_qw",
)


@dataclass(frozen=True)
class TopicConfig:
    front_image: str
    left_image: str
    right_image: str
    puppet_left: str
    puppet_right: str
    master_left: str
    master_right: str
    joint_command_left: str
    joint_command_right: str
    eef_left: str
    eef_right: str

    @property
    def required_collection_topics(self) -> tuple[str, ...]:
        return (
            self.front_image,
            self.left_image,
            self.right_image,
            self.puppet_left,
            self.puppet_right,
            self.master_left,
            self.master_right,
            self.eef_left,
            self.eef_right,
        )

    @property
    def optional_collection_topics(self) -> tuple[str, ...]:
        return (self.joint_command_left, self.joint_command_right)


@dataclass(frozen=True)
class SafetyConfig:
    joint_lower: np.ndarray
    joint_upper: np.ndarray
    gripper_lower: float
    gripper_upper: float
    max_joint_step_rad: float
    max_gripper_step_m: float
    state_timeout_sec: float
    image_timeout_sec: float
    max_tracking_error_rad: float
    max_gripper_tracking_error_m: float


@dataclass(frozen=True)
class RobotConfig:
    ros_distro: str
    robot_workspace: Path
    camera_workspace: Path
    topics: TopicConfig
    safety: SafetyConfig
    camera_serials: dict[str, str]
    camera_names: dict[str, str]
    can_serials: dict[str, str]


def load_robot_config(path: str | Path) -> RobotConfig:
    path = Path(path).expanduser().resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    topics = TopicConfig(**raw["topics"])
    safety_raw = raw["safety"]
    joint_lower = np.asarray(safety_raw["joint_lower_rad"], dtype=np.float64)
    joint_upper = np.asarray(safety_raw["joint_upper_rad"], dtype=np.float64)
    if joint_lower.shape != (6,) or joint_upper.shape != (6,):
        raise ValueError("safety joint bounds must each contain six values")
    if np.any(joint_lower >= joint_upper):
        raise ValueError("every joint lower bound must be smaller than its upper bound")
    safety = SafetyConfig(
        joint_lower=joint_lower,
        joint_upper=joint_upper,
        gripper_lower=float(safety_raw["gripper_lower_m"]),
        gripper_upper=float(safety_raw["gripper_upper_m"]),
        max_joint_step_rad=float(safety_raw["max_joint_step_rad"]),
        max_gripper_step_m=float(safety_raw["max_gripper_step_m"]),
        state_timeout_sec=float(safety_raw["state_timeout_sec"]),
        image_timeout_sec=float(safety_raw["image_timeout_sec"]),
        max_tracking_error_rad=float(safety_raw["max_tracking_error_rad"]),
        max_gripper_tracking_error_m=float(safety_raw["max_gripper_tracking_error_m"]),
    )
    camera_serials = {str(k): str(v) for k, v in raw["camera_serials"].items()}
    camera_names = {str(k): str(v) for k, v in raw["camera_names"].items()}
    camera_keys = {"front", "left", "right"}
    if set(camera_serials) != camera_keys or set(camera_names) != camera_keys:
        raise ValueError("camera_serials and camera_names must each define front, left, and right")
    if len(set(camera_serials.values())) != 3:
        raise ValueError("camera serial numbers must be unique")
    if len(set(camera_names.values())) != 3:
        raise ValueError("camera ROS names must be unique")
    return RobotConfig(
        ros_distro=str(raw["ros_distro"]),
        robot_workspace=Path(raw["robot_workspace"]),
        camera_workspace=Path(raw["camera_workspace"]),
        topics=topics,
        safety=safety,
        camera_serials=camera_serials,
        camera_names=camera_names,
        can_serials={str(k): str(v) for k, v in raw["can_serials"].items()},
    )


def validate_joint_vector(value: np.ndarray, *, name: str = "joint vector") -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (ACTION_DIM,):
        raise ValueError(f"{name} must have shape ({ACTION_DIM},), got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return value


def validate_eef_vector(value: np.ndarray, *, name: str = "EEF vector") -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (EEF_DIM,):
        raise ValueError(f"{name} must have shape ({EEF_DIM},), got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains NaN or infinity")
    for start in (3, 10):
        norm = float(np.linalg.norm(value[start : start + 4]))
        if not 0.95 <= norm <= 1.05:
            raise ValueError(f"{name} contains a non-unit quaternion (norm={norm:.6f})")
    return value
