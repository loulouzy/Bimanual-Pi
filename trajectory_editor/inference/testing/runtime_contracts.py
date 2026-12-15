"""TEST runtime data contracts; no ROS, Qt or model-runtime dependency.

Joint units are radians; gripper units are metres. These annotations document
wire formats, not runtime validators. Safety validation lives in action_safety.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict
import numpy as np

ACTION_DIM = 14
ACTION_FIELDS = (
    "L_j0", "L_j1", "L_j2", "L_j3", "L_j4", "L_j5", "L_gripper",
    "R_j0", "R_j1", "R_j2", "R_j3", "R_j4", "R_j5", "R_gripper",
)

ARM_IDX = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=int)
GRIP_IDX = np.array([6, 13], dtype=int)
DIMENSION_NAMES = [
    "L j0",
    "L j1",
    "L j2",
    "L j3",
    "L j4",
    "L j5",
    "L grip",
    "R j0",
    "R j1",
    "R j2",
    "R j3",
    "R j4",
    "R j5",
    "R grip",
]

@dataclass
class RolloutConfig:
    prompt: str = "Flip the parcel box over."
    host: str = "127.0.0.1"
    port: int = 8001
    rate_hz: float = 30.0
    exec_steps: int = 50
    max_seconds: float = 60.0
    max_joint_step: float = 0.08
    max_gripper_step: float = 0.015
    hard_raw_joint_jump: float = 0.35
    command_speed: int = 30
    gripper_effort: float = 0.5
    observation_age_limit: float = 1.5
    arm_age_limit: float = 0.75
    observation_recovery_seconds: float = 2.5
    feedback_recovery_seconds: float = 5.0
    feedback_grace_seconds: float = 10.0
    auto_enable: bool = True


ControlSource = Literal["model", "hold", "human", "reset", "stopped"]


class PolicyObservation(TypedDict):
    """Physical state [14], three RGB uint8 CHW images, task instruction."""
    state: np.ndarray
    images: dict[str, np.ndarray]
    prompt: str


class PolicyReply(TypedDict):
    """Physical absolute actions [horizon, 14], normally horizon=50."""
    actions: np.ndarray


class CommandAudit(TypedDict):
    event: Literal["command"]
    source: Literal["model", "human", "reset"]
    generation: int
    sequence: int
    ros_time_ns: int
    monotonic: float
    state_at_publish: list[float]
    action: list[float]
    paired_publish_succeeded: Literal[True]


class ControlBoundaryAudit(TypedDict):
    event: Literal["control_boundary"]
    previous: ControlSource
    source: ControlSource
    generation: int
    reason: str
    ros_time_ns: int
    monotonic: float


class CorrectionSessionSummary(TypedDict):
    schema_version: Literal[1]
    prompt: str
    checkpoint: str
    status: Literal["finished", "stopped", "aborted"]
    bag_finalized: bool
    reset_included: Literal[False]
