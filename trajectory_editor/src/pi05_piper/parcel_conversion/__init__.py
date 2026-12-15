"""Parcel-flip MCAP to LeRobot v2.1 conversion package.

The package mirrors the conversion pipeline boundaries: schema, MCAP I/O,
time synchronization, dataset writing, and command-line orchestration.
"""

from pi05_piper.parcel_conversion.converter import ConversionSummary, convert_dataset
from pi05_piper.parcel_conversion.schema import CAMERA_TOPICS, JOINT_TOPICS, lerobot_features
from pi05_piper.parcel_conversion.synchronization import InvalidSynchronizationError

__all__ = [
    "CAMERA_TOPICS",
    "JOINT_TOPICS",
    "ConversionSummary",
    "InvalidSynchronizationError",
    "convert_dataset",
    "lerobot_features",
]
