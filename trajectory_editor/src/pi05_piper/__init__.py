"""Dual-Piper pi0.5 infrastructure.

The package intentionally keeps robot I/O separate from the OpenPI model runtime.
"""

from pi05_piper.schema import ACTION_DIM, ACTION_HORIZON, JOINT_NAMES

__all__ = ["ACTION_DIM", "ACTION_HORIZON", "JOINT_NAMES"]

