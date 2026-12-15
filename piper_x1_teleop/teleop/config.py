"""Validated local configuration; no device setup is performed here."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from .arm_pairing import validate_motion_direction


@dataclass(frozen=True)
class Config:
    robot_address: str = '192.0.2.10:50051'
    feedback_ssh_host: str = ''
    leader_can_interface: str = ''
    leader_can_serial: str = ''
    side: str = 'left'
    rate_hz: float = 50.0
    adaptive_command_rate: bool = False
    command_initial_hz: float = 50.0
    command_utilization: float = 0.8
    feedback_rate_hz: float | None = None
    input_timeout_s: float = 0.2
    feedback_timeout_s: float = 0.3
    rpc_timeout_s: float = 0.15
    command_rpc_timeout_s: float | None = None
    wait_on_transport_timeout: bool = False
    max_tracking_error_rad: float = 0.12
    tracking_error_grace_s: float = 0.0
    max_solver_step_rad: float = 0.25
    max_orientation_error_rad: float = 0.035
    max_speed_rad_s: tuple[float, ...] = (0.15,) * 6
    max_accel_rad_s2: tuple[float, ...] = (0.5,) * 6
    first_three_scale: tuple[float, ...] = (1., 1., 1.)
    leader_to_x1_base_rpy_deg: tuple[float, ...] = (0., 0., 0.)
    motion_direction: str = 'native'
    live_motion_verified: bool = False
    simulation_only: bool = False
    pause_on_input_loss: bool = False
    continuous_follow: bool = False
    direct_joint_targets: bool = False
    trajectory_mode: str = 'legacy'
    trajectory_max_speed_rad_s: tuple[float, ...] = (1.5,) * 6
    trajectory_max_accel_rad_s2: tuple[float, ...] = (7.5,) * 6
    trajectory_max_jerk_rad_s3: tuple[float, ...] = (75.,) * 6
    trajectory_sync_margin_s: float = .005
    mapping_mode: str = 'relative'
    leader_reference_rad: tuple[float, ...] = (0.,) * 6
    follower_reference_rad: tuple[float, ...] = (0.,) * 6
    acquire_tolerance_rad: float = .05
    absolute_max_command_lead_rad: float = .2
    auto_resync: bool = False
    continuous_resync: bool = False
    resync_duration_s: float = 0.6
    enable_live_gripper: bool = False
    gripper_direct_targets: bool = False
    leader_gripper_full_open_m: float = 0.07
    log_directory: str = 'logs'

    def __post_init__(self):
        validate_motion_direction(self.motion_direction)
        if self.side not in ('left', 'right'):
            raise ValueError('side must be left or right')
        if not isinstance(self.robot_address, str) or not self.robot_address.strip():
            raise ValueError('robot_address is required')
        if not isinstance(self.log_directory, str) or not self.log_directory.strip():
            raise ValueError('log_directory is required')
        if (not isinstance(self.leader_can_interface, str) or
            any(not (c.isalnum() or c in '_-') for c in self.leader_can_interface)):
            raise ValueError('invalid CAN interface name')
        if not isinstance(self.leader_can_serial, str) or any(not c.isalnum() for c in self.leader_can_serial):
            raise ValueError('invalid CAN adapter serial')
        if type(self.live_motion_verified) is not bool:
            raise ValueError('live_motion_verified must be boolean')
        if type(self.simulation_only) is not bool:
            raise ValueError('simulation_only must be boolean')
        if type(self.pause_on_input_loss) is not bool:
            raise ValueError('pause_on_input_loss must be boolean')
        if type(self.wait_on_transport_timeout) is not bool:
            raise ValueError('wait_on_transport_timeout must be boolean')
        if type(self.continuous_follow) is not bool or type(self.enable_live_gripper) is not bool:
            raise ValueError('follow/gripper flags must be boolean')
        if type(self.direct_joint_targets) is not bool:
            raise ValueError('direct_joint_targets must be boolean')
        if self.trajectory_mode not in ('legacy', 'ruckig'):
            raise ValueError('trajectory_mode must be legacy or ruckig')
        if self.trajectory_mode == 'ruckig' and not self.direct_joint_targets:
            raise ValueError('Ruckig mode requires direct_joint_targets; do not stack the old limiter')
        if (isinstance(self.trajectory_sync_margin_s, bool) or
                not isinstance(self.trajectory_sync_margin_s, (int, float)) or
                not math.isfinite(self.trajectory_sync_margin_s) or not 0 <= self.trajectory_sync_margin_s <= .1):
            raise ValueError('trajectory_sync_margin_s must be finite and in [0,0.1]')
        if self.mapping_mode not in ('relative', 'absolute'):
            raise ValueError('mapping_mode must be relative or absolute')
        if self.mapping_mode == 'absolute' and not (self.continuous_follow and self.direct_joint_targets):
            raise ValueError('absolute mapping requires continuous_follow and direct_joint_targets for smooth acquisition')
        if type(self.gripper_direct_targets) is not bool:
            raise ValueError('gripper_direct_targets must be boolean')
        if type(self.auto_resync) is not bool:
            raise ValueError('auto_resync must be boolean')
        if type(self.adaptive_command_rate) is not bool or type(self.continuous_resync) is not bool:
            raise ValueError('adaptive/correction flags must be boolean')
        if self.continuous_resync and not (self.auto_resync and self.direct_joint_targets):
            raise ValueError('continuous_resync requires auto_resync and direct_joint_targets')
        if self.feedback_rate_hz is not None and (isinstance(self.feedback_rate_hz, bool) or
                not isinstance(self.feedback_rate_hz, (int, float)) or
                not math.isfinite(self.feedback_rate_hz) or not 0 < self.feedback_rate_hz <= 100):
            raise ValueError('feedback_rate_hz must be in (0,100]')
        if isinstance(self.tracking_error_grace_s, bool) or not isinstance(self.tracking_error_grace_s, (int, float)) or not math.isfinite(self.tracking_error_grace_s) or self.tracking_error_grace_s < 0:
            raise ValueError('tracking_error_grace_s must be nonnegative and finite')
        for key in ('leader_gripper_full_open_m', 'rate_hz', 'command_initial_hz', 'command_utilization',
                    'resync_duration_s', 'input_timeout_s', 'feedback_timeout_s', 'rpc_timeout_s',
                    'acquire_tolerance_rad', 'absolute_max_command_lead_rad',
                    'max_tracking_error_rad', 'max_solver_step_rad', 'max_orientation_error_rad'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be a positive finite number')
        if self.rate_hz > 100 or self.rpc_timeout_s > self.feedback_timeout_s:
            raise ValueError('rate_hz must be <= 100; RPC timeout must not exceed feedback timeout')
        if self.command_rpc_timeout_s is not None and (isinstance(self.command_rpc_timeout_s, bool) or
                not isinstance(self.command_rpc_timeout_s, (int, float)) or
                not math.isfinite(self.command_rpc_timeout_s) or not 0 < self.command_rpc_timeout_s <= min(self.input_timeout_s, self.feedback_timeout_s)):
            raise ValueError('command RPC deadline must fit both input and feedback freshness windows')
        if self.command_initial_hz > 100 or self.command_utilization > 1:
            raise ValueError('initial cadence must be <=100Hz and utilization <=1')
        for key, length in [('max_speed_rad_s', 6), ('max_accel_rad_s2', 6),
                            ('trajectory_max_speed_rad_s', 6), ('trajectory_max_accel_rad_s2', 6),
                            ('trajectory_max_jerk_rad_s3', 6),
                            ('leader_reference_rad', 6), ('follower_reference_rad', 6),
                            ('first_three_scale', 3), ('leader_to_x1_base_rpy_deg', 3)]:
            value = getattr(self, key)
            if not isinstance(value, (list, tuple)) or len(value) != length:
                raise ValueError(f'{key} must contain {length} numbers')
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
                raise ValueError(f'{key} must contain finite numbers')
            if (key in ('max_speed_rad_s', 'max_accel_rad_s2') or key.startswith('trajectory_max_')) and any(v <= 0 for v in value):
                raise ValueError(f'{key} values must be positive')
            if key == 'first_three_scale' and any(v == 0 for v in value):
                raise ValueError('first_three_scale values must be nonzero')
            object.__setattr__(self, key, tuple(float(v) for v in value))


def load_config(path: Path | None) -> Config:
    if path is None:
        return Config()
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('configuration must be a JSON object')
    return Config(**data)
