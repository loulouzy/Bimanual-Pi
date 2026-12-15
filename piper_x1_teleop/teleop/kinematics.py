"""URDF forward kinematics and reference-relative wrist orientation fitting."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .arm_pairing import validate_motion_direction

MODELS = Path(__file__).resolve().parents[1] / 'models'


def vector(value, length=6):
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.all(np.isfinite(result)):
        raise ValueError(f'expected {length} finite values')
    return result


class ArmModel:
    def __init__(self, path: Path, prefix: str, controller_limits: bool = False):
        root = ET.parse(path).getroot()
        self.origins, self.axes, limits = [], [], []
        for i in range(1, 7):
            name = f'{prefix}{i}'
            joint = root.find(f"joint[@name='{name}']")
            if joint is None or joint.get('type') != 'revolute':
                raise ValueError(f'missing revolute joint {name}')
            origin, axis, limit = joint.find('origin'), joint.find('axis'), joint.find('limit')
            matrix = np.eye(4)
            matrix[:3, 3] = vector(np.fromstring(origin.get('xyz', '0 0 0'), sep=' '), 3)
            matrix[:3, :3] = Rotation.from_euler('xyz', vector(np.fromstring(origin.get('rpy', '0 0 0'), sep=' '), 3)).as_matrix()
            axis_value = vector(np.fromstring(axis.get('xyz'), sep=' '), 3)
            if not np.isclose(np.linalg.norm(axis_value), 1.0, atol=1e-5):
                raise ValueError(f'{name} axis is not a unit vector')
            self.origins.append(matrix)
            self.axes.append(axis_value)
            limits.append([float(limit.get('lower')), float(limit.get('upper'))])
        self.limits = np.array(limits, dtype=float)
        if controller_limits:
            found = set()
            for controller in root.findall('ros2_control'):
                for joint in controller.findall('joint'):
                    name = joint.get('name', '')
                    if name in {f'{prefix}{i}' for i in range(1, 7)}:
                        i = int(name[-1]) - 1
                        params = {p.get('name'): p.text for p in joint.findall('param')}
                        self.limits[i, 0] = max(self.limits[i, 0], float(params['lower_limit']))
                        self.limits[i, 1] = min(self.limits[i, 1], float(params['upper_limit']))
                        found.add(i)
            if len(found) != 6:
                raise ValueError('missing X1 controller limits')
        if not np.all(np.isfinite(self.limits)) or np.any(self.limits[:, 0] >= self.limits[:, 1]):
            raise ValueError('invalid joint limits')

    def validate(self, q):
        q = vector(q)
        if np.any(q < self.limits[:, 0] - 1e-9) or np.any(q > self.limits[:, 1] + 1e-9):
            raise ValueError('joint target outside model/controller limits')
        return q

    def forward(self, q):
        q = vector(q)
        transform = np.eye(4)
        for origin, axis, angle in zip(self.origins, self.axes, q):
            motion = np.eye(4)
            motion[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
            transform = transform @ origin @ motion
        return transform


@dataclass(frozen=True)
class MappingResult:
    target: np.ndarray
    desired_rotation: np.ndarray
    orientation_error_rad: float


class WristMapper:
    def __init__(self, side: str, scales=(1., 1., 1.), base_rpy_deg=(0., 0., 0.),
                 max_orientation_error=0.035, max_solver_step=0.25, best_effort=False,
                 motion_direction='native'):
        self.best_effort = best_effort
        if side not in ('left', 'right'):
            raise ValueError('invalid arm side')
        self.piper = ArmModel(MODELS / 'piper_description.urdf', 'joint')
        self.x1 = ArmModel(MODELS / 'ex001_robot.urdf', f'{side}_arm_joint', True)
        self.scales = vector(scales, 3)
        self.motion_direction = validate_motion_direction(motion_direction)
        # Reflect local lateral Y, retaining X (reach) and Z (height).
        # An orientation needs S R S, not S R, to remain a proper rotation.
        self.lateral_reflection = np.diag([1.,-1.,1.])
        self.base_rotation = Rotation.from_euler('xyz', vector(base_rpy_deg, 3), degrees=True).as_matrix()
        self.max_orientation_error = float(max_orientation_error)
        self.max_solver_step = float(max_solver_step)
        self.reference = None
        self.previous = None

    def align(self, leader, follower):
        leader = self._leader(leader).copy()
        follower = self.x1.validate(follower).copy()
        # Factory home lies exactly on J2/J3 limits; discard only the
        # sub-nanoradian roundoff already accepted by validate().
        follower = np.clip(follower, self.x1.limits[:, 0], self.x1.limits[:, 1])
        self.reference = (leader, follower, self.piper.forward(leader)[:3, :3], self.x1.forward(follower)[:3, :3])
        self.previous = follower.copy()

    def _leader(self, leader):
        if not self.best_effort:
            return self.piper.validate(leader)
        leader = vector(leader)
        if np.any(np.abs(leader) > 2 * np.pi):
            raise ValueError('Piper measured angle exceeds supported CAN range')
        return leader

    def desired_orientation(self, leader):
        if self.reference is None:
            raise ValueError('reference has not been captured')
        leader = self._leader(leader)
        _, _, leader_ref_r, follower_ref_r = self.reference
        a = self.base_rotation
        delta = a @ self.piper.forward(leader)[:3, :3] @ leader_ref_r.T @ a.T
        if self.motion_direction=='mirror_lateral':
            delta = self.lateral_reflection @ delta @ self.lateral_reflection
        return delta @ follower_ref_r

    def orientation_error(self, target, desired):
        actual = self.x1.forward(target)[:3, :3]
        return float(Rotation.from_matrix(desired.T @ actual).magnitude())

    def solve(self, leader):
        leader = self._leader(leader)
        if self.reference is None or self.previous is None:
            raise ValueError('reference has not been captured')
        leader_ref, follower_ref, _, _ = self.reference
        desired = self.desired_orientation(leader)
        target = self.previous.copy()
        direction = np.array([-1.,1.,1.]) if self.motion_direction=='mirror_lateral' else np.ones(3)
        target[:3] = follower_ref[:3] + direction * self.scales * (leader[:3] - leader_ref[:3])
        if self.best_effort:
            target[:3] = np.clip(target[:3], self.x1.limits[:3, 0], self.x1.limits[:3, 1])
        if np.any(target[:3] < self.x1.limits[:3, 0]) or np.any(target[:3] > self.x1.limits[:3, 1]):
            raise ValueError('mapped first-three joint target outside limits')
        lower, upper = self.x1.limits[3:].T
        start = np.clip(target[3:], lower + 1e-10, upper - 1e-10)
        # First three joints are fixed during this solve. Orientation fitting
        # needs only rotations, so avoid rebuilding six 4x4 transforms for
        # every finite-difference evaluation.
        prefix = np.eye(3)
        for origin, axis, angle in zip(self.x1.origins[:3], self.x1.axes[:3], target[:3]):
            prefix = prefix @ origin[:3, :3] @ Rotation.from_rotvec(axis * angle).as_matrix()
        # Optimize an exactly zero delta, not the near-zero absolute wrist
        # position. TRF initializes a nearly zero trust region for tiny but
        # nonzero x0, which otherwise falsely accepts a large residual.
        def residual(delta):
            actual = prefix
            for origin, axis, angle in zip(self.x1.origins[3:], self.x1.axes[3:], start + delta):
                actual = actual @ origin[:3, :3] @ Rotation.from_rotvec(axis * angle).as_matrix()
            orientation = Rotation.from_matrix(desired.T @ actual).as_rotvec()
            # Near singularities, prefer the nearby wrist solution over a
            # distant exact orientation branch in best-effort teleoperation.
            return np.concatenate((orientation, .05 * delta)) if self.best_effort else orientation
        fit = least_squares(residual, np.zeros(3), bounds=(lower - start, upper - start),
                            max_nfev=60, ftol=1e-8, xtol=1e-8, gtol=1e-8)
        target[3:] = start + fit.x
        self.x1.validate(target)
        error = self.orientation_error(target, desired)
        if not self.best_effort and (not fit.success or error > self.max_orientation_error):
            raise ValueError(f'wrist orientation has no acceptable solution: {error:.3f} rad')
        if np.max(np.abs(target - self.previous)) > self.max_solver_step:
            raise ValueError('wrist solution jumped too far; realign')
        self.previous = target.copy()
        return MappingResult(target, desired, error)
