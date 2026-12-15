"""Inference-only moving endpoint tracking using the shared planner's path certificate."""
import math
import numpy as np

from piper_x1_teleop.teleop.kinematics import vector
from piper_x1_teleop.teleop.trajectory import JointStep, OnlineJointPlanner, TrajectoryLimitError, TrajectoryPlanningError


class MovingEndpointStep(JointStep):
    """An ACK candidate sampled from a certified moving-endpoint trajectory."""


class TrackingJointPlanner(OnlineJointPlanner):
    def propose_tracking(self, target, dt, velocity, acceleration):
        target, velocity, acceleration = map(vector, (target, velocity, acceleration))
        self._check_position(target, 'target')
        if not math.isfinite(dt) or not 0 < dt <= .1:
            raise ValueError('trajectory sample period must be in (0,100ms]')
        # Reserve floating-point headroom for the strict feasibility check on
        # the *next* ACKed state at the speed limit.
        speed_limit = self.max_speed * (1 - 1e-8)
        velocity = np.clip(velocity, -speed_limit, speed_limit)
        acceleration = np.clip(acceleration, -self.max_accel, self.max_accel)
        derivatives = [acceleration] if np.any(velocity) or np.any(acceleration) else []
        if np.any(acceleration) and np.any(velocity):
            derivatives.append(np.zeros(6))
        for target_acceleration in derivatives:
            try:
                step = self._moving_step(target, dt, velocity, target_acceleration, speed_limit)
                if step is not None:
                    return step
            except (TrajectoryPlanningError, TrajectoryLimitError):
                continue
        # The shared solver includes a certified per-axis braking fallback.
        return super().propose(target, dt)

    def _solve(self, inp, dt):
        trajectory = self.ruckig.Trajectory(6)
        try:
            self.otg.validate_input(inp, True, True)
            result = self.otg.calculate(inp, trajectory)
        except Exception as exc:
            raise TrajectoryPlanningError(exc, inp, dt) from exc
        if int(result) < 0 or not math.isfinite(trajectory.duration) or trajectory.duration < 0:
            raise TrajectoryPlanningError(result, inp, dt)
        return trajectory

    def _moving_step(self, target, dt, velocity, acceleration, speed_limit):
        inp = self.ruckig.InputParameter(6)
        inp.current_position = self.position.tolist()
        inp.current_velocity = self.velocity.tolist()
        inp.current_acceleration = self.acceleration.tolist()
        inp.target_position = target.tolist()
        inp.target_velocity = velocity.tolist()
        inp.target_acceleration = acceleration.tolist()
        inp.max_velocity = speed_limit.tolist()
        inp.minimum_duration = dt
        inp.max_acceleration = self.max_accel.tolist()
        inp.max_jerk = self.max_jerk.tolist()
        held = self._settled_axes(self.position, self.velocity, self.acceleration, target) & (velocity == 0) & (acceleration == 0)
        inp.enabled = (~held).tolist()
        trajectory = self._solve(inp, dt)
        # A distant moving endpoint can require reversing first to match its
        # derivatives. Its arrival would already miss this reference window.
        if trajectory.duration > 2 * dt:
            return None
        self._check_path(trajectory, held, self.position, inp, dt)
        p, v, a = map(np.asarray, trajectory.at_time(min(dt, trajectory.duration)))
        p[held], v[held], a[held] = self.position[held], 0., 0.
        self._check_position(p, 'sample')
        # A moving endpoint can fit inside the limits but have no room to stop.
        # Certify a full fastest stop from the actual proposed sample before ACK.
        inp.current_position, inp.current_velocity, inp.current_acceleration = p.tolist(), v.tolist(), a.tolist()
        inp.target_velocity = inp.target_acceleration = [0.] * 6
        inp.minimum_duration = None
        inp.control_interface = self.ruckig.ControlInterface.Velocity
        inp.synchronization = self.ruckig.Synchronization.No
        stopped = (v == 0) & (a == 0)
        if not np.all(stopped):
            inp.enabled = (~stopped).tolist()
            stop = self._solve(inp, dt)
            self._check_path(stop, stopped, p, inp, dt)
        return MovingEndpointStep(p, v, a, dt, trajectory.duration, solver_attempts=1)
