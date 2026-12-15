"""Latest-target online joint trajectories, with state committed only on ACK.

Uses a state-carrying Ruckig online trajectory design, sending one ACKed
sample at a time rather than queueing a whole motion. All values here are
SI units (rad, rad/s, rad/s^2).
"""
from dataclasses import dataclass, field
import math
import numpy as np
from .kinematics import vector


# Numerical residue only, not an operator motion deadband (units: rad, rad/s,
# rad/s²). These thresholds never suppress an operator motion.
POSITION_EPS = 1e-12
VELOCITY_EPS = 1e-12
ACCELERATION_EPS = 1e-10
LIMIT_EPS = 1e-9
MAX_SYNC_ATTEMPTS = 3
# Published Ruckig 0.12.2 endpoint precision, used ONLY at completed profiles.
END_POSITION_EPS, END_VELOCITY_EPS, END_ACCELERATION_EPS = 1e-8, 1e-8, 1e-10


class TrajectoryLimitError(ValueError):
    """A position violation with enough context to replay it offline."""
    def __init__(self, positions, limits, stage, **details):
        excess = np.maximum(limits[:, 0]-positions, positions-limits[:, 1])
        index = int(np.argmax(excess))
        super().__init__(f'trajectory position exceeds model/controller limits: '
                         f'J{index+1}, {stage}, excess {excess[index]:.9g} rad')
        self.diagnostics = dict(stage=stage, joint_index=index+1,
                                position=positions.tolist(), limits=limits.tolist(),
                                excess_rad=float(excess[index]), **details)


class TrajectoryPlanningError(RuntimeError):
    def __init__(self, reason, inp, dt):
        super().__init__(f'Ruckig trajectory calculation failed: {reason}')
        self.diagnostics = {
            name: list(getattr(inp, name)) for name in (
                'current_position', 'current_velocity', 'current_acceleration',
                'target_position', 'target_velocity', 'target_acceleration',
                'max_velocity', 'max_acceleration', 'max_jerk')}
        self.diagnostics.update(
            position_delta=(np.array(inp.target_position)-np.array(inp.current_position)).tolist(),
            sample_dt_s=dt, synchronization=str(inp.synchronization).rsplit('.',1)[-1],
            enabled=list(inp.enabled),
            control_interface=str(inp.control_interface).rsplit('.',1)[-1],
            minimum_duration_s=inp.minimum_duration,
            reason=str(reason))


def require_ruckig():
    try:
        import ruckig
    except ImportError as exc:
        raise RuntimeError('Ruckig 模式需要安装 requirements-planner.txt；原模式不需要此依赖') from exc
    return ruckig


@dataclass(frozen=True)
class JointStep:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    sample_dt: float
    duration: float
    stationary_hold: bool = False
    synchronization_padding_s: float = 0.
    trajectory_reused: bool = False
    boundary_braking: bool = False
    solver_attempts: int = 0
    boundary_guard: dict | None = field(default=None, repr=False, compare=False)
    _continuation: object = field(default=None, repr=False, compare=False)
    _sample_time: float = field(default=0., repr=False, compare=False)


@dataclass(frozen=True)
class _Continuation:
    trajectory: object
    target: np.ndarray
    held_axes: np.ndarray
    hold_position: np.ndarray
    endpoint: np.ndarray
    padding: float
    braking: bool = False
    guard: dict | None = None


def _segment_extrema(p, v, a, j, duration):
    """Exact position candidates on a constant-jerk cubic segment."""
    values = [p, p+duration*(v+duration*(a/2+duration*j/6))]
    if j == 0.:
        roots = [-v/a] if a != 0. else []
    else:
        discriminant = a*a-2*j*v
        if discriminant < 0.:
            roots = []
        else:
            # Stable quadratic roots of v+a*t+j*t²/2=0; avoid cancellation.
            q = -.5*(a+math.copysign(math.sqrt(discriminant), a))
            roots = [2*q/j, v/q] if q != 0. else [-a/j]
    for t in roots:
        if 0. < t < duration:
            values.append(p+t*(v+t*(a/2+t*j/6)))
    return values


def trajectory_position_bounds(trajectory, held_axes, hold_position):
    """Inspect all polynomial segments, including Ruckig's brake prefix.

    Community 0.12.2 has no enforced position bounds. Do not rely on its
    position_extrema helper (upstream #215), nor on sparse time samples.
    This adapter intentionally supports only our pinned single-section API.
    """
    profiles = trajectory.profiles
    if len(profiles) != 1 or len(profiles[0]) != 6:
        raise ValueError('unsupported trajectory profile layout')
    bounds = np.zeros((6, 2))
    end_position = vector(trajectory.at_time(trajectory.duration)[0])
    for axis, profile in enumerate(profiles[0]):
        if held_axes[axis]:
            bounds[axis] = hold_position[axis]
            continue
        values = [end_position[axis], profile.p[-1]]
        groups = [profile.brake, profile] if profile.brake.duration > 0. else [profile]
        for group in groups:
            for p, v, a, j, duration in zip(group.p, group.v, group.a, group.j, group.t):
                if duration < 0. or not all(math.isfinite(x) for x in (p,v,a,j,duration)):
                    raise ValueError('invalid trajectory polynomial')
                if duration > 0.:
                    values.extend(_segment_extrema(p,v,a,j,duration))
        # Some axes finish before the common horizon (e.g. velocity braking).
        tail = trajectory.duration-profile.brake.duration-profile.t_sum[-1]
        if tail > 0.:
            values.extend(_segment_extrema(profile.p[-1],profile.v[-1],profile.a[-1],0.,tail))
        if not all(math.isfinite(x) for x in values):
            raise ValueError('nonfinite trajectory extrema')
        bounds[axis] = min(values), max(values)
    return bounds


class OnlineJointPlanner:
    """Replan from the last accepted command's p/v/a toward the newest target.

    Derivatives are planned command states, not measured robot derivatives.
    Target velocity/acceleration are zero, so a stationary leader settles.
    No command queue, robot I/O, or command retry is performed here.
    """
    def __init__(self, position, max_speed, max_accel, max_jerk, limits, *, synchronization_margin_s=0.):
        self.ruckig = require_ruckig()
        if (isinstance(synchronization_margin_s,bool) or not isinstance(synchronization_margin_s,(int,float)) or
                not math.isfinite(synchronization_margin_s) or
                not 0 <= synchronization_margin_s <= .1):
            raise ValueError('synchronization margin must be in [0,0.1] seconds')
        self.synchronization_margin_s = synchronization_margin_s
        self.position = vector(position).copy()
        self.velocity, self.acceleration = np.zeros(6), np.zeros(6)
        self.max_speed, self.max_accel, self.max_jerk = (
            vector(value).copy() for value in (max_speed, max_accel, max_jerk))
        if any(np.any(value <= 0) for value in (self.max_speed, self.max_accel, self.max_jerk)):
            raise ValueError('trajectory limits must be positive')
        self.limits = np.array(limits, dtype=float, copy=True)
        if (self.limits.shape != (6, 2) or not np.all(np.isfinite(self.limits)) or
                np.any(self.limits[:, 0] >= self.limits[:, 1])):
            raise ValueError('invalid trajectory joint limits')
        self._check_position(self.position)
        self.position = np.clip(self.position, self.limits[:, 0], self.limits[:, 1])
        self.otg = self.ruckig.Ruckig(6, .01)
        self._validator = self.otg
        self._continuation, self._sample_time, self._cached_state = None, 0., None

    def _check_position(self, position, stage='initial', **details):
        if (np.any(position < self.limits[:, 0] - LIMIT_EPS) or
                np.any(position > self.limits[:, 1] + LIMIT_EPS)):
            raise TrajectoryLimitError(position, self.limits, stage, **details)

    def _check_path(self, trajectory, held_axes, position, inp, dt):
        bounds = trajectory_position_bounds(trajectory, held_axes, position)
        for edge in range(2):
            self._check_position(bounds[:, edge], 'path',
                                 path_bounds=bounds.tolist(), sample_dt_s=dt,
                                 current_position=list(inp.current_position),
                                 current_velocity=list(inp.current_velocity),
                                 current_acceleration=list(inp.current_acceleration),
                                 target_position=list(inp.target_position),
                                 max_velocity=list(inp.max_velocity),
                                 max_acceleration=list(inp.max_acceleration),
                                 max_jerk=list(inp.max_jerk),
                                 enabled=list(inp.enabled),
                                 synchronization=str(inp.synchronization).rsplit('.',1)[-1],
                                 control_interface=str(inp.control_interface).rsplit('.',1)[-1],
                                 minimum_duration_s=inp.minimum_duration)

    @staticmethod
    def _settled_axes(position, velocity, acceleration, target):
        return ((np.abs(position-target) <= POSITION_EPS) &
                (np.abs(velocity) <= VELOCITY_EPS) &
                (np.abs(acceleration) <= ACCELERATION_EPS))

    @classmethod
    def _settled(cls, position, velocity, acceleration, target):
        return np.all(cls._settled_axes(position,velocity,acceleration,target))

    def propose(self, target, dt):
        target = vector(target)
        self._check_position(target, 'target')
        if not math.isfinite(dt) or dt <= 0 or dt > .1:
            raise ValueError('trajectory sample period must be in (0,100ms]')
        target = np.clip(target, self.limits[:, 0], self.limits[:, 1])
        position, velocity, acceleration = (vector(value).copy() for value in
                                          (self.position, self.velocity, self.acceleration))
        self._check_position(position, 'current')
        if self._settled(position, velocity, acceleration, target):
            # Ruckig 0.12.2 may fail synchronizing a zero-duration trajectory
            # with floating-point residue. Keep the last ACKed position;
            # proposal alone must never change the committed p/v/a state.
            return JointStep(position.copy(), np.zeros(6), np.zeros(6), dt, 0., True)
        cached = self._continuation
        if (cached is not None and np.array_equal(target, cached.target) and
                all(np.array_equal(q, old) for q, old in
                    zip((position,velocity,acceleration), self._cached_state))):
            # Continue the already certified trajectory, but only from an
            # ACKed sample. A rejected or unsent proposal cannot advance time.
            return self._sample(cached, self._sample_time+dt, dt, reused=True)
        # A stopped axis can sit exactly on a joint boundary while other axes
        # still move. Remove only its numerical residue, so synchronized
        # replanning does not invent motion across that boundary.
        settled_axes = self._settled_axes(position,velocity,acceleration,target)
        target[settled_axes] = position[settled_axes]
        numerical_rest = (np.abs(velocity)<=VELOCITY_EPS) & (np.abs(acceleration)<=ACCELERATION_EPS)
        velocity[numerical_rest] = acceleration[numerical_rest] = 0.
        inp = self.ruckig.InputParameter(6)
        inp.current_position = position.tolist()
        inp.current_velocity = velocity.tolist()
        inp.current_acceleration = acceleration.tolist()
        inp.enabled = (~settled_axes).tolist()
        inp.target_position = target.tolist()
        inp.target_velocity, inp.target_acceleration = [0.] * 6, [0.] * 6
        inp.max_velocity = self.max_speed.tolist()
        inp.max_acceleration = self.max_accel.tolist()
        inp.max_jerk = self.max_jerk.tolist()
        synchronization_padding = self.synchronization_margin_s
        if self.synchronization_margin_s > 0:
            # Calculate independent minimum durations only to choose a common
            # horizon with room to spare. This probe is never executed or
            # committed: the command still comes from a Time-synchronized solve.
            inp.synchronization = self.ruckig.Synchronization.No
            probe = self.ruckig.Trajectory(6)
            try:
                probe_result = self.otg.calculate(inp, probe)
            except Exception as exc:
                raise TrajectoryPlanningError(exc, inp, dt) from exc
            if int(probe_result) < 0 or not math.isfinite(probe.duration) or probe.duration < 0:
                raise TrajectoryPlanningError(f'independent duration calculation: {probe_result}', inp, dt)
            inp.minimum_duration = probe.duration + self.synchronization_margin_s
        inp.synchronization = self.ruckig.Synchronization.Time
        try:
            self._validator.validate_input(inp, True, True)
        except Exception as exc:
            raise TrajectoryPlanningError(exc, inp, dt) from exc
        for attempt in range(MAX_SYNC_ATTEMPTS):
            trajectory = self.ruckig.Trajectory(6)
            try:
                result = self.otg.calculate(inp, trajectory)
            except Exception as exc:
                if '[ruckig] error in step 2' not in str(exc):
                    raise TrajectoryPlanningError(exc, inp, dt) from exc
                result = None
                reason = str(exc)
            else:
                reason = str(result)
            if result is not None and int(result) >= 0:
                break
            if ((result is not None and int(result) != -111) or
                    attempt+1 == MAX_SYNC_ATTEMPTS or not math.isfinite(trajectory.duration)):
                error = TrajectoryPlanningError(reason, inp, dt)
                error.diagnostics.update(solver_attempts=attempt+1,
                                         synchronization_padding_s=synchronization_padding)
                raise error
            extra = max(self.synchronization_margin_s, 1e-6, trajectory.duration*1e-8)*(2**attempt)
            synchronization_padding += extra
            inp.minimum_duration = max(trajectory.duration, inp.minimum_duration or 0.)+extra
        if not math.isfinite(trajectory.duration) or trajectory.duration < 0:
            raise TrajectoryPlanningError('invalid trajectory duration', inp, dt)
        braking, guard = False, None
        try:
            self._check_path(trajectory, settled_axes, position, inp, dt)
        except TrajectoryLimitError as path_error:
            guard = path_error.diagnostics
            # A target inside the bounds does not imply its entire path fits:
            # a retargeted, moving joint needs distance to stop. Try a fastest
            # per-axis velocity stop from the SAME p/v/a, with unchanged limits.
            # It is certified in full before even its first sample can be sent.
            inp.control_interface = self.ruckig.ControlInterface.Velocity
            inp.synchronization = self.ruckig.Synchronization.No
            inp.minimum_duration = None
            stop_held = (velocity == 0.) & (acceleration == 0.)
            inp.enabled = (~stop_held).tolist()
            stop = self.ruckig.Trajectory(6)
            try:
                stop_result = self.otg.calculate(inp, stop)
                if int(stop_result) < 0 or not math.isfinite(stop.duration) or stop.duration < 0:
                    raise TrajectoryPlanningError(f'boundary braking: {stop_result}', inp, dt)
                self._check_path(stop, stop_held, position, inp, dt)
            except Exception as exc:
                path_error.diagnostics['braking_failure'] = str(exc)
                raise path_error from exc
            trajectory, braking = stop, True
            settled_axes = stop_held
        endpoint = vector(trajectory.at_time(trajectory.duration)[0]).copy() if braking else target.copy()
        continuation = _Continuation(trajectory,target.copy(),settled_axes.copy(),
                                     position.copy(),endpoint,synchronization_padding,braking,guard)
        return self._sample(continuation, dt, dt, solver_attempts=attempt+1)

    def _sample(self, continuation, sample_time, dt, reused=False, solver_attempts=0):
        trajectory = continuation.trajectory
        remaining_duration = max(0., trajectory.duration-max(0.,sample_time-dt))
        sample_time = min(sample_time, trajectory.duration)
        p, v, a = (vector(value).copy() for value in trajectory.at_time(sample_time))
        p[continuation.held_axes] = continuation.hold_position[continuation.held_axes]
        v[continuation.held_axes] = a[continuation.held_axes] = 0.
        if sample_time >= trajectory.duration:
            if not (np.all(np.abs(p-continuation.endpoint)<=END_POSITION_EPS) and
                    np.all(np.abs(v)<=END_VELOCITY_EPS) and
                    np.all(np.abs(a)<=END_ACCELERATION_EPS)):
                raise ValueError('trajectory endpoint violates numerical precision contract')
            # Completed profiles use the library's documented endpoint
            # precision. Never reset derivatives while still moving/braking.
            # This also prevents a cached endpoint retaining residue forever.
            p, v, a = continuation.endpoint.copy(), np.zeros(6), np.zeros(6)
        # Do not hide a braking overshoot with clipping, which would break
        # derivative continuity. Stop before sending an out-of-range sample.
        self._check_position(p, 'sample', sample_dt_s=dt, sample_time_s=sample_time,
                             velocity=v.tolist(), acceleration=a.tolist())
        p = np.clip(p, self.limits[:, 0], self.limits[:, 1])
        return JointStep(p, v, a, dt, remaining_duration,
                         synchronization_padding_s=continuation.padding,
                         trajectory_reused=reused, boundary_braking=continuation.braking,
                         solver_attempts=solver_attempts, boundary_guard=continuation.guard,
                         _continuation=continuation,
                         _sample_time=sample_time)

    def commit(self, step):
        self.position = step.position.copy()
        self.velocity = step.velocity.copy()
        self.acceleration = step.acceleration.copy()
        self._continuation, self._sample_time = step._continuation, step._sample_time
        if step.boundary_braking and step._sample_time >= step._continuation.trajectory.duration:
            self._continuation = None  # Re-evaluate the requested target after coming to rest.
        self._cached_state = tuple(q.copy() for q in (self.position,self.velocity,self.acceleration))
