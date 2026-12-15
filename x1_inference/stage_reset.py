"""Safe reverse-trajectory replay and stage reset back to the end of grasp_soda_and_cup (start of pour_soda_water).

Pure stdlib + numpy module (compatible with both x1_inference/.venv and piper_x1_teleop/.venv).
Never opens hardware or sends robot commands.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .core import models, validate_measured_joints
from .initial_pose import (
    ACCEL_RAD_S2,
    J3_RECOVERY_MAX_EXCESS_RAD,
    JERK_RAD_S3,
    MAX_DURATION_S,
    MIN_DURATION_S,
    SIDES,
    SPEED_RAD_S,
    TOLERANCE_RAD,
    fixed_motion_limits,
)

# Representative observed grasp_soda_and_cup -> pour_soda_water settled medoid from 40 real soda-water demos.
DEFAULT_POUR_START_POSE = dict(
    source='soda_water_demo_medoid_40ep',
    source_rollout='soda_water_medoid_both_grasped',
    stage='pour_soda_water',
    joints=dict(
        left=[-0.009012, 1.728964, -0.784812, -0.947394, 0.084878, -0.060464],
        right=[0.236038, 1.533384, -0.811273, -0.770771, 0.292020, -0.066186],
    ),
)

DEFAULT_LOOP_TOL_RAD = 0.20
DEFAULT_MIN_STEP_RAD = 0.04
DEFAULT_MATCH_TOL_RAD = 0.20
DEFAULT_RIGHT_GRIPPER_OPEN_RATIO = 0.90
WAYPOINT_START_TOLERANCE_RAD = 0.08
SAMPLE_GRID_NS = 100_000_000  # 10 Hz uniform extraction grid
SMOOTH_TABLE_DT_S = 0.005     # 200 Hz internal convolution grid


def validate_waypoints(waypoints, arm_models=None):
    """Validate a sequence of dual-arm joint dictionaries against URDF limits."""
    if not isinstance(waypoints, (list, tuple)) or len(waypoints) < 2:
        raise ValueError('回放路径至少需要起点和终点两个有效姿态')
    arm_models = arm_models or models()
    validated = []
    for index, point in enumerate(waypoints):
        if not isinstance(point, dict) or set(point.keys()) != set(SIDES):
            raise ValueError(f'路径第 {index} 个点必须包含左右臂各六轴')
        validated.append({side: arm_models[side].validate(point[side]).copy() for side in SIDES})
    return validated


def _boxcar_valid(array, width):
    prefix = np.cumsum(np.vstack([np.zeros((1, array.shape[1]), dtype=float), array]), axis=0)
    return (prefix[width:] - prefix[:-width]) / float(width)


class ReverseWaypointPlan:
    """C^2-smooth multi-waypoint dual-arm joint plan with strict convex-hull and derivative bounds.

    Constructed by convolving the speed-parameterized piecewise-linear path with two boxcar kernels:
      - Exact start and target endpoints with zero start/end velocity and acceleration.
      - Every point lies inside the convex hull of the validated waypoints (cannot overshoot joint limits).
      - Per-axis velocity <= speed, acceleration <= accel, jerk <= JERK_RAD_S3 everywhere (even at corners).
    """

    def __init__(self, waypoints, config, *, arm_models=None):
        arm_models = arm_models or models()
        if not isinstance(waypoints, (list, tuple)) or len(waypoints) < 2:
            raise ValueError('回放路径至少需要起点和终点')
        start_point = waypoints[0]
        if not isinstance(start_point, dict) or set(start_point.keys()) != set(SIDES):
            raise ValueError('路径起点必须包含左右臂各六轴')
        self.start = {s: validate_measured_joints(start_point[s], arm_models[s], s).copy() for s in SIDES}
        rest = validate_waypoints(waypoints[1:] if len(waypoints) > 2 else [waypoints[0], waypoints[-1]], arm_models)
        if len(waypoints) == 2:
            cleaned = [self.start, rest[-1]]
        else:
            cleaned = [self.start] + rest
        self.target = {s: cleaned[-1][s].copy() for s in SIDES}
        self.speed, self.accel = fixed_motion_limits(config)

        raw_points = np.array([np.concatenate([p['left'], p['right']]) for p in cleaned], dtype=float)
        pts = [raw_points[0]]
        for p in raw_points[1:]:
            if float(np.max(np.abs(p - pts[-1]))) > 1e-6:
                pts.append(p)
        pts = np.asarray(pts, dtype=float)
        self.waypoint_count = len(pts)

        if len(pts) == 1:
            self.duration = MIN_DURATION_S
            self._times = np.array([0.0, self.duration], dtype=float)
            self._table = np.vstack([pts[0], pts[0]])
            return

        speed12 = np.concatenate([self.speed, self.speed])
        accel12 = np.concatenate([self.accel, self.accel])
        seg_durations = np.max(np.abs(np.diff(pts, axis=0)) / speed12[None, :], axis=1)
        cum_t = np.concatenate([[0.0], np.cumsum(seg_durations)])
        s_total = float(cum_t[-1])

        n_base = max(2, int(math.ceil(s_total / SMOOTH_TABLE_DT_S)) + 1)
        t_base = np.linspace(0.0, s_total, n_base)
        dt_eff = s_total / (n_base - 1)
        base = np.column_stack([np.interp(t_base, cum_t, pts[:, col]) for col in range(12)])

        # Boxcar 1 bounds |q''| <= 2 * v_i / tau1 <= a_i; Boxcar 2 bounds |q'''| <= 2 * a_i / tau2 <= jerk.
        tau1 = float(np.max(2.0 * speed12 / accel12))
        tau2 = float(np.max(2.0 * accel12 / JERK_RAD_S3))
        k1 = max(2, int(math.ceil(tau1 / dt_eff)) + 1)
        k2 = max(2, int(math.ceil(tau2 / dt_eff)) + 1)
        pad = (k1 - 1) + (k2 - 1)
        padded = np.vstack([
            np.repeat(pts[:1], pad, axis=0),
            base,
            np.repeat(pts[-1:], pad, axis=0),
        ])
        smoothed = _boxcar_valid(_boxcar_valid(padded, k1), k2)
        low = np.min(pts, axis=0)
        high = np.max(pts, axis=0)
        smoothed = np.clip(smoothed, low, high)
        smoothed[0] = pts[0]
        smoothed[-1] = pts[-1]

        raw_duration = float((len(smoothed) - 1) * dt_eff)
        scale = max(1.0, MIN_DURATION_S / raw_duration) if raw_duration > 0 else 1.0
        self.duration = raw_duration * scale
        self._times = np.linspace(0.0, self.duration, len(smoothed))
        self._table = smoothed

    def at(self, elapsed):
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('轨迹时间无效')
        if elapsed <= 0.0:
            row = self._table[0]
        elif elapsed >= self.duration:
            row = self._table[-1]
        else:
            pos = (elapsed / self.duration) * (len(self._table) - 1)
            idx = int(math.floor(pos))
            frac = pos - idx
            if idx >= len(self._table) - 1:
                row = self._table[-1]
            else:
                row = (1.0 - frac) * self._table[idx] + frac * self._table[idx + 1]
        return {'left': row[:6].copy(), 'right': row[6:12].copy()}

    def summary(self):
        return dict(
            duration_s=self.duration,
            waypoint_count=self.waypoint_count,
            start={s: q.tolist() for s, q in self.start.items()},
            target={s: q.tolist() for s, q in self.target.items()},
            max_speed_rad_s=self.speed.tolist(),
            max_accel_rad_s2=self.accel.tolist(),
            max_jerk_rad_s3=JERK_RAD_S3,
            gripper_commands=False,
            lift_commands=False,
            collision_planned=False,
            trajectory_type='reverse_waypoints',
        )


def _clamp_tiny_j3_for_waypoint(joints, model, side):
    arr = np.asarray(joints, dtype=float)
    if arr.shape != (6,) or not np.isfinite(arr).all():
        return None
    if side == 'left' and model.limits[2, 1] == 0.0 and 0.0 < arr[2] <= J3_RECOVERY_MAX_EXCESS_RAD:
        arr = arr.copy()
        arr[2] = 0.0
    try:
        return model.validate(arr).copy()
    except ValueError:
        return None


def _is_recording_active(rollout_dir: Path) -> bool:
    lock = rollout_dir / '.recording.lock'
    if not lock.exists():
        return False
    try:
        import fcntl
        with lock.open('r') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            else:
                fcntl.flock(f, fcntl.LOCK_UN)
                return False
    except OSError:
        return False


def extract_pour_trajectory(rollout_dir, arm_models=None):
    """Extract uniform 10 Hz dual-arm trajectory from the start of `pour_soda_water` to the end of a rollout.

    Supports both:
      1. Rollouts that transitioned into `pour_soda_water` via `stage_transition` or `stage_override` in `events.jsonl`.
      2. Rollouts that began directly at `pour_soda_water` (`rollout.json['initial_stage'] == 'pour_soda_water'`).

    Returns None if the rollout has no `pour_soda_water` stage or lacks valid paired dual-arm samples.
    """
    rollout_dir = Path(rollout_dir)
    samples_path = rollout_dir / 'samples.jsonl'
    events_path = rollout_dir / 'events.jsonl'
    meta_path = rollout_dir / 'rollout.json'
    if not samples_path.is_file():
        return None

    pour_ns = None
    origin = None
    if events_path.is_file():
        with events_path.open('rb') as f:
            for line in f:
                if b'"stage_transition"' not in line and b'"stage_override"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get('kind') in ('stage_transition', 'stage_override') and event.get('to_stage') == 'pour_soda_water':
                    pour_ns = event.get('time_ns')
                    origin = event.get('kind')
                    break

    if pour_ns is None and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            meta = {}
        if meta.get('initial_stage') == 'pour_soda_water':
            origin = 'initial_stage'

    if origin is None:
        return None

    arm_models = arm_models or models()
    cutoff_ns = (pour_ns - 50_000_000) if pour_ns is not None else None
    left_t, left_q, right_t, right_q = [], [], [], []
    with samples_path.open('rb') as f:
        for line in f:
            if b'"arm_state/left"' in line:
                side = 'left'
            elif b'"arm_state/right"' in line:
                side = 'right'
            else:
                continue
            try:
                sample = json.loads(line).get('sample') or {}
            except json.JSONDecodeError:
                continue
            ts = sample.get('aligned_timestamp_ns') or sample.get('local_receive_ns') or sample.get('source_timestamp_ns')
            pos = sample.get('position')
            if ts is None or pos is None:
                continue
            if cutoff_ns is not None and ts < cutoff_ns:
                continue
            q = _clamp_tiny_j3_for_waypoint(pos, arm_models[side], side)
            if q is None:
                continue
            if side == 'left':
                left_t.append(int(ts))
                left_q.append(q)
            else:
                right_t.append(int(ts))
                right_q.append(q)

    if not left_t or not right_t:
        return None

    left_t_arr = np.asarray(left_t, dtype=np.int64)
    left_q_arr = np.asarray(left_q, dtype=float)
    right_t_arr = np.asarray(right_t, dtype=np.int64)
    right_q_arr = np.asarray(right_q, dtype=float)

    t_start = max(int(left_t_arr[0]), int(right_t_arr[0]))
    if pour_ns is not None:
        t_start = max(t_start, int(pour_ns))
    t_end = min(int(left_t_arr[-1]), int(right_t_arr[-1]))
    if t_end < t_start:
        return None

    grid = np.arange(t_start, t_end, SAMPLE_GRID_NS, dtype=np.int64)
    if len(grid) == 0 or grid[-1] != t_end:
        grid = np.append(grid, t_end)
    if grid[0] != t_start:
        grid = np.insert(grid, 0, t_start)

    li = np.clip(np.searchsorted(left_t_arr, grid), 0, len(left_t_arr) - 1)
    ri = np.clip(np.searchsorted(right_t_arr, grid), 0, len(right_t_arr) - 1)
    trajectory = np.hstack([left_q_arr[li], right_q_arr[ri]])
    return dict(
        rollout_dir=str(rollout_dir),
        rollout_name=rollout_dir.name,
        origin=origin,
        trajectory=trajectory,
        pour_start={'left': trajectory[0, :6].copy(), 'right': trajectory[0, 6:12].copy()},
        duration_recorded_s=float((t_end - t_start) / 1e9),
    )


def simplify_reverse_waypoints(points, *, loop_tol=DEFAULT_LOOP_TOL_RAD, min_step=DEFAULT_MIN_STEP_RAD):
    """Remove redundant 12-D loops and micro-jitter while keeping endpoints."""
    pts = np.asarray(points, dtype=float)
    if len(pts) <= 2:
        return pts.copy()

    # 1. Synchronized 12-D loop elimination: if an earlier pose along the reverse path is within `loop_tol`,
    #    skip the intervening oscillation loop directly while preserving two-arm coordination.
    shortcut = [pts[0]]
    index = 0
    total = len(pts)
    while index < total - 1:
        dists = np.max(np.abs(pts[index + 1:] - pts[index]), axis=1)
        matches = np.where(dists <= loop_tol)[0]
        if len(matches) > 0:
            farthest = index + 1 + int(matches[-1])
            if farthest > index + 1:
                index = farthest
                shortcut.append(pts[index])
                continue
        index += 1
        shortcut.append(pts[index])
    if not np.allclose(shortcut[-1], pts[-1], atol=1e-9, rtol=0):
        shortcut.append(pts[-1])

    # 2. Sparsify tiny micro-steps (preserving exact start and end).
    cleaned = [shortcut[0]]
    for point in shortcut[1:-1]:
        if float(np.max(np.abs(point - cleaned[-1]))) >= min_step:
            cleaned.append(point)
    cleaned.append(shortcut[-1])
    return np.asarray(cleaned, dtype=float)


def find_pour_rollout(rollout_path=None, rollout_root=None, *, arm_models=None, max_scan=8):
    """Locate the most recent completed rollout containing a `pour_soda_water` stage."""
    candidates = []
    if rollout_path:
        path = Path(rollout_path)
        if path.is_dir():
            candidates.append(path)
    if rollout_root:
        root = Path(rollout_root)
        if root.is_dir():
            seen = {p.resolve() for p in candidates}
            dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True)
            for path in dirs[:max_scan]:
                resolved = path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    candidates.append(path)

    for candidate in candidates:
        if _is_recording_active(candidate):
            continue
        extracted = extract_pour_trajectory(candidate, arm_models=arm_models)
        if extracted is not None:
            return extracted
    return None


def _points_to_waypoints(points):
    return [{'left': row[:6].tolist(), 'right': row[6:12].tolist()} for row in points]


def build_pour_return_plan(
    current_joints,
    config,
    *,
    rollout_path=None,
    rollout_root=None,
    arm_models=None,
    loop_tol=DEFAULT_LOOP_TOL_RAD,
    min_step=DEFAULT_MIN_STEP_RAD,
    match_tol=DEFAULT_MATCH_TOL_RAD,
):
    """Plan a safe return to the end of `grasp_soda_and_cup` (`pour_soda_water` start).

    Prefers loop-shortcutted reverse trajectory replay along the latest recorded rollout when the robot
    is within `match_tol` of that rollout's post-`pour_soda_water` trajectory; falls back cleanly to smooth
    direct joint interpolation when no matching trajectory is nearby.
    """
    arm_models = arm_models or models()
    current = {}
    for side in SIDES:
        q = _clamp_tiny_j3_for_waypoint(current_joints[side], arm_models[side], side)
        if q is None:
            validate_measured_joints(current_joints[side], arm_models[side], side)
        current[side] = q
    cur12 = np.concatenate([current['left'], current['right']])

    extracted = find_pour_rollout(rollout_path, rollout_root, arm_models=arm_models)
    if extracted is not None:
        target = extracted['pour_start']
        target_source = extracted['rollout_name']
    else:
        target = {s: arm_models[s].validate(DEFAULT_POUR_START_POSE['joints'][s]).copy() for s in SIDES}
        target_source = DEFAULT_POUR_START_POSE['source_rollout'] + '（默认代表姿态）'

    target_error = max(float(np.max(np.abs(current[s] - target[s]))) for s in SIDES)
    if target_error <= TOLERANCE_RAD:
        return dict(
            mode='already_at_target',
            already_at_target=True,
            reason=f'双臂已在双臂抓取结束姿态附近（最大误差 {target_error:.4f} rad <= {TOLERANCE_RAD:.3f} rad）',
            source_rollout=target_source,
            waypoints=[{s: current[s].tolist() for s in SIDES}, {s: target[s].tolist() for s in SIDES}],
            target={s: target[s].tolist() for s in SIDES},
            duration_s=0.0,
            waypoint_count=1,
            match_error_rad=target_error,
        )

    fallback_reason = '未找到含倒水阶段的近期 Rollout，使用代表性双臂抓取结束姿态进行平滑关节插值'
    match_error = None
    if extracted is not None:
        traj = extracted['trajectory']
        dists = np.max(np.abs(traj - cur12[None, :]), axis=1)
        match_error = float(np.min(dists))
        if match_error <= match_tol:
            idx = int(np.where(dists <= match_tol)[0][0])
            rev = np.vstack([cur12[None, :], traj[idx::-1]])
            simplified = simplify_reverse_waypoints(rev, loop_tol=loop_tol, min_step=min_step)
            waypoints = _points_to_waypoints(simplified)
            plan = ReverseWaypointPlan(waypoints, config, arm_models=arm_models)
            if plan.duration <= MAX_DURATION_S - 10.0:
                mode = 'reverse_replay' if len(waypoints) > 2 else 'direct_quintic'
                reason = (
                    f'沿最近轨迹 {extracted["rollout_name"]} 原路反向回放'
                    if mode == 'reverse_replay'
                    else f'当前位置已靠近 {extracted["rollout_name"]} 倒水起点，平滑直达'
                )
                return dict(
                    mode=mode,
                    already_at_target=False,
                    reason=reason,
                    source_rollout=extracted['rollout_name'],
                    waypoints=waypoints,
                    target={s: target[s].tolist() for s in SIDES},
                    duration_s=plan.duration,
                    waypoint_count=len(waypoints),
                    match_error_rad=float(dists[idx]),
                )
            fallback_reason = (
                f'最近轨迹原路回放预计 {plan.duration:.1f} s 超过安全上限，改为平滑关节插值直达倒水起点姿态'
            )
        else:
            fallback_reason = (
                f'当前双臂距最近轨迹 {extracted["rollout_name"]} 最小偏差 {match_error:.2f} rad'
                f'（超过 {match_tol:.2f} rad），改为平滑关节插值回到该次倒水起点姿态'
            )

    direct_waypoints = [
        {s: current[s].tolist() for s in SIDES},
        {s: target[s].tolist() for s in SIDES},
    ]
    direct_plan = ReverseWaypointPlan(direct_waypoints, config, arm_models=arm_models)
    return dict(
        mode='direct_quintic',
        already_at_target=False,
        reason=fallback_reason,
        source_rollout=target_source,
        waypoints=direct_waypoints,
        target={s: target[s].tolist() for s in SIDES},
        duration_s=direct_plan.duration,
        waypoint_count=2,
        match_error_rad=match_error,
    )
