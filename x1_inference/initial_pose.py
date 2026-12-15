"""Move arm joints to an observed training start pose; no lift/gripper commands."""
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np

from .core import models, validate_measured_joints
from .motion import MotionProcess

POSES = Path(__file__).with_name('initial_poses.json')
SIDES = ('left', 'right')
SPEED_RAD_S = .3
ACCEL_RAD_S2 = .6
JERK_RAD_S3 = 1.8
MIN_DURATION_S = 2.
TOLERANCE_RAD = .02
# X1 wrist pitch (J4) carries gripper + wrist camera under PD control with ~0.044 rad steady gravity sag on both arms.
J4_TOLERANCE_RAD = .06
INITIAL_GRIPPER_CLOSE_RATIO = 0.0
FINAL_SETTLE_TIMEOUT_S = 3.


def joint_tolerances(base_tol=TOLERANCE_RAD):
    tol = float(base_tol)
    return np.array([tol, tol, tol, max(tol, J4_TOLERANCE_RAD), tol, tol], dtype=float)
RATE_HZ = 30.
MAX_DURATION_S = 90.
J3_RECOVERY_MAX_EXCESS_RAD = .001
J3_RECOVERY_INSET_RAD = .003


def load_profiles(path=POSES):
    data = json.loads(Path(path).read_text())
    if data.get('schema') != 'x1_training_initial_poses_v1' or data.get('units') != 'rad':
        raise ValueError('训练初始姿态格式或单位不匹配')
    for profile in data['profiles'].values():
        validate_profile(profile)
    return data['profiles']


def validate_profile(profile):
    if set(profile['joints']) != set(SIDES):
        raise ValueError('初始姿态必须包含左右臂各六轴')
    arm_models = models()
    return {side: arm_models[side].validate(profile['joints'][side]).copy() for side in SIDES}


def profile_for_task(prompt):
    for name, profile in load_profiles().items():
        if profile['prompt'].strip() == prompt.strip():
            return name, deepcopy(profile)
    raise ValueError('该任务没有对应的训练初始姿态，请选择已训练的双臂倒苏打水任务')


def fixed_motion_limits(config):
    speed = np.minimum(np.asarray(config['max_speed_rad_s'], dtype=float), SPEED_RAD_S)
    accel = np.minimum(np.asarray(config['max_accel_rad_s2'], dtype=float), ACCEL_RAD_S2)
    for value in (speed, accel):
        if value.shape != (6,) or not np.isfinite(value).all() or np.any(value <= 0):
            raise ValueError('初始姿态速度/加速度约束无效')
    return speed, accel


class FixedJointPlan:
    """Convex quintic joint interpolation with analytic derivative limits.

    Both endpoints are measured/validated arm positions. The convex path cannot
    overshoot a joint limit. It is a joint-space path, not collision planning.
    """
    def __init__(self, start, target, config):
        arm_models = models()
        self.start = {s: validate_measured_joints(start[s], arm_models[s], s).copy() for s in SIDES}
        self.target = {s: arm_models[s].validate(target[s]).copy() for s in SIDES}
        self.delta = {s: self.target[s] - self.start[s] for s in SIDES}
        self.speed, self.accel = fixed_motion_limits(config)
        largest = np.max(np.abs(np.array(list(self.delta.values()))), axis=0)
        # max(s')=15/8; max(abs(s''))=10/sqrt(3); max(abs(s'''))=60.
        self.duration = max(MIN_DURATION_S, float(np.max(1.875 * largest / self.speed)),
            float(np.max(np.sqrt((10 / math.sqrt(3)) * largest / self.accel))),
            float(np.max(np.cbrt(60 * largest / JERK_RAD_S3))))

    def at(self, elapsed):
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('轨迹时间无效')
        u = min(1., elapsed / self.duration)
        blend = float(np.clip(u*u*u*(10 + u*(-15 + 6*u)), 0., 1.))
        return {s: self.start[s] + self.delta[s] * blend for s in SIDES}

    def summary(self):
        return dict(duration_s=self.duration, start={s:q.tolist() for s,q in self.start.items()},
            target={s:q.tolist() for s,q in self.target.items()}, max_speed_rad_s=self.speed.tolist(),
            max_accel_rad_s2=self.accel.tolist(), max_jerk_rad_s3=JERK_RAD_S3,
            gripper_commands=False, lift_commands=False, collision_planned=False)


class InitialPoseProcess(MotionProcess):
    worker_module = 'x1_inference.initial_pose_worker'

    def move(self, profile, cancelled, *, allow_j3_recovery=False, close_grippers=False,
             gripper_target_ratio=INITIAL_GRIPPER_CLOSE_RATIO):
        validate_profile(profile)
        self._write(dict(command='initial_pose', profile=profile, sent_mono=time.monotonic(),
                         allow_j3_recovery=allow_j3_recovery, close_grippers=bool(close_grippers),
                         gripper_target_ratio=float(gripper_target_ratio)))
        return self._read(MAX_DURATION_S + 5, cancelled)

    def replay_waypoints(self, waypoints, cancelled, *, allow_j3_recovery=False, metadata=None):
        from .stage_reset import validate_waypoints
        validate_waypoints(waypoints)
        self._write(dict(command='replay_waypoints', waypoints=waypoints, sent_mono=time.monotonic(),
                         allow_j3_recovery=allow_j3_recovery, metadata=metadata or {}))
        return self._read(MAX_DURATION_S + 5, cancelled)

    def open_right_gripper(self, cancelled, *, target_ratio=0.90):
        target_ratio = float(target_ratio)
        if not math.isfinite(target_ratio) or not 0.5 <= target_ratio <= 1.0:
            raise ValueError('右夹爪张开目标必须在 0.50–1.00 之间')
        self._write(dict(command='open_right_gripper', target_ratio=target_ratio, sent_mono=time.monotonic()))
        return self._read(25, cancelled)


def readonly_check(profile, collection_config):
    from .core import ObservationSource, base_robot_config
    from piper_x1_teleop.teleop.ros_feedback import ROSFeedback
    source = ObservationSource(collection_config)
    config = base_robot_config(source)
    feedback = ROSFeedback(config['feedback_ssh_host'], sides=SIDES, max_age_s=config['feedback_timeout_s'])
    try:
        readings = {s: feedback.read(s) for s in SIDES}
        start = {s: readings[s].joints for s in SIDES}
        plan = FixedJointPlan(start, validate_profile(profile), config)
        return dict(readonly=True, profile=profile, plan=plan.summary(),
                    feedback_stamps={s: readings[s].source_timestamp_ns for s in SIDES})
    finally:
        feedback.close()


def main():
    import argparse
    import signal
    import threading
    from .core import defaults, ObservationSource, base_robot_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, choices=('one_arm', 'both_arms'))
    parser.add_argument('--check', action='store_true', help='只读检查当前关节与固定目标（默认）')
    parser.add_argument('--execute', action='store_true', help='显式执行双臂关节移动')
    parser.add_argument('--collection-config', default=defaults()['collection_config'])
    args = parser.parse_args()
    if args.check and args.execute:
        parser.error('--check 和 --execute 不能同时使用')
    profile = load_profiles()[args.profile]
    if not args.execute:
        print(json.dumps(readonly_check(profile, args.collection_config), ensure_ascii=False, indent=2))
        return
    source = ObservationSource(args.collection_config)
    config = base_robot_config(source)
    cancelled = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: cancelled.set())
    signal.signal(signal.SIGTERM, lambda *_: cancelled.set())
    motion = InitialPoseProcess()
    motion.on_event = lambda event: print(json.dumps(event, ensure_ascii=False), flush=True)
    try:
        motion.start(config, SIDES, dict(task_deadline_mono=time.monotonic()+MAX_DURATION_S), cancelled)
        print(json.dumps(motion.move(profile, cancelled), ensure_ascii=False), flush=True)
    finally:
        motion.close()


if __name__ == '__main__':
    main()
