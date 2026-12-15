"""Isolated fixed training-start, stage-reset replay, and right-gripper release with shared SDK lock."""
import math
import queue
import threading
import time

import numpy as np

from .core import models, validate_measured_joints
from .initial_pose import (FINAL_SETTLE_TIMEOUT_S, FixedJointPlan, INITIAL_GRIPPER_CLOSE_RATIO,
                           J3_RECOVERY_INSET_RAD, J3_RECOVERY_MAX_EXCESS_RAD,
                           MAX_DURATION_S, RATE_HZ, SIDES, TOLERANCE_RAD, fixed_motion_limits,
                           joint_tolerances, validate_profile)
from .motion_worker import InputLease, SettledFeedback, main
from .stage_reset import (DEFAULT_RIGHT_GRIPPER_OPEN_RATIO, ReverseWaypointPlan, WAYPOINT_START_TOLERANCE_RAD,
                          validate_waypoints)
from piper_x1_teleop.teleop.robot import X1Robot


J3_INDEX = 2
RECOVERY_PERIOD_S = .075
RECOVERY_TIMEOUT_S = 3.
RECOVERY_TRACKING_RAD = .001
RECOVERY_STEPS = 4
RECOVERY_INCREMENT_RAD = J3_RECOVERY_INSET_RAD / RECOVERY_STEPS
J3_MAX_LEAD_RAD = .0015
# Loaded stage-reset replay (left hand carrying the metal module):
# normal wrist gravity sag on left_J4 reaches 0.03-0.10 rad in live rollouts,
# so match live inference tracking limit (0.12 rad) and loaded settle tolerance (0.06 rad).
REPLAY_MAX_TRACKING_RAD = .14
REPLAY_SETTLE_TOLERANCE_RAD = .06


def left_j3_near_zero(joints, model):
    return (joints.shape == (6,) and model.limits[J3_INDEX, 1] == 0.
            and 0. < joints[J3_INDEX] <= J3_RECOVERY_MAX_EXCESS_RAD)


def recover_left_j3(robot, initial, read_feedback, stopped, check, emit, model, deadline, period):
    """Advance only legal position setpoints toward the interior after fresh feedback."""
    anchor = initial['left'].joints.copy()
    target = anchor.copy()
    target[J3_INDEX] = -J3_RECOVERY_INSET_RAD
    model.validate(target)
    emit(dict(event='initial_pose_j3_recovery_started', measured_rad=float(anchor[J3_INDEX]),
              target_rad=float(target[J3_INDEX]), max_excess_rad=J3_RECOVERY_MAX_EXCESS_RAD,
              minimum_command_interval_s=period, increment_rad=RECOVERY_INCREMENT_RAD,
              max_target_lead_rad=J3_MAX_LEAD_RAD))

    # Start toward the first interior setpoint. A goal at exactly zero can be
    # ACKed without moving the encoder off a slightly positive reading.
    goals = iter(np.linspace(-RECOVERY_INCREMENT_RAD, target[J3_INDEX], RECOVERY_STEPS))
    goal = next(goals)
    commands = 0
    last_sent = None
    j3 = float(anchor[J3_INDEX])
    stamps = {s: initial[s].source_timestamp_ns for s in SIDES}
    observed_stamps = stamps
    settled = SettledFeedback()
    next_send = time.monotonic()
    until = min(deadline, next_send + RECOVERY_TIMEOUT_S)
    while time.monotonic() < until:
        readings = read_feedback(allow_left_j3_boundary=True)
        latest_stamps = {s: readings[s].source_timestamp_ns for s in SIDES}
        if any(latest_stamps[s] is None or latest_stamps[s] < observed_stamps[s] for s in SIDES):
            raise ValueError('左臂 J3 回退期间反馈时间戳无效或回退')
        observed_stamps = latest_stamps
        measured = readings['left'].joints
        j3 = float(measured[J3_INDEX])
        left_drift = np.abs(measured - anchor)
        left_drift[J3_INDEX] = 0.
        right_drift = np.abs(readings['right'].joints - initial['right'].joints)
        for arm, drift, limit in (('左臂', left_drift, RECOVERY_TRACKING_RAD),
                                  ('右臂', right_drift, J3_RECOVERY_INSET_RAD)):
            axis = int(np.argmax(drift))
            if drift[axis] > limit:
                emit(dict(event='initial_pose_j3_recovery_drift', side='left' if arm == '左臂' else 'right',
                          joint=f'J{axis+1}', drift_rad=float(drift[axis]), limit_rad=limit,
                          start={s: initial[s].joints.tolist() for s in SIDES},
                          measured={s: readings[s].joints.tolist() for s in SIDES},
                          source_stamps_ns=latest_stamps, commands=commands,
                          last_left_target=command.tolist() if commands else None))
                raise RuntimeError(f'左臂 J3 回退期间其他关节位置变化过大（{arm} J{axis+1}，'
                                   f'{drift[axis]:.6f} > {limit:.6f} rad）')
        if j3 < -J3_RECOVERY_INSET_RAD - RECOVERY_TRACKING_RAD:
            raise RuntimeError('左臂 J3 实测位置超出微量回退范围')

        if all(latest_stamps[s] > stamps[s] for s in SIDES):
            stamps = latest_stamps
            if goal is None:
                if abs(j3 - target[J3_INDEX]) <= RECOVERY_TRACKING_RAD:
                    validate_measured_joints(measured, model, 'left')
                    if settled.observe(readings) and time.monotonic() < until:
                        check()
                        emit(dict(event='initial_pose_j3_recovered', measured_rad=j3, commands=commands))
                        return readings, commands
                else:
                    settled = SettledFeedback()
            elif time.monotonic() >= next_send:
                # The encoder can lag at any waypoint. Advance toward it only
                # as far as this reading allows, without replaying an ACKed target.
                candidate = max(goal, j3 - J3_MAX_LEAD_RAD)
                if last_sent is not None:
                    candidate = max(candidate, last_sent - RECOVERY_INCREMENT_RAD)
                if j3 - candidate > J3_MAX_LEAD_RAD:
                    candidate = np.nextafter(candidate, j3)
                if j3 <= goal:
                    goal = next(goals, None)
                elif candidate < j3 and (last_sent is None or candidate < last_sent):
                    check()
                    if time.monotonic() >= until:
                        break
                    command = anchor.copy()
                    command[J3_INDEX] = candidate
                    model.validate(command)
                    robot.send_joints('left', command)
                    last_sent = candidate
                    commands += 1
                    emit(dict(event='initial_pose_j3_recovery_ack', side='left', joint='J3',
                              measured_rad=j3, target_rad=float(candidate), ack_ns=time.time_ns(),
                              ack_monotonic_ns=time.monotonic_ns()))
                    if candidate == goal:
                        goal = next(goals, None)
                    next_send = time.monotonic() + period
        stopped.wait(.01)
    pending = '等待实测稳定' if goal is None else f'下一目标 {goal:+.6f} rad'
    raise RuntimeError(f'左臂 J3 回退超时（末次实测 {j3:+.6f} rad，{pending}，'
                       f'已确认 {commands} 步）')


def _execute_plan(robot, target, make_plan, plan_meta, config, stopped, lease, emit, deadline, *,
                  allow_j3_recovery=False, expected_start=None, tracking_limit_rad=None, settle_tolerance_rad=None):
    speed, accel = fixed_motion_limits(config)
    arm_models = models()
    previous = None
    max_tracking = min(.08 if tracking_limit_rad is None else float(tracking_limit_rad),
                       float(config['max_tracking_error_rad']))
    settle_tol = joint_tolerances(TOLERANCE_RAD) if settle_tolerance_rad is None else np.full(6, float(settle_tolerance_rad))

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError('初始姿态移动超时，停止发送')
        if stopped.is_set():
            raise RuntimeError('已中断初始姿态移动')
        if time.monotonic() - lease.last_seen > .5:
            raise TimeoutError('初始姿态控制保活超过 500 ms 未更新')

    def feedback(*, allow_left_j3_boundary=False):
        check()
        readings = {s: robot.read_joints(s) for s in SIDES}
        check()
        for side, item in readings.items():
            joints = item.joints
            if allow_left_j3_boundary and side == 'left' and left_j3_near_zero(joints, arm_models[side]):
                # Validate the other five axes. Keep the raw J3 value for
                # feedback checks and require strict validation before planning.
                joints = joints.copy()
                joints[J3_INDEX] = 0.
            validate_measured_joints(joints, arm_models[side], side)
            if previous is not None:
                diff = np.abs(item.joints - previous[side])
                axis = int(np.argmax(diff))
                err = float(diff[axis])
                if err > max_tracking:
                    raise RuntimeError(f'{side} J{axis+1} 初始姿态移动跟踪误差过大（{err:.4f} > {max_tracking:.4f} rad）')
        return readings

    def stable_feedback(*, allow_left_j3_boundary=False):
        settled = SettledFeedback()
        until = min(deadline, time.monotonic()+3)
        while time.monotonic() < until:
            readings = feedback(allow_left_j3_boundary=allow_left_j3_boundary)
            if settled.observe(readings):
                return readings
            stopped.wait(.02)
        raise RuntimeError('关节反馈未稳定，未开始固定姿态移动')

    def check_start_anchor(readings):
        if expected_start is None:
            return
        drift = max(float(np.max(np.abs(readings[s].joints - expected_start[s]))) for s in SIDES)
        if drift > WAYPOINT_START_TOLERANCE_RAD:
            raise RuntimeError(f'双臂已偏离预览起点 {drift:.3f} rad（上限 {WAYPOINT_START_TOLERANCE_RAD:.2f} rad），'
                               '请重新确认姿态后再执行')

    initial = stable_feedback(allow_left_j3_boundary=allow_j3_recovery)
    recover_j3 = allow_j3_recovery and left_j3_near_zero(initial['left'].joints, arm_models['left'])
    if not recover_j3 and all(np.all(np.abs(initial[s].joints - target[s]) <= settle_tol) for s in SIDES):
        return dict(initial_pose_complete=True, already_at_target=True,
                    measured={s:initial[s].joints.tolist() for s in SIDES}, commands=0)
    check_start_anchor(initial)
    check()
    robot.activate(should_continue=lambda: not stopped.is_set() and time.monotonic()<deadline and
                   time.monotonic()-lease.last_seen <= .5)
    check()
    # Mode activation may take seconds. Always replan from fresh, settled feedback.
    initial = stable_feedback(allow_left_j3_boundary=recover_j3)
    recovery_commands = 0
    if recover_j3 and left_j3_near_zero(initial['left'].joints, arm_models['left']):
        period = max(RECOVERY_PERIOD_S, J3_MAX_LEAD_RAD / speed[J3_INDEX],
                     float(np.sqrt(J3_MAX_LEAD_RAD / accel[J3_INDEX])))
        initial, recovery_commands = recover_left_j3(
            robot, initial, feedback, stopped, check, emit, arm_models['left'], deadline, period)
    check_start_anchor(initial)
    plan = make_plan({s:initial[s].joints for s in SIDES})
    emit(dict(event='initial_pose_plan', **plan_meta, **plan.summary()))
    previous = {s:initial[s].joints.copy() for s in SIDES}
    elapsed, commands = 0., recovery_commands
    period = 1 / RATE_HZ
    settle = SettledFeedback()
    final_sent_at = None
    reported = time.monotonic()
    while True:
        tick = time.monotonic()
        readings = feedback()
        if final_sent_at is not None:
            errors = {s: np.abs(readings[s].joints - target[s]) for s in SIDES}
            excess = {s: errors[s] - settle_tol for s in SIDES}
            side = max(SIDES, key=lambda s: float(np.max(excess[s])))
            axis = int(np.argmax(excess[side]))
            error = float(errors[side][axis])
            axis_tol = float(settle_tol[axis])
            in_tolerance = all(bool(np.all(errors[s] <= settle_tol)) for s in SIDES)
            settle_age = time.monotonic() - final_sent_at
            if in_tolerance:
                if settle.observe(readings):
                    return dict(initial_pose_complete=True, commands=commands,
                                measured={s:readings[s].joints.tolist() for s in SIDES}, target=plan.summary()['target'])
            elif settle.previous is not None:
                settle = SettledFeedback()
            if settle_age >= FINAL_SETTLE_TIMEOUT_S:
                name = '左臂' if side == 'left' else '右臂'
                detail = (f'{name} J{axis+1} 误差 {error:.4f} rad，容差 {axis_tol:.3f} rad'
                          if not in_tolerance else '误差已进入容差，但双臂反馈尚未持续稳定')
                emit(dict(event='initial_pose_settle_timeout', side=side, joint=f'J{axis+1}',
                          measured={s:readings[s].joints.tolist() for s in SIDES}, target=plan.summary()['target'],
                          max_error_rad=error, tolerance_rad=axis_tol))
                raise TimeoutError(f'初始姿态未到位：{detail}，已停止发送')
            if tick - reported >= .5:
                emit(dict(event='initial_pose_settling', elapsed_s=settle_age, timeout_s=FINAL_SETTLE_TIMEOUT_S,
                          max_error_rad=max(float(np.max(errors[s])) for s in SIDES)))
                reported = tick
        candidate = plan.at(elapsed)
        for s in SIDES:
            arm_models[s].validate(candidate[s])
        # Each iteration advances only one bounded sample, after all prior ACKs.
        for side in SIDES:
            check()
            latest = robot.read_joints(side)
            check()
            validate_measured_joints(latest.joints, arm_models[side], side)
            diff = np.abs(latest.joints - previous[side])
            axis = int(np.argmax(diff))
            err = float(diff[axis])
            if err > max_tracking:
                raise RuntimeError(f'{side} J{axis+1} 发送前跟踪误差过大（{err:.4f} > {max_tracking:.4f} rad）')
            started = time.time_ns()
            robot.send_joints(side, candidate[side])
            emit(dict(event='initial_pose_joint_ack', side=side, target=candidate[side].tolist(),
                      rpc_started_ns=started, ack_ns=time.time_ns(), trajectory_time_s=elapsed))
            previous[side] = candidate[side].copy()
            commands += 1
        if elapsed >= plan.duration and final_sent_at is None:
            final_sent_at = time.monotonic()
        if final_sent_at is None and time.monotonic()-reported >= .5:
            emit(dict(event='initial_pose_progress', elapsed_s=elapsed, duration_s=plan.duration,
                      max_error_rad=max(float(np.max(np.abs(readings[s].joints - target[s]))) for s in SIDES)))
            reported = time.monotonic()
        # No catch-up jump following a delayed SDK call; slow calls extend wall time.
        stopped.wait(max(0, period-(time.monotonic()-tick)))
        elapsed = min(plan.duration, elapsed+period)


def execute_close_both_grippers(robot, grippers, target_ratio, stopped, lease, emit, deadline):
    """Smoothly close BOTH left and right grippers after reaching training initial pose."""
    target_ratio = float(target_ratio)
    if not math.isfinite(target_ratio) or not 0.0 <= target_ratio <= 0.5:
        raise ValueError('双夹爪关闭目标必须在 0.00–0.50 之间')

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError('双夹爪关闭超时，停止发送')
        if stopped.is_set():
            raise RuntimeError('已中断双夹爪关闭')
        if time.monotonic() - lease.last_seen > .5:
            raise TimeoutError('双夹爪控制保活超过 500 ms 未更新')

    check()
    measured = {}
    for side in SIDES:
        val = grippers[side].read_gripper()
        if val is None or not math.isfinite(val):
            raise RuntimeError(f'{side} 夹爪反馈不可用')
        measured[side] = float(val)
    if all(measured[s] <= target_ratio + 0.025 for s in SIDES):
        return dict(already_closed=True, measured=measured, target_ratio=target_ratio, commands=0)

    check()
    if not getattr(robot, 'active', False):
        robot.activate(should_continue=lambda: not stopped.is_set() and time.monotonic() < deadline and
                       time.monotonic() - lease.last_seen <= .5)
    for side in SIDES:
        grippers[side].active = True
    check()
    emit(dict(event='initial_pose_grippers_close_started', measured=dict(measured), target_ratio=target_ratio))

    commands = 0
    final_sent_at = None
    until = min(deadline, time.monotonic() + 8.0)
    while time.monotonic() < until:
        check()
        all_cmd_reached = True
        for side in SIDES:
            g = grippers[side]
            prev_cmd = (g.last_gripper_target / 1.53) if g.last_gripper_target is not None else measured[side]
            if prev_cmd > target_ratio + 0.005 or measured[side] > target_ratio + 0.025:
                sent = g.send_gripper_ratio(target_ratio)
                if sent:
                    commands += 1
                    cmd_ratio = float(g.last_gripper_target / 1.53) if g.last_gripper_target is not None else target_ratio
                    emit(dict(event='initial_pose_gripper_ack', side=side, target_ratio=cmd_ratio, commands=commands))
            val = g.read_gripper()
            if val is None or not math.isfinite(val):
                raise RuntimeError(f'{side} 夹爪反馈无效')
            measured[side] = float(val)
            last_cmd = (g.last_gripper_target / 1.53) if g.last_gripper_target is not None else measured[side]
            if last_cmd > target_ratio + 0.005:
                all_cmd_reached = False
        if all_cmd_reached:
            if final_sent_at is None:
                final_sent_at = time.monotonic()
            settle_elapsed = time.monotonic() - final_sent_at
            if all(measured[s] <= target_ratio + 0.025 for s in SIDES):
                return dict(already_closed=False, measured=dict(measured), target_ratio=target_ratio, commands=commands)
            if settle_elapsed >= 1.2 and all(measured[s] <= target_ratio + 0.08 for s in SIDES):
                return dict(already_closed=False, measured=dict(measured), target_ratio=target_ratio, commands=commands)
            if settle_elapsed >= 2.5:
                worst = max(SIDES, key=lambda s: measured[s])
                name = '左夹爪' if worst == 'left' else '右夹爪'
                raise TimeoutError(f'{name}未关闭到位（实测 {measured[worst]:.3f}，目标 {target_ratio:.2f}），已停止发送')
        stopped.wait(.05)
    raise TimeoutError('双夹爪关闭超时，已停止发送')


def execute_pose(robot, profile, config, stopped, lease, emit, deadline, *, allow_j3_recovery=False,
                 close_grippers=False, grippers=None, gripper_target_ratio=INITIAL_GRIPPER_CLOSE_RATIO):
    target = validate_profile(profile)
    result = _execute_plan(
        robot,
        target,
        lambda start: FixedJointPlan(start, target, config),
        dict(source_episode=profile['episode_index']),
        config,
        stopped,
        lease,
        emit,
        deadline,
        allow_j3_recovery=allow_j3_recovery,
    )
    if close_grippers:
        if grippers is None:
            raise RuntimeError('未初始化双夹爪控制通道')
        result['grippers'] = execute_close_both_grippers(
            robot, grippers, gripper_target_ratio, stopped, lease, emit, deadline
        )
    return result


def execute_waypoints(robot, waypoints, config, stopped, lease, emit, deadline, *,
                      allow_j3_recovery=False, metadata=None):
    validated = validate_waypoints(waypoints)
    expected_start = validated[0]
    target = validated[-1]
    meta = dict(metadata or {})
    plan_meta = dict(source_rollout=meta.get('source_rollout'), reset_mode=meta.get('mode', 'reverse_replay'))
    return _execute_plan(
        robot,
        target,
        lambda start: ReverseWaypointPlan([start] + validated[1:], config),
        plan_meta,
        config,
        stopped,
        lease,
        emit,
        deadline,
        allow_j3_recovery=allow_j3_recovery,
        expected_start=expected_start,
        tracking_limit_rad=REPLAY_MAX_TRACKING_RAD,
        settle_tolerance_rad=REPLAY_SETTLE_TOLERANCE_RAD,
    )


def execute_open_right_gripper(robot, target_ratio, stopped, lease, emit, deadline):
    """Smoothly open ONLY the right gripper. Never sends arm joint or left gripper commands."""
    target_ratio = float(target_ratio)
    if not math.isfinite(target_ratio) or not 0.5 <= target_ratio <= 1.0:
        raise ValueError('右夹爪张开目标必须在 0.50–1.00 之间')

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError('右夹爪松开超时，停止发送')
        if stopped.is_set():
            raise RuntimeError('已中断右夹爪松开')
        if time.monotonic() - lease.last_seen > .5:
            raise TimeoutError('右夹爪控制保活超过 500 ms 未更新')

    check()
    current = robot.read_gripper()
    if current is None or not math.isfinite(current):
        raise RuntimeError('右夹爪反馈不可用')
    if current >= target_ratio - 0.05:
        return dict(right_gripper_open_complete=True, already_open=True,
                    measured_ratio=float(current), target_ratio=target_ratio, commands=0)

    check()
    robot.activate(should_continue=lambda: not stopped.is_set() and time.monotonic() < deadline and
                   time.monotonic() - lease.last_seen <= .5)
    check()
    current = robot.read_gripper()
    if current is None or not math.isfinite(current):
        raise RuntimeError('激活后右夹爪反馈不可用')
    emit(dict(event='right_gripper_open_started', measured_ratio=float(current), target_ratio=target_ratio))

    commands = 0
    final_sent_at = None
    until = min(deadline, time.monotonic() + 8.0)
    while time.monotonic() < until:
        check()
        sent = robot.send_gripper_ratio(target_ratio)
        if sent:
            commands += 1
            cmd_ratio = float(robot.last_gripper_target / 1.53) if robot.last_gripper_target is not None else target_ratio
            emit(dict(event='right_gripper_open_ack', target_ratio=cmd_ratio, commands=commands))
        measured = robot.read_gripper()
        if measured is None or not math.isfinite(measured):
            raise RuntimeError('右夹爪反馈无效')
        last_cmd = (robot.last_gripper_target / 1.53) if robot.last_gripper_target is not None else current
        if last_cmd >= target_ratio - 0.01:
            if final_sent_at is None:
                final_sent_at = time.monotonic()
            if measured >= target_ratio - 0.08:
                return dict(right_gripper_open_complete=True, measured_ratio=float(measured),
                            target_ratio=target_ratio, commands=commands)
            if time.monotonic() - final_sent_at >= 2.5:
                raise TimeoutError(f'右夹爪未张开到位（实测 {measured:.3f}，目标 {target_ratio:.2f}），已停止发送')
        stopped.wait(.05)
    raise TimeoutError('右夹爪松开超时，已停止发送')


def serve(requests, stopped, emit, lease=None):
    first = requests.get(timeout=5)
    if first.get('command') != 'connect':
        raise ValueError('初始姿态进程首条请求必须为 connect')
    sides = tuple(first['sides'])
    settings = first.get('settings') or {}
    right_gripper_only = (sides == ('right',) and settings.get('gripper_side') == 'right')
    if not right_gripper_only and settings.get('open_grippers'):
        raise ValueError('推理控制台已更新（回到训练初始姿态现为关闭夹爪），请重启推理控制台窗口后再操作')
    dual_close_grippers = (not right_gripper_only and bool(settings.get('close_grippers', False)))
    if not right_gripper_only and sides != SIDES:
        raise ValueError('初始姿态进程需要双臂 connect 请求')
    config = first['config']
    deadline = min(settings.get('task_deadline_mono', float('inf')), time.monotonic()+MAX_DURATION_S)
    lease = lease or InputLease()
    if right_gripper_only:
        robot = X1Robot(config['robot_address'], config['rpc_timeout_s'],
            feedback_ssh_host=config['feedback_ssh_host'], gripper_side='right', controlled_side='right',
            feedback_timeout_s=config['feedback_timeout_s'], gripper_max_step_ratio=0.15,
            command_rpc_timeout_s=config.get('command_rpc_timeout_s'))
    else:
        robot = X1Robot(config['robot_address'], config['rpc_timeout_s'],
            feedback_ssh_host=config['feedback_ssh_host'],
            gripper_side='left' if dual_close_grippers else None,
            feedback_timeout_s=config['feedback_timeout_s'],
            gripper_max_step_ratio=0.15 if dual_close_grippers else None,
            command_rpc_timeout_s=config.get('command_rpc_timeout_s'))
    grippers = {'left': robot} if dual_close_grippers else None
    cleanup_done = threading.Event()
    def cancellation():
        while not cleanup_done.wait(.02):
            if time.monotonic() >= deadline:
                stopped.set()
            if stopped.is_set():
                robot.feedback_recovery_stop.set()
    threading.Thread(target=cancellation, daemon=True).start()
    try:
        if stopped.is_set():
            return
        robot.connect()
        if stopped.is_set():
            return
        if dual_close_grippers:
            from x2robot.sdk import RightGripperControllerStub
            right_proxy = X1Robot(config['robot_address'], config['rpc_timeout_s'], gripper_side='right')
            right_proxy.gripper_max_step_ratio = 0.15
            right_proxy.gripper = RightGripperControllerStub(robot.channels.get_channel('sensor'))
            grippers['right'] = right_proxy
        lease.touch()
        emit(dict(connected=True))
        while not stopped.is_set():
            try:
                request = requests.get(timeout=.05)
            except queue.Empty:
                continue
            cmd = request.get('command')
            if not 0 <= time.monotonic()-request['sent_mono'] <= .3:
                raise ValueError('初始姿态指令无效或过期')
            lease.touch()
            if right_gripper_only:
                if cmd != 'open_right_gripper':
                    raise ValueError('右夹爪模式仅允许 open_right_gripper 指令')
                result = execute_open_right_gripper(
                    robot,
                    request.get('target_ratio', DEFAULT_RIGHT_GRIPPER_OPEN_RATIO),
                    stopped,
                    lease,
                    emit,
                    deadline,
                )
            elif cmd == 'initial_pose':
                want_close = bool(request.get('close_grippers', False))
                result = execute_pose(
                    robot, request['profile'], config, stopped, lease, emit, deadline,
                    allow_j3_recovery=request.get('allow_j3_recovery') is True,
                    close_grippers=want_close,
                    grippers=grippers if want_close else None,
                    gripper_target_ratio=request.get('gripper_target_ratio', INITIAL_GRIPPER_CLOSE_RATIO),
                )
            elif cmd == 'replay_waypoints':
                if dual_close_grippers:
                    raise ValueError('原路复原阶段不允许开启双夹爪关闭通道')
                result = execute_waypoints(robot, request['waypoints'], config, stopped, lease, emit, deadline,
                                           allow_j3_recovery=request.get('allow_j3_recovery') is True,
                                           metadata=request.get('metadata'))
            else:
                raise ValueError('初始姿态指令无效或过期')
            emit(result)
            return  # No automatic policy execution after initialization.
    finally:
        stopped.set()
        robot.close()
        cleanup_done.set()


if __name__ == '__main__':
    main(serve)
