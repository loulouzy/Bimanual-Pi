#!/usr/bin/env python3
"""Open grippers, set lift to 0.304 m, then home both X1 arms."""
import argparse
import math
import time
import numpy as np
from x2robot import connect
from x2robot.sdk import GripperPosition, JointPositions, LiftPosition, ManipulatorControlMode, ManipulatorControlModeParam, RobotModeParam, RobotWorkMode
try:
    from control_robot import acquire_process_lock, arm_controller, require_success, get_manipulator_mode_or_unset
except ImportError as exc:
    raise ImportError(
        "Missing robot-host helper module 'control_robot.py'. This script runs on the robot host "
        "(e.g. ~/robot-homing/) alongside the vendor-provided control_robot module supplying "
        "acquire_process_lock, arm_controller, require_success, and get_manipulator_mode_or_unset; "
        "see docs/robot-home.md for deployment details."
    ) from exc
from home_feedback import HomeFeedback, FeedbackRobot
from home_modes import activate_home_modes

SIDES = ('left', 'right')
TARGET = np.zeros(6)
JOINT_SPEED_RAD_S = 0.5
RPC_TIMEOUT_S = 0.5
# Loaded rm001_g1_dvt1.yaml: joint_position_limit_upper = 1.53 on both sides.
GRIPPER_OPEN_POSITION = 1.53
LIFT_HEIGHT_M = 0.304
LIFT_TOLERANCE_M = 0.003


def active_time(robot):
    feedback = getattr(robot, 'feedback', None)
    return time.monotonic() - (feedback.waited_s if feedback is not None else 0.)


def read_lift(robot):
    height = float(robot.lift.get_lift_position(timeout=RPC_TIMEOUT_S).position)
    if not math.isfinite(height) or not -0.005 <= height <= 0.785:
        raise RuntimeError('升降高度反馈无效或超出范围')
    return height


def move_lift_to_height(robot):
    height = read_lift(robot)
    if abs(height - LIFT_HEIGHT_M) <= LIFT_TOLERANCE_M:
        print(f'升降高度已在目标附近：{height:.4f} m，目标 {LIFT_HEIGHT_M:.3f} m。', flush=True)
        return
    require_success(robot.lift.set_lift_position(LiftPosition(position=LIFT_HEIGHT_M), timeout=RPC_TIMEOUT_S), 'set lift height')
    deadline = active_time(robot) + 60.0
    while active_time(robot) < deadline:
        height = read_lift(robot)
        if abs(height - LIFT_HEIGHT_M) <= LIFT_TOLERANCE_M:
            print(f'升降高度已到位：{height:.4f} m。', flush=True)
            return
        time.sleep(0.1)
    raise RuntimeError(f'升降台未在 60 秒内到位：{height:.4f} m；未开始双臂回零')


def read_grippers(robot):
    if getattr(robot, 'feedback', None) is not None:
        data = robot.feedback.read(None)
        return {side:data[side+'_gripper'][0] for side in SIDES}
    result = {}
    for side in SIDES:
        value = float(getattr(robot, side + '_gripper').get_position(timeout=RPC_TIMEOUT_S).position)
        if not math.isfinite(value):
            raise RuntimeError(f'{side} 夹爪位置反馈无效')
        result[side] = value
    return result


def open_grippers(robot):
    read_grippers(robot)
    for side in SIDES:
        require_success(getattr(robot, side + '_gripper').set_position(
            GripperPosition(position=GRIPPER_OPEN_POSITION), timeout=RPC_TIMEOUT_S), f'open {side} gripper')
    deadline = active_time(robot) + 8.0
    while active_time(robot) < deadline:
        positions = read_grippers(robot)
        if all(abs(value - GRIPPER_OPEN_POSITION) < 0.05 for value in positions.values()):
            print(f'两侧夹爪已打开到配置上限附近：{positions}', flush=True)
            return
        time.sleep(0.1)
    raise RuntimeError(f'夹爪未在 8 秒内到达打开目标：{positions}；未开始双臂回零')


def read_joints(robot):
    if getattr(robot, 'feedback', None) is not None:
        data = robot.feedback.read(None)
        return {side:np.asarray(data[side+'_arm'],dtype=float) for side in SIDES}
    result = {}
    for side in SIDES:
        state = arm_controller(robot, side).get_joint_states(timeout=RPC_TIMEOUT_S)
        q = np.asarray(state.position, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise RuntimeError(f'{side} 关节反馈无效')
        result[side] = q
    return result


def send_joints(robot, targets):
    for side in SIDES:
        msg = JointPositions()
        msg.positions = targets[side].tolist()
        require_success(arm_controller(robot, side).set_joint_positions(msg, timeout=RPC_TIMEOUT_S), f'{side} joint command')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='只读取当前关节、夹爪和高度，不发送运动指令或切换模式')
    parser.add_argument('--server', default='localhost:50051')
    parser.add_argument('--feedback', choices=('sdk','ros'), default='sdk',
                        help='GUI 使用 ros：直接订阅真实关节／夹爪／升降反馈，缺失时等待')
    args = parser.parse_args()
    lock = acquire_process_lock()
    feedback = None
    try:
        robot = connect(f'x2://{args.server}')
        model = str(robot.get_robot_model())
        if model.lower() not in ('quanta_x1', 'ex001'):
            raise RuntimeError(f'机器人型号 {model!r} 与 X1 不匹配')
        if args.feedback == 'ros':
            feedback = HomeFeedback()
            robot = FeedbackRobot(robot, feedback)
            print('归位使用真实 ROS 反馈；数据缺失时停止新发送并等待恢复。', flush=True)
        actual = read_joints(robot)
        for side in SIDES:
            print(f'{side}: 当前关节 {np.round(actual[side], 4).tolist()}；目标 {[0.0] * 6}', flush=True)
        print(f'夹爪当前开口：{read_grippers(robot)}；完全打开目标：{GRIPPER_OPEN_POSITION}', flush=True)
        print(f'升降当前高度：{read_lift(robot):.4f} m；目标：{LIFT_HEIGHT_M:.3f} m', flush=True)
        if args.check:
            print('只读检查结束，未发送运动指令。')
            return
        print('准备打开夹爪、升降到 0.304 m、双臂回零；切换全局 SDK 关节位置模式。', flush=True)
        print('这是关节插值，不是厂家的整机回零轨迹；路径未做碰撞规划。', flush=True)
        activate_home_modes(robot,feedback.read_sdk_task if feedback is not None else None)
        # Refresh after switching; first command holds current arm positions.
        commanded = read_joints(robot)
        send_joints(robot, commanded)
        open_grippers(robot)
        move_lift_to_height(robot)
        commanded = read_joints(robot)
        started = active_time(robot)
        last = time.monotonic()
        feedback_generation = feedback.generation if feedback is not None else 0
        next_feedback = last
        violations = 0
        while True:
            # Read before sending. A gap blocks here and cannot produce a
            # backlog of commands or advance the virtual homing position.
            actual = read_joints(robot)
            now = time.monotonic()
            if feedback is not None and feedback.generation != feedback_generation:
                commanded = {s:actual[s].copy() for s in SIDES}
                feedback_generation = feedback.generation
                last = now
                violations = 0
            if active_time(robot) - started > 180:
                raise RuntimeError('回零超时，停止发送')
            dt = min(max(now - last, 0.0), 0.1)
            last = now
            for side in SIDES:
                commanded[side] += np.clip(TARGET - commanded[side], -JOINT_SPEED_RAD_S * dt, JOINT_SPEED_RAD_S * dt)
            send_joints(robot, commanded)
            if now >= next_feedback:
                err = max(float(np.max(np.abs(actual[s] - commanded[s]))) for s in SIDES)
                violations = violations + 1 if err > 0.15 else 0
                if violations >= 3:
                    raise RuntimeError(f'关节跟踪误差过大 {err:.3f} rad，停止发送')
                if all(np.max(np.abs(actual[s] - TARGET)) < 0.03 for s in SIDES):
                    print('双臂已到厂家配置的关节零位附近（误差 < 0.03 rad）。', flush=True)
                    return
                next_feedback = now + 0.2
            time.sleep(0.03)
    except KeyboardInterrupt:
        print('用户中断，停止发送；请检查机器人实际状态。', flush=True)
        raise SystemExit(130)
    finally:
        try:
            if feedback is not None:
                feedback.close()
        finally:
            lock.close()

if __name__ == '__main__':
    main()
