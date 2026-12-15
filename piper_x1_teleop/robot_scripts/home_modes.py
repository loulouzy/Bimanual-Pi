"""Confirm home activation without blindly restarting an existing SDK task."""
import time
import grpc
from x2robot.sdk import (RobotModeParam, RobotWorkMode, ManipulatorControlMode,
                         ManipulatorControlModeParam)
try:
    from control_robot import require_success, get_manipulator_mode_or_unset
except ImportError as exc:
    raise ImportError(
        "Missing robot-host helper module 'control_robot.py' (supplied by the robot host environment; "
        "see docs/robot-home.md)."
    ) from exc
from sdk_task_state import check_task, running_sdk, read_checked_task

MODE_SWITCH_TIMEOUT_S = 12.0  # Vendor TaskOperation itself has a 10-second deadline.
MODE_READ_TIMEOUT_S = 1.0


def transport_error(exc):
    return isinstance(exc,grpc.RpcError) and exc.code() in (grpc.StatusCode.DEADLINE_EXCEEDED,grpc.StatusCode.UNAVAILABLE)


def read_mode(robot):
    deadline=time.monotonic()+3.
    while True:
        try:return get_manipulator_mode_or_unset(robot,MODE_READ_TIMEOUT_S)
        except grpc.RpcError as exc:
            if not transport_error(exc) or time.monotonic()>=deadline:raise
            time.sleep(.1)


def confirm_sdk(read_task,after):
    deadline=time.monotonic()+3.
    while True:
        task=read_checked_task(read_task,after=after,timeout=max(.01,deadline-time.monotonic()))
        if running_sdk(task):return task
        if time.monotonic()>=deadline:
            raise RuntimeError(f'SDK任务尚未确认运行：{task}；未执行归位，不重发启动请求')
        time.sleep(.1)


def activate_home_modes(robot,read_task=None):
    task=read_checked_task(read_task) if read_task is not None else None
    if task is not None and running_sdk(task):
        print('厂家SDK任务已正常运行，复用当前模式，不重复启动。',flush=True)
    else:
        started=time.monotonic()
        print(f'请求SDK模式，等待厂家任务确认（期限 {MODE_SWITCH_TIMEOUT_S:g} 秒）…',flush=True)
        try:
            require_success(robot.system.set_work_mode(RobotModeParam(mode=RobotWorkMode.SDK),
                timeout=MODE_SWITCH_TIMEOUT_S),'set SDK mode')
        except grpc.RpcError as exc:
            if not transport_error(exc):
                raise RuntimeError('厂家拒绝SDK模式切换：'+str(exc.details())+'；未执行归位') from exc
            if read_task is None:
                raise RuntimeError('SDK工作模式请求失败或超时，执行结果可能未知；未执行归位，不自动重发') from exc
            # Any failed RPC is ambiguous: inspect fresh task state, never resend.
            confirm_sdk(read_task,started)
            print('请求回执异常，但新鲜厂家任务状态已确认SDK运行；未重发请求。',flush=True)
        else:
            if read_task is not None:confirm_sdk(read_task,started)
    desired=ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS
    current=read_mode(robot)
    if current!=desired:
        try:
            require_success(robot.robot_control.set_manipulator_control_mode(
                ManipulatorControlModeParam(mode=desired),timeout=MODE_SWITCH_TIMEOUT_S),'set joint mode')
        except grpc.RpcError as exc:
            if not transport_error(exc):raise
            # Confirm below; a timed-out setter may already have taken effect.
            if read_mode(robot)!=desired:
                raise RuntimeError('关节模式切换结果未确认；未执行归位，不自动重发模式请求')
    if read_mode(robot)!=desired:raise RuntimeError('关节控制模式未生效，未执行归位')
    if read_task is not None:
        task=read_checked_task(read_task)
        if not running_sdk(task):raise RuntimeError('SDK任务已不在运行状态，未执行归位')
        if task['error_code']==4:
            print('厂家任务保留历史错误码4；新鲜SDK实时状态为RUNNING且错误原因为空，已联合确认运行。',flush=True)
