"""Robot adapter. Importing and creating this module sends no commands."""
from __future__ import annotations
import socket
import math
import threading
import time
from dataclasses import dataclass
from importlib.metadata import version
import numpy as np
from .kinematics import vector
if __package__ == 'teleop':
    from robot_scripts.sdk_task_state import check_task as check_sdk_task, running_sdk as sdk_task_running, read_checked_task, wait_sdk_idle
else:
    from ..robot_scripts.sdk_task_state import check_task as check_sdk_task, running_sdk as sdk_task_running, read_checked_task, wait_sdk_idle


@dataclass(frozen=True)
class JointFeedback:
    joints: np.ndarray
    source_timestamp_ns: int | None


class FeedbackUnavailable(RuntimeError):
    """Temporary absence of feedback, distinct from protection or bad data."""


class FeedbackDisconnected(FeedbackUnavailable):
    """The read-only feedback stream needs a new connection."""


def is_transport_timeout(exc):
    if isinstance(exc, (TimeoutError, ConnectionError, FeedbackUnavailable)):
        return True
    import grpc
    return isinstance(exc, grpc.RpcError) and exc.code() in (
        grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.UNAVAILABLE)


def require_success(result, name):
    if result is None or not getattr(result, 'is_success', False):
        raise RuntimeError(f'{name}: {getattr(result, "error_message", "missing/unsuccessful result")}')


class X1Robot:
    simulated = False

    def __init__(self, address: str, timeout: float, feedback_ssh_host='', gripper_side=None, *,
                 controlled_side=None, feedback_timeout_s=.3, feedback_rate_hz=100, command_rpc_timeout_s=None,
                 gripper_direct_targets=False, recover_feedback_on_timeout=False, gripper_max_step_ratio=None):
        if controlled_side not in (None, 'left', 'right'):
            raise ValueError('invalid controlled arm side')
        if gripper_side not in (None, 'left', 'right') or (controlled_side and gripper_side and gripper_side != controlled_side):
            raise ValueError('gripper side must match controlled arm')
        self.controlled_side = controlled_side
        self.command_rpc_timeout_s = command_rpc_timeout_s or timeout
        self.feedback_timeout_s, self.feedback_rate_hz = feedback_timeout_s, feedback_rate_hz
        self.gripper_side = gripper_side
        self.gripper_direct_targets = gripper_direct_targets
        if gripper_max_step_ratio is not None and (not np.isfinite(gripper_max_step_ratio) or
                                                   not 0 < gripper_max_step_ratio <= 1):
            raise ValueError('invalid gripper step ratio')
        self.gripper_max_step_ratio = gripper_max_step_ratio
        self.gripper = None
        self.active = False
        self.last_gripper_send = 0.
        self.last_gripper_target = None
        self.feedback_ssh_host = feedback_ssh_host
        self.ros_feedback = None
        self.recover_feedback_on_timeout = recover_feedback_on_timeout
        self.feedback_recovery_lock = threading.Lock()
        self.feedback_recovery_stop = threading.Event()
        self.feedback_recovery_thread = None
        self.feedback_recovery_error = ''
        self.address, self.timeout, self.channels = address, timeout, None
        self.heartbeat_stop = threading.Event()
        self.heartbeat_thread = None

    def connect(self):
        self.feedback_recovery_stop.clear()
        # Use the SDK's public stubs directly: Robot() starts a heartbeat thread
        # that cannot be stopped and its model-detection RPC has no deadline.
        if version('x2robot') != '1.0.9':
            raise RuntimeError('x2robot SDK 1.0.9 is required')
        from x2robot.channel_manager import RobotChannelManager
        from x2robot.sdk import (RobotModelType, SystemStub, StateStub, RobotControlStub,
                                 LeftArmControllerStub, RightArmControllerStub)
        if self.feedback_ssh_host:
            from .ros_feedback import ROSFeedback
            self.ros_feedback = ROSFeedback(self.feedback_ssh_host,
                sides=(self.controlled_side,) if self.controlled_side else ('left', 'right'),
                max_age_s=self.feedback_timeout_s, rate_hz=self.feedback_rate_hz)
            # The old client's heartbeat may have stopped only seconds ago.
            # Wait without creating a new SDK client, so its auto-stop cannot
            # overlap with a new start or be kept alive by this new heartbeat.
            wait_sdk_idle(self.ros_feedback.read_sdk_task,
                          should_continue=lambda: not self.feedback_recovery_stop.is_set())
        self.channels = RobotChannelManager(self.address)
        sensor = self.channels.get_channel('sensor')
        self.system, self.state = SystemStub(sensor), StateStub(sensor)
        self.robot_control = RobotControlStub(sensor)
        self.left_arm = LeftArmControllerStub(self.channels.get_channel('left_arm'))
        self.right_arm = RightArmControllerStub(self.channels.get_channel('right_arm'))
        if self.gripper_side is not None:
            from x2robot.sdk import LeftGripperControllerStub, RightGripperControllerStub
            self.gripper = (LeftGripperControllerStub if self.gripper_side == 'left' else RightGripperControllerStub)(sensor)
        model = self.system.get_model_type(timeout=self.timeout).model_type
        if model not in (RobotModelType.EX001, RobotModelType.CX001):
            raise RuntimeError(f'expected Quanta X1, got model {model}')
        self.heartbeat_stop.clear()
        self.heartbeat_thread = threading.Thread(target=self._heartbeat, daemon=True, name='x1-heartbeat')
        self.heartbeat_thread.start()

    def _heartbeat(self):
        from x2robot.sdk import HeartBeatRequest
        request = HeartBeatRequest(client_id=socket.gethostname())
        while not self.heartbeat_stop.is_set():
            try:
                self.state.heart_beat(request, timeout=self.timeout)
            except Exception:
                # Read/command workers report connection errors independently.
                pass
            self.heartbeat_stop.wait(1.0)

    def read_joints(self, side):
        if self.ros_feedback is not None:
            try:
                return self.ros_feedback.read(side)
            except FeedbackDisconnected:
                if self.recover_feedback_on_timeout:
                    self._recover_feedback()
                raise
        arm = self.left_arm if side == 'left' else self.right_arm
        message = arm.get_joint_states(timeout=self.timeout)
        q = vector(message.position)
        names = list(message.name)
        if names and (len(names) != 6 or any(not name.endswith(f'joint{i}') for i, name in enumerate(names, 1))):
            raise RuntimeError(f'unexpected X1 joint names/order: {names}')
        stamp = message.header.stamp if message.header is not None else None
        timestamp = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec) if stamp is not None else 0
        return JointFeedback(q, timestamp if timestamp > 0 else None)

    def _recover_feedback(self):
        # Retry only the read-only subscriber. Never replay a motion/mode RPC.
        with self.feedback_recovery_lock:
            if self.feedback_recovery_stop.is_set() or (self.feedback_recovery_thread is not None and
                                                        self.feedback_recovery_thread.is_alive()):
                return
            old = self.ros_feedback
            def recover():
                from .ros_feedback import ROSFeedback
                old.close()
                while not self.feedback_recovery_stop.is_set():
                    try:
                        stream = ROSFeedback(self.feedback_ssh_host,
                            sides=(self.controlled_side,) if self.controlled_side else ('left','right'),
                            max_age_s=self.feedback_timeout_s, rate_hz=self.feedback_rate_hz)
                        if self.feedback_recovery_stop.is_set():
                            stream.close()
                            return
                        self.ros_feedback = stream
                        self.feedback_recovery_error = ''
                        return
                    except Exception as exc:
                        self.feedback_recovery_error = str(exc)
                        if not is_transport_timeout(exc):
                            # Invalid payload/protection are not outages.
                            old.error = 'feedback reconnect failed: '+str(exc)
                            old.stream_closed = False
                            return
                    self.feedback_recovery_stop.wait(1.)
            self.feedback_recovery_thread = threading.Thread(target=recover,name='feedback-reconnect',daemon=True)
            self.feedback_recovery_thread.start()

    def activate(self, should_continue=lambda: True):
        from x2robot.sdk import (RobotModeParam, RobotWorkMode, ManipulatorControlMode,
                                 ManipulatorControlModeParam)
        if not should_continue():
            raise RuntimeError('activation cancelled')
        read_task=self.ros_feedback.read_sdk_task if self.ros_feedback is not None else None
        task=read_checked_task(read_task) if read_task else None
        if not should_continue():raise RuntimeError('activation cancelled before work mode switch')
        if task is None or not sdk_task_running(task):
            started=time.monotonic()
            try:
                require_success(self.system.set_work_mode(RobotModeParam(mode=RobotWorkMode.SDK),
                    timeout=max(self.timeout,12.) if read_task else self.timeout),'set SDK mode')
            except Exception as exc:
                if read_task is None or not is_transport_timeout(exc):raise
                confirmed=read_checked_task(read_task,after=started)
                if not sdk_task_running(confirmed):
                    raise RuntimeError('SDK模式请求结果未确认；停止激活，不自动重发模式请求') from exc
            else:
                if read_task:
                    confirmed=read_checked_task(read_task,after=started)
                    if not sdk_task_running(confirmed):
                        raise RuntimeError('厂家SDK任务尚未确认运行；未激活控制，不重复请求')
        if not should_continue():
            raise RuntimeError('activation cancelled after work mode switch')
        import grpc
        desired = ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS
        try:
            current = self.robot_control.get_manipulator_control_mode(timeout=self.timeout).mode
        except grpc.RpcError as exc:
            if exc.code() == grpc.StatusCode.INVALID_ARGUMENT and 'Control mode is not set' in (exc.details() or ''):
                current = None
            else:
                raise
        # Re-setting an already active controller can fail on the real server.
        if current != desired:
            if not should_continue():
                raise RuntimeError('activation cancelled before joint mode switch')
            require_success(self.robot_control.set_manipulator_control_mode(
                ManipulatorControlModeParam(mode=desired), timeout=self.timeout), 'set joint position mode')
        actual = self.robot_control.get_manipulator_control_mode(timeout=self.timeout).mode
        if actual != ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS:
            raise RuntimeError('joint mode did not take effect')
        if read_task:
            task=read_checked_task(read_task)
            if not sdk_task_running(task):raise RuntimeError('厂家SDK任务已不在运行状态；未激活控制')
        if not should_continue():raise RuntimeError('activation cancelled before enabling commands')
        self.active = True

    def send_joints(self, side, joints):
        self.send_joints_with_deadline(side, joints, self.command_rpc_timeout_s)

    def send_joints_with_deadline(self, side, joints, timeout):
        if side not in ('left', 'right') or (self.controlled_side is not None and side != self.controlled_side):
            raise ValueError('joint command rejected: arm side does not match this session')
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('invalid command deadline')
        from x2robot.sdk import JointPositions
        arm = self.left_arm if side == 'left' else self.right_arm
        result = arm.set_joint_positions(JointPositions(positions=vector(joints).tolist()),
                                        timeout=min(timeout, self.command_rpc_timeout_s))
        require_success(result, 'send joint command')

    def read_gripper(self):
        if self.gripper is None:
            return None
        value = float(self.gripper.get_position(timeout=self.timeout).position)
        if not np.isfinite(value):
            raise ValueError('invalid physical gripper feedback')
        return value / 1.53

    def send_gripper_ratio(self, ratio):
        if self.gripper is None:
            return False
        if not self.active or not np.isfinite(ratio):
            raise RuntimeError('gripper not active or invalid target')
        now = time.monotonic()
        if now-self.last_gripper_send < .1:
            return False
        from x2robot.sdk import GripperPosition
        target = float(np.clip(ratio, 0., 1.)) * 1.53
        if not self.gripper_direct_targets:
            previous = self.last_gripper_target
            if previous is None:
                previous = self.read_gripper() * 1.53
            step = .12 if self.gripper_max_step_ratio is None else self.gripper_max_step_ratio * 1.53
            target = float(np.clip(target, previous-step, previous+step))
        require_success(self.gripper.set_position(GripperPosition(position=target), timeout=self.timeout), 'send gripper')
        self.last_gripper_target, self.last_gripper_send = target, now
        return True

    def close(self):
        self.active = False
        self.feedback_recovery_stop.set()
        if self.feedback_recovery_thread is not None:
            self.feedback_recovery_thread.join()
        if self.ros_feedback is not None:
            self.ros_feedback.close()
            self.ros_feedback = None
        self.heartbeat_stop.set()
        if self.heartbeat_thread is not None:
            self.heartbeat_thread.join(timeout=self.timeout + 0.2)
        if self.channels is not None:
            self.channels.close_all()
            self.channels = None


class DemoRobot:
    """Deterministic synthetic device; no SDK or physical hardware access."""
    simulated = True

    def __init__(self):
        self.q = np.deg2rad([0., 60., -90., 0., 0., 0.])
        self.active = False
        self.commands = 0

    def connect(self):
        pass

    def read_joints(self, side):
        return JointFeedback(self.q.copy(), time.time_ns())

    def activate(self, should_continue=lambda: True):
        if not should_continue():
            raise RuntimeError('activation cancelled')
        self.active = True

    def send_joints(self, side, joints):
        if not self.active:
            raise RuntimeError('demo control mode not active')
        self.q = vector(joints).copy()
        self.commands += 1

    def close(self):
        self.active = False
