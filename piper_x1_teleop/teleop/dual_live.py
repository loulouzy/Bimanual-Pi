"""Two passive leaders, per-arm trajectories and one shared live connection."""
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import threading
import time

from .can_reader import PassiveCANReader, adapter_serial
from .config import load_config
from .robot import X1Robot, FeedbackUnavailable, is_transport_timeout
from .runtime import Runtime
from .arm_pairing import leader_side_for, validate_arm_pairing, validate_motion_direction

SIDES = ('left', 'right')


@dataclass(frozen=True)
class DualLiveConfig:
    configs: dict
    arm_pairing: str = 'same_side'
    motion_direction: str = 'native'

    def __post_init__(self):
        validate_arm_pairing(self.arm_pairing)
        validate_motion_direction(self.motion_direction)
        if set(self.configs) != set(SIDES):
            raise ValueError('必须配置左右两臂')
        for side, cfg in self.configs.items():
            if cfg.side != side or cfg.simulation_only or cfg.mapping_mode != 'absolute':
                raise ValueError('双臂实机要求对应侧、非仿真及固定零位映射配置')
            if not cfg.leader_can_interface or not cfg.leader_can_serial:
                raise ValueError('必须固定每侧 CAN 接口及 USB 序列号')
        for key in ('leader_can_interface', 'leader_can_serial'):
            if len({getattr(c, key) for c in self.configs.values()}) != 2:
                raise ValueError('左右主臂接口和序列号必须分别独立')
        if len({(c.robot_address, c.feedback_ssh_host) for c in self.configs.values()}) != 1:
            raise ValueError('双臂必须属于同一机器人及反馈主机')

    def leader_side(self, robot_side):
        return leader_side_for(robot_side, self.arm_pairing)


def load_dual_live_config(path, mode='ruckig', *, arm_pairing=None, motion_direction=None):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    base = load_config(path.parent/data['base_config'])
    arm_pairing = validate_arm_pairing(data.get('arm_pairing', 'same_side') if arm_pairing is None else arm_pairing)
    direction = validate_motion_direction(data.get('motion_direction',base.motion_direction) if motion_direction is None else motion_direction)
    if set(data['arms']) != set(SIDES):
        raise ValueError('必须同时配置 left 和 right')
    configs = {}
    for side in SIDES:
        arm = data['arms'][leader_side_for(side, arm_pairing)]
        configs[side] = replace(base, side=side, motion_direction=direction, leader_can_interface=arm['interface'],
                               leader_can_serial=arm['serial'], trajectory_mode=mode,
                               mapping_mode='absolute', direct_joint_targets=True, continuous_follow=True,
                               gripper_direct_targets=mode == 'ruckig',
                               log_directory=str(path.parent/'logs'/f'dual-live-{side}-{mode}'))
    return DualLiveConfig(configs, arm_pairing, direction)


class SharedX1Connection:
    """One heartbeat, one ROS stream, serialized global mode activation."""
    def __init__(self, config):
        values = list(config.configs.values())
        cfg = values[0]
        self.robot = X1Robot(cfg.robot_address, min(c.rpc_timeout_s for c in values),
                             cfg.feedback_ssh_host, controlled_side=None,
                             feedback_timeout_s=min(c.feedback_timeout_s for c in values),
                             feedback_rate_hz=max(c.feedback_rate_hz or c.rate_hz for c in values),
                             recover_feedback_on_timeout=cfg.wait_on_transport_timeout)
        self.connect_lock = threading.Lock()
        self.activate_lock = threading.Lock()
        self.inhibited = threading.Event()
        self.connected = False
        self.connect_error = None

    def connect(self):
        with self.connect_lock:
            if self.connect_error is not None:
                raise RuntimeError(f'共享连接失败: {self.connect_error}')
            if not self.connected:
                try:
                    self.robot.connect()
                except Exception as exc:
                    self.robot.close()
                    if not is_transport_timeout(exc):
                        self.connect_error = exc
                    raise
                self.connected = True

    def check_commands_allowed(self):
        if self.inhibited.is_set():
            raise FeedbackUnavailable('双臂会话正在等待通信恢复或已停止发送')

    def activate(self, should_continue):
        with self.activate_lock:
            self.check_commands_allowed()
            if not should_continue():
                raise RuntimeError('双臂启动已取消')
            if not self.robot.active:
                self.robot.activate(should_continue=should_continue)
            self.check_commands_allowed()

    def close(self):
        self.inhibited.set()
        self.robot.close()


class X1ArmPort(X1Robot):
    """Reuse SDK command validation and per-gripper state, without owning I/O."""
    def __init__(self, shared, cfg):
        super().__init__(cfg.robot_address, cfg.rpc_timeout_s, controlled_side=cfg.side,
                         gripper_side=cfg.side if cfg.enable_live_gripper else None,
                         command_rpc_timeout_s=cfg.command_rpc_timeout_s,
                         gripper_direct_targets=cfg.gripper_direct_targets)
        self.shared = shared

    def connect(self):
        self.shared.connect()
        self.left_arm, self.right_arm = self.shared.robot.left_arm, self.shared.robot.right_arm
        if self.gripper_side is not None:
            from x2robot.sdk import LeftGripperControllerStub, RightGripperControllerStub
            stub = LeftGripperControllerStub if self.gripper_side == 'left' else RightGripperControllerStub
            self.gripper = stub(self.shared.robot.channels.get_channel('sensor'))

    def read_joints(self, side):
        if side != self.controlled_side:
            raise ValueError('feedback arm side does not match this session')
        return self.shared.robot.read_joints(side)

    def activate(self, should_continue=lambda:True):
        self.shared.activate(should_continue)
        if not should_continue():
            raise RuntimeError('本侧启动已取消')
        self.active = True

    def send_joints_with_deadline(self, side, joints, timeout):
        self.shared.check_commands_allowed()
        return super().send_joints_with_deadline(side, joints, timeout)

    def send_gripper_ratio(self, ratio):
        self.shared.check_commands_allowed()
        return super().send_gripper_ratio(ratio)

    def close(self):
        # The session closes shared resources after both Runtime fences finish.
        self.active = False


class DualLiveSession:
    def __init__(self, config, *, reader_factory=PassiveCANReader, verify_devices=True,
                 transport=None, backend_factory=X1ArmPort):
        self.config = config
        self.transport = transport or SharedX1Connection(config)
        self.reader_factory, self.verify_devices = reader_factory, verify_devices
        self.lock, self.fault_lock = threading.RLock(), threading.Lock()
        self.pending = set()
        self.failed, self.stop_event, self.closed_event = (threading.Event() for _ in range(3))
        self.failure_reason = ''
        self.waiting = threading.Event()
        self.wait_reason = ''
        self.closing, self.close_error = False, ''
        self.worker = None
        self.runtimes = {
            side: Runtime(cfg, backend=backend_factory(self.transport, cfg), reader_factory=reader_factory,
                          on_fault=lambda reason, s=side: self._record_fault(s, reason),
                          on_wait=lambda reason, s=side: self._record_wait(s, reason),
                          resume_allowed=lambda: not self.waiting.is_set() and not self.failed.is_set())
            for side, cfg in config.configs.items()}

    def _record_wait(self, side, reason):
        with self.fault_lock:
            if not self.failed.is_set() and not self.waiting.is_set():
                self.wait_reason = f'{side} 通信暂不可用，双臂等待恢复：{reason}'
                self.transport.inhibited.set()
                self.transport.robot.active = False
                self.waiting.set()

    def _record_fault(self, side, reason):
        # Called under one Runtime's lock; never acquire another Runtime here.
        with self.fault_lock:
            if not self.failed.is_set():
                self.failure_reason = f'{"左" if side == "left" else "右"}臂故障，双臂停止发送：{reason}'
                self.transport.inhibited.set()
                self.failed.set()

    def connect(self):
        with self.lock:
            if self.worker is not None or self.closing:
                raise RuntimeError('请先完全断开旧双臂会话')
            if self.verify_devices:
                for cfg in self.config.configs.values():
                    if adapter_serial(cfg.leader_can_interface) != cfg.leader_can_serial:
                        raise RuntimeError(f'{self.config.leader_side(cfg.side)} 主臂 CAN 序列号不匹配')
                    flags = int((Path('/sys/class/net')/cfg.leader_can_interface/'flags').read_text(), 16)
                    if not flags & 1:
                        raise RuntimeError(f'{cfg.leader_can_interface} 尚未启用')
            self.worker = threading.Thread(target=self._run, name='dual-live-supervisor', daemon=True)
            self.worker.start()
            for runtime in self.runtimes.values():
                if self.failed.is_set():
                    break
                runtime.connect()
                runtime._event('arm_pairing', arm_pairing=self.config.arm_pairing,
                               motion_direction=self.config.motion_direction,
                               leader_side=self.config.leader_side(runtime.config.side),
                               robot_side=runtime.config.side,
                               interface=runtime.config.leader_can_interface,
                               usb_serial=runtime.config.leader_can_serial)

    def request_follow(self, sides=SIDES):
        with self.lock:
            if self.closing or self.worker is None or self.failed.is_set():
                raise RuntimeError(self.failure_reason or '请先连接双臂')
            if not sides or any(s not in SIDES for s in sides):
                raise ValueError('invalid follow arm sides')
            for side in sides:
                if self.runtimes[side].snapshot()['state'] not in ('只读', '暂停', '连接中'):
                    raise RuntimeError(f'{side} 当前状态不能启动')
            self.pending.update(sides)

    def _run(self):
        propagated = False
        while not self.stop_event.wait(.01):
            if self.failed.is_set():
                with self.lock:
                    self.pending.clear()
                if not propagated:
                    propagated = True
                    for runtime in self.runtimes.values():
                        runtime._fault(self.failure_reason)
                continue
            if self.waiting.is_set():
                for runtime in self.runtimes.values():
                    runtime._wait_for_transport(self.wait_reason, notify=False)
                ready = True
                for runtime in self.runtimes.values():
                    with runtime.lock:
                        ready = ready and runtime._recovery_ready_locked(time.monotonic())
                        if runtime.resume_follow:
                            try:
                                runtime._fresh_locked(time.monotonic(), require_source=True)
                            except RuntimeError:
                                ready = False
                if ready:
                    with self.fault_lock:
                        if not self.failed.is_set() and not self.stop_event.is_set():
                            self.transport.inhibited.clear()
                            self.waiting.clear()
                            self.wait_reason = ''
                continue
            with self.lock:
                if not self.pending or self.closing:
                    continue
                ready = True
                for side in self.pending:
                    runtime = self.runtimes[side]
                    with runtime.lock:
                        if runtime.state not in ('只读', '暂停'):
                            ready = False
                            break
                        try:
                            runtime._fresh_locked(time.monotonic(), require_source=True)
                        except RuntimeError:
                            ready = False
                            break
                if ready:
                    sides, self.pending = tuple(self.pending), set()
                    for side in sides:
                        try:
                            self.runtimes[side].follow()
                        except Exception as exc:
                            self.runtimes[side]._fault(f'双臂启动失败: {exc}')
                            break

    def pause(self, sides=SIDES):
        with self.lock:
            self.pending.difference_update(sides)
            for side in sides:
                self.runtimes[side].pause()

    def close(self):
        with self.lock:
            if self.closing:
                return
            self.closing = True
            self.pending.clear()
            self.transport.inhibited.set()
            self.stop_event.set()
            for runtime in self.runtimes.values():
                runtime.close()
        def finish():
            try:
                if self.worker is not None:
                    self.worker.join()
                for runtime in self.runtimes.values():
                    while not runtime.closed_event.wait(.05):
                        if runtime.snapshot()['state'] == '关闭失败':
                            raise RuntimeError(runtime.snapshot()['reason'])
                self.transport.close()
                self.closed_event.set()
            except Exception as exc:
                self.close_error = str(exc)
        threading.Thread(target=finish, name='dual-live-close', daemon=True).start()

    def status(self):
        result = dict(mode='dual-live', pid=os.getpid(), wall_time_ns=time.time_ns(),
                      arm_pairing=self.config.arm_pairing,
                      motion_direction=self.config.motion_direction,
                      failure_reason=self.failure_reason, wait_reason=self.wait_reason, closing=self.closing, arms={})
        with self.lock:
            pending = self.pending.copy()
        now = time.monotonic()
        for side, runtime in self.runtimes.items():
            snap = runtime.snapshot()
            info = {k: snap[k] for k in ('state','reason','trajectory_mode','mapping_mode','acquiring',
                    'transport_waiting','resume_follow',
                    'leader_hz','feedback_hz','command_hz','requested_command_hz','last_command_rpc_s',
                    'last_command_rpc_error','leader_input_status','leader_rx','log_path','log_error',
                    'gripper_feedback','gripper_feedback_error','log_dropped')}
            leader, feedback, grip = snap['leader'], snap['feedback'], snap['gripper']
            info.update(pending_follow=side in pending,
                        leader_side=self.config.leader_side(side), robot_side=side,
                        interface=runtime.config.leader_can_interface,
                        leader_age_s=now-leader.received_at if leader else None,
                        leader_joints=list(leader.joints) if leader else None,
                        feedback_joints=feedback.joints.tolist() if feedback else None,
                        feedback_age_s=now-feedback.source_advanced_at if feedback and feedback.source_advanced_at is not None else None,
                        last_command=snap['last_command'].tolist() if snap['last_command'] is not None else None,
                        gripper_opening_m=grip[0] if grip else None,
                        gripper_age_s=now-grip[1] if grip else None)
            result['arms'][side] = info
        return result
