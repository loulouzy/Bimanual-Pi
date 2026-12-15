"""Single-arm runtime; device I/O, solver and commands use separate workers."""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import math
import threading
import time
import numpy as np

from .can_reader import LeaderSample, PassiveCANReader, adapter_serial
from .eventlog import EventLog
from .kinematics import WristMapper, vector
from .robot import DemoRobot, X1Robot, FeedbackUnavailable, is_transport_timeout
from .smoothing import CommandCadence, ReferenceBlend
from .trajectory import JointStep, OnlineJointPlanner, TrajectoryPlanningError, TrajectoryLimitError, require_ruckig

# Measured encoder/compliance overshoot tolerated when seeding an initial
# command from hardware feedback near a joint stop (e.g. X1 J2/J3 at 0.0).
FEEDBACK_BOUNDARY_TOLERANCE_RAD = 0.03


@dataclass(frozen=True)
class Feedback:
    joints: np.ndarray
    received_at: float
    latency_s: float
    source_timestamp_ns: int | None
    source_advanced_at: float | None


@dataclass(frozen=True)
class Preview:
    target: np.ndarray
    desired_rotation: np.ndarray
    solve_error_rad: float
    source_received_at: float
    source_sequence: int
    solved_at: float


class RateLimiter:
    """Bound target velocity and velocity change; fault if limits would be crossed."""
    def __init__(self, position, max_speed, max_accel, limits, response_time=None):
        self.response_time = response_time
        self.position = vector(position).copy()
        self.velocity = np.zeros(6)
        self.max_speed = vector(max_speed)
        self.max_accel = vector(max_accel)
        self.limits = np.asarray(limits, dtype=float)
        if np.any(self.position < self.limits[:, 0] - 1e-9) or np.any(self.position > self.limits[:, 1] + 1e-9):
            raise ValueError('initial position exceeds limits')
        self.position = np.clip(self.position, self.limits[:, 0], self.limits[:, 1])

    def step(self, desired, dt):
        desired = vector(desired)
        if not math.isfinite(dt) or dt <= 0 or dt > 0.1:
            raise ValueError('control period over 100 ms or invalid')
        if np.any(desired < self.limits[:, 0]) or np.any(desired > self.limits[:, 1]):
            raise ValueError('desired position exceeds limits')
        delta = desired - self.position
        # Do not amplify numerical rest-position noise through sqrt braking.
        settled = (np.abs(delta) <= 1e-9) & (np.abs(self.velocity) <= 1e-9)
        self.position[settled] = desired[settled]
        self.velocity[settled] = 0.
        delta[settled] = 0.
        braking_speed = np.sqrt(2 * self.max_accel * np.abs(delta))
        wanted = np.sign(delta) * np.minimum(self.max_speed, braking_speed)
        if self.response_time is not None:
            # Proportional approach avoids bang-bang corrections near the
            # target. Velocity and acceleration bounds remain enforced.
            wanted = np.sign(delta) * np.minimum(np.abs(wanted), np.abs(delta) / self.response_time)
        change = np.clip(wanted - self.velocity, -self.max_accel * dt, self.max_accel * dt)
        velocity = np.clip(self.velocity + change, -self.max_speed, self.max_speed)
        position = self.position + velocity * dt
        if np.any(position < self.limits[:, 0]) or np.any(position > self.limits[:, 1]):
            raise ValueError('deceleration would cross a joint limit')
        self.position, self.velocity = position, velocity
        return position.copy()

    def propose(self, desired, dt):
        # Startup candidates obey the same bounds but only advance on ACK.
        candidate = RateLimiter(self.position, self.max_speed, self.max_accel,
                                self.limits, self.response_time)
        candidate.velocity = self.velocity.copy()
        position = candidate.step(desired, dt)
        return JointStep(position, candidate.velocity.copy(),
                         (candidate.velocity-self.velocity)/dt, dt, 0.)

    def commit(self, step):
        self.position, self.velocity = step.position.copy(), step.velocity.copy()


class TrackingErrorMonitor:
    def __init__(self, threshold, grace):
        self.threshold, self.grace, self.since = threshold, grace, None

    def check(self, error, now):
        if error <= self.threshold:
            self.since = None
            return
        if self.since is None:
            self.since = now
        if error > max(.5, self.threshold) or now-self.since >= self.grace:
            raise RuntimeError(f'关节跟踪误差 {math.degrees(error):.1f}°，持续 {now-self.since:.2f}s，超过允许范围')


class Runtime:
    def __init__(self, config, *, demo=False, backend=None, reader_factory=PassiveCANReader,
                 simulated_leader_mode='sine', on_fault=None, on_wait=None, resume_allowed=lambda: True):
        if simulated_leader_mode not in ('sine', 'manual'):
            raise ValueError('unknown simulated leader mode')
        self.config, self.demo = config, demo
        self.on_fault = on_fault
        self.on_wait, self.resume_allowed = on_wait, resume_allowed
        self.transport_waiting = False
        self.resume_follow = False
        self.recovery_samples = deque(maxlen=100)
        if config.trajectory_mode == 'ruckig':
            require_ruckig()  # Fail before connecting to or activating a device.
        self.simulated_leader_mode = simulated_leader_mode
        self.simulated_offsets = np.zeros(6)
        self.backend = backend or (DemoRobot() if demo else X1Robot(config.robot_address, config.rpc_timeout_s, config.feedback_ssh_host,
                                                                 config.side if config.enable_live_gripper else None, controlled_side=config.side,
                                                                 feedback_timeout_s=config.feedback_timeout_s,
                                                                 feedback_rate_hz=config.feedback_rate_hz or config.rate_hz,
                                                                 command_rpc_timeout_s=config.command_rpc_timeout_s,
                                                                 gripper_direct_targets=config.gripper_direct_targets,
                                                                 recover_feedback_on_timeout=config.wait_on_transport_timeout))
        if config.simulation_only and not self.backend.simulated:
            raise ValueError('此配置仅用于仿真，不能连接Bimanual-π实机')
        if self.demo and not self.backend.simulated:
            raise ValueError('模拟主臂不能驱动Bimanual-π实机')
        self.reader_factory = reader_factory
        self.lock = threading.RLock()
        self.command_lock = threading.Lock()
        self.gripper_command_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.closed_event = threading.Event()
        self.closed_event.set()
        self.state = '未连接'
        self.reason = ''
        self.leader = self.feedback = self.preview = self.mapper = None
        self.gripper = None
        self.gripper_feedback = None
        self.gripper_feedback_error = ''
        self.last_command = None
        self.last_command_rpc_s = None
        self.last_command_rpc_error = False
        self.reference_blend = None
        self.joint_planner = None
        self.acquiring = False
        self.follow_waiting = False
        self._budget_waiting = False
        self.lead_holding = False
        self.command_cadence = CommandCadence(config.rate_hz, adaptive=config.adaptive_command_rate,
                                             initial_hz=config.command_initial_hz,
                                             utilization=config.command_utilization)
        self.post_limit_error = None
        self.reader = None
        self.generation = 0
        self.threads = []
        self.event_log = None
        self.leader_times, self.feedback_times, self.command_times = (deque(maxlen=300) for _ in range(3))

    def _event(self, name, **data):
        if self.event_log is not None:
            self.event_log.log(name, **data)

    def _spawn(self, target, name):
        thread = threading.Thread(target=target, name=name, daemon=True)
        self.threads.append(thread)
        thread.start()

    def _fault(self, reason):
        with self.lock:
            if self.state in ('未连接', '断开中', '停止中', '故障'):
                return
            self.transport_waiting = self.resume_follow = False
            self.state, self.reason = '停止中', str(reason)
            self.acquiring = False
            self.follow_waiting = False
            self.reference_blend = None
            self.joint_planner = None
            self.generation += 1
            generation = self.generation
            self.mapper = self.preview = None
            self._event('fault', reason=str(reason), generation=generation)
            if self.on_fault is not None:
                self.on_fault(str(reason))
        def finish_fault():
            # A checked command may already be in flight. Only show the final
            # fault state after it finishes; its outcome can remain unknown.
            with self.command_lock, self.gripper_command_lock:
                with self.lock:
                    if self.state == '停止中' and self.generation == generation:
                        self.state = '故障'
        self._spawn(finish_fault, 'fault-fence')

    def _handle_error(self, reason, exc, *, unknown=False):
        if self.config.wait_on_transport_timeout and is_transport_timeout(exc):
            self._wait_for_transport(reason, unknown=unknown)
        else:
            self._fault(reason)

    def _wait_for_transport(self, reason, *, unknown=False, notify=True):
        with self.lock:
            if self.state in ('未连接', '连接中', '断开中', '停止中', '故障'):
                return
            if self.transport_waiting:
                return
            self.resume_follow = self.follow_waiting or self.state in ('准备跟随', '跟随')
            self.transport_waiting = True
            self.recovery_samples.clear()
            self.state, self.reason = '通信暂停中', f'等待通信恢复：{reason}；恢复后自动继续，可点暂停取消'
            self.follow_waiting = False
            self.acquiring = False
            self.mapper = self.preview = self.joint_planner = self.reference_blend = None
            self.generation += 1
            generation = self.generation
            self.backend.active = False
            self.backend.last_gripper_target = None
            self._event('transport_wait', reason=str(reason), unknown_command=unknown,
                        resume_follow=self.resume_follow, generation=generation)
            if notify and self.on_wait is not None:
                self.on_wait(str(reason))
        def finish_wait():
            with self.command_lock, self.gripper_command_lock:
                with self.lock:
                    if self.state == '通信暂停中' and self.generation == generation:
                        self.recovery_samples.clear()  # Only feedback after all in-flight calls finished.
                        self.state = '等待通信'
        self._spawn(finish_wait, 'transport-wait-fence')

    def _recovery_ready_locked(self, now):
        if self.state != '等待通信' or self.feedback is None or self.feedback.source_advanced_at is None:
            return False
        if not 0 <= now-self.feedback.source_advanced_at <= self.config.feedback_timeout_s:
            return False
        samples = list(self.recovery_samples)
        return (len(samples) >= 3 and samples[-1][0]-samples[0][0] >= .25 and
                np.max(np.ptp(np.array([q for _, q in samples]), axis=0)) <= .002)

    def _on_leader(self, sample):
        with self.lock:
            if not self.stop_event.is_set():
                self.leader = sample
                self.leader_times.append(sample.received_at)
                self._event('leader', joints=list(sample.joints), sequence=sample.sequence,
                            received_at=sample.received_at, kernel_timestamps_ns=list(sample.kernel_timestamps_ns))

    def _on_gripper(self, opening, received_at):
        with self.lock:
            self.gripper = (opening, received_at)
            self._event('leader_gripper', opening_m=opening, received_at=received_at)

    def connect(self):
        with self.lock:
            if self.state != '未连接':
                raise RuntimeError('already connected or connecting')
            if not self.demo and not self.config.leader_can_interface:
                raise ValueError('select the leader CAN interface first')
            self.event_log = EventLog(self.config.log_directory)
            self.state, self.reason = '连接中', ''
            self.stop_event.clear()
            self.closed_event.clear()
            self._event('connect_requested', side=self.config.side, demo=self.demo,
                        robot_address=self.config.robot_address, feedback_ssh_host=self.config.feedback_ssh_host,
                        can_interface=self.config.leader_can_interface,
                        backend=type(self.backend).__name__, trajectory_mode=self.config.trajectory_mode,
                        mapping_mode=self.config.mapping_mode, gripper_direct_targets=self.config.gripper_direct_targets,
                        trajectory_max_speed_rad_s=list(self.config.trajectory_max_speed_rad_s),
                        trajectory_max_accel_rad_s2=list(self.config.trajectory_max_accel_rad_s2),
                        trajectory_max_jerk_rad_s3=list(self.config.trajectory_max_jerk_rad_s3),
                        trajectory_sync_margin_s=self.config.trajectory_sync_margin_s)
        self._spawn(self._connect_worker, 'connect')

    def _connect_worker(self):
        try:
            if not self.demo and self.config.leader_can_serial:
                actual = adapter_serial(self.config.leader_can_interface)
                if actual != self.config.leader_can_serial:
                    raise RuntimeError(f'主臂 CAN 序列号不匹配：{actual}，请核对接口')
            while not self.stop_event.is_set():
                try:
                    self.backend.connect()  # Read-only connection; no mode or motion.
                    break
                except Exception as exc:
                    if not self.config.wait_on_transport_timeout or not is_transport_timeout(exc):
                        raise
                    self.backend.close()
                    with self.lock:
                        if self.state != '连接中':
                            return
                        self.reason = f'连接超时，等待自动重连：{exc}'
                        self._event('connect_retry', reason=str(exc))
                    if self.stop_event.wait(1.):
                        return
            if self.stop_event.is_set():
                return
            if self.demo:
                self._spawn(self._demo_leader, 'demo-leader')
            else:
                self.reader = self.reader_factory(self.config.leader_can_interface, self._on_leader,
                                                  self._fault, max_age_s=self.config.input_timeout_s)
                self.reader.on_gripper = self._on_gripper
                self.reader.start()
            with self.lock:
                if self.state != '连接中':
                    return
                self.state = '只读'
                self.reason = ''
                self._event('connected')
            self._spawn(self._poll, 'feedback')
            if hasattr(self.backend, 'read_gripper'):
                self._spawn(self._poll_gripper, 'gripper-feedback')
            self._spawn(self._solve, 'wrist-solver')
            self._spawn(self._command, 'joint-command')
            if (self.backend.simulated or self.config.enable_live_gripper) and hasattr(self.backend, 'send_gripper_ratio'):
                self._spawn(self._command_gripper, 'gripper-command')
        except Exception as exc:
            self._fault(f'连接失败: {exc}')

    def _demo_leader(self):
        start, seq = time.monotonic(), 0
        previous_time = start
        manual_position = np.zeros(6)
        center = np.deg2rad([0., 60., -90., 0., 0., 0.])
        while not self.stop_event.wait(0.02):
            now = time.monotonic()
            # Small, smooth synthetic motion provides a visible preview.
            if self.simulated_leader_mode == 'manual':
                with self.lock:
                    desired = self.simulated_offsets.copy()
                # A mouse click can jump a slider across its entire range.
                # A simulated leader moves toward that input continuously,
                # rather than producing an artificial instantaneous joint jump.
                dt = min(max(now - previous_time, 0.), .1)
                manual_position += np.clip(desired - manual_position, -.8 * dt, .8 * dt)
                delta = manual_position.copy()
            else:
                delta = np.deg2rad([2, 2, 2, 8, 8, 5]) * np.sin((now - start) * np.array([.4,.3,.5,.6,.4,.5]))
            previous_time = now
            seq += 1
            self._on_leader(LeaderSample(tuple(center + delta), seq, now, ()))

    def set_simulated_offsets(self, offsets):
        if not self.demo or self.simulated_leader_mode != 'manual':
            raise RuntimeError('manual simulated leader is not active')
        with self.lock:
            self.simulated_offsets = vector(offsets).copy()

    def _poll_gripper(self):
        # Optional gripper telemetry must never block arm freshness updates.
        while not self.stop_event.is_set():
            try:
                value = self.backend.read_gripper()
                with self.lock:
                    self.gripper_feedback = value
                    self.gripper_feedback_error = ''
                    self._event('gripper_feedback', ratio=value)
            except Exception as exc:
                with self.lock:
                    self.gripper_feedback = None
                    self.gripper_feedback_error = f'夹爪反馈暂不可用：{type(exc).__name__}，正在重试'
                    self._event('gripper_feedback_error', reason=str(exc))
            self.stop_event.wait(.1)

    def _poll(self):
        period = 1 / self.config.rate_hz
        previous_stamp = None
        source_advanced_at = None
        waiting_for_feedback = False
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                reading = self.backend.read_joints(self.config.side)
                q = vector(reading.joints).copy()
                ended = time.monotonic()
                stamp = reading.source_timestamp_ns
                if stamp is None or (previous_stamp is not None and stamp < previous_stamp):
                    source_advanced_at = None
                elif previous_stamp is not None and stamp > previous_stamp:
                    source_advanced_at = ended
                previous_stamp = stamp
                with self.lock:
                    self.feedback = Feedback(q, ended, ended - started, stamp, source_advanced_at)
                    self.feedback_times.append(ended)
                    if self.transport_waiting and source_advanced_at == ended:
                        self.recovery_samples.append((ended, q.copy()))
                        while self.recovery_samples and ended-self.recovery_samples[0][0] > .35:
                            self.recovery_samples.popleft()
                    if waiting_for_feedback:
                        self._event('feedback_recovered')
                        if self.state in ('只读', '暂停') and self.reason.startswith('反馈暂不可用'):
                            self.reason = '反馈已恢复，请对齐参考后开始跟随'
                        waiting_for_feedback = False
                    self._event('feedback', joints=q.tolist(), received_at=ended, rpc_s=ended-started,
                                source_timestamp_ns=stamp, source_advanced_at=source_advanced_at)
            except Exception as exc:
                with self.lock:
                    self.feedback = None
                    self.feedback_times.clear()
                    previous_stamp = source_advanced_at = None
                    self.recovery_samples.clear()
                    if self.config.wait_on_transport_timeout and is_transport_timeout(exc):
                        self._wait_for_transport(f'Bimanual-π状态读取失败: {exc}')
                    elif isinstance(exc, FeedbackUnavailable) and self.state in ('只读', '已对齐', '暂停'):
                        if self.state == '已对齐':
                            self.pause('反馈暂不可用，恢复后请重新对齐参考')
                        else:
                            self.reason = f'反馈暂不可用，等待恢复：{exc}'
                        if not waiting_for_feedback:
                            self._event('feedback_unavailable', reason=str(exc))
                    else:
                        self._fault(f'Bimanual-π状态读取失败: {exc}')
                    waiting_for_feedback = True
                # Continue displaying recovered telemetry after a fault, but
                # never reactivate or send motion as part of recovery.
            self.stop_event.wait(max(0, period - (time.monotonic() - started)))

    def _fresh_locked(self, now, require_source=False):
        if self.leader is None or not 0 <= now - self.leader.received_at <= self.config.input_timeout_s:
            raise FeedbackUnavailable(self._leader_input_status_locked(now))
        if self.feedback is None or not 0 <= now - self.feedback.received_at <= self.config.feedback_timeout_s:
            raise FeedbackUnavailable('Bimanual-π关节反馈缺失或过期')
        if require_source and (self.feedback.source_advanced_at is None or
                               not 0 <= now - self.feedback.source_advanced_at <= self.config.feedback_timeout_s):
            raise FeedbackUnavailable('Bimanual-π反馈源时间戳缺失、未前进或过期')

    def _leader_input_status_locked(self, now):
        if self.leader is not None:
            age = now-self.leader.received_at
            if 0 <= age <= self.config.input_timeout_s:
                return f'六轴数据有效，最近完整帧 {age*1000:.0f} ms 前（静止数据同样有效）'
            return f'Piper 主臂数据已过期：最近完整帧 {age:.2f} s 前；等待 CAN 新帧'
        if self.reader is not None and hasattr(self.reader, 'diagnostics'):
            status = self.reader.diagnostics(now)
            missing = [key for key, count in status['joint_frame_counts'].items() if count == 0]
            if len(missing) == 3:
                return f'Piper 主臂尚未收到关节帧（{self.config.leader_can_interface}），请检查主臂发送与 CAN 链路'
            return 'Piper 主臂尚未组装出完整六轴数据；'+(
                '未收到 '+ '/'.join(missing) if missing else '三组关节帧未在 50 ms 内到齐')
        return 'Piper 主臂尚未收到完整六轴数据；等待 CAN 新帧'

    def _initial_command_from_feedback_locked(self, joints, limits):
        q = vector(joints).copy()
        excess = np.maximum(limits[:, 0] - q, q - limits[:, 1])
        worst_index = int(np.argmax(excess))
        worst = float(excess[worst_index])
        if worst > FEEDBACK_BOUNDARY_TOLERANCE_RAD:
            raise ValueError(
                f'实测关节 J{worst_index + 1} 超出限位 {worst:.4f} rad'
                f'（超过边界容差 {FEEDBACK_BOUNDARY_TOLERANCE_RAD:.3f} rad）'
            )
        clamped = np.clip(q, limits[:, 0], limits[:, 1])
        if worst > 1e-9:
            self._event('feedback_boundary_clamped',
                        joint_index=worst_index + 1,
                        excess_rad=worst,
                        measured=q.tolist(),
                        clamped=clamped.tolist())
        return clamped

    def align(self):
        with self.lock:
            if self.state not in ('只读', '暂停'):
                raise RuntimeError('请在只读或暂停状态对齐')
            self._fresh_locked(time.monotonic())
            mapper = WristMapper(self.config.side, self.config.first_three_scale,
                                 self.config.leader_to_x1_base_rpy_deg,
                                 self.config.max_orientation_error_rad,
                                 float('inf') if self.config.simulation_only or self.config.continuous_follow else self.config.max_solver_step_rad,
                                 best_effort=self.config.simulation_only or self.config.continuous_follow,
                                 motion_direction=self.config.motion_direction)
            initial_follower = self._initial_command_from_feedback_locked(self.feedback.joints, mapper.x1.limits)
            if self.config.mapping_mode == 'absolute':
                # Fixed calibration, independent of where either arm happens
                # to be when Start is pressed. Seed only the wrist IK branch.
                mapper.align(self.config.leader_reference_rad, self.config.follower_reference_rad)
                mapper.previous = initial_follower.copy()
            else:
                mapper.align(self.leader.joints, initial_follower)
            self.mapper, self.preview = mapper, None
            self.follow_waiting = False
            self.reference_blend = None
            self.joint_planner = None
            self.last_command = initial_follower.copy()
            self.post_limit_error = None
            self.generation += 1
            self.state, self.reason = '已对齐', ''
            self._event('fixed_mapping' if self.config.mapping_mode == 'absolute' else 'align',
                        leader=list(self.leader.joints), follower=self.feedback.joints.tolist(),
                        leader_reference=list(self.config.leader_reference_rad) if self.config.mapping_mode == 'absolute' else None,
                        follower_reference=list(self.config.follower_reference_rad) if self.config.mapping_mode == 'absolute' else None,
                        base_rpy_deg=list(self.config.leader_to_x1_base_rpy_deg),
                        first_three_scale=list(self.config.first_three_scale),
                        motion_direction=self.config.motion_direction)

    def _solve(self):
        last_seq, last_generation = -1, -1
        period = 1 / self.config.rate_hz
        for _ in self._ticks(period):
            with self.lock:
                if self.transport_waiting:
                    if not self._recovery_ready_locked(time.monotonic()) or not self.resume_allowed():
                        continue
                    resume = self.resume_follow
                    self.transport_waiting = self.resume_follow = False
                    self.state, self.reason = '暂停', '通信已恢复，重新从实测姿态平滑接合'
                    self.follow_waiting = resume
                    self._event('transport_recovered', resume_follow=resume)
                if self.follow_waiting and self.state in ('只读', '暂停'):
                    try:
                        self._fresh_locked(time.monotonic(), require_source=True)
                    except RuntimeError as exc:
                        self.reason = f'等待新鲜输入与反馈：{exc}；收到后自动开始，可点暂停取消'
                        continue
                    try:
                        if self.config.mapping_mode == 'absolute':
                            self.follow()
                        else:
                            self.align_and_follow()
                    except Exception as exc:
                        self._fault(f'启动主从跟随失败: {exc}')
                    continue
                if self.state not in ('已对齐', '准备跟随', '跟随') or self.mapper is None:
                    continue
                if self.config.pause_on_input_loss and not self.backend.simulated and (self.leader is None or
                        time.monotonic() - self.leader.received_at > self.config.input_timeout_s):
                    self.pause('主臂数据中断，已暂停发送；数据恢复后点“对齐参考”再“开始跟随”')
                    continue
                if (self.config.simulation_only or self.config.continuous_follow) and (self.leader is None or
                        time.monotonic() - self.leader.received_at > self.config.input_timeout_s):
                    self.reason = '等待主臂新数据；保持最后目标，恢复输入后继续跟随'
                    continue
                try:
                    self._fresh_locked(time.monotonic(), require_source=self.state in ('准备跟随', '跟随'))
                except RuntimeError as exc:
                    self._handle_error(str(exc), exc)
                    continue
                leader, mapper, generation = self.leader, self.mapper, self.generation
                if last_seq == leader.sequence and last_generation == generation:
                    continue
            try:
                solve_started = time.monotonic()
                result = mapper.solve(leader.joints)
                solved_at = time.monotonic()
                with self.lock:
                    if self.generation == generation and self.mapper is mapper and self.state in ('已对齐', '准备跟随', '跟随'):
                        self.preview = Preview(result.target.copy(), result.desired_rotation.copy(),
                                               result.orientation_error_rad, leader.received_at,
                                               leader.sequence, solved_at)
                        self._event('preview', target=result.target.tolist(), solve_error_rad=result.orientation_error_rad,
                                    source_sequence=leader.sequence, source_received_at=leader.received_at,
                                    solve_duration_s=solved_at-solve_started)
                        last_seq, last_generation = leader.sequence, generation
            except Exception as exc:
                with self.lock:
                    if self.generation == generation:
                        self._fault(f'姿态补偿失败: {exc}')

    def align_and_follow(self):
        """Capture and prepare the reference atomically, without a GUI-tick race."""
        with self.lock:
            self.align()
            result = self.mapper.solve(self.leader.joints)
            self.preview = Preview(result.target.copy(), result.desired_rotation.copy(),
                                   result.orientation_error_rad, self.leader.received_at,
                                   self.leader.sequence, time.monotonic())
            self.follow()

    def follow(self):
        with self.lock:
            if not self.backend.simulated and not self.config.live_motion_verified:
                raise RuntimeError('现场验证尚未启用；请先完成只读和预览检查')
            if self.config.mapping_mode == 'absolute' and self.state in ('只读', '暂停'):
                try:
                    self._fresh_locked(time.monotonic(), require_source=True)
                except RuntimeError as exc:
                    if not self.follow_waiting:
                        self._event('follow_waiting', reason=str(exc))
                    self.follow_waiting = True
                    self.reason = f'等待新鲜输入与反馈：{exc}；收到后自动开始，可点暂停取消'
                    return
                self.align()  # Initialize the fixed mapping, not a new relative zero.
                result = self.mapper.solve(self.leader.joints)
                self.preview = Preview(result.target.copy(), result.desired_rotation.copy(), result.orientation_error_rad,
                                       self.leader.received_at, self.leader.sequence, time.monotonic())
            if self.state != '已对齐' or self.preview is None:
                raise RuntimeError('请先对齐并等待有效预览')
            now = time.monotonic()
            self._fresh_locked(now, require_source=True)
            if now - self.preview.source_received_at > self.config.input_timeout_s:
                raise RuntimeError('补偿预览已过期')
            if self.config.mapping_mode != 'absolute' and np.max(np.abs(self.preview.target - self.feedback.joints)) > self.config.max_tracking_error_rad:
                raise RuntimeError('预览目标与实测关节差距过大，请重新对齐')
            self.state, self.reason = '准备跟随', ''
            self._event('follow_requested', generation=self.generation)
            generation = self.generation
        self._spawn(lambda: self._activate(generation), 'activate')

    def _activate(self, generation):
        try:
            with self.command_lock, self.gripper_command_lock:
                with self.lock:
                    if self.generation != generation or self.state != '准备跟随':
                        return
                def should_continue():
                    with self.lock:
                        return self.generation == generation and self.state == '准备跟随' and not self.stop_event.is_set()
                self.backend.activate(should_continue=should_continue)
                with self.lock:
                    if self.generation != generation or self.state != '准备跟随':
                        return
                    now = time.monotonic()
                    self._fresh_locked(now, require_source=True)
                    if self.preview is None or now - self.preview.source_received_at > self.config.input_timeout_s:
                        raise FeedbackUnavailable('激活后预览已过期')
                    if self.config.mapping_mode != 'absolute' and np.max(np.abs(self.preview.target - self.feedback.joints)) > self.config.max_tracking_error_rad:
                        raise RuntimeError('激活后目标与反馈差距过大')
                    self.last_command = self._initial_command_from_feedback_locked(self.feedback.joints, self.mapper.x1.limits)
                    self.joint_planner = None
                    self.acquiring = self.config.mapping_mode == 'absolute'
                    self.lead_holding = False
                    self.state = '跟随'
                    self._event('following', generation=generation)
        except Exception as exc:
            with self.lock:
                if self.generation == generation and self.state == '准备跟随':
                    self._handle_error(f'激活控制失败: {exc}（模式可能已部分切换）', exc, unknown=True)

    def pause(self, reason=None):
        with self.lock:
            if self.transport_waiting:
                self.resume_follow = False
                self.follow_waiting = False
                self.reason = '已取消自动继续；等待通信恢复，恢复后保持暂停'
                self._event('transport_resume_cancelled')
                return
            if self.follow_waiting or self.state in ('已对齐', '准备跟随', '跟随'):
                self.state = '暂停中'
                self.follow_waiting = False
                self.acquiring = False
                self.reference_blend = None
                self.joint_planner = None
                self.reason = '正在停止发送，等待在途命令结束'
                self.mapper = self.preview = None
                self.generation += 1
                generation = self.generation
                self._event('pause_requested', generation=generation)
            else:
                return
        def finish_pause():
            # Fence off any command or mode transition that was already in flight.
            with self.command_lock, self.gripper_command_lock:
                with self.lock:
                    if self.state == '暂停中' and self.generation == generation:
                        self.state = '暂停'
                        self.reason = reason or '已停止发送；机器人实际停止状态需由控制器确认'
        self._spawn(finish_pause, 'pause-fence')

    def _resync_locked(self, reason):
        if self.config.mapping_mode == 'absolute':
            raise RuntimeError('固定映射禁止自动重写主从零位')
        self._fresh_locked(time.monotonic(), require_source=True)
        previous_command = self.last_command.copy()
        mapper = WristMapper(self.config.side, self.config.first_three_scale,
                             self.config.leader_to_x1_base_rpy_deg,
                             self.config.max_orientation_error_rad, float('inf'), best_effort=True,
                             motion_direction=self.config.motion_direction)
        initial_follower = self._initial_command_from_feedback_locked(self.feedback.joints, mapper.x1.limits)
        mapper.align(self.leader.joints, initial_follower)
        q = mapper.reference[1].copy()
        desired = mapper.x1.forward(q)[:3, :3]
        self.mapper = mapper
        self.generation += 1  # Discard any solution computed against the old anchor.
        self.preview = Preview(q.copy(), desired, 0., self.leader.received_at,
                               self.leader.sequence, time.monotonic())
        if self.config.continuous_resync:
            self.reference_blend = ReferenceBlend(previous_command-q, time.monotonic(), self.config.resync_duration_s)
            command = previous_command
        else:
            self.reference_blend = None
            command = q
        self.last_command = command.copy()
        self._event('automatic_resync', reason=reason, leader=list(self.leader.joints), follower=q.tolist(),
                    mode='continuous' if self.config.continuous_resync else 'instant',
                    command_before=previous_command.tolist(), command_after=command.tolist(),
                    duration_s=self.config.resync_duration_s if self.config.continuous_resync else 0.)
        return command

    def _ticks(self, period):
        """Run the latest sample after an overrun, then restart the cadence.

        Never enqueue missed periods. A slow RPC already consumed the period;
        adding another full sleep would amplify transport jitter.
        """
        interval = lambda: period() if callable(period) else period
        deadline = time.monotonic() + interval()
        while not self.stop_event.wait(max(0., deadline-time.monotonic())):
            yield
            deadline += interval()
            now = time.monotonic()
            if deadline <= now:
                deadline = now

    def _command_gripper(self):
        for _ in self._ticks(.1):
            generation = None
            try:
                with self.gripper_command_lock:
                    with self.lock:
                        generation = self.generation
                        now = time.monotonic()
                        if self.state != '跟随' or self.gripper is None:
                            continue
                        opening, received = self.gripper
                        if not 0 <= now-received <= self.config.input_timeout_s:
                            continue
                        if self.leader is None or now-self.leader.received_at > self.config.input_timeout_s:
                            continue
                        self._fresh_locked(now, require_source=True)
                        ratio = float(np.clip(opening / self.config.leader_gripper_full_open_m, 0., 1.))
                    accepted = self.backend.send_gripper_ratio(ratio)
                    self._event('gripper_command', leader_opening_m=opening, ratio=ratio,
                                source_received_at=received,
                                sdk_target=getattr(self.backend, 'last_gripper_target', None),
                                accepted=accepted,
                                direct_target=self.config.gripper_direct_targets)
            except Exception as exc:
                with self.lock:
                    if self.state == '跟随' and self.generation == generation:
                        self._handle_error(f'夹爪发送失败: {exc}（命令执行状态可能未知）', exc, unknown=True)

    def _command(self):
        limiter, generation, last_time = None, -1, None
        input_waiting = False
        for _ in self._ticks(lambda: self.command_cadence.period):
            send_started = None
            planned_step = None
            acquisition_complete = False
            minimum_command_budget = min(.02, self.config.command_rpc_timeout_s or self.config.rpc_timeout_s)
            try:
                with self.lock:
                    if self.state != '跟随':
                        limiter, last_time = None, None
                        input_waiting = False
                        continue
                    if generation != self.generation or limiter is None:
                        generation = self.generation
                        tracking = TrackingErrorMonitor(self.config.max_tracking_error_rad, self.config.tracking_error_grace_s)
                        limiter = RateLimiter(self.last_command, self.config.max_speed_rad_s,
                                              self.config.max_accel_rad_s2, self.mapper.x1.limits,
                                              response_time=.08 if self.config.simulation_only or self.config.continuous_follow else None)
                        # Start with one normal bounded sample. A microsecond
                        # scheduling interval creates near-zero derivatives that
                        # can make the next Ruckig calculation ill-conditioned.
                        last_time = time.monotonic() - self.command_cadence.period
                with self.command_lock:
                    with self.lock:
                        now = time.monotonic()
                        if self.state != '跟随' or self.generation != generation:
                            continue
                        if self.config.pause_on_input_loss and not self.backend.simulated and (self.leader is None or
                                now - self.leader.received_at > self.config.input_timeout_s):
                            self.pause('主臂数据中断，已暂停发送；数据恢复后点“对齐参考”再“开始跟随”')
                            continue
                        if (self.config.simulation_only or self.config.continuous_follow) and (self.leader is None or
                                now - self.leader.received_at > self.config.input_timeout_s or
                                self.preview is None or
                                now - self.preview.source_received_at > self.config.input_timeout_s):
                            self.reason = '等待主臂新数据；保持最后目标，恢复输入后继续跟随'
                            if self.leader is None or now-self.leader.received_at > self.config.input_timeout_s:
                                input_waiting = True
                            limiter.velocity[:] = 0.
                            self.joint_planner = None  # No derivative state is extrapolated across a data gap.
                            if self.config.mapping_mode == 'absolute':
                                self.acquiring = True
                            last_time = now
                            continue
                        self._fresh_locked(now, require_source=True)
                        if self.preview is None or now - self.preview.source_received_at > self.config.input_timeout_s:
                            raise RuntimeError('姿态补偿结果过期')
                        resync_reason = ('输入中断后恢复，按实际姿态重新接合'
                                         if input_waiting and self.config.auto_resync and self.config.mapping_mode != 'absolute' else None)
                        input_waiting = False
                        if not self.config.simulation_only:
                            tracking_error = float(np.max(np.abs(self.feedback.joints - self.last_command)))
                            if (self.config.continuous_resync or self.config.mapping_mode == 'absolute') and tracking_error > max(.5, self.config.max_tracking_error_rad):
                                raise RuntimeError(f'关节跟踪误差 {math.degrees(tracking_error):.1f}° 超过硬停止门限')
                            try:
                                tracking.check(tracking_error, now)
                            except RuntimeError as exc:
                                if self.config.mapping_mode == 'absolute':
                                    pass  # Handle lag by pacing the trajectory, never by changing the zero.
                                elif not self.config.auto_resync:
                                    raise
                                elif not (self.config.continuous_resync and self.reference_blend is not None and self.reference_blend.active(now)):
                                    resync_reason = str(exc)
                        command = (self.preview.target.copy() if self.config.simulation_only or self.config.direct_joint_targets
                                   else limiter.step(self.preview.target, now - last_time))
                        if self.config.continuous_resync and self.reference_blend is not None:
                            command += self.reference_blend.offset(now)
                            command = np.clip(command, self.mapper.x1.limits[:, 0], self.mapper.x1.limits[:, 1])
                        mapped_target = command.copy()
                        if self.config.trajectory_mode == 'ruckig':
                            if self.joint_planner is None:
                                self.joint_planner = OnlineJointPlanner(
                                    self.last_command, self.config.trajectory_max_speed_rad_s,
                                    self.config.trajectory_max_accel_rad_s2,
                                    self.config.trajectory_max_jerk_rad_s3, self.mapper.x1.limits,
                                    synchronization_margin_s=self.config.trajectory_sync_margin_s)
                            planner = self.joint_planner
                            # A delayed RPC must not advance through a backlog
                            # of trajectory time and cause a large catch-up step.
                            plan_dt = min(max(now-last_time, 1e-6), self.command_cadence.period)
                            planned_step = planner.propose(mapped_target, plan_dt)
                            command = planned_step.position.copy()
                        elif self.config.mapping_mode == 'absolute':
                            # Legacy follows directly once engaged. Startup,
                            # input recovery and a target beyond the hardware
                            # lead window first approach with bounded p/v.
                            if (self.acquiring or self.joint_planner is not None or
                                    np.max(np.abs(mapped_target-self.feedback.joints)) > self.config.absolute_max_command_lead_rad):
                                if not self.acquiring:
                                    self._event('absolute_reacquiring', reason='目标超出从臂跟随窗口')
                                self.acquiring = True
                                if self.joint_planner is None:
                                    self.joint_planner = RateLimiter(
                                        self.last_command, self.config.max_speed_rad_s,
                                        self.config.max_accel_rad_s2, self.mapper.x1.limits, response_time=.08)
                                planner = self.joint_planner
                                plan_dt = min(max(now-last_time, 1e-6), self.command_cadence.period)
                                planned_step = planner.propose(mapped_target, plan_dt)
                                command = planned_step.position.copy()
                        guarded_target = (command if self.config.continuous_resync or self.config.trajectory_mode == 'ruckig'
                                          else self.preview.target)
                        if self.config.mapping_mode == 'absolute':
                            lead = float(np.max(np.abs(command-self.feedback.joints)))
                            holding = lead > self.config.absolute_max_command_lead_rad
                            if holding != self.lead_holding:
                                self._event('trajectory_lead_hold' if holding else 'trajectory_lead_resumed', lead_rad=lead)
                            self.lead_holding = holding
                            if holding:
                                command = self.last_command.copy()
                                planned_step = None  # Freeze virtual trajectory time until hardware catches up.
                            acquisition_complete = (self.acquiring and not holding and
                                np.max(np.abs(self.preview.target-self.feedback.joints)) <= self.config.acquire_tolerance_rad and
                                (self.config.trajectory_mode == 'ruckig' or
                                 (planned_step is not None and np.max(np.abs(command-mapped_target)) <= 1e-6 and
                                  np.max(np.abs(planned_step.velocity)) <= 1e-4)))
                        elif self.config.auto_resync and np.max(np.abs(guarded_target-self.feedback.joints)) > .25:
                            resync_reason = '目标偏离实际关节超过 0.25 rad，重新同步参考'
                        if resync_reason is not None:
                            command = self._resync_locked(resync_reason)
                            generation = self.generation
                            limiter = None
                            mapped_target = command.copy()
                            if self.config.trajectory_mode == 'ruckig':
                                # Keep p/v/a through a reference change. A new
                                # target must not restart the trajectory at rest.
                                planned_step = planner.propose(mapped_target, plan_dt)
                                command = planned_step.position.copy()
                        if self.config.simulation_only:
                            self.reason = ('仿真在关节限位内跟随最接近姿态；请查看补偿误差'
                                           if self.preview.solve_error_rad > self.config.max_orientation_error_rad
                                           else '仿真直接跟随：无软件速度／加速度限制')
                        elif self.config.continuous_follow:
                            self.reason = ('真机 Ruckig 在线轨迹跟随：保留位置／速度／加速度状态'
                                           if self.config.trajectory_mode == 'ruckig' else
                                           '真机直接跟随：无客户端关节速度／加速度限制'
                                           if self.config.direct_joint_targets else
                                           '真机连续跟随；关节目标受限位、速度和加速度约束')
                        if self.config.mapping_mode == 'absolute':
                            self.reason = ('从臂正在平滑接近主臂对应姿态；固定映射不改变零位' if self.acquiring else
                                           '固定映射主从跟随；无需逐次对齐参考')
                            if self.lead_holding:
                                self.reason = '等待从臂追上已接受目标，固定映射保持不变'
                        if planned_step is not None and planned_step.boundary_braking:
                            self.reason = '接近关节边界，连续制动后重新规划主臂目标'
                        if resync_reason is not None:
                            self.reason = ('正在连续修正主从参考，保持目标连续' if self.config.continuous_resync
                                           else '已自动同步实际关节参考，继续跟随')
                        elif self.config.continuous_resync and self.reference_blend is not None and self.reference_blend.active(now):
                            self.reason = '正在连续修正主从参考，保持目标连续'
                        error = self.mapper.orientation_error(command, self.preview.desired_rotation)
                        source_sequence = self.preview.source_sequence
                        command_timeout = self.config.rpc_timeout_s
                        command_expires_at = None
                        if self.config.command_rpc_timeout_s is not None:
                            command_expires_at = min(self.preview.source_received_at+self.config.input_timeout_s,
                                                     self.feedback.source_advanced_at+self.config.feedback_timeout_s)-.01
                            command_timeout = min(self.config.command_rpc_timeout_s, command_expires_at-time.monotonic())
                            if command_timeout < minimum_command_budget:
                                self.reason = '等待新鲜输入与反馈；当前剩余时间不足以发送新命令'
                                if not self._budget_waiting:
                                    self._event('command_budget_wait', remaining_s=command_timeout,
                                                minimum_s=minimum_command_budget, source_sequence=source_sequence)
                                self._budget_waiting = True
                                last_time = now
                                continue
                        self._budget_waiting = False
                        side = self.config.side
                        last_time = now
                        self._event('command_attempt', target=command.tolist(), source_sequence=source_sequence,
                                    generation=generation, requested_hz=self.command_cadence.requested_hz,
                                    command_timeout_s=command_timeout,
                                    trajectory_mode=self.config.trajectory_mode,
                                    mapped_target=mapped_target.tolist(),
                                    preview_age_s=now-self.preview.source_received_at,
                                    feedback_source_age_s=now-self.feedback.source_advanced_at,
                                    trajectory_velocity=planned_step.velocity.tolist() if planned_step else None,
                                    trajectory_acceleration=planned_step.acceleration.tolist() if planned_step else None,
                                    trajectory_sample_dt_s=planned_step.sample_dt if planned_step else None,
                                    trajectory_duration_s=planned_step.duration if planned_step else None,
                                    trajectory_stationary_hold=planned_step.stationary_hold if planned_step else None,
                                    trajectory_sync_padding_s=planned_step.synchronization_padding_s if planned_step else None,
                                    trajectory_reused=planned_step.trajectory_reused if planned_step else None,
                                    trajectory_boundary_braking=planned_step.boundary_braking if planned_step else None,
                                    trajectory_boundary_guard=planned_step.boundary_guard if planned_step else None,
                                    trajectory_solver_attempts=planned_step.solver_attempts if planned_step else None,
                                    reference_correction_offset=(mapped_target-self.preview.target).tolist() if self.config.continuous_resync else None)
                    send_started = time.monotonic()
                    if command_expires_at is not None:
                        command_timeout = min(command_timeout, command_expires_at-send_started)
                        if command_timeout < minimum_command_budget:
                            self._event('command_expired_before_send', source_sequence=source_sequence,
                                        remaining_s=command_timeout, minimum_s=minimum_command_budget)
                            continue
                    if self.config.command_rpc_timeout_s is not None and hasattr(self.backend, 'send_joints_with_deadline'):
                        self.backend.send_joints_with_deadline(side, command, command_timeout)
                    else:
                        self.backend.send_joints(side, command)
                    send_ended = time.monotonic()
                    with self.lock:
                        self.last_command_rpc_s = send_ended-send_started
                        self.last_command_rpc_error = False
                        self.command_cadence.observe(send_ended-send_started)
                        self._event('command_accepted', target=command.tolist(),
                                    post_limit_orientation_error_rad=error, source_sequence=source_sequence,
                                    generation=generation, state_at_response=self.state,
                                    rpc_duration_s=send_ended-send_started, effective_command_timeout_s=command_timeout)
                        if self.state == '跟随' and self.generation == generation:
                            if planned_step is not None and self.joint_planner is planner:
                                planner.commit(planned_step)
                            if acquisition_complete:
                                self.acquiring = False
                                if self.config.trajectory_mode == 'legacy':
                                    self.joint_planner = None
                                self._event('absolute_acquired', target=mapped_target.tolist())
                            self.last_command = command.copy()
                            self.post_limit_error = error
                            self.command_times.append(time.monotonic())
            except Exception as exc:
                if isinstance(exc, (TrajectoryPlanningError, TrajectoryLimitError)):
                    with self.lock:
                        now = time.monotonic()
                        self._event('trajectory_failed', **exc.diagnostics,
                                    source_sequence=self.preview.source_sequence if self.preview else None,
                                    leader_age_s=now-self.leader.received_at if self.leader else None,
                                    preview_age_s=now-self.preview.source_received_at if self.preview else None,
                                    feedback_age_s=now-self.feedback.source_advanced_at
                                    if self.feedback and self.feedback.source_advanced_at is not None else None)
                if send_started is not None:
                    with self.lock:
                        self.last_command_rpc_s = time.monotonic()-send_started
                        self.last_command_rpc_error = True
                        self._event('command_failed', target=command.tolist(), reason=str(exc),
                                    rpc_duration_s=self.last_command_rpc_s, command_timeout_s=command_timeout)
                suffix = '（命令执行状态可能未知）' if send_started is not None else ''
                with self.lock:
                    if self.state == '跟随' and self.generation == generation:
                        self._handle_error(f'控制中断: {exc}{suffix}', exc, unknown=send_started is not None)

    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            def rate(timestamps):
                recent = [value for value in timestamps if now - value <= 2.0]
                return (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else 0.0
            return {'state': self.state, 'reason': self.reason, 'leader': self.leader,
                    'follow_waiting': self.follow_waiting,
                    'transport_waiting': self.transport_waiting, 'resume_follow': self.resume_follow,
                    'leader_input_status': self._leader_input_status_locked(now),
                    'leader_rx': self.reader.diagnostics(now) if self.reader is not None and hasattr(self.reader, 'diagnostics') else None,
                    'gripper': self.gripper, 'gripper_feedback': self.gripper_feedback,
                    'gripper_feedback_error': self.gripper_feedback_error,
                    'feedback': self.feedback, 'preview': self.preview,
                    'last_command': None if self.last_command is None else self.last_command.copy(),
                    'post_limit_error': self.post_limit_error, 'demo': self.demo,
                    'log_path': str(self.event_log.path) if self.event_log else None,
                    'log_dropped': self.event_log.dropped if self.event_log else 0,
                    'log_error': self.event_log.error if self.event_log else None,
                    'leader_hz': rate(self.leader_times), 'feedback_hz': rate(self.feedback_times),
                    'command_hz': rate(self.command_times),
                    'requested_command_hz': self.command_cadence.requested_hz,
                    'last_command_rpc_s': self.last_command_rpc_s,
                    'last_command_rpc_error': self.last_command_rpc_error,
                    'rpc_p80_s': self.command_cadence.rpc_p80_s,
                    'trajectory_mode': self.config.trajectory_mode,
                    'mapping_mode': self.config.mapping_mode, 'acquiring': self.acquiring,
                    'trajectory_velocity': None if self.joint_planner is None else self.joint_planner.velocity.copy(),
                    'reference_correction_active': self.reference_blend is not None and self.reference_blend.active(now)}

    def close(self):
        with self.lock:
            if self.closed_event.is_set() or self.state == '断开中':
                return
            self.generation += 1
            self.transport_waiting = self.resume_follow = False
            self.state = '断开中'
            self.acquiring = False
            self.follow_waiting = False
            self.reference_blend = None
            self.joint_planner = None
            self.mapper = self.preview = None
            self.stop_event.set()
            self._event('close_requested')
        # Do not permit a new Runtime to connect until all old workers and
        # in-flight commands have finished and channels are closed.
        def close_backend():
            try:
                if self.reader is not None:
                    self.reader.close()
                for thread in list(self.threads):
                    if thread is not threading.current_thread():
                        thread.join()
                with self.command_lock, self.gripper_command_lock:
                    self.backend.close()
                if self.event_log is not None:
                    self._event('closed')
                    self.event_log.close()
            except Exception as exc:
                with self.lock:
                    self.state = '关闭失败'
                    self.reason = f'执行端关闭失败，请重试：{exc}'
                    self._event('close_failed', reason=str(exc))
                return
            else:
                with self.lock:
                    self.state = '未连接'
                self.closed_event.set()
        self._spawn(close_backend, 'close-backend')
