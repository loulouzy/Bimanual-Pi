"""Sequential SDK commands; EOF/lease loss cancels activation and all pending targets."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time

import numpy as np

from .core import (models, guard_target, limit_target_delta, PredictionRejected, inference_motion_limits,
                   validate_measured_joints, command_frequency)
from piper_x1_teleop.teleop.robot import X1Robot
from piper_x1_teleop.teleop.runtime import RateLimiter, Runtime
from piper_x1_teleop.teleop.trajectory import TrajectoryPlanningError, require_ruckig

from .tracking_planner import MovingEndpointStep, TrackingJointPlanner


class InputLease:
    def __init__(self):
        self.touch()

    def touch(self):
        self.last_seen = time.monotonic()


class SettledFeedback:
    """Require advancing source stamps and <=0.05rad/s for 100ms after waiting starts."""
    def __init__(self):
        self.previous = None
        self.since = None
        self.ready = False

    def observe(self, readings):
        now = time.monotonic()
        values = {side: (np.asarray(item.joints).copy(), getattr(item, 'source_timestamp_ns', None))
                  for side, item in readings.items()}
        if any(stamp is None for _, stamp in values.values()):
            self.ready = False
            return False
        if self.previous is None:
            self.previous, self.since = values, now
            return False
        if any(values[s][1] < self.previous[s][1] for s in values):
            raise ValueError('等待期间实测反馈时间戳回退')
        if any(values[s][1] == self.previous[s][1] for s in values):
            return self.ready
        moving = any(np.max(np.abs(q - self.previous[s][0])) /
                     ((stamp - self.previous[s][1]) / 1e9) > .05 for s, (q, stamp) in values.items())
        if moving:
            self.since = now
        self.previous = values
        self.ready = not moving and now - self.since >= .1
        return self.ready


def new_planner(position, motion_limits, limits):
    if motion_limits['trajectory']=='ruckig':
        return TrackingJointPlanner(position,motion_limits['effective_speed_rad_s'],
            motion_limits['accel_rad_s2'],motion_limits['jerk_rad_s3'],limits,
            synchronization_margin_s=.005)
    return RateLimiter(position,motion_limits['effective_speed_rad_s'],motion_limits['accel_rad_s2'],limits)


class TrackingErrorGuard:
    """Two-tier tracking check: instant stop past hard ceiling, brief grace on rapid-reversal lag."""

    def __init__(self, threshold_rad, *, grace_s=.25, hard_rad=.22):
        self.threshold = float(threshold_rad)
        self.grace_s = max(0., float(grace_s))
        self.hard = max(self.threshold, float(hard_rad))
        self._since = {}

    def check(self, side, error_rad, now, message):
        error_rad = float(error_rad)
        if error_rad <= self.threshold:
            self._since.pop(side, None)
            return None
        since = self._since.get(side)
        if since is None:
            since = now
            self._since[side] = since
        duration = max(0., now - since)
        if error_rad > self.hard or duration >= self.grace_s:
            raise ValueError(message)
        return dict(event='tracking_error_transient', side=side, tracking_error_rad=error_rad,
                    threshold_rad=self.threshold, hard_rad=self.hard,
                    duration_s=duration, grace_s=self.grace_s)


class SharedRightArmPort(X1Robot):
    """Right-arm teleop backend sharing motion_worker's single X1Robot connection."""

    def __init__(self, robot, gripper_proxy, cfg, leader_side, activate_lock, stopped, emit):
        super().__init__(cfg.robot_address, cfg.rpc_timeout_s, controlled_side='right',
                         gripper_side='right' if cfg.enable_live_gripper else None,
                         command_rpc_timeout_s=cfg.command_rpc_timeout_s,
                         gripper_direct_targets=cfg.gripper_direct_targets)
        self._robot = robot
        self._gripper_proxy = gripper_proxy
        self._cfg = cfg
        self._leader_side = leader_side
        self._activate_lock = activate_lock
        self._stopped = stopped
        self._emit = emit

    def connect(self):
        self.left_arm = self._robot.left_arm
        self.right_arm = self._robot.right_arm
        if self.gripper_side is not None:
            self.gripper = self._gripper_proxy.gripper

    def read_joints(self, side):
        if side != 'right':
            raise ValueError('SharedRightArmPort 仅支持读取右臂反馈')
        return self._robot.read_joints('right')

    def activate(self, should_continue=lambda: True):
        with self._activate_lock:
            if self._stopped.is_set() or not should_continue():
                raise RuntimeError('右臂遥操启动已取消')
            if not self._robot.active:
                self._robot.activate(should_continue=lambda: not self._stopped.is_set() and should_continue())
            self.active = True

    def _check_alive(self):
        if self._stopped.is_set():
            raise RuntimeError('实机执行已停止')

    def send_joints_with_deadline(self, side, joints, timeout):
        self._check_alive()
        rpc_started_ns = time.time_ns()
        result = super().send_joints_with_deadline(side, joints, timeout)
        ack_ns = time.time_ns()
        self._emit(dict(
            event='joint_ack', side='right', target=np.asarray(joints, dtype=float).tolist(),
            rpc_started_ns=rpc_started_ns, ack_ns=ack_ns, ack_monotonic_ns=time.monotonic_ns(),
            trajectory=self._cfg.trajectory_mode, moving_endpoint=False,
            source='leader_teleop', leader_side=self._leader_side,
            interface=self._cfg.leader_can_interface,
        ))
        return result

    def send_joints(self, side, joints):
        self._check_alive()
        rpc_started_ns = time.time_ns()
        result = super().send_joints(side, joints)
        ack_ns = time.time_ns()
        self._emit(dict(
            event='joint_ack', side='right', target=np.asarray(joints, dtype=float).tolist(),
            rpc_started_ns=rpc_started_ns, ack_ns=ack_ns, ack_monotonic_ns=time.monotonic_ns(),
            trajectory=self._cfg.trajectory_mode, moving_endpoint=False,
            source='leader_teleop', leader_side=self._leader_side,
            interface=self._cfg.leader_can_interface,
        ))
        return result

    def send_gripper_ratio(self, ratio):
        self._check_alive()
        rpc_started_ns = time.time_ns()
        sent = super().send_gripper_ratio(ratio)
        ack_ns = time.time_ns()
        self._emit(dict(
            event='gripper_ack' if sent else 'gripper_rate_skipped', side='right',
            sent=bool(sent), requested_ratio=float(ratio),
            target_ratio=(float(self.last_gripper_target) / 1.53
                          if self.last_gripper_target is not None else None),
            rpc_started_ns=rpc_started_ns if sent else None,
            ack_ns=ack_ns if sent else None,
            source='leader_teleop', leader_side=self._leader_side,
        ))
        return sent

    def close(self):
        self.active = False


class RightTwistTeleopBridge:
    """Manage on-demand right-arm Piper teleop during grasp_soda_and_cup within one SDK session."""

    def __init__(self, settings, robot, gripper_proxy, activate_lock, stopped, emit, *,
                 reader_factory=None, verify_can=True):
        from piper_x1_teleop.teleop.can_reader import PassiveCANReader, adapter_serial
        from piper_x1_teleop.teleop.dual_live import load_dual_live_config

        cc_path = Path(settings['collection_config']).resolve()
        cc = json.loads(cc_path.read_text())
        teleop_path = (cc_path.parent / cc.get('teleop_config', '../piper_x1_teleop/config.dual-live.json')).resolve()
        dual_cfg = load_dual_live_config(
            teleop_path, 'ruckig',
            arm_pairing=cc.get('arm_pairing', 'cross_side'),
            motion_direction=cc.get('motion_direction', 'mirror_lateral'),
        )
        self.cfg = dual_cfg.configs['right']
        self.leader_side = dual_cfg.leader_side('right')
        self.arm_pairing = dual_cfg.arm_pairing
        self.motion_direction = dual_cfg.motion_direction
        if verify_can:
            iface = self.cfg.leader_can_interface
            actual = adapter_serial(iface)
            if actual != self.cfg.leader_can_serial:
                raise RuntimeError(f'{self.leader_side}主臂 CAN ({iface}) 序列号不匹配：{actual}')
            flags = int((Path('/sys/class/net') / iface / 'flags').read_text(), 16)
            if not (flags & 1):
                raise RuntimeError(f'左主臂 CAN ({iface}) 尚未启用，请先点击「启用主臂 CAN」后再开始')
        self._gripper_proxy = gripper_proxy
        self._stopped = stopped
        self._emit = emit
        self.fault_reason = ''
        self.engaged = False
        self.port = SharedRightArmPort(robot, gripper_proxy, self.cfg, self.leader_side,
                                       activate_lock, stopped, emit)
        self.runtime = Runtime(
            self.cfg, backend=self.port,
            reader_factory=reader_factory or PassiveCANReader,
            on_fault=self._on_fault,
        )

    def _on_fault(self, reason):
        if not self.fault_reason:
            self.fault_reason = f'右臂主从遥操故障：{reason}'

    def connect(self):
        self.runtime.connect()
        deadline = time.monotonic() + 5.0
        while not self._stopped.is_set() and time.monotonic() < deadline:
            snap = self.runtime.snapshot()
            if snap['state'] in ('故障', '停止中'):
                raise RuntimeError(f"右臂遥操连接失败：{snap['reason']}")
            if snap['state'] != '连接中':
                return
            time.sleep(0.02)
        if not self._stopped.is_set():
            raise TimeoutError('连接左主臂 CAN 超时')

    def check_healthy(self):
        if self.fault_reason:
            raise RuntimeError(self.fault_reason)

    def set_engaged(self, active, *, limiters, previous, tracking_guard):
        self.check_healthy()
        active = bool(active)
        if active == self.engaged:
            return
        if active:
            limiters.pop('right', None)
            previous.pop('right', None)
            tracking_guard._since.pop('right', None)
            self.port.last_gripper_target = self._gripper_proxy.last_gripper_target
            self.port.last_gripper_send = self._gripper_proxy.last_gripper_send
            self.runtime.follow()
            self.engaged = True
            self._emit(dict(
                event='teleop_handoff', side='right', active=True,
                leader_side=self.leader_side, interface=self.cfg.leader_can_interface,
                arm_pairing=self.arm_pairing, motion_direction=self.motion_direction,
            ))
        else:
            self.runtime.pause('双臂抓取阶段结束，右臂交回双臂策略')
            # Synchronously fence any in-flight teleop RPC before policy touches right arm.
            with self.runtime.command_lock, self.runtime.gripper_command_lock:
                pass
            if self.port.last_gripper_target is not None:
                self._gripper_proxy.last_gripper_target = self.port.last_gripper_target
                self._gripper_proxy.last_gripper_send = self.port.last_gripper_send
            limiters.pop('right', None)
            previous.pop('right', None)
            tracking_guard._since.pop('right', None)
            self.engaged = False
            self._emit(dict(event='teleop_handoff', side='right', active=False))

    def status_summary(self):
        snap = self.runtime.snapshot()
        return dict(
            engaged=self.engaged, state=snap['state'], reason=snap['reason'],
            acquiring=snap['acquiring'], leader_side=self.leader_side,
            interface=self.cfg.leader_can_interface,
            last_command=snap['last_command'].tolist() if snap['last_command'] is not None else None,
        )

    def close(self):
        try:
            self.runtime.close()
            self.runtime.closed_event.wait(timeout=5.0)
        except Exception:
            pass


def serve(requests, stopped, emit, lease=None, *, teleop_factory=RightTwistTeleopBridge):
    first = requests.get(timeout=5)
    if first.get('command') != 'connect':
        raise ValueError('首条请求必须为 connect')
    config, sides, settings = first['config'], tuple(first['sides']), first['settings']
    if not sides or len(set(sides)) != len(sides) or any(s not in ('left', 'right') for s in sides):
        raise ValueError('无效执行侧别')
    motion_limits = inference_motion_limits(config, settings)
    command_dt = 1 / command_frequency(settings)
    if motion_limits['trajectory']=='ruckig':require_ruckig()
    robot = X1Robot(config['robot_address'], config['rpc_timeout_s'],
                    feedback_ssh_host=config['feedback_ssh_host'], gripper_side=sides[0],
                    controlled_side=sides[0] if len(sides) == 1 else None,
                    feedback_timeout_s=config['feedback_timeout_s'],
                    gripper_max_step_ratio=settings['gripper_step_ratio'],
                    command_rpc_timeout_s=config.get('command_rpc_timeout_s'))
    activate_lock = threading.Lock()
    cleanup_done = threading.Event()
    def cancel_connection():
        while not cleanup_done.wait(.02):
            if time.monotonic() >= settings.get('task_deadline_mono', float('inf')):
                stopped.set()
            if stopped.is_set():
                robot.feedback_recovery_stop.set()
    threading.Thread(target=cancel_connection, daemon=True).start()
    arm_models = models()
    grippers = {sides[0]: robot}
    previous, limiters = {}, {}
    lease = lease or InputLease()
    waiting = False
    recovering = False
    settled = SettledFeedback()
    teleop = None
    tracking_guard = TrackingErrorGuard(
        config['max_tracking_error_rad'],
        grace_s=settings.get('tracking_error_grace_s', config.get('tracking_error_grace_s', .25)),
        hard_rad=settings.get('tracking_error_hard_rad', max(.22, config['max_tracking_error_rad'] * 1.8)),
    )

    def policy_sides_now():
        if teleop is not None and teleop.engaged:
            return tuple(s for s in sides if s != 'right')
        return sides

    def feedback():
        if teleop is not None:
            teleop.check_healthy()
        readings = {side: robot.read_joints(side) for side in sides}
        now = time.monotonic()
        for side, item in readings.items():
            validate_measured_joints(item.joints, arm_models[side], side)
            if side in limiters:
                err = float(np.max(np.abs(item.joints - limiters[side].position)))
                transient = tracking_guard.check(side, err, now, side + ' 实测跟踪误差过大')
                if transient is not None:
                    emit(transient)
        return readings

    def enter_wait(recovery=False):
        nonlocal waiting, settled, recovering
        if recovery and not recovering:
            settled = SettledFeedback()
        recovering = recovering or recovery
        waiting = True
    try:
        if stopped.is_set() or time.monotonic() >= settings.get('task_deadline_mono', float('inf')):
            return
        robot.connect()
        if stopped.is_set():
            return
        if len(sides) == 2:
            from x2robot.sdk import LeftGripperControllerStub, RightGripperControllerStub
            side = sides[1]
            proxy = X1Robot(config['robot_address'], config['rpc_timeout_s'], gripper_side=side)
            proxy.gripper_max_step_ratio = settings['gripper_step_ratio']
            proxy.gripper = (LeftGripperControllerStub if side == 'left' else RightGripperControllerStub)(
                robot.channels.get_channel('sensor'))
            grippers[side] = proxy
        if settings.get('grasp_right_teleop', False) and 'right' in sides:
            teleop = teleop_factory(settings, robot, grippers['right'], activate_lock, stopped, emit)
            teleop.connect()
            if stopped.is_set():
                return
        emit({'connected': True})
        last_action = None
        waiting_since = time.monotonic()
        while not stopped.is_set():
            if teleop is not None:
                teleop.check_healthy()
            if waiting:
                if time.monotonic() - lease.last_seen > .5:
                    raise TimeoutError('等待预测期间控制连接超过 500 ms 未保活')
                if last_action is not None and time.monotonic() - last_action > .5:
                    enter_wait(recovery=True)
                fresh = feedback()  # Read-only checks; no HOLD or motion RPC.
                if recovering:
                    active_fresh = {s: fresh[s] for s in policy_sides_now()}
                    if active_fresh:
                        settled.observe(active_fresh)
            elif last_action is not None and time.monotonic() - last_action > .5:
                raise TimeoutError('动作输入超过 500 ms 未更新，已结束实机执行')
            try:
                request = requests.get(timeout=.05)
            except queue.Empty:
                if not waiting and last_action is None and time.monotonic() - waiting_since > 30:
                    raise TimeoutError('等待首个策略动作超时')
                continue
            if stopped.is_set():
                break
            if time.monotonic() >= settings.get('task_deadline_mono', float('inf')):
                raise TimeoutError('任务时限已到')
            if not 0 <= time.monotonic() - request['sent_mono'] <= .3:
                raise ValueError('实机动作请求已过期')
            lease.touch()
            if request.get('command') == 'wait_prediction':
                if teleop is not None and robot.active:
                    teleop.set_engaged(bool(request.get('teleop_right', False)),
                                       limiters=limiters, previous=previous, tracking_guard=tracking_guard)
                enter_wait(recovery=request.get('recovery', False))
                reply = {'waiting': True}
                if teleop is not None:
                    reply['teleop_right'] = teleop.status_summary()
                emit(reply)
                continue
            if request.get('command') != 'action':
                raise ValueError('未知实机指令')
            if not 0 <= (time.time_ns() - request['observation_stamp']) / 1e9 <= settings['observation_ttl_s']:
                raise ValueError('生成动作的观测已过期')
            if waiting and last_action is not None and time.monotonic() - last_action > .5:
                enter_wait(recovery=True)
            want_teleop = bool(teleop is not None and request.get('teleop_right', False))
            active_sides = tuple(s for s in sides if s in request['target'] and not (want_teleop and s == 'right'))
            readings = feedback()
            if stopped.is_set():
                return
            raw_targets, targets, candidates, proposals, bridges = {}, {}, {}, {}, {}
            try:
                if recovering and active_sides and not settled.observe({s: readings[s] for s in active_sides}):
                    raise PredictionRejected('等待关节反馈稳定后继续')
                for side in active_sides:
                    # A fresh prediction can lead the ACKed position because
                    # the limiter follows a distant goal one bounded sample
                    # at a time. Keep raw jump checks inside a chunk.
                    reference = None if waiting else previous.get(side)
                    measured = readings[side].joints
                    raw_targets[side] = guard_target(request['target'][side], measured, reference, arm_models[side],
                                                    None, settings['max_raw_jump_rad'], side=side)
                    targets[side] = limit_target_delta(raw_targets[side], measured, settings['max_target_delta_rad'])
                    fresh_limiter = recovering or side not in limiters
                    candidates[side] = (new_planner(readings[side].joints,motion_limits,arm_models[side].limits)
                        if fresh_limiter else limiters[side])
                    try:
                        planner = candidates[side]
                        reference = request.get('tracking', {}).get(side)
                        if reference is not None and isinstance(planner, TrackingJointPlanner):
                            v, a = (np.array(reference[key], dtype=float) for key in ('velocity', 'acceleration'))
                            clipped = targets[side][:6] != raw_targets[side][:6]
                            v[clipped] = a[clipped] = 0.
                            proposals[side] = planner.propose_tracking(targets[side][:6], command_dt, v, a)
                        else:
                            proposals[side] = planner.propose(targets[side][:6], command_dt)
                    except (ValueError,TrajectoryPlanningError) as exc:
                        emit(dict(event="trajectory_rejected",side=side,reason=str(exc),
                                  diagnostics=getattr(exc,"diagnostics",None),context=request.get("context",{})))
                        raise PredictionRejected('轨迹速度/加速度约束暂不能满足：' + str(exc)) from exc
                    # A limiter restarted from measured feedback must be compared with that same
                    # start. Using the stale previous command made a steady tracking offset
                    # (measured != last command) reject every retry forever after one rejection.
                    anchor = readings[side].joints if fresh_limiter else limiters[side].position
                    # This is the command about to be sent, not the distant
                    # policy goal. Check both arms before sending either one.
                    guard_target(np.r_[proposals[side].position, targets[side][6]], readings[side].joints,
                        anchor, arm_models[side], settings['max_target_delta_rad'], settings['max_step_rad'], side=side)
                    if waiting and np.max(np.abs(targets[side][:6] - anchor)) > settings['max_step_rad']:
                        bridges[side] = dict(policy_target=raw_targets[side][:6].tolist(),
                            previous_ack_or_initial=anchor.tolist(), measured=readings[side].joints.tolist())
            except PredictionRejected as exc:
                enter_wait(recovery=True)
                emit({'rejected': True, 'reason': str(exc)})
                continue
            if not robot.active:
                with activate_lock:
                    if not robot.active:
                        robot.activate(should_continue=lambda: not stopped.is_set())
                # Activation can take seconds. Never execute its now obsolete first action.
                emit({'activated': True, 'discarded': True})
                last_action = time.monotonic()
                continue
            if teleop is not None:
                teleop.set_engaged(want_teleop, limiters=limiters, previous=previous, tracking_guard=tracking_guard)
            limiters.update(candidates)
            waiting = False
            recovering = False
            applied = {}
            for side in active_sides:
                if stopped.is_set():
                    break
                # Re-check after activation and after the other side's blocking RPC.
                latest = robot.read_joints(side)
                if stopped.is_set():
                    return
                validate_measured_joints(latest.joints, arm_models[side], side)
                tracking_error = float(np.max(np.abs(latest.joints - limiters[side].position)))
                transient = tracking_guard.check(side, tracking_error, time.monotonic(), side + ' 发送前实测跟踪误差过大')
                if transient is not None:
                    emit(transient)
                if (time.time_ns() - request['observation_stamp']) / 1e9 > settings['observation_ttl_s']:
                    raise ValueError('发送前观测已过期')
                proposal = proposals[side]
                rpc_started_ns = time.time_ns()
                robot.send_joints(side, proposal.position)
                emit(dict(event='joint_ack', side=side, target=proposal.position.tolist(),
                          rpc_started_ns=rpc_started_ns, ack_ns=time.time_ns(),
                          ack_monotonic_ns=time.monotonic_ns(),
                          trajectory=motion_limits['trajectory'], moving_endpoint=isinstance(proposal, MovingEndpointStep),
                          planned_velocity_rad_s=proposal.velocity.tolist(),
                          planned_acceleration_rad_s2=proposal.acceleration.tolist(),
                          boundary_braking=proposal.boundary_braking,
                          boundary_guard=proposal.boundary_guard,
                          trajectory_reused=proposal.trajectory_reused,
                          measured_before_rpc=latest.joints.tolist(),
                          feedback_source_timestamp_ns=getattr(latest,'source_timestamp_ns',None),
                          previous_command=limiters[side].position.tolist(),
                          sample_dt_s=proposal.sample_dt,
                          tracking_error_rad=tracking_error,
                          tracking_margin_rad=float(config['max_tracking_error_rad']-tracking_error),
                          context=request.get('context', {})))
                if targets[side] is not raw_targets[side]:
                    emit(dict(event='policy_delta_clipped', side=side, raw_target=raw_targets[side][:6].tolist(),
                              limited_target=targets[side][:6].tolist(), measured=readings[side].joints.tolist(),
                              max_delta_rad=settings['max_target_delta_rad'], context=request.get('context', {})))
                if side in bridges:
                    emit(dict(event='replan_bridge', side=side, **bridges[side],
                              applied_target=proposal.position.tolist(), context=request.get('context', {})))
                limiters[side].commit(proposal)
                if stopped.is_set():
                    break
                grippers[side].active = True
                if grippers[side].last_gripper_target is None:
                    grippers[side].last_gripper_target = grippers[side].read_gripper() * 1.53
                if stopped.is_set():
                    return
                rpc_started_ns = time.time_ns()
                sent = grippers[side].send_gripper_ratio(targets[side][6])
                emit(dict(event='gripper_ack' if sent else 'gripper_rate_skipped', side=side,
                          sent=bool(sent),
                          requested_ratio=float(targets[side][6]),
                          target_ratio=(float(grippers[side].last_gripper_target) / 1.53
                                        if grippers[side].last_gripper_target is not None else None),
                          rpc_started_ns=rpc_started_ns if sent else None,
                          ack_ns=time.time_ns() if sent else None,
                          context=request.get('context', {})))
                previous[side] = raw_targets[side][:6].copy()
                applied[side] = limiters[side].position.tolist()
            last_action = time.monotonic()
            reply = {'applied': applied}
            if teleop is not None:
                reply['teleop_right'] = teleop.status_summary()
            emit(reply)
    finally:
        stopped.set()
        if teleop is not None:
            teleop.close()
        robot.close()
        cleanup_done.set()


def main(serve_function=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--lock-fd', type=int, required=True)
    args = parser.parse_args()
    os.fstat(args.lock_fd)  # Child owns the lock until all SDK calls and cleanup finish.
    stopped = threading.Event()
    requests = queue.Queue(maxsize=2)
    lease = InputLease()
    protocol = sys.stdout
    emit_lock = threading.Lock()

    def emit(value):
        try:
            with emit_lock:
                print(json.dumps(value, ensure_ascii=False, allow_nan=False), file=protocol, flush=True)
        except (BrokenPipeError, OSError):
            stopped.set()

    def read():
        try:
            for line in sys.stdin:
                request = json.loads(line)
                if request.get('command') == 'lease':
                    if not 0 <= time.monotonic() - request['sent_mono'] <= .3:
                        raise ValueError('控制保活请求已过期')
                    lease.touch()  # No queue entry and no ACK, even during a long activation RPC.
                else:
                    requests.put_nowait(request)
        except Exception as exc:
            emit({'error': str(exc)})
        finally:
            stopped.set()

    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    threading.Thread(target=read, daemon=True).start()
    try:
        with redirect_stdout(sys.stderr):
            (serve_function or serve)(requests, stopped, emit, lease)
    except Exception as exc:
        emit({'error': str(exc)})


if __name__ == '__main__':
    main()
