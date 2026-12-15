"""Opt-in live timeout recovery; all devices and motion are simulated."""
from dataclasses import replace
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from teleop.dual_live import DualLiveConfig, DualLiveSession, SharedX1Connection, SIDES
from teleop.robot import (DemoRobot, FeedbackUnavailable, FeedbackDisconnected,
                         X1Robot, is_transport_timeout)
from teleop.config import Config
from teleop.runtime import Runtime
from test_dual_live import FakeRobot, Reader, config, wait_for, close


@pytest.fixture(autouse=True)
def adapters(monkeypatch):
    monkeypatch.setattr('teleop.runtime.adapter_serial',
                        lambda interface:'LEFT' if interface=='fake_left' else 'RIGHT')


class RecoveringRobot(FakeRobot):
    unavailable = False
    freeze_stamp = False
    timeout_next = False

    def __init__(self):
        super().__init__()
        self.targets = {s:[] for s in SIDES}
        self.frozen = time.time_ns()

    def read_joints(self, side):
        if self.protection:
            raise RuntimeError('机器人保护状态')
        if self.unavailable:
            raise FeedbackUnavailable('injected transport outage')
        value = super().read_joints(side)
        if self.freeze_stamp:
            return replace(value, source_timestamp_ns=self.frozen)
        return value

    def send(self, side, msg, timeout):
        self.targets[side].append(np.array(msg.positions))
        if self.timeout_next and side == 'left':
            self.timeout_next = False
            self.unavailable = True
            self.attempts[side] += 1
            # The server may have executed a request whose ACK was lost.
            self.q[side] = np.array(msg.positions)
            raise TimeoutError('ACK lost after execution')
        return super().send(side, msg, timeout)


def waiting_session(tmp_path, mode='ruckig'):
    cfg = config(tmp_path, mode, timeout=3.)
    cfg = DualLiveConfig({s:replace(c, wait_on_transport_timeout=True)
                          for s,c in cfg.configs.items()})
    transport = SharedX1Connection(cfg)
    b = transport.robot = RecoveringRobot()
    s = DualLiveSession(cfg, transport=transport, reader_factory=Reader, verify_devices=False)
    s.connect()
    wait_for(lambda:all(r.reader and r.feedback and r.feedback.source_advanced_at
                       for r in s.runtimes.values()))
    for r in s.runtimes.values():r.reader.emit()
    s.request_follow()
    wait_for(lambda:all(len(v)>2 for v in b.sent.values()))
    return s,b


@pytest.mark.parametrize('mode',['legacy','ruckig'])
def test_dual_timeout_waits_then_automatically_replans_from_actual_pose(tmp_path,mode):
    s,b = waiting_session(tmp_path,mode)
    try:
        b.timeout_next = True
        wait_for(lambda:all(r.state == '等待通信' for r in s.runtimes.values()))
        assert s.waiting.is_set() and not s.failed.is_set()
        counts=b.attempts.copy()
        time.sleep(.08)
        assert b.attempts == counts
        assert all(r.joint_planner is None for r in s.runtimes.values())
        actual=np.array([.15,.65,-.95,0.,0.,0.])
        for side in SIDES:b.q[side]=actual.copy()
        first={side:len(b.targets[side]) for side in SIDES}
        b.unavailable=False
        for r in s.runtimes.values():r.reader.emit()
        time.sleep(.12)
        assert b.attempts == counts  # Feedback must first be stable for 250 ms.
        wait_for(lambda:all(b.attempts[k]>counts[k]+2 for k in SIDES))
        assert not s.failed.is_set() and not s.waiting.is_set()
        for side,r in s.runtimes.items():
            assert np.max(np.abs(b.targets[side][first[side]]-actual)) < .016
            assert r.mapper.reference[0] == pytest.approx(np.zeros(6))
            assert r.mapper.reference[1] == pytest.approx(np.zeros(6))
        s.pause()
        wait_for(lambda:all(r.state=='暂停' for r in s.runtimes.values()))
        close(s)
        for side in SIDES:
            events=[json.loads(x) for x in next((tmp_path/side).glob('*.jsonl')).read_text().splitlines()]
            recovered=next(i for i,e in enumerate(events) if e['event']=='transport_recovered')
            first_attempt=next(e for e in events[recovered:] if e['event']=='command_attempt')
            assert first_attempt['trajectory_sample_dt_s']==pytest.approx(.01)
    finally:close(s)


def test_pause_cancels_automatic_recovery_and_explicit_start_still_works(tmp_path):
    s,b=waiting_session(tmp_path)
    try:
        b.unavailable=True
        wait_for(lambda:all(r.state=='等待通信' for r in s.runtimes.values()))
        s.pause()
        count=b.attempts.copy()
        b.unavailable=False
        for r in s.runtimes.values():r.reader.emit()
        wait_for(lambda:all(r.state=='暂停' for r in s.runtimes.values()))
        time.sleep(.06)
        assert b.attempts==count and not s.failed.is_set()
        s.request_follow()
        wait_for(lambda:all(b.attempts[k]>count[k] for k in SIDES))
    finally:close(s)


def test_frozen_source_timestamp_cannot_release_wait_and_protection_stays_fatal(tmp_path):
    s,b=waiting_session(tmp_path)
    try:
        b.unavailable=True
        wait_for(lambda:all(r.state=='等待通信' for r in s.runtimes.values()))
        count=b.attempts.copy()
        b.freeze_stamp=True;b.unavailable=False
        time.sleep(.45)
        assert b.attempts==count and s.waiting.is_set()
        b.protection=True
        wait_for(lambda:all(r.state=='故障' for r in s.runtimes.values()))
        assert b.attempts==count and s.failed.is_set()
    finally:close(s)


def test_close_during_wait_cannot_resume(tmp_path):
    s,b=waiting_session(tmp_path)
    b.unavailable=True
    wait_for(lambda:all(r.state=='等待通信' for r in s.runtimes.values()))
    counts=b.attempts.copy()
    close(s)
    b.unavailable=False
    time.sleep(.05)
    assert b.attempts==counts and b.closes==1


def test_recovery_requires_fresh_leaders_for_both_previously_following_arms(tmp_path):
    s,b=waiting_session(tmp_path)
    try:
        b.unavailable=True
        wait_for(lambda:all(r.state=='等待通信' for r in s.runtimes.values()))
        right=s.runtimes['right']
        with right.lock:
            right.leader=replace(right.leader,received_at=time.monotonic()-5)
        count=b.attempts.copy()
        b.unavailable=False
        s.runtimes['left'].reader.emit()
        time.sleep(.4)
        assert b.attempts==count and s.waiting.is_set()
        right.reader.emit()
        wait_for(lambda:all(b.attempts[k]>count[k] for k in SIDES))
    finally:close(s)


def test_gripper_timeout_waits_and_recovers_without_fault(tmp_path):
    class B(DemoRobot):
        unavailable=False
        grip_attempts=0
        def read_joints(self,side):
            if self.unavailable:raise FeedbackUnavailable('gap after gripper timeout')
            return super().read_joints(side)
        def send_gripper_ratio(self,ratio):
            self.grip_attempts+=1
            if self.grip_attempts==1:
                self.unavailable=True
                raise TimeoutError('gripper ACK lost')
            return True
    cfg=Config(wait_on_transport_timeout=True,mapping_mode='absolute',continuous_follow=True,
               direct_joint_targets=True,input_timeout_s=1.,log_directory=str(tmp_path))
    b=B();r=Runtime(cfg,demo=True,backend=b)
    r.connect()
    try:
        wait_for(lambda:r.leader and r.feedback and r.feedback.source_advanced_at)
        r._on_gripper(.02,time.monotonic())
        r.follow()
        wait_for(lambda:r.state=='等待通信')
        assert b.grip_attempts==1
        b.unavailable=False
        r._on_gripper(.04,time.monotonic())
        wait_for(lambda:b.grip_attempts>1)
        assert r.state=='跟随'
    finally:r.close();assert r.closed_event.wait(3)


def test_feedback_reconnect_is_single_read_only_subscriber(monkeypatch):
    entered,release=threading.Event(),threading.Event()
    old=SimpleNamespace(read=lambda side:(_ for _ in ()).throw(FeedbackDisconnected('EOF')),
                        close=lambda:None)
    created=[]
    def stream(*args,**kwargs):
        created.append(kwargs);entered.set();assert release.wait(2)
        return SimpleNamespace(read=lambda side:'fresh',close=lambda:None)
    monkeypatch.setattr('teleop.ros_feedback.ROSFeedback',stream)
    robot=X1Robot('unused',.3,'fake-host',recover_feedback_on_timeout=True)
    robot.ros_feedback=old
    try:
        with pytest.raises(FeedbackDisconnected):robot.read_joints('left')
        assert entered.wait(1)
        for _ in range(5):
            with pytest.raises(FeedbackDisconnected):robot.read_joints('right')
        assert len(created)==1 and not robot.active
        release.set()
        wait_for(lambda:robot.ros_feedback is not old)
        assert robot.read_joints('left')=='fresh'
    finally:release.set();robot.close()


def test_initial_connection_timeout_retries_without_motion(tmp_path):
    class B(DemoRobot):
        connects=0
        def connect(self):
            self.connects+=1
            if self.connects==1:raise TimeoutError('initial connection timeout')
    b=B();r=Runtime(Config(wait_on_transport_timeout=True,log_directory=str(tmp_path)),demo=True,backend=b)
    r.connect()
    try:
        wait_for(lambda:r.state=='只读')
        assert b.connects==2 and b.commands==0
    finally:r.close();assert r.closed_event.wait(3)


def test_grpc_deadline_and_unavailable_are_transient_but_other_errors_are_fatal():
    import grpc
    class Error(grpc.RpcError):
        def __init__(self,code):self.status=code
        def code(self):return self.status
    assert is_transport_timeout(Error(grpc.StatusCode.DEADLINE_EXCEEDED))
    assert is_transport_timeout(Error(grpc.StatusCode.UNAVAILABLE))
    assert not is_transport_timeout(Error(grpc.StatusCode.INVALID_ARGUMENT))
    assert not is_transport_timeout(ValueError('NaN'))
