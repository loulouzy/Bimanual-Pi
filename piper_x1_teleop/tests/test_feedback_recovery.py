"""Telemetry recovery must never imply resuming physical actuation."""
import threading
import time
import io
import json
from types import SimpleNamespace
import numpy as np
import pytest
from teleop.config import Config
from teleop.robot import DemoRobot, FeedbackUnavailable, JointFeedback
from teleop.ros_feedback import ROSFeedback
from teleop.runtime import Runtime


def wait_for(predicate, timeout=3):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if predicate(): return
        time.sleep(.005)
    raise AssertionError('timeout')


class Backend(DemoRobot):
    unavailable=False
    protection=False
    activations=0
    def read_joints(self, side):
        if self.protection: raise RuntimeError('机器人保护状态')
        if self.unavailable: raise FeedbackUnavailable('temporary gap')
        return super().read_joints(side)
    def activate(self, should_continue=lambda:True):
        super().activate(should_continue)
        self.activations+=1


def test_preview_recovers_from_temporary_gap_without_modes_or_commands(tmp_path):
    b=Backend();r=Runtime(Config(log_directory=str(tmp_path)),demo=True,backend=b)
    r.connect()
    try:
        wait_for(lambda:r.snapshot()['feedback'] is not None)
        b.unavailable=True
        wait_for(lambda:r.snapshot()['feedback'] is None)
        assert r.state=='只读'
        assert b.commands==b.activations==0
        b.unavailable=False
        wait_for(lambda:r.snapshot()['feedback'] is not None and r.snapshot()['feedback'].source_advanced_at is not None)
        assert r.state=='只读' and b.commands==b.activations==0
    finally:r.close();assert r.closed_event.wait(3)


def test_motion_faults_on_gap_and_telemetry_recovery_never_restarts_motion(tmp_path):
    b=Backend();r=Runtime(Config(log_directory=str(tmp_path)),demo=True,backend=b)
    r.connect()
    try:
        wait_for(lambda:r.snapshot()['leader'] is not None and r.snapshot()['feedback'] is not None and
                 r.snapshot()['feedback'].source_advanced_at is not None)
        r.align_and_follow();wait_for(lambda:b.commands>1)
        b.unavailable=True
        wait_for(lambda:r.state=='故障')
        count=b.commands
        b.unavailable=False
        wait_for(lambda:r.snapshot()['feedback'] is not None and r.snapshot()['feedback'].source_advanced_at is not None)
        time.sleep(.1)
        assert r.state=='故障' and b.commands==count and b.activations==1
    finally:r.close();assert r.closed_event.wait(3)


def test_protection_error_is_not_treated_as_preview_gap(tmp_path):
    b=Backend();b.protection=True
    r=Runtime(Config(log_directory=str(tmp_path)),demo=True,backend=b)
    r.connect()
    try:
        wait_for(lambda:r.state=='故障')
        assert b.commands==b.activations==0
    finally:r.close();assert r.closed_event.wait(3)


def test_ros_feedback_uses_configured_age_and_requires_fresh_protection_state():
    r=ROSFeedback.__new__(ROSFeedback)
    r.lock=threading.Lock();r.sides=('left',);r.max_age_s=.5
    r.error=None;r.robot_error='';r.robot_state_received_at=time.monotonic()
    sample=JointFeedback(np.zeros(6),123)
    r.samples={'left':(sample,time.monotonic()-.4)}
    assert r.read('left') is sample
    r.samples={'left':(sample,time.monotonic()-.6)}
    with pytest.raises(FeedbackUnavailable,match='500 ms'):r.read('left')
    r.samples={'left':(sample,time.monotonic())}
    r.robot_state_received_at=time.monotonic()-1
    with pytest.raises(FeedbackUnavailable,match='保护状态更新过期'):r.read('left')
    r.robot_error='protection stop'
    with pytest.raises(RuntimeError,match='机器人保护状态') as exc:r.read('left')
    assert not isinstance(exc.value,FeedbackUnavailable)


def test_nan_hardware_feedback_is_rejected_and_identifies_the_affected_arm():
    r=ROSFeedback.__new__(ROSFeedback)
    r.lock=threading.Lock();r.sides=('left',);r.samples={};r.error=None
    message=dict(side='left',names=[f'left_arm_joint{i}' for i in range(1,7)],
                 q=[float('nan')]*6,stamp=123)
    r.process=SimpleNamespace(stdout=io.StringIO(json.dumps(message)+'\n'))
    r._run()
    assert r.samples=={}
    assert 'left' in r.error and 'NaN/Inf' in r.error
