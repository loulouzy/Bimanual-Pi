"""Continuous reanchoring and ACK-driven cadence, with no real robot access."""
import time
from dataclasses import replace
import numpy as np
import pytest

from teleop.can_reader import LeaderSample
from teleop.config import Config
from teleop.robot import JointFeedback
from teleop.runtime import Runtime
from teleop.smoothing import CommandCadence, ReferenceBlend


def test_cadence_adapts_to_acknowledged_capacity_and_recovers():
    c=CommandCadence(100,adaptive=True)
    for _ in range(100):c.observe(.02)
    assert c.requested_hz == pytest.approx(40,abs=.01)
    for _ in range(160):c.observe(.004)
    assert c.requested_hz == pytest.approx(100,abs=.01)
    for _ in range(100):c.observe(.08)
    assert c.requested_hz == pytest.approx(20,abs=.01)
    fixed=CommandCadence(30)
    for _ in range(100):fixed.observe(.08)
    assert fixed.requested_hz==30


def test_reference_offset_is_continuous_and_leaves_primary_motion_unfiltered():
    b=ReferenceBlend([.2,-.1,0,.05,0,0],1.,.6)
    samples=np.array([b.offset(t) for t in np.linspace(1.,1.6,61)])
    assert samples[0] == pytest.approx(b.residual)
    assert samples[-1] == pytest.approx(np.zeros(6),abs=1e-12)
    assert np.max(np.abs(np.diff(samples,axis=0)))<.007
    assert np.max(np.abs(b.offset(1.+1e-5)-b.offset(1.)))<1e-12
    assert np.max(np.abs(b.offset(1.6-1e-5)))<1e-12
    # Incoming motion is added directly; the blend only changes the reference.
    a=np.zeros(6)+b.offset(1.3)
    q=np.ones(6)*.2+b.offset(1.3)
    assert q-a == pytest.approx(np.ones(6)*.2)


class FixedBackend:
    simulated=False
    def __init__(self):self.q=np.array([0.,.6,-.9,0.,0.,0.]);self.commands=[]
    def connect(self):pass
    def read_joints(self,side):return JointFeedback(self.q.copy(),time.time_ns())
    def activate(self,should_continue=lambda:True):assert should_continue()
    def send_joints(self,side,q):self.commands.append((time.monotonic(),q.copy()))
    def close(self):pass


class Reader:
    def __init__(self,interface,callback,on_error,max_age_s):self.callback=callback
    def start(self):pass
    def close(self):pass


def wait_for(predicate,timeout=3):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        if predicate():return
        time.sleep(.003)
    raise AssertionError('timeout')


def test_reanchor_first_command_is_identical_then_error_fades_and_new_input_passes(tmp_path):
    cfg=Config(side='left',leader_can_interface='fake',rate_hz=100,input_timeout_s=2.,
               log_directory=str(tmp_path),live_motion_verified=True,direct_joint_targets=True,
               continuous_follow=True,auto_resync=True,continuous_resync=True,resync_duration_s=.3,
               tracking_error_grace_s=.02)
    b=FixedBackend();r=Runtime(cfg,backend=b,reader_factory=Reader);r.connect()
    try:
        wait_for(lambda:r.reader is not None and r.feedback is not None and r.feedback.source_advanced_at is not None)
        leader=np.array([0.,1.,-1.,0.,0.,0.]);r.reader.callback(LeaderSample(tuple(leader),1,time.monotonic(),()))
        r.align_and_follow();wait_for(lambda:r.state=='跟随')
        leader[0]=.18;r.reader.callback(LeaderSample(tuple(leader),2,time.monotonic(),()))
        wait_for(lambda:len(b.commands)>2 and b.commands[-1][1][0]>.17)
        wait_for(lambda:r.reference_blend is not None)
        blend=r.reference_blend
        wait_for(lambda:any(t>=blend.started_at for t,q in b.commands))
        before=next(q for t,q in reversed(b.commands) if t<=blend.started_at)
        after=next(q for t,q in b.commands if t>=blend.started_at)
        assert after==pytest.approx(before,abs=1e-8)
        assert blend.residual[0]>.17
        # Soft tracking error during a fade must not restart the fade every tick.
        time.sleep(.08)
        assert r.reference_blend is blend
        assert .10 < r.last_command[0] < .18
        leader[0]+=.02;r.reader.callback(LeaderSample(tuple(leader),3,time.monotonic(),()))
        wait_for(lambda:r.preview.source_sequence==3)
        time.sleep(.3)
        assert r.state=='跟随'
        assert r.last_command[0]==pytest.approx(.02,abs=.003)
    finally:r.close();assert r.closed_event.wait(3)


def test_continuous_mode_keeps_large_tracking_error_stop(tmp_path):
    cfg=Config(side='left',leader_can_interface='fake',rate_hz=100,input_timeout_s=2.,
               log_directory=str(tmp_path),live_motion_verified=True,direct_joint_targets=True,
               continuous_follow=True,auto_resync=True,continuous_resync=True)
    b=FixedBackend();r=Runtime(cfg,backend=b,reader_factory=Reader);r.connect()
    try:
        wait_for(lambda:r.reader is not None and r.feedback is not None and r.feedback.source_advanced_at is not None)
        r.reader.callback(LeaderSample((0.,1.,-1.,0.,0.,0.),1,time.monotonic(),()))
        r.align_and_follow();wait_for(lambda:len(b.commands)>2)
        b.q[0]=.6
        wait_for(lambda:r.state=='故障')
        count=len(b.commands);time.sleep(.05)
        assert len(b.commands)==count
    finally:r.close();assert r.closed_event.wait(3)


def test_adaptive_continuous_policy_in_mujoco_tracks_recovers_and_pauses(tmp_path):
    pytest.importorskip('mujoco')
    from teleop.mujoco_robot import MujocoRobot
    class Backend(MujocoRobot):
        simulated=False  # Exercise real policy, including tracking checks.
        def connect(self):
            super().connect()
            # MuJoCo soft joint constraints can overshoot an exact limit by
            # nanoradians. Use an interior pose for real-policy validation;
            # do not weaken the physical controller's target limits.
            with self.lock:
                q=np.array([0.,.1,-.1,0.,0.,0.])
                self.data.qpos[self.qpos_indices]=q
                self.data.ctrl[self.actuator_ids]=q
                self.mujoco.mj_forward(self.model,self.data)
        def send_joints(self,side,q):
            time.sleep(.004)
            super().send_joints(side,q)
    cfg=Config(side='left',leader_can_interface='fake',rate_hz=100,input_timeout_s=.2,
               log_directory=str(tmp_path),live_motion_verified=True,direct_joint_targets=True,
               continuous_follow=True,auto_resync=True,continuous_resync=True,adaptive_command_rate=True,
               tracking_error_grace_s=.3)
    b=Backend('left',show_viewer=False);r=Runtime(cfg,backend=b,reader_factory=Reader);r.connect()
    try:
        wait_for(lambda:r.reader is not None and r.feedback is not None and r.feedback.source_advanced_at is not None)
        leader=np.array([0.,1.,-1.,0.,0.,0.]);r.reader.callback(LeaderSample(tuple(leader),1,time.monotonic(),()))
        r.align_and_follow();wait_for(lambda:r.state=='跟随')
        for i in range(100):
            q=leader.copy();q[0]=.1*np.sin(i*.04)
            r.reader.callback(LeaderSample(tuple(q),i+2,time.monotonic(),()))
            time.sleep(.01)
            assert r.state=='跟随',r.reason
        assert b.commands>35 and r.command_cadence.requested_hz>80
        assert abs(r.feedback.joints[0])>.015
        time.sleep(.25)
        count=b.commands;time.sleep(.04);assert b.commands==count
        generation=r.generation
        r.reader.callback(LeaderSample(tuple(q),200,time.monotonic(),()))
        wait_for(lambda:r.generation>generation)
        assert r.state=='跟随' and r.reference_blend is not None
        r.pause();wait_for(lambda:r.state=='暂停')
        count=b.commands;time.sleep(.04);assert b.commands==count
    finally:r.close();assert r.closed_event.wait(3)
