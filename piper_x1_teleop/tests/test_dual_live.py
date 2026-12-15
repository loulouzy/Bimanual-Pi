"""Dual live policy with fake SDK stubs; never accesses a real robot or CAN."""
from dataclasses import replace
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from teleop.can_reader import LeaderSample
from teleop.config import Config
from teleop.dual_live import (DualLiveConfig, DualLiveSession, SharedX1Connection,
                              X1ArmPort, load_dual_live_config, SIDES)
from teleop.robot import JointFeedback


@pytest.fixture(autouse=True)
def fake_adapter_identity(monkeypatch):
    monkeypatch.setattr('teleop.runtime.adapter_serial',
                        lambda interface:'LEFT' if interface=='fake_left' else 'RIGHT')


def wait_for(predicate,timeout=4):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if predicate():return
        time.sleep(.003)
    raise AssertionError('timeout')


class Reader:
    def __init__(self,interface,callback,on_error,max_age_s):
        self.callback=callback;self.seq=0
    def start(self):pass
    def close(self):pass
    def emit(self,q=(.1,.8,-1.,0.,0.,0.)):
        self.seq+=1
        self.callback(LeaderSample(tuple(q),self.seq,time.monotonic(),()))


class FakeRobot:
    def __init__(self):
        self.active=False
        self.connects=self.activations=self.closes=0
        self.q={side:np.array([0.,.6,-.9,0.,0.,0.]) for side in SIDES}
        self.sent={side:[] for side in SIDES}
        self.attempts={side:0 for side in SIDES}
        self.started={side:threading.Event() for side in SIDES}
        self.release={side:threading.Event() for side in SIDES}
        for event in self.release.values():event.set()
        self.fail_side=None
        self.protection=False
        self.left_arm=SimpleNamespace(set_joint_positions=lambda msg,timeout:self.send('left',msg,timeout))
        self.right_arm=SimpleNamespace(set_joint_positions=lambda msg,timeout:self.send('right',msg,timeout))
        self.channels=SimpleNamespace(get_channel=lambda name:None)
    def connect(self):self.connects+=1;time.sleep(.01)
    def activate(self,should_continue=lambda:True):
        assert should_continue();self.activations+=1;time.sleep(.01)
        assert should_continue();self.active=True
    def read_joints(self,side):
        if self.protection:raise RuntimeError('机器人保护状态')
        return JointFeedback(self.q[side].copy(),time.time_ns())
    def send(self,side,msg,timeout):
        self.attempts[side]+=1;self.started[side].set();self.release[side].wait(3)
        if self.fail_side==side:raise TimeoutError('injected unknown execution result')
        self.q[side]=np.array(msg.positions)
        self.sent[side].append(self.q[side].copy())
        return SimpleNamespace(is_success=True)
    def close(self):self.closes+=1


def config(tmp_path,mode='ruckig',timeout=2.):
    if mode=='ruckig':pytest.importorskip('ruckig')
    return DualLiveConfig({side:Config(side=side,leader_can_interface='fake_'+side,
        leader_can_serial='LEFT' if side=='left' else 'RIGHT',mapping_mode='absolute',
        trajectory_mode=mode,live_motion_verified=True,continuous_follow=True,direct_joint_targets=True,
        input_timeout_s=timeout,feedback_timeout_s=.5,rpc_timeout_s=.3,command_rpc_timeout_s=min(.38,timeout),
        max_speed_rad_s=(.4,)*6,max_accel_rad_s2=(1.2,)*6,rate_hz=100,
        log_directory=str(tmp_path/side)) for side in SIDES})


def session(tmp_path,mode='ruckig',timeout=2.,robot=None):
    cfg=config(tmp_path,mode,timeout)
    transport=SharedX1Connection(cfg);transport.robot=robot or FakeRobot()
    s=DualLiveSession(cfg,transport=transport,reader_factory=Reader,verify_devices=False)
    s.connect()
    try:
        wait_for(lambda:all(r.reader is not None and r.feedback is not None and
                           r.feedback.source_advanced_at is not None for r in s.runtimes.values()))
    except Exception:
        close(s)
        raise
    return s,transport.robot


def close(s):
    for event in s.transport.robot.release.values():event.set()
    s.close();assert s.closed_event.wait(4),s.close_error


@pytest.mark.parametrize('mode',['legacy','ruckig'])
def test_both_sides_wait_for_both_inputs_then_use_one_connection_and_activation(tmp_path,mode):
    s,b=session(tmp_path,mode)
    try:
        s.request_follow()
        s.runtimes['left'].reader.emit()
        time.sleep(.05)
        assert b.activations==0 and not any(b.sent.values())
        s.runtimes['right'].reader.emit(q=(-.1,.7,-1.,0.,0.,0.))
        wait_for(lambda:all(len(b.sent[side])>3 for side in SIDES))
        assert b.connects==b.activations==1
        assert b.sent['left'][-1][0]>0 and b.sent['right'][-1][0]<0
        for r in s.runtimes.values():
            assert r.mapper.reference[0]==pytest.approx(np.zeros(6))
            assert r.mapper.reference[1]==pytest.approx(np.zeros(6))
        s.pause()
        wait_for(lambda:all(r.state=='暂停' for r in s.runtimes.values()))
        count={side:len(v) for side,v in b.sent.items()};time.sleep(.05)
        assert count=={side:len(v) for side,v in b.sent.items()}
    finally:close(s)
    assert b.closes==1


def test_joint_requests_can_be_in_flight_for_both_separate_arm_channels(tmp_path):
    robot=FakeRobot()
    for event in robot.release.values():event.clear()
    s,b=session(tmp_path,robot=robot)
    try:
        for r in s.runtimes.values():r.reader.emit()
        s.request_follow()
        assert all(b.started[side].wait(2) for side in SIDES)
        assert b.attempts=={'left':1,'right':1}
        for r in s.runtimes.values():
            assert r.joint_planner.position==pytest.approx([0.,.6,-.9,0.,0.,0.])
    finally:close(s)


def test_one_unknown_command_result_stops_both_and_is_never_retried(tmp_path):
    robot=FakeRobot();robot.fail_side='left'
    s,b=session(tmp_path,robot=robot)
    try:
        for r in s.runtimes.values():r.reader.emit()
        s.request_follow()
        wait_for(lambda:all(r.state=='故障' for r in s.runtimes.values()))
        assert s.failed.is_set() and b.attempts['left']==1
        count=b.attempts.copy()
        robot.fail_side=None
        for r in s.runtimes.values():r.reader.emit()
        time.sleep(.07)
        assert b.attempts==count
        with pytest.raises(RuntimeError,match='故障'):s.request_follow()
    finally:close(s)


def test_protection_feedback_stops_both_sides(tmp_path):
    s,b=session(tmp_path)
    try:
        for r in s.runtimes.values():r.reader.emit()
        s.request_follow();wait_for(lambda:all(b.sent.values()))
        b.protection=True
        wait_for(lambda:all(r.state=='故障' for r in s.runtimes.values()))
        count=b.attempts.copy();time.sleep(.05)
        assert b.attempts==count
    finally:close(s)


def test_left_input_loss_holds_left_while_right_continues_then_fixed_mapping_resumes(tmp_path):
    s,b=session(tmp_path,timeout=.15)
    stop=threading.Event()
    def right_input():
        while not stop.wait(.01):s.runtimes['right'].reader.emit(q=(-.1,.7,-1.,0.,0.,0.))
    thread=threading.Thread(target=right_input);thread.start()
    try:
        s.runtimes['left'].reader.emit();s.request_follow()
        wait_for(lambda:all(len(b.sent[side])>2 for side in SIDES))
        time.sleep(.20)
        count={side:len(v) for side,v in b.sent.items()}
        time.sleep(.06)
        assert len(b.sent['left'])==count['left'] and len(b.sent['right'])>count['right']
        assert not s.failed.is_set()
        old=b.sent['left'][-1].copy()
        s.runtimes['left'].reader.emit(q=(.2,.8,-1.,0.,0.,0.))
        wait_for(lambda:len(b.sent['left'])>count['left']+1)
        assert np.max(np.abs(b.sent['left'][count['left']]-old))<=1.5*.01+1e-7
        assert s.runtimes['left'].mapper.reference[1]==pytest.approx(np.zeros(6))
    finally:stop.set();thread.join();close(s)


def test_pause_cancels_pending_group_and_cross_arm_routes_are_rejected(tmp_path):
    s,b=session(tmp_path)
    try:
        s.request_follow();s.pause()
        for r in s.runtimes.values():r.reader.emit()
        time.sleep(.05)
        assert b.activations==0 and not any(b.sent.values())
        port=s.runtimes['left'].backend
        with pytest.raises(ValueError,match='side'):port.send_joints('right',np.zeros(6))
        with pytest.raises(ValueError,match='side'):port.read_joints('right')
    finally:close(s)


def test_gripper_ports_preserve_independent_targets(tmp_path,monkeypatch):
    import x2robot.sdk as sdk
    cfg=config(tmp_path)
    cfg=DualLiveConfig({side:replace(c,enable_live_gripper=True,gripper_direct_targets=True)
                       for side,c in cfg.configs.items()})
    values={side:[] for side in SIDES}
    for side,name in (('left','LeftGripperControllerStub'),('right','RightGripperControllerStub')):
        def factory(channel,s=side):
            return SimpleNamespace(
                get_position=lambda **kw:SimpleNamespace(position=0.),
                set_position=lambda msg,**kw:(values[s].append(msg.position) or SimpleNamespace(is_success=True)))
        monkeypatch.setattr(sdk,name,factory)
    shared=SharedX1Connection(cfg);shared.robot=FakeRobot()
    ports={side:X1ArmPort(shared,c) for side,c in cfg.configs.items()}
    try:
        for port in ports.values():port.connect();port.activate()
        ports['left'].send_gripper_ratio(1.)
        ports['right'].send_gripper_ratio(.2)
        assert values['left']==pytest.approx([1.53])
        assert values['right']==pytest.approx([.306])
        assert shared.robot.connects==shared.robot.activations==1
    finally:shared.close()


def test_live_configuration_rejects_duplicate_adapters_and_uses_wired_shared_policy(tmp_path):
    cfg=config(tmp_path)
    for key in ('leader_can_interface','leader_can_serial'):
        values=dict(cfg.configs)
        values['right']=replace(values['right'],**{key:getattr(values['left'],key)})
        with pytest.raises(ValueError,match='独立'):DualLiveConfig(values)
    live=load_dual_live_config(Path(__file__).resolve().parents[1]/'config.dual-live.json',arm_pairing='same_side')
    assert live.configs['left'].leader_can_interface=='can1'
    assert live.configs['right'].leader_can_interface=='can0'
    assert all(c.robot_address=='192.0.2.10:50051' and c.rate_hz==100 and
               c.mapping_mode=='absolute' for c in live.configs.values())


@pytest.mark.parametrize('mode',['legacy','ruckig'])
def test_home_boundary_feedback_overshoot_clamps_and_follows_both_arms(tmp_path,mode):
    import json
    robot=FakeRobot()
    robot.q['left']=np.array([-0.0005,0.0029,-0.0109,0.0227,-0.0040,-0.0093])
    robot.q['right']=np.array([0.0002,-0.0008,0.001342,0.0338,-0.0120,0.0128])
    s,b=session(tmp_path,mode,robot=robot)
    try:
        s.request_follow()
        s.runtimes['left'].reader.emit(q=(.1,.3,-.4,0.,0.,0.))
        s.runtimes['right'].reader.emit(q=(-.1,.3,-.45,0.,0.,0.))
        wait_for(lambda:all(len(b.sent[side])>5 for side in SIDES))
        assert not s.failed.is_set()
        for side,r in s.runtimes.items():
            limits=r.mapper.x1.limits
            for cmd in b.sent[side]:
                assert np.all(cmd>=limits[:,0]-1e-9) and np.all(cmd<=limits[:,1]+1e-9)
        right_log=Path(s.runtimes['right'].event_log.path)
    finally:close(s)
    events=[json.loads(line) for line in right_log.read_text().splitlines()]
    clamped=[e for e in events if e['event']=='feedback_boundary_clamped']
    assert clamped and clamped[0]['joint_index']==3 and clamped[0]['excess_rad']==pytest.approx(0.001342)


def test_large_out_of_limit_feedback_faults_both_arms_instead_of_clamping(tmp_path):
    robot=FakeRobot()
    robot.q['right']=np.array([0.,0.,0.15,0.,0.,0.])
    s,b=session(tmp_path,'ruckig',robot=robot)
    try:
        s.request_follow()
        s.runtimes['left'].reader.emit(q=(.1,.3,-.4,0.,0.,0.))
        s.runtimes['right'].reader.emit(q=(-.1,.3,-.45,0.,0.,0.))
        wait_for(lambda:s.failed.is_set() and all(r.snapshot()['state']=='故障' for r in s.runtimes.values()))
        assert '超出限位' in s.status()['failure_reason']
        assert b.attempts['right']==0
    finally:close(s)


def test_command_thread_catches_limiter_initialization_error_and_faults_cleanly(tmp_path,monkeypatch):
    def broken_limiter(*args,**kwargs):
        raise ValueError('injected limiter init failure')
    monkeypatch.setattr('teleop.runtime.RateLimiter',broken_limiter)
    s,b=session(tmp_path,'ruckig')
    try:
        s.request_follow()
        s.runtimes['left'].reader.emit()
        s.runtimes['right'].reader.emit()
        wait_for(lambda:s.failed.is_set() and all(r.snapshot()['state']=='故障' for r in s.runtimes.values()))
        assert 'injected limiter init failure' in s.status()['failure_reason']
        assert not any(b.attempts.values())
        for r in s.runtimes.values():
            cmd_threads=[t for t in r.threads if t.name=='joint-command']
            assert cmd_threads and cmd_threads[0].is_alive()
    finally:close(s)
