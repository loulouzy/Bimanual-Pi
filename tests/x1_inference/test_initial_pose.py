from copy import deepcopy
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from x1_inference.core import defaults, models
from x1_inference.initial_pose import (FixedJointPlan, load_profiles, profile_for_task,
    validate_profile, SIDES, SPEED_RAD_S, ACCEL_RAD_S2, JERK_RAD_S3)
from x1_inference.initial_pose_worker import execute_pose
from x1_inference.motion_worker import InputLease


def config():
    return dict(max_speed_rad_s=[.4]*6, max_accel_rad_s2=[1.2]*6, max_tracking_error_rad=.12)


def zero():
    return {side:np.zeros(6) for side in SIDES}


def test_profiles_are_observed_nonzero_training_starts_for_each_task():
    profiles=load_profiles()
    assert set(profiles) == {'both_arms'}
    assert profiles['both_arms']['sample_count'] == 40
    assert profiles['both_arms']['episode_index'] == 33
    for name,profile in profiles.items():
        assert profile_for_task(profile['prompt'])[0]==name
        joints=validate_profile(profile)
        assert all(joints[side][2]<-.5 and joints[side][3]>.3 for side in SIDES)
        assert profile['frame_index']==0 and profile['timestamp_s']==0
    with pytest.raises(ValueError,match='没有对应'):
        profile_for_task('Some untrained task.')


@pytest.mark.parametrize('bad', ['nan','outside','dimension','missing'])
def test_invalid_fixed_pose_rejected_before_motion(bad):
    profile=deepcopy(load_profiles()['both_arms'])
    if bad=='nan':profile['joints']['left'][0]=float('nan')
    if bad=='outside':profile['joints']['right'][0]=100
    if bad=='dimension':profile['joints']['left']=[0]*7
    if bad=='missing':profile['joints'].pop('right')
    with pytest.raises((ValueError,KeyError)):
        validate_profile(profile)


@pytest.mark.parametrize('reduced_config_limits', [False, True])
def test_quintic_path_derivative_bounds_endpoints_and_no_overshoot(reduced_config_limits):
    goal=validate_profile(load_profiles()['both_arms'])
    cfg=config()
    if reduced_config_limits:
        cfg['max_speed_rad_s'][2]=.06
        cfg['max_accel_rad_s2'][1]=.05
    plan=FixedJointPlan(zero(),goal,cfg)
    stamps=np.linspace(0,plan.duration,4001)
    dt=stamps[1]-stamps[0]
    for side in SIDES:
        q=np.array([plan.at(t)[side] for t in stamps])
        assert np.all(q>=np.minimum(0,goal[side])-1e-12)
        assert np.all(q<=np.maximum(0,goal[side])+1e-12)
        assert np.all(np.max(np.abs(np.diff(q,axis=0)/dt),axis=0)<=plan.speed+1e-7)
        assert np.all(np.max(np.abs(np.diff(q,n=2,axis=0)/dt**2),axis=0)<=plan.accel+1e-5)
        assert np.max(np.abs(np.diff(q,n=3,axis=0)/dt**3))<=JERK_RAD_S3+1e-4
        np.testing.assert_array_equal(plan.at(0)[side],np.zeros(6))
        np.testing.assert_allclose(plan.at(plan.duration+1)[side],goal[side],atol=1e-15)
        assert np.max(np.abs(np.diff(q,axis=0)[[0,-1]]/dt))<1e-6
    assert plan.summary()['max_speed_rad_s'][2]==(.06 if reduced_config_limits else SPEED_RAD_S)
    assert plan.summary()['max_accel_rad_s2'][1]==(.05 if reduced_config_limits else ACCEL_RAD_S2)
    assert not plan.summary()['gripper_commands'] and not plan.summary()['lift_commands']


def test_initial_pose_moves_faster_and_does_not_keep_old_four_second_floor():
    goal=validate_profile(load_profiles()['both_arms'])
    plan=FixedJointPlan(zero(),goal,config())
    old_duration=max(4.,1.875*max(np.max(np.abs(q)) for q in goal.values())/.12)
    assert plan.duration < old_duration/2
    small={side:np.zeros(6) for side in SIDES}
    small['left'][0]=.02
    assert FixedJointPlan(zero(),small,config()).duration==2.


class FastEvent(threading.Event):
    def wait(self, timeout=None):
        time.sleep(min(timeout or 0,.0001))
        return self.is_set()


class Robot:
    def __init__(self,start=None):
        self.q={s:q.copy() for s,q in (start or zero()).items()}
        self.activated=0
        self.sent=[]
        self.fail_feedback=False
        self.cancel_on_send=None
        self.cancel_on_read=None
        self.stamp=1_000_000_000
    def read_joints(self,side):
        if self.fail_feedback:raise RuntimeError('hardware protection')
        if self.cancel_on_read:self.cancel_on_read.set()
        self.stamp+=10_000_000
        return SimpleNamespace(joints=self.q[side].copy(),source_timestamp_ns=self.stamp)
    def activate(self,should_continue):
        assert should_continue()
        self.activated+=1
    def send_joints(self,side,q):
        self.sent.append((side,q.copy()))
        self.q[side]=q.copy()
        if self.cancel_on_send:self.cancel_on_send.set()


def run(robot,stopped=None,lease=None,profile=None,*,allow_j3_recovery=False):
    stopped=stopped or FastEvent()
    lease=lease or InputLease()
    # A parent-equivalent lease thread remains active throughout the test.
    end=threading.Event()
    def alive():
        while not end.wait(.02):lease.touch()
    thread=threading.Thread(target=alive,daemon=True);thread.start()
    events=[]
    try:
        result=execute_pose(robot,profile or load_profiles()['both_arms'],config(),stopped,lease,
                            events.append,time.monotonic()+10,allow_j3_recovery=allow_j3_recovery)
        return result,events
    finally:
        end.set();thread.join(timeout=1)


def test_fixed_program_reaches_measured_target_and_only_sends_arm_joints():
    robot=Robot()
    result,events=run(robot)
    assert result['initial_pose_complete'] and robot.activated==1
    targets=validate_profile(load_profiles()['both_arms'])
    for side in SIDES:
        np.testing.assert_allclose(robot.q[side],targets[side])
        samples=np.array([q for s,q in robot.sent if s==side])
        assert np.max(np.abs(np.diff(samples,axis=0)))<=SPEED_RAD_S/30+1e-9
    assert result['commands']==len(robot.sent)
    assert all(event['event'] in ('initial_pose_plan','initial_pose_joint_ack','initial_pose_progress') for event in events)


def test_already_at_training_pose_does_not_activate_or_send():
    robot=Robot(validate_profile(load_profiles()['both_arms']))
    result,_=run(robot)
    assert result['already_at_target'] and result['commands']==0
    assert robot.activated==0 and not robot.sent


def test_initial_pose_closes_both_grippers_smoothly_when_requested():
    class FakeGripper:
        def __init__(self, ratio, *, min_ratio=0.0):
            self.ratio = float(ratio)
            self.min_ratio = float(min_ratio)
            self.active = False
            self.last_gripper_target = None
            self.sent = []

        def read_gripper(self):
            return self.ratio

        def send_gripper_ratio(self, target):
            assert self.active
            prev = (self.last_gripper_target / 1.53) if self.last_gripper_target is not None else self.ratio
            step = min(0.15, max(-0.15, float(target) - prev))
            next_cmd = float(np.clip(prev + step, 0.0, 1.0))
            self.last_gripper_target = next_cmd * 1.53
            self.ratio = max(self.min_ratio, next_cmd)
            self.sent.append(next_cmd)
            return True

    goal = validate_profile(load_profiles()['both_arms'])
    robot = Robot(goal)  # already at arm pose, but both grippers open
    grippers = {'left': FakeGripper(0.9), 'right': FakeGripper(0.7)}
    events = []
    result = execute_pose(
        robot, load_profiles()['both_arms'], config(), FastEvent(), InputLease(),
        events.append, time.monotonic() + 10, close_grippers=True, grippers=grippers,
    )
    assert result['initial_pose_complete']
    assert result['grippers']['already_closed'] is False
    assert result['grippers']['target_ratio'] == 0.0
    assert result['grippers']['measured']['left'] <= 0.025
    assert result['grippers']['measured']['right'] <= 0.025
    assert len(grippers['left'].sent) >= 5 and len(grippers['right'].sent) >= 4
    assert any(e['event'] == 'initial_pose_grippers_close_started' for e in events)
    assert robot.activated == 1

    # When both grippers are already closed (including small negative encoder noise) and arms at target,
    # no activation or commands happen.
    robot2 = Robot(goal)
    grippers2 = {'left': FakeGripper(-0.003), 'right': FakeGripper(0.005)}
    result2 = execute_pose(
        robot2, load_profiles()['both_arms'], config(), FastEvent(), InputLease(),
        lambda _e: None, time.monotonic() + 10, close_grippers=True, grippers=grippers2,
    )
    assert result2['grippers']['already_closed'] is True
    assert robot2.activated == 0 and not grippers2['left'].sent and not grippers2['right'].sent

    # When only one gripper is open and the other is already closed with slight negative noise,
    # only the open side needs closing commands.
    robot3 = Robot(goal)
    grippers3 = {'left': FakeGripper(-0.003), 'right': FakeGripper(0.85)}
    result3 = execute_pose(
        robot3, load_profiles()['both_arms'], config(), FastEvent(), InputLease(),
        lambda _e: None, time.monotonic() + 10, close_grippers=True, grippers=grippers3,
    )
    assert result3['grippers']['already_closed'] is False
    assert not grippers3['left'].sent and len(grippers3['right'].sent) >= 5
    assert result3['grippers']['measured']['right'] <= 0.025

    # If a gripper is physically blocked from closing, raise TimeoutError cleanly.
    robot4 = Robot(goal)
    grippers4 = {'left': FakeGripper(0.8, min_ratio=0.4), 'right': FakeGripper(0.8)}
    lease4 = InputLease()
    end4 = threading.Event()
    def alive4():
        while not end4.wait(.02):
            lease4.touch()
    t4 = threading.Thread(target=alive4, daemon=True)
    t4.start()
    try:
        with pytest.raises(TimeoutError, match=r'左夹爪未关闭到位'):
            execute_pose(
                robot4, load_profiles()['both_arms'], config(), FastEvent(), lease4,
                lambda _e: None, time.monotonic() + 10, close_grippers=True, grippers=grippers4,
            )
    finally:
        end4.set()
        t4.join(timeout=1)


def test_worker_serve_rejects_legacy_open_grippers_setting():
    import queue as queue_mod
    from x1_inference.initial_pose_worker import serve
    reqs = queue_mod.Queue()
    reqs.put(dict(command='connect', sides=list(SIDES), config=config(), settings=dict(open_grippers=True)))
    with pytest.raises(ValueError, match='请重启推理控制台窗口'):
        serve(reqs, threading.Event(), lambda _e: None)


def test_initial_pose_tolerates_j4_gravity_sag_and_rejects_excess_error(monkeypatch):
    import x1_inference.initial_pose_worker as worker
    goal = validate_profile(load_profiles()['both_arms'])

    class RobotWithJ4GravitySag(Robot):
        def send_joints(self, side, q):
            super().send_joints(side, q)
            if np.allclose(q, goal[side], atol=1e-10, rtol=0):
                self.q[side][3] += .045

    result, _ = run(RobotWithJ4GravitySag(), profile=load_profiles()['both_arms'])
    assert result['initial_pose_complete']

    class RobotWithExcessJ4Offset(Robot):
        def send_joints(self, side, q):
            super().send_joints(side, q)
            if side == 'left' and np.allclose(q, goal[side], atol=1e-10, rtol=0):
                self.q[side][3] += .075

    class RobotWithNonJ4Offset(Robot):
        def send_joints(self, side, q):
            super().send_joints(side, q)
            if side == 'left' and np.allclose(q, goal[side], atol=1e-10, rtol=0):
                self.q[side][1] += .038

    monkeypatch.setattr(worker, 'FINAL_SETTLE_TIMEOUT_S', .03)
    robot = RobotWithExcessJ4Offset()
    with pytest.raises(TimeoutError, match=r'左臂 J4 误差 0\.0750 rad，容差 0\.060 rad'):
        run(robot, profile=load_profiles()['both_arms'])
    assert robot.activated == 1

    robot2 = RobotWithNonJ4Offset()
    with pytest.raises(TimeoutError, match=r'左臂 J2 误差 0\.0380 rad，容差 0\.020 rad'):
        run(robot2, profile=load_profiles()['both_arms'])
    assert robot2.activated == 1


def test_cancel_after_one_ack_cannot_send_other_arm():
    robot=Robot();stop=FastEvent();robot.cancel_on_send=stop
    with pytest.raises(RuntimeError,match='已中断'):
        run(robot,stop)
    assert len(robot.sent)==1 and robot.sent[0][0]=='left'


def test_feedback_fault_and_lost_lease_stop_before_activation():
    robot=Robot();robot.fail_feedback=True
    with pytest.raises(RuntimeError,match='hardware protection'):
        run(robot)
    assert not robot.sent and not robot.activated
    robot=Robot();lease=InputLease();lease.last_seen-=1
    with pytest.raises(TimeoutError,match='保活'):
        execute_pose(robot,load_profiles()['both_arms'],config(),FastEvent(),lease,lambda event:None,time.monotonic()+5)
    assert not robot.sent and not robot.activated


def test_fixed_pose_reports_left_j3_measured_limit_before_activation():
    robot = Robot()
    robot.q['left'][2] = 0.0005750656127929688
    with pytest.raises(ValueError, match=r'左臂 J3 实测关节反馈越界：\+0\.000575 rad'):
        run(robot)
    assert not robot.sent and not robot.activated


def test_fixed_pose_recovers_observed_left_j3_before_planning():
    # Current near-zero feedback from the failed double-arm rollout.
    start = {
        'left': np.array([-.001726, .002110, .0005750656127929688, .029182, -.008202, .012016]),
        'right': np.array([-.000575, .006328, -.014380, .010872, .005531, .008202]),
    }
    robot = Robot(start)
    original_send = robot.send_joints

    def send(side, q):
        if side == 'left' and q[2] == 0:
            # The real SDK ACKed zero, but the encoder stayed just above it.
            robot.sent.append((side, q.copy()))
        else:
            original_send(side, q)

    robot.send_joints = send
    result, events = run(robot, profile=load_profiles()['both_arms'], allow_j3_recovery=True)
    assert result['initial_pose_complete'] and result['commands'] == len(robot.sent)
    recovered = next(i for i, event in enumerate(events) if event['event'] == 'initial_pose_j3_recovered')
    assert events[0]['event'] == 'initial_pose_j3_recovery_started'
    assert events[recovered + 1]['event'] == 'initial_pose_plan'
    assert events[recovered + 1]['start']['left'][2] == pytest.approx(-.003)
    assert events[recovered + 1]['start']['right'] == start['right'].tolist()
    recovery = [event for event in events[:recovered] if event['event'] == 'initial_pose_j3_recovery_ack']
    assert events[recovered]['commands'] == len(recovery)
    for side, q in robot.sent[:len(recovery)]:
        assert side == 'left' and q[2] <= 0
        np.testing.assert_array_equal(np.delete(q, 2), np.delete(start['left'], 2))
    goals = [event['target_rad'] for event in recovery]
    np.testing.assert_allclose(goals, [-.00075, -.0015, -.00225, -.003])
    assert all(abs(event['target_rad'] - event['measured_rad']) <= .0015 for event in recovery)
    assert np.all(np.diff([event['ack_monotonic_ns'] for event in recovery]) >= 75_000_000)


def test_recovery_interpolates_each_waypoint_with_logged_feedback_lag():
    robot = Robot()
    measured = .00019168853759765625
    robot.q['left'][2] = measured
    original_send = robot.send_joints

    def send(side, q):
        original_send(side, q)
        if side == 'left' and -.003 <= q[2] <= -.00075:
            # Replay the stationary encoder at the first ACK. Model a
            # persistent tracking offset for subsequent interior setpoints.
            robot.q[side][2] = q[2] + (.00075 + measured)

    robot.send_joints = send
    result, events = run(robot, allow_j3_recovery=True)
    assert result['initial_pose_complete']
    acks = [e for e in events if e['event'] == 'initial_pose_j3_recovery_ack']
    goals = [e['target_rad'] for e in acks]
    assert goals[:2] == pytest.approx([-.00075, measured - .0015])
    assert goals[-1] == pytest.approx(-.003)
    assert all(0 < e['measured_rad'] - e['target_rad'] <= .0015 for e in acks)
    assert np.all(np.diff(goals) < 0)
    assert np.all(-np.diff(goals) <= .00075 + 1e-12)
    plan = next(e for e in events if e['event'] == 'initial_pose_plan')
    assert plan['start']['left'][2] == pytest.approx(-.003 + .00075 + measured)


@pytest.mark.parametrize(('side', 'joint', 'value'), [
    ('left', 2, .0011), ('right', 2, .000575), ('left', 1, -.000575), ('right', 1, -.000575),
])
def test_j3_recovery_refuses_other_limit_violations(side, joint, value):
    robot = Robot()
    robot.q['left'][2] = .000575
    robot.q[side][joint] = value
    with pytest.raises(ValueError, match='实测关节反馈越界'):
        run(robot, allow_j3_recovery=True)
    assert not robot.sent and not robot.activated


@pytest.mark.parametrize('fault', ['out_of_bounds', 'other_axis_drift', 'stale', 'no_motion', 'rpc_failure', 'cancelled'])
def test_j3_recovery_stops_before_normal_trajectory_on_failure(monkeypatch, fault):
    from x1_inference import initial_pose_worker
    monkeypatch.setattr(initial_pose_worker, 'RECOVERY_TIMEOUT_S', .3)
    robot = Robot()
    robot.q['left'][2] = .000575
    stopped = FastEvent()
    original_read = robot.read_joints
    initial_stamp = None

    def read(side):
        status = original_read(side)
        if fault == 'stale' and initial_stamp is not None:
            status.source_timestamp_ns = initial_stamp
        return status

    def send(side, q):
        nonlocal initial_stamp
        initial_stamp = robot.stamp
        robot.sent.append((side, q.copy()))
        if fault == 'out_of_bounds':
            robot.q['left'][2] = .002
        if fault == 'other_axis_drift':
            robot.q['left'][1] = .001151
        if fault == 'cancelled':
            stopped.set()
        if fault == 'rpc_failure':
            raise RuntimeError('SDK 请求未确认')

    robot.read_joints, robot.send_joints = read, send
    with pytest.raises((ValueError, RuntimeError), match='反馈越界|左臂 J2|回退超时|已中断|SDK 请求未确认'):
        run(robot, stopped, allow_j3_recovery=True)
    expected = [-.00075, .000575 - .0015] if fault == 'no_motion' else [-.00075]
    assert all(side == 'left' for side, _ in robot.sent)
    assert [q[2] for _, q in robot.sent] == pytest.approx(expected)


def test_feedback_tracking_error_does_not_retry_motion():
    robot=Robot()
    def broken(side,q):
        robot.sent.append((side,q.copy()))
        robot.q[side]=q.copy()
        robot.q['right'][0]+=.2
    robot.send_joints=broken
    with pytest.raises(RuntimeError,match='跟踪误差'):
        run(robot)
    assert len(robot.sent)==1 and robot.sent[0][0]=='left'


def test_cancel_after_blocking_feedback_prevents_next_send():
    robot=Robot();stop=FastEvent()
    def activate(should_continue):
        robot.activated+=1
        robot.cancel_on_read=stop
    robot.activate=activate
    with pytest.raises(RuntimeError,match='已中断'):
        run(robot,stop)
    assert not robot.sent


def test_gui_initial_pose_uses_task_specific_target_and_requires_explicit_click(tmp_path,monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_inference import gui
    app=W.QApplication.instance() or W.QApplication([])
    monkeypatch.setattr(gui,'SETTINGS',tmp_path/'settings.json')
    window=gui.Window(settings={})
    window.prompt.setCurrentText(load_profiles()['both_arms']['prompt'])
    jobs=[]
    monkeypatch.setattr(window,'worker',lambda name,fn:jobs.append((name,fn)))
    monkeypatch.setattr(W.QMessageBox,'question',lambda *a:W.QMessageBox.No)
    window.move_initial_pose()
    assert not jobs
    messages=[]
    monkeypatch.setattr(W.QMessageBox,'question',lambda *a:messages.append(a[2]) or W.QMessageBox.Yes)
    moved=[]
    monkeypatch.setattr(window.controller,'move_to_training_initial',lambda profile,token:moved.append(profile))
    window.move_initial_pose()
    assert jobs[0][0]=='initial_pose'
    jobs[0][1]()
    assert moved[0]['episode_index']==33 and 'episode_000033' in messages[0]
    assert '双臂' in messages[0] and '自动缓慢关闭左右夹爪' in messages[0] and '升降保持原样' in messages[0]
    assert '自动缓慢关闭左右夹爪' in window.initial_pose_btn.toolTip()
    assert '0.3 rad/s' in messages[0] and '0.6 rad/s²' in messages[0]
    assert '左臂 J3' in messages[0] and '0.001 rad' in messages[0]
    window.timer.stop()
    window.closed=True;window.close()


@pytest.mark.parametrize('cancel', [False,True])
def test_controller_initial_movement_cleans_up_without_starting_policy(tmp_path,monkeypatch,cancel):
    import x1_inference.controller as module
    import x1_inference.initial_pose as pose_module
    monkeypatch.setattr(module,'ROOT',tmp_path)
    calls=[]
    class Motion:
        process=None
        def start(self,config,sides,settings,cancelled):
            calls.append(('start',sides))
            assert settings['task_deadline_mono']>time.monotonic()
            assert settings['close_grippers'] is True
        def move(self,profile,token,*,allow_j3_recovery=False,close_grippers=False):
            assert allow_j3_recovery and close_grippers
            calls.append(('move',profile['episode_index']))
            self.on_event(dict(event='initial_pose_progress',elapsed_s=1.,duration_s=9.))
            if cancel:token.set()
            return dict(initial_pose_complete=True,measured=profile['joints'])
        def close(self):calls.append(('close',))
    monkeypatch.setattr(pose_module,'InitialPoseProcess',Motion)
    controller=module.Controller(defaults())
    policy=SimpleNamespace(infer=lambda *args:pytest.fail('Initialization cannot run the policy'),close=lambda:None)
    controller.client=policy
    token=threading.Event()
    if cancel:
        with pytest.raises(RuntimeError,match='未完成'):
            controller.move_to_training_initial(load_profiles()['both_arms'],token)
    else:
        result=controller.move_to_training_initial(load_profiles()['both_arms'],token)
        assert result['initial_pose_complete'] and '双爪已关闭' in controller.message and '保持停止' in controller.message
    assert calls==[('start',('left','right')),('move',33),('close',)]
    assert not controller.running and controller.motion is None and controller.client is policy
    assert controller.latest_rollout is None and controller.source.recorder is None
    assert list((tmp_path/'x1_inference/logs').glob('initial-pose-*.jsonl'))
    controller.close()


def test_controller_blocks_initialization_during_inference_and_keeps_failed_cleanup_owned(tmp_path,monkeypatch):
    import x1_inference.controller as module
    import x1_inference.initial_pose as pose_module
    monkeypatch.setattr(module,'ROOT',tmp_path)
    controller=module.Controller(defaults())
    controller.running=True
    with pytest.raises(RuntimeError,match='先停止推理'):
        controller.move_to_training_initial(load_profiles()['both_arms'],threading.Event())
    controller.running=False
    class Motion:
        def start(self,*a):pass
        def move(self,*a,**k):return dict(initial_pose_complete=True)
        def close(self):raise RuntimeError('SDK cleanup still busy')
    monkeypatch.setattr(pose_module,'InitialPoseProcess',Motion)
    with pytest.raises(RuntimeError,match='cleanup'):
        controller.move_to_training_initial(load_profiles()['both_arms'],threading.Event())
    assert controller.motion is not None
    with pytest.raises(RuntimeError,match='先停止推理'):
        controller.move_to_training_initial(load_profiles()['both_arms'],threading.Event())
    controller.motion=None;controller.close()


def test_cli_default_is_readonly_and_never_starts_sdk_motion(monkeypatch,capsys):
    from x1_inference import initial_pose as module
    import sys
    monkeypatch.setattr(sys,'argv',['initial_pose','--profile','both_arms'])
    monkeypatch.setattr(module,'readonly_check',lambda profile,config:dict(readonly=True,episode=profile['episode_index']))
    monkeypatch.setattr(module,'InitialPoseProcess',lambda:pytest.fail('Default CLI must be readonly'))
    module.main()
    assert json.loads(capsys.readouterr().out)==dict(readonly=True,episode=33)
