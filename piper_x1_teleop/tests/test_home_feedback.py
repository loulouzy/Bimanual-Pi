"""Factory homing ROS freshness, protection and read-only routing."""
import importlib.util
import sys
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import pytest

spec=importlib.util.spec_from_file_location('home_feedback_tests',Path(__file__).resolve().parents[1]/'robot_scripts/home_feedback.py')
m=importlib.util.module_from_spec(spec)
with patch.object(sys,'path',[str(Path(__file__).resolve().parents[1]/'robot_scripts')]+sys.path):
    spec.loader.exec_module(m)


@pytest.fixture
def reader(monkeypatch):
    clock=SimpleNamespace(now=100.)
    monkeypatch.setattr(m,'time',SimpleNamespace(monotonic=lambda:clock.now,sleep=lambda delay:None))
    f=m.HomeFeedback()
    monkeypatch.setattr(f,'_start',lambda:None)
    f.process=SimpleNamespace(poll=lambda:None)
    def feed(stamp=1):
        f._accept(dict(state=0,error=''))
        for key,names in m.NAMES.items():
            f._accept(dict(key=key,names=names,q=[0.]*len(names),stamp=stamp))
    feed()
    return f,clock,feed


def test_snapshot_requires_all_sources_and_unchanged_timestamps_do_not_refresh(reader):
    f,clock,feed=reader
    assert set(f.snapshot())==set(m.NAMES)
    clock.now+=.6;feed(stamp=1)
    with pytest.raises(m.FeedbackNotReady,match='新鲜反馈'):f.snapshot()
    feed(stamp=2)
    assert f.snapshot()['left_arm']==[0.]*6


def test_missing_gripper_or_lift_prevents_motion_preflight(reader):
    f,clock,feed=reader
    del f.samples['left_gripper']
    with pytest.raises(m.FeedbackNotReady,match='left_gripper'):f.snapshot()
    feed(2);del f.samples['lift']
    with pytest.raises(m.FeedbackNotReady,match='lift'):f.snapshot()


def test_protection_stops_instead_of_waiting(reader):
    f,clock,feed=reader
    f._accept(dict(state=7,error='tracking protection'))
    with pytest.raises(RuntimeError,match='保护状态') as exc:f.snapshot()
    assert not isinstance(exc.value,m.FeedbackNotReady)


@pytest.mark.parametrize('names,q,stamp',[(['wrong']*6,[0.]*6,1),
    ([f'left_arm_joint{i}' for i in range(1,7)],[float('nan')]*6,1),
    ([f'left_arm_joint{i}' for i in range(1,7)],[0.]*6,0)])
def test_bad_data_is_fatal(reader,names,q,stamp):
    f,clock,feed=reader
    with pytest.raises(ValueError):f._accept(dict(key='left_arm',names=names,q=q,stamp=stamp))


def test_gap_waits_then_advances_recovery_generation_without_replaying_commands(reader,monkeypatch):
    f,clock,feed=reader
    clock.now+=1.
    def recover(delay):
        clock.now+=.1
        feed(2)
    monkeypatch.setattr(m.time,'sleep',recover)
    assert f.read('left_arm')==[0.]*6
    assert f.generation==1 and f.waited_s==pytest.approx(.1)


def test_wait_can_be_interrupted(reader,monkeypatch):
    f,clock,feed=reader
    clock.now+=1.
    monkeypatch.setattr(m.time,'sleep',lambda delay:(_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):f.read('left_arm')


def test_proxy_routes_all_reads_to_ros_and_writes_to_existing_sdk(reader):
    f,clock,feed=reader
    calls=[]
    def fail(**kwargs):raise AssertionError('broken SDK getter must not be called')
    sdk=SimpleNamespace(**{key:SimpleNamespace(get_joint_states=fail,get_position=fail,
        get_lift_position=fail,set_position=lambda msg:calls.append(msg)) for key in m.NAMES})
    robot=m.FeedbackRobot(sdk,f)
    assert robot.left_arm.get_joint_states().position==[0.]*6
    assert robot.right_gripper.get_position().position==0.
    assert robot.lift.get_lift_position().position==0.
    assert calls==[]
    robot.left_gripper.set_position('explicit command')
    assert calls==['explicit command']


def test_sdk_task_readback_requires_fresh_valid_schema(reader,monkeypatch):
    f,clock,feed=reader
    f._accept(dict(sdk_task=dict(type=5,status=3,error_code=0)))
    assert f.read_sdk_task()==dict(type=5,status=3,error_code=0)
    with pytest.raises(ValueError):f._accept(dict(sdk_task=dict(type=5,status=3,error_code=False)))
    clock.now+=1.;feed(2)
    monkeypatch.setattr(m.time,'sleep',lambda delay:setattr(clock,'now',clock.now+delay))
    with pytest.raises(RuntimeError,match='无法读取新鲜SDK任务状态'):f.read_sdk_task(timeout=.1)


def test_task_readback_cannot_bypass_protection(reader):
    f,clock,feed=reader
    f._accept(dict(sdk_task=dict(type=5,status=3,error_code=0)))
    f._accept(dict(state=7,error='hardware protection'))
    with pytest.raises(RuntimeError,match='保护状态'):f.read_sdk_task()


def test_supervisor_startup_diagnostics_do_not_poison_feedback():
    f=m.HomeFeedback()
    process=SimpleNamespace(stdout=iter(['{"startup_stage":"preparing_sdk_environment"}',
        '{"startup_stage":"starting_readonly_subscriber"}','{"state":0,"error":""}']))
    f._run(process)
    assert f.error is None and f.state[:2]==(0,'')


def test_joint_task_readback_keeps_history_and_independent_sdk_proof(reader):
    f,clock,feed=reader
    f._accept(dict(sdk_task=dict(type=5,status=3,error_code=4)))
    f._accept(dict(sdk_status=dict(status=1,error_reason='')))
    result=f.read_sdk_task(include_sdk_status=True)
    assert result==dict(type=5,status=3,error_code=4,sdk_status=dict(status=1,error_reason=''))
    assert f.read_sdk_task()==dict(type=5,status=3,error_code=4)


@pytest.mark.parametrize('status',[dict(status=True,error_reason=''),dict(status=4,error_reason=''),
    dict(status=1,error_reason=None),dict(status=1)])
def test_invalid_sdk_realtime_status_is_rejected(reader,status):
    f,_,_=reader
    with pytest.raises(ValueError,match='SDK实时状态'):f._accept(dict(sdk_status=status))


@pytest.mark.parametrize('missing,after',[(False,0.),(True,0.),(False,100.05)])
def test_joint_readback_rejects_stale_missing_or_pre_request_sdk(reader,monkeypatch,missing,after):
    f,clock,feed=reader
    if not missing:f._accept(dict(sdk_status=dict(status=1,error_reason='')))
    clock.now=100.1 if after else 102.;feed(2)
    f._accept(dict(sdk_task=dict(type=5,status=3,error_code=4)))
    def tick(delay):
        clock.now+=delay
        feed(int(clock.now*100))
        f._accept(dict(sdk_task=dict(type=5,status=3,error_code=4)))
    monkeypatch.setattr(m.time,'sleep',tick)
    with pytest.raises(RuntimeError,match='SDK实时状态'):
        f.read_sdk_task(include_sdk_status=True,after=after,timeout=.1)


def test_new_sdk_observation_after_request_can_be_confirmed(reader,monkeypatch):
    f,clock,feed=reader
    f._accept(dict(sdk_task=dict(type=5,status=3,error_code=4)))
    f._accept(dict(sdk_status=dict(status=1,error_reason='')))
    def new_sample(delay):
        clock.now+=delay
        feed(2)
        f._accept(dict(sdk_task=dict(type=5,status=3,error_code=4)))
        f._accept(dict(sdk_status=dict(status=1,error_reason='')))
    monkeypatch.setattr(m.time,'sleep',new_sample)
    assert f.read_sdk_task(include_sdk_status=True,after=100.01)['sdk_status']['status']==1
