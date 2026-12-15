"""Teleoperation's SDK proof must be fresh and observed after a mode request."""
import json
import threading
from types import SimpleNamespace
import pytest
from teleop import ros_feedback as m


@pytest.fixture
def reader(monkeypatch):
    clock=SimpleNamespace(now=100.)
    monkeypatch.setattr(m,'time',SimpleNamespace(monotonic=lambda:clock.now))
    r=m.ROSFeedback.__new__(m.ROSFeedback)
    r.lock=threading.Lock();r.sdk_task=None;r.sdk_status=None;r.samples={}
    r.sides=('left',);r.max_age_s=.3;r.error=None;r.robot_error=''
    r.robot_state_received_at=clock.now;r.stream_closed=False
    r.stop=SimpleNamespace(is_set=lambda:True,wait=lambda dt:(setattr(clock,'now',clock.now+dt) or False))
    def feed(*messages):
        r.process=SimpleNamespace(stdout=iter(json.dumps(x) for x in messages))
        r._run()
    feed(dict(sdk_task=dict(type=5,status=3,error_code=4)),
         dict(sdk_status=dict(status=1,error_reason='')))
    return r,clock,feed


def test_task_and_independent_sdk_proof_are_returned_without_erasing_history(reader):
    r,_,_=reader
    assert r.read_sdk_task(include_sdk_status=True)==dict(type=5,status=3,error_code=4,
                                                        sdk_status=dict(status=1,error_reason=''))


@pytest.mark.parametrize('missing,after',[(True,0.),(False,0.),(False,100.05)])
def test_missing_expired_or_pre_request_sdk_status_blocks_confirmation(reader,missing,after):
    r,clock,feed=reader
    if missing:r.sdk_status=None
    clock.now=100.1 if after else 102.
    r.robot_state_received_at=clock.now
    feed(dict(sdk_task=dict(type=5,status=3,error_code=4)))
    with pytest.raises(RuntimeError,match='SDK实时状态'):
        r.read_sdk_task(include_sdk_status=True,after=after,timeout=.05)


def test_malformed_sdk_status_fails_feedback_instead_of_confirming_running(reader):
    r,_,feed=reader
    feed(dict(sdk_status=dict(status=True,error_reason='')))
    assert 'SDK实时状态无效' in r.error


def test_hardware_protection_still_overrides_live_sdk_running(reader):
    r,_,_=reader
    r.robot_error='protective stop'
    with pytest.raises(RuntimeError,match='机器人保护状态'):
        r.read_sdk_task(include_sdk_status=True)
