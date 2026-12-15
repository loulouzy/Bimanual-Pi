"""A retained task error cannot override independent live SDK evidence."""
from types import SimpleNamespace
import pytest
from robot_scripts import sdk_task_state as m


def task(status=3,error=4,sdk=1,reason=''):
    return dict(type=5,status=status,error_code=error,sdk_status=dict(status=sdk,error_reason=reason))


def test_running_task_history_requires_sdk_running_with_empty_error():
    value=task()
    m.check_task(value)
    assert m.running_sdk(value) and value['error_code']==4


@pytest.mark.parametrize('value',[task(sdk=3),task(sdk=1,reason='actual fault'),
    task(status=4),task(error=3),dict(type=6,status=3,error_code=4)])
def test_current_fault_or_another_task_is_never_treated_as_history(value):
    with pytest.raises(RuntimeError):m.check_task(value)
    assert not m.running_sdk(value)


@pytest.mark.parametrize('value',[task(sdk=0),task(sdk=2),task(status=2),
    dict(type=5,status=3,error_code=4)])
def test_missing_or_inconsistent_proof_is_pending_and_never_running(value):
    with pytest.raises(m.SdkStateNotReady):m.check_task(value)
    assert not m.running_sdk(value)


def test_initialization_and_stale_sdk_transition_wait_without_mode_request(monkeypatch):
    clock=SimpleNamespace(now=1.)
    monkeypatch.setattr(m,'time',SimpleNamespace(monotonic=lambda:clock.now,
        sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    values=iter([task(status=2,sdk=0),task(sdk=0),task()]);reads=[]
    def read(**kwargs):reads.append(kwargs);return next(values)
    assert m.read_checked_task(read,after=.5)==task()
    assert len(reads)==3 and all(x['include_sdk_status'] and x['after']==.5 for x in reads)


def test_persistent_inconsistent_state_times_out_without_reclassification(monkeypatch):
    clock=SimpleNamespace(now=1.)
    monkeypatch.setattr(m,'time',SimpleNamespace(monotonic=lambda:clock.now,
        sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    with pytest.raises(RuntimeError,match='未确认一致'):
        m.read_checked_task(lambda **kw:task(sdk=2),timeout=.1)


def test_idle_history_does_not_hide_a_live_sdk_error():
    value=dict(type=0,status=1,error_code=4,sdk_status=dict(status=3,error_reason='timeout'))
    with pytest.raises(RuntimeError,match='SDK服务异常'):m.check_task(value)


def fake_clock(monkeypatch):
    clock=SimpleNamespace(now=1.)
    monkeypatch.setattr(m,'time',SimpleNamespace(monotonic=lambda:clock.now,
        sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    return clock


def test_new_client_waits_for_previous_running_and_stopping_task_to_be_idle(monkeypatch):
    fake_clock(monkeypatch)
    idle=dict(type=0,status=1,error_code=4,sdk_status=dict(status=2,error_reason=''))
    values=iter([task(error=0),task(error=0,sdk=2),idle]);reads=[]
    def read(**kw):reads.append(kw);return next(values)
    assert m.wait_sdk_idle(read)==idle
    assert len(reads)==3
    assert all(r['include_sdk_status'] and r['after']==1. for r in reads)


def test_handoff_timeout_does_not_accept_healthy_but_still_running_task(monkeypatch):
    fake_clock(monkeypatch)
    with pytest.raises(RuntimeError,match='尚未确认退出'):
        m.wait_sdk_idle(lambda **_:task(error=0),timeout=.2)


@pytest.mark.parametrize('value',[task(sdk=3,reason='stop timeout'),task(status=4),
    dict(type=6,status=3,error_code=0,sdk_status=dict(status=2,error_reason=''))])
def test_handoff_rejects_real_errors_paused_tasks_and_other_controllers(monkeypatch,value):
    fake_clock(monkeypatch)
    with pytest.raises(RuntimeError):m.wait_sdk_idle(lambda **_:value)


def test_cancel_during_handoff_wait_never_returns_ready(monkeypatch):
    clock=fake_clock(monkeypatch)
    with pytest.raises(RuntimeError,match='等待已取消'):
        m.wait_sdk_idle(lambda **_:task(error=0),should_continue=lambda:clock.now<1.1)


def test_handoff_cannot_use_task_without_independent_sdk_status(monkeypatch):
    fake_clock(monkeypatch)
    with pytest.raises(RuntimeError,match='缺少独立SDK实时状态'):
        m.wait_sdk_idle(lambda **_:dict(type=0,status=1,error_code=0))
