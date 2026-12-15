"""Safety decisions for the standalone recovery entry point; no robot access."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

spec = importlib.util.spec_from_file_location('sdk_recovery_worker_test',
    Path(__file__).resolve().parents[1] / 'robot_scripts/sdk_recovery_worker.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class IO:
    def __init__(self):
        self.value = dict(task=dict(type=5, status=4, error_code=4),
                          protection=dict(robot_state=0, error_msg=''),
                          monitor=dict(has_error=False), sdk=dict(status=3, error_reason='old timeout'),
                          joint_motion_rad=0.)
        self.calls, self.accept, self.change = [], True, False
        self.types = [SimpleNamespace(Request=lambda **kw: kw)] * 3

    def snapshot(self):
        value = copy.deepcopy(self.value)
        if self.change:
            self.value['task'] = dict(type=6, status=3, error_code=0)
        return value

    def call(self, index, request, timeout):
        self.calls.append((index, request))
        if self.accept:
            self.value['task'] = dict(type=0, status=1, error_code=4)
            self.value['sdk'] = dict(status=2, error_reason='')
        return SimpleNamespace(res=self.accept, error_code=0 if self.accept else 2)

    def spin(self, duration):
        pass


def test_readonly_never_mutates():
    io = IO()
    m.recover(io)
    assert io.calls == []


def test_stop_exact_failed_sdk_once_and_preserve_idle_historical_error():
    io = IO()
    after = m.recover(io, execute=True)
    assert io.calls == [(1, dict(operation_type=2, task_type=5, is_from_remote=False))]
    assert after['task'] == dict(type=0, status=1, error_code=4)


@pytest.mark.parametrize('task', [dict(type=5, status=3, error_code=0),
    dict(type=6, status=4, error_code=4), dict(type=5, status=4, error_code=1),
    dict(type=5, status=2, error_code=4), dict(type=0, status=1, error_code=3)])
def test_other_or_healthy_or_initializing_task_is_never_stopped(task):
    io = IO()
    io.value['task'] = task
    with pytest.raises(RuntimeError, match='任务不在允许'):
        m.recover(io, execute=True)
    assert io.calls == []


def test_task_race_does_not_stop_new_owner():
    io = IO()
    io.change = True
    with pytest.raises(RuntimeError):
        m.recover(io, execute=True)
    assert io.calls == []


@pytest.mark.parametrize('unsafe', ['protection', 'moving', 'hardware'])
def test_protection_and_motion_block_writes(unsafe):
    io = IO()
    if unsafe == 'protection':
        io.value['protection']['robot_state'] = 7
    elif unsafe == 'moving':
        io.value['joint_motion_rad'] = .01
    else:
        io.value['monitor']['safety_controller_info'] = dict(has_error=True)
    with pytest.raises(RuntimeError):
        m.recover(io, execute=True, recover_exception=True)
    assert io.calls == []


def test_latched_sdk_error_is_not_reported_as_recovered():
    io = IO()
    io.value['task'] = dict(type=0, status=1, error_code=4)
    with pytest.raises(RuntimeError, match='SDK服务仍报告ERROR'):
        m.recover(io, execute=True)
    assert io.calls == []


def test_recover_exception_refuses_aggregate_monitor_fault():
    io = IO()
    io.value['task'] = dict(type=0, status=1, error_code=4)
    io.value['monitor']['has_error'] = True
    with pytest.raises(RuntimeError, match='综合监控'):
        m.recover(io, execute=True, recover_exception=True)
    assert io.calls == []


def test_vendor_rejection_is_not_retried():
    io = IO()
    io.accept = False
    with pytest.raises(RuntimeError, match='厂家拒绝'):
        m.recover(io, execute=True)
    assert len(io.calls) == 1


def test_ambiguous_write_timeout_is_not_retried():
    io = IO()
    def call(*args):
        io.calls.append(args)
        raise RuntimeError('回执超时，执行结果未知')
    io.call = call
    with pytest.raises(RuntimeError, match='结果未知'):
        m.recover(io, execute=True)
    assert len(io.calls) == 1


def test_optional_exception_recovery_once_from_idle():
    io = IO()
    io.value['task'] = dict(type=0, status=1, error_code=4)
    m.recover(io, execute=True, recover_exception=True)
    assert io.calls == [(2, {})]


def test_restart_only_prepared_from_idle_with_sdk_error():
    io = IO()
    io.value['task'] = dict(type=0, status=1, error_code=4)
    result = m.recover(io, execute=True, prepare_restart=True)
    assert result['sdk']['status'] == 3
    assert io.calls == []


def test_healthy_idle_restart_preparation_is_idempotent():
    io = IO()
    io.value['task'] = dict(type=0, status=1, error_code=4)
    io.value['sdk'] = dict(status=0, error_reason='')
    assert m.recover(io, execute=True, prepare_restart=True)['sdk']['status'] == 0
    assert io.calls == []
