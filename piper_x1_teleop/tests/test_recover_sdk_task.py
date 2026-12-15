"""Ending a specifically failed SDK task cannot start motion or reset faults."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
import pytest

spec=importlib.util.spec_from_file_location('recover_sdk_task_unit',Path(__file__).resolve().parents[1]/'robot_scripts/recover_sdk_task.py')
m=importlib.util.module_from_spec(spec)
native=ModuleType('native_home');native.RosTransport=None
with patch.dict(sys.modules,{'native_home':native}):spec.loader.exec_module(m)

class IO:
    def __init__(self):
        self.now=1.;self.stops=0;self.task=dict(type=5,status=4,error_code=4)
        self.done=True;self.accept=True
    def snapshot(self):return dict(task=dict(self.task))
    def require_services(self):pass
    def spin(self,dt):self.now+=dt
    def stop_sdk(self):
        self.stops+=1
        if self.accept:self.task=dict(type=0,status=1,error_code=0)
        return SimpleNamespace(done=lambda:self.done,result=lambda:SimpleNamespace(res=self.accept,error_code=4))

def run(io,execute=True,cancelled=lambda:False):
    return m.RecoverSdkTask(io,cancelled,emit=lambda s:None,clock=lambda:io.now).run(execute)

def test_read_only_does_not_stop_failed_task():
    io=IO();assert '只读' in run(io,False);assert io.stops==0

def test_only_failed_sdk_is_ended_once_and_no_motion_resumes():
    io=IO();assert '保持停止' in run(io);assert io.stops==1


def test_idle_keeps_old_running_error_without_another_stop():
    io=IO();io.task=dict(type=0,status=1,error_code=4)
    assert '已空闲' in run(io)
    assert io.stops==0


def test_accepted_stop_confirms_idle_even_when_vendor_retains_old_error():
    io=IO();native=io.stop_sdk
    def stop():
        result=native();io.task=dict(type=0,status=1,error_code=4);return result
    io.stop_sdk=stop
    assert '会话已结束' in run(io)
    assert io.stops==1

@pytest.mark.parametrize('task',[dict(type=5,status=3,error_code=0),dict(type=6,status=4,error_code=4),dict(type=5,status=4,error_code=1)])
def test_never_stops_other_or_healthy_tasks(task):
    io=IO();io.task=task
    with pytest.raises(RuntimeError,match='不是预期'):run(io)
    assert io.stops==0

def test_recheck_prevents_stop_after_task_changes():
    io=IO();io.require_services=lambda:setattr(io,'task',dict(type=6,status=3,error_code=0))
    with pytest.raises(RuntimeError,match='已变化'):run(io)
    assert io.stops==0

def test_timeout_is_not_replayed():
    io=IO();io.done=False
    with pytest.raises(RuntimeError,match='结果未知'):run(io)
    assert io.stops==1

def test_vendor_rejection_is_not_replayed_or_reset():
    io=IO();io.accept=False
    with pytest.raises(RuntimeError,match='厂家拒绝'):run(io)
    assert io.stops==1

def test_protection_or_cancel_prevents_stop():
    io=IO();assert '已取消' in run(io,cancelled=lambda:True);assert io.stops==0
    def protected():raise RuntimeError('hardware protection')
    io.snapshot=protected
    with pytest.raises(RuntimeError,match='hardware protection'):run(io)
    assert io.stops==0
