"""Vendor ROS path: no SDK, one start, acknowledged stop and physical completion."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

spec=importlib.util.spec_from_file_location('native_home_test',Path(__file__).resolve().parents[1]/'robot_scripts/native_home.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class IO:
    def __init__(self):
        self.now=1.;self.starts=0;self.stops=0;self.ready=True;self.protected=False
        self.task_value=dict(type=0,status=1,error_code=0)
        self.receipt=True;self.finished=True;self.stale=False;self.reject_stop=False
    def spin(self,delay):self.now+=delay
    def require_services(self):
        if not self.ready:raise RuntimeError('services unavailable')
    def task(self):return dict(self.task_value)
    def snapshot(self):
        if self.protected and self.starts:raise RuntimeError('hardware protection')
        return dict(task=self.task(),mode=9,planner=3 if self.finished else 2,
                    mode_received=0 if self.stale else self.now,
                    arms={s:[0.]*6 for s in ('left','right')})
    def start_home(self):
        self.starts+=1
        if self.receipt is not False:self.task_value=dict(type=6,status=3,error_code=0)
    def start_done(self):return self.receipt is not None
    def start_result(self):return SimpleNamespace(res=self.receipt,error_code=2)
    def stop_home(self):
        self.stops+=1
        self.task_value=dict(type=0,status=1,error_code=0)
        return SimpleNamespace(done=lambda:True,result=lambda:SimpleNamespace(res=not self.reject_stop,error_code=4))


def run(io,execute=True,cancel=lambda:False):
    return m.NativeHome(io,cancel,emit=lambda s:None,clock=lambda:io.now).run(execute)


def test_check_never_requests_mode_motion_or_stop():
    io=IO();assert '只读检查结束' in run(io,False)
    assert io.starts==io.stops==0


def test_completed_requires_receipt_fresh_planner_finish_and_actual_zero():
    io=IO();assert '归位完成' in run(io)
    assert io.starts==1 and io.stops==0
    snap=io.snapshot()
    assert not m.home_finished(snap,False,1)
    snap['mode_received']=0;assert not m.home_finished(snap,True,1)
    snap['mode_received']=2;snap['planner']=2;assert not m.home_finished(snap,True,1)
    snap['planner']=3;snap['arms']['left'][5]=.1;assert not m.home_finished(snap,True,1)


def test_factory_task_error_never_starts_or_resets_anything():
    io=IO();io.task_value=dict(type=5,status=4,error_code=4)
    with pytest.raises(RuntimeError,match='厂家当前任务异常'):run(io)
    assert io.starts==io.stops==0


def test_idle_historical_sdk_error_allows_a_new_explicit_home_without_reset():
    io=IO();io.task_value=dict(type=0,status=1,error_code=4)
    assert '归位完成' in run(io)
    assert io.starts==1 and io.stops==0


def test_wait_for_other_owner_release_without_stopping_it():
    io=IO();io.task_value=dict(type=5,status=3,error_code=0)
    original=io.spin
    def spin(dt):
        original(dt)
        if io.now>2 and not io.starts:io.task_value=dict(type=0,status=1,error_code=0)
    io.spin=spin
    assert '归位完成' in run(io)
    assert io.starts==1 and io.stops==0


def test_occupied_other_owner_blocks_start_without_any_stop():
    io=IO();io.task_value=dict(type=5,status=3,error_code=0)
    with pytest.raises(RuntimeError,match='其他任务尚未释放'):run(io)
    assert io.starts==io.stops==0


def test_unavailable_cancel_service_blocks_start():
    io=IO();io.ready=False
    with pytest.raises(RuntimeError,match='services unavailable'):run(io)
    assert io.starts==0


def test_rejection_is_not_replayed_and_never_stops_other_task():
    io=IO();io.receipt=False
    with pytest.raises(RuntimeError,match='厂家拒绝ROS归位'):run(io)
    assert io.starts==1 and io.stops==0


def test_cancel_before_start_sends_nothing():
    io=IO();assert '未发送请求' in run(io,cancel=lambda:True)
    assert io.starts==io.stops==0


def test_cancel_during_motion_only_stops_owned_home_once():
    io=IO();io.finished=False
    original=io.start_home
    def start():original();io.task_value=dict(type=6,status=3,error_code=0)
    io.start_home=start
    assert '已中断' in run(io,cancel=lambda:bool(io.starts))
    assert io.starts==io.stops==1


def test_protection_attempts_home_stop_and_does_not_clear_fault():
    io=IO();io.protected=True
    original=io.start_home
    def start():original();io.task_value=dict(type=6,status=3,error_code=0)
    io.start_home=start
    with pytest.raises(RuntimeError,match='hardware protection'):run(io)
    assert io.starts==io.stops==1


def test_missing_start_receipt_is_never_replayed():
    io=IO();io.receipt=None;io.finished=False
    original=io.start_home
    def start():original();io.task_value=dict(type=6,status=3,error_code=0)
    io.start_home=start
    with pytest.raises(RuntimeError,match='回执超时'):run(io)
    assert io.starts==io.stops==1


def test_stale_finished_flag_cannot_report_success():
    io=IO();io.stale=True
    with pytest.raises(RuntimeError,match='180秒'):run(io)
    assert io.starts==1


def test_stop_rejected_is_not_reissued():
    io=IO();io.reject_stop=True;io.finished=False
    original=io.start_home
    def start():original();io.task_value=dict(type=6,status=3,error_code=0)
    io.start_home=start
    with pytest.raises(RuntimeError,match='拒绝中断归位'):run(io,cancel=lambda:bool(io.starts))
    assert io.starts==io.stops==1


def test_fresh_but_previous_finished_mode_is_not_new_execution_evidence():
    io=IO()
    io.start_home=lambda:setattr(io,'starts',io.starts+1)
    with pytest.raises(RuntimeError,match='180秒'):run(io)
    assert io.starts==1 and io.stops==0
