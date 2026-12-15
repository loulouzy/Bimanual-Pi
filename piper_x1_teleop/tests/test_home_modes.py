"""Offline home mode gate, with fake task snapshots and RPCs."""
import importlib.util
from pathlib import Path
from types import ModuleType,SimpleNamespace
from unittest.mock import Mock,patch
import sys
import grpc
import pytest
from x2robot.sdk import ManipulatorControlMode
control=ModuleType('control_robot')
control.require_success=lambda result,name:None
control.get_manipulator_mode_or_unset=lambda r,timeout:r.robot_control.get_manipulator_control_mode(timeout=timeout).mode
spec=importlib.util.spec_from_file_location('home_modes_unit',Path(__file__).resolve().parents[1]/'robot_scripts/home_modes.py')
m=importlib.util.module_from_spec(spec)
with patch.dict(sys.modules,{'control_robot':control}), patch.object(sys,'path',
        [str(Path(__file__).resolve().parents[1]/'robot_scripts')]+sys.path):spec.loader.exec_module(m)
DESIRED=ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS
RUNNING=dict(type=5,status=3,error_code=0)
IDLE=dict(type=0,status=0,error_code=0)
ERROR=dict(type=5,status=4,error_code=4)
class Rpc(grpc.RpcError):
    def __init__(self,code=grpc.StatusCode.DEADLINE_EXCEEDED):self.status=code
    def code(self):return self.status
    def details(self):return 'injected error'
def robot(mode=DESIRED):
    return SimpleNamespace(system=SimpleNamespace(set_work_mode=Mock()),robot_control=SimpleNamespace(
        get_manipulator_control_mode=Mock(return_value=SimpleNamespace(mode=mode)),set_manipulator_control_mode=Mock()))
def test_running_sdk_reuses_both_modes_without_mutating_calls():
    r=robot();m.activate_home_modes(r,lambda **kw:RUNNING)
    r.system.set_work_mode.assert_not_called();r.robot_control.set_manipulator_control_mode.assert_not_called()
def test_error_task_prevents_any_mode_request():
    r=robot()
    with pytest.raises(RuntimeError,match='厂家任务异常'):m.activate_home_modes(r,lambda **kw:ERROR)
    r.system.set_work_mode.assert_not_called();r.robot_control.get_manipulator_control_mode.assert_not_called()
@pytest.mark.parametrize('timeout',[False,True])
def test_one_sdk_request_and_fresh_confirmed_readback(timeout):
    r=robot();states=iter([IDLE,RUNNING,RUNNING]);reads=[]
    if timeout:r.system.set_work_mode.side_effect=Rpc()
    def read(**kw):reads.append(kw);return next(states)
    m.activate_home_modes(r,read)
    assert r.system.set_work_mode.call_count==1 and r.system.set_work_mode.call_args.kwargs['timeout']==12
    assert reads[1]['after']>0

def test_timeout_followed_by_task_error_stops_before_joint_mode():
    r=robot();r.system.set_work_mode.side_effect=Rpc();states=iter([IDLE,ERROR])
    with pytest.raises(RuntimeError,match='厂家任务异常'):m.activate_home_modes(r,lambda **kw:next(states))
    assert r.system.set_work_mode.call_count==1
    r.robot_control.get_manipulator_control_mode.assert_not_called()

def test_explicit_rejection_is_not_hidden_by_readback():
    r=robot();r.system.set_work_mode.side_effect=Rpc(grpc.StatusCode.PERMISSION_DENIED)
    with pytest.raises(RuntimeError,match='厂家拒绝'):m.activate_home_modes(r,lambda **kw:IDLE)
    assert r.system.set_work_mode.call_count==1

def test_no_task_readback_keeps_timed_out_result_unknown():
    r=robot();r.system.set_work_mode.side_effect=Rpc()
    with pytest.raises(RuntimeError,match='执行结果可能未知'):m.activate_home_modes(r)
    assert r.system.set_work_mode.call_count==1

@pytest.mark.parametrize('confirmed',[False,True])
def test_joint_timeout_reads_back_once_without_repeating_write(confirmed):
    r=robot(None);r.robot_control.set_manipulator_control_mode.side_effect=Rpc()
    if confirmed:r.robot_control.get_manipulator_control_mode.side_effect=[SimpleNamespace(mode=None),SimpleNamespace(mode=DESIRED),SimpleNamespace(mode=DESIRED)]
    if confirmed:m.activate_home_modes(r,lambda **kw:RUNNING)
    else:
        with pytest.raises(RuntimeError,match='关节模式切换结果未确认'):m.activate_home_modes(r,lambda **kw:RUNNING)
    assert r.robot_control.set_manipulator_control_mode.call_count==1


def test_paused_sdk_is_not_mislabelled_as_error_or_blindly_restarted():
    r=robot()
    with pytest.raises(RuntimeError,match='暂停状态'):
        m.activate_home_modes(r,lambda **kw:dict(type=5,status=4,error_code=0))
    r.system.set_work_mode.assert_not_called()


def test_other_owner_is_not_replaced_by_sdk_home():
    r=robot()
    with pytest.raises(RuntimeError,match='其他控制任务'):
        m.activate_home_modes(r,lambda **kw:dict(type=1,status=3,error_code=0))
    r.system.set_work_mode.assert_not_called()


def test_idle_vendor_history_does_not_block_a_new_explicit_sdk_request():
    r=robot();states=iter([dict(type=0,status=1,error_code=4),RUNNING,RUNNING])
    m.activate_home_modes(r,lambda **kw:next(states))
    assert r.system.set_work_mode.call_count==1


HISTORY_RUNNING=dict(type=5,status=3,error_code=4,sdk_status=dict(status=1,error_reason=''))


@pytest.mark.parametrize('rpc_timeout',[False,True])
def test_running_history_confirmed_by_independent_sdk_status_after_single_request(rpc_timeout):
    r=robot()
    if rpc_timeout:r.system.set_work_mode.side_effect=Rpc()
    states=iter([dict(type=0,status=1,error_code=4,sdk_status=dict(status=2,error_reason='')),
                 HISTORY_RUNNING,HISTORY_RUNNING])
    m.activate_home_modes(r,lambda **kw:next(states))
    assert r.system.set_work_mode.call_count==1
    r.robot_control.set_manipulator_control_mode.assert_not_called()


def test_existing_running_history_is_reused_only_with_sdk_running_proof():
    r=robot()
    m.activate_home_modes(r,lambda **kw:HISTORY_RUNNING)
    r.system.set_work_mode.assert_not_called()


def test_real_sdk_error_even_with_task_running_blocks_before_any_setters():
    r=robot()
    task=dict(HISTORY_RUNNING,sdk_status=dict(status=3,error_reason='live failure'))
    with pytest.raises(RuntimeError,match='SDK服务异常'):
        m.activate_home_modes(r,lambda **kw:task)
    r.system.set_work_mode.assert_not_called()
    r.robot_control.get_manipulator_control_mode.assert_not_called()
