"""Exercise the installed SDK against a local fake gRPC server, never hardware."""
from concurrent import futures
import pytest

grpc = pytest.importorskip('grpc')
pytest.importorskip('x2robot')
from x2robot.sdk import (ModelTypeResult, RobotModelType, HeartBeatResponse,
                         ExecutionResult, ManipulatorControlModeParam,
                         ManipulatorControlMode, JointPositions)
from x2robot.sensor_msgs import JointState
from x2robot.std_msgs import Header
from x2robot.builtin_interfaces import Time
from teleop.robot import X1Robot
from types import SimpleNamespace
from unittest.mock import Mock


def test_actual_sdk_messages_over_local_fake_grpc():
    calls = []
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=6))
    q = [0., 1., -1., 0., 0., 0.]

    def method(name, response, request_type=None):
        def handle(request, context):
            calls.append((name, request_type.FromString(request) if request_type else request))
            return response.SerializeToString()
        return grpc.unary_unary_rpc_method_handler(handle)

    groups = {
        'xr.sdk.System': {
            'GetModelType': method('model', ModelTypeResult(model_type=RobotModelType.EX001)),
            'SetWorkMode': method('work_mode', ExecutionResult(is_success=True)),
        },
        'xr.sdk.State': {'HeartBeat': method('heartbeat', HeartBeatResponse())},
        'xr.sdk.RobotControl': {
            'SetManipulatorControlMode': method('set_mode', ExecutionResult(is_success=True)),
            'GetManipulatorControlMode': method('get_mode', ManipulatorControlModeParam(
                mode=ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS)),
        },
        'xr.sdk.LeftArmController': {
            'GetJointStates': method('read', JointState(name=[f'left_arm_joint{i}' for i in range(1, 7)], position=q,
                                                       header=Header(stamp=Time(sec=123, nanosec=456)))),
            'SetJointPositions': method('send', ExecutionResult(is_success=True), JointPositions),
        },
    }
    for service, handlers in groups.items():
        server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(service, handlers),))
    port = server.add_insecure_port('127.0.0.1:0')
    assert port
    server.start()
    robot = X1Robot(f'127.0.0.1:{port}', timeout=1.0)
    try:
        robot.connect()
        reading = robot.read_joints('left')
        assert list(reading.joints) == pytest.approx(q)
        assert reading.source_timestamp_ns == 123_000_000_456
        assert not {'work_mode', 'set_mode', 'send'} & {name for name, _ in calls}
        robot.activate()
        robot.send_joints('left', q)
        assert {'work_mode', 'get_mode', 'send'} <= {name for name, _ in calls}
        assert 'set_mode' not in {name for name, _ in calls}
        assert [msg.positions for name, msg in calls if name == 'send'] == [q]
    finally:
        robot.close()
        server.stop(0).wait()


def test_model_mismatch_rejected_before_modes_or_motion():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    def model(request, context):
        return ModelTypeResult(model_type=RobotModelType.CX002).SerializeToString()
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
        'xr.sdk.System', {'GetModelType': grpc.unary_unary_rpc_method_handler(model)}),))
    port = server.add_insecure_port('127.0.0.1:0')
    server.start()
    robot = X1Robot(f'127.0.0.1:{port}', timeout=1.0)
    try:
        with pytest.raises(RuntimeError, match='expected Quanta X1'):
            robot.connect()
        assert robot.heartbeat_thread is None
    finally:
        robot.close()
        server.stop(0).wait()


def test_new_connection_does_not_create_sdk_client_until_old_session_exits(monkeypatch):
    import teleop.ros_feedback as feedback
    from x2robot import channel_manager
    calls=[]
    stream=SimpleNamespace(read_sdk_task=lambda **_:None,close=lambda:calls.append('observer_closed'))
    monkeypatch.setattr(feedback,'ROSFeedback',lambda *a,**kw:(calls.append('readonly_observer') or stream))
    def handoff(read,**kw):
        assert calls==['readonly_observer']
        assert kw['should_continue']()
        raise RuntimeError('上一SDK会话尚未确认退出')
    monkeypatch.setattr('teleop.robot.wait_sdk_idle',handoff)
    monkeypatch.setattr(channel_manager,'RobotChannelManager',lambda *_:pytest.fail('SDK client must wait'))
    r=X1Robot('unused',.2,feedback_ssh_host='fake-host')
    try:
        with pytest.raises(RuntimeError,match='尚未确认退出'):r.connect()
        assert r.channels is None and r.heartbeat_thread is None
    finally:r.close()
    assert calls==['readonly_observer','observer_closed']


def test_physical_gripper_ratio_uses_device_limit_and_bounded_steps():
    from types import SimpleNamespace
    robot = X1Robot('unused', .2, gripper_side='right')
    sent=[]
    robot.gripper=SimpleNamespace(get_position=lambda **kw:SimpleNamespace(position=0.),
        set_position=lambda msg,**kw:(sent.append(msg.position) or ExecutionResult(is_success=True)))
    with pytest.raises(RuntimeError):robot.send_gripper_ratio(1.)
    robot.active=True
    for _ in range(15):
        robot.last_gripper_send=0
        robot.send_gripper_ratio(1.)
    assert sent[-1]==pytest.approx(1.53)
    assert all(0<=q<=1.53 for q in sent)
    assert all(b-a<=.1200001 for a,b in zip([0]+sent,sent))


def test_activation_switches_only_when_needed_and_checks_result():
    from types import SimpleNamespace
    r=X1Robot('unused',.2)
    mode=[0];sets=[]
    r.system=SimpleNamespace(set_work_mode=lambda *a,**k:ExecutionResult(is_success=True))
    def set_mode(msg,**kw):
        sets.append(msg.mode);mode[0]=msg.mode
        return ExecutionResult(is_success=True)
    r.robot_control=SimpleNamespace(get_manipulator_control_mode=lambda **kw:ManipulatorControlModeParam(mode=mode[0]),set_manipulator_control_mode=set_mode)
    r.activate();r.activate()
    assert len(sets)==1 and r.active


def task_robot(states):
    robot=X1Robot('unused',.3)
    robot.system=SimpleNamespace(set_work_mode=Mock(return_value=ExecutionResult(is_success=True)))
    mode=ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS
    robot.robot_control=SimpleNamespace(get_manipulator_control_mode=Mock(return_value=ManipulatorControlModeParam(mode=mode)),set_manipulator_control_mode=Mock())
    robot.ros_feedback=SimpleNamespace(read_sdk_task=Mock(side_effect=states))
    return robot


def test_failed_vendor_task_stops_activation_before_any_setters():
    r=task_robot([dict(type=5,status=4,error_code=4)])
    with pytest.raises(RuntimeError,match='厂家任务异常'):r.activate()
    r.system.set_work_mode.assert_not_called()
    r.robot_control.get_manipulator_control_mode.assert_not_called()
    assert not r.active


def test_healthy_sdk_task_is_reused_without_work_mode_restart():
    r=task_robot([dict(type=5,status=3,error_code=0)]*2)
    r.activate()
    r.system.set_work_mode.assert_not_called()
    r.robot_control.set_manipulator_control_mode.assert_not_called()
    assert r.active


def test_new_explicit_activation_after_sdk_stop_allows_only_idle_historical_error():
    r=task_robot([dict(type=0,status=1,error_code=4)]+[dict(type=5,status=3,error_code=0)]*2)
    r.activate()
    assert r.system.set_work_mode.call_count==1 and r.active


def test_teleop_activation_accepts_retained_error_only_with_live_sdk_running():
    running=dict(type=5,status=3,error_code=4,sdk_status=dict(status=1,error_reason=''))
    r=task_robot([running,running])
    r.activate()
    r.system.set_work_mode.assert_not_called()
    assert r.active
    assert all(call.kwargs['include_sdk_status'] for call in r.ros_feedback.read_sdk_task.call_args_list)


def test_teleop_live_sdk_error_blocks_even_when_task_claims_running():
    value=dict(type=5,status=3,error_code=4,sdk_status=dict(status=3,error_reason='live error'))
    r=task_robot([value])
    with pytest.raises(RuntimeError,match='SDK服务异常'):r.activate()
    r.system.set_work_mode.assert_not_called()
    r.robot_control.get_manipulator_control_mode.assert_not_called()
    assert not r.active


@pytest.mark.parametrize('running',[False,True])
def test_timed_out_sdk_activation_requires_fresh_running_task_and_is_not_replayed(running):
    class Timeout(grpc.RpcError):
        def code(self):return grpc.StatusCode.DEADLINE_EXCEEDED
    current=dict(type=5,status=3,error_code=0) if running else dict(type=5,status=4,error_code=4)
    r=task_robot([dict(type=0,status=1,error_code=0),current,current])
    r.system.set_work_mode.side_effect=Timeout()
    if running:r.activate();assert r.active
    else:
        with pytest.raises(RuntimeError,match='厂家任务异常'):r.activate()
        assert not r.active
    assert r.system.set_work_mode.call_count==1
    assert r.system.set_work_mode.call_args.kwargs['timeout']==12
    assert r.ros_feedback.read_sdk_task.call_args_list[1].kwargs['after']>0


def test_direct_gripper_reaches_full_target_in_one_fresh_sample():
    from types import SimpleNamespace
    robot=X1Robot('unused',.2,gripper_side='left',gripper_direct_targets=True)
    sent=[]
    robot.gripper=SimpleNamespace(
        get_position=lambda **kw:pytest.fail('direct targets do not need an incremental start position'),
        set_position=lambda msg,**kw:(sent.append(msg.position) or ExecutionResult(is_success=True)))
    robot.active=True
    assert robot.send_gripper_ratio(1.) is True
    assert sent==pytest.approx([1.53])
    for ratio,expected in ((.5,.765),(0.,0.),(2.,1.53)):
        robot.last_gripper_send=0
        robot.send_gripper_ratio(ratio)
        assert sent[-1]==pytest.approx(expected)


@pytest.mark.parametrize('step_ratio,expected', [(None,.12),(.1875,.1875*1.53)])
def test_optional_inference_gripper_step_preserves_legacy_default(step_ratio,expected):
    robot=X1Robot('unused',.2,gripper_side='left',gripper_max_step_ratio=step_ratio)
    robot.active=True
    robot.last_gripper_target=.3*1.53
    sent=[]
    robot.gripper=SimpleNamespace(set_position=lambda msg,**kw:
        (sent.append(msg.position) or ExecutionResult(is_success=True)))
    assert robot.send_gripper_ratio(1.)
    assert sent==pytest.approx([.3*1.53+expected])


@pytest.mark.parametrize('ratio', [0.,-.1,1.01,float('nan'),float('inf')])
def test_invalid_inference_gripper_step_rejected_without_connection(ratio):
    with pytest.raises(ValueError,match='gripper step'):
        X1Robot('unused',.2,gripper_max_step_ratio=ratio)
