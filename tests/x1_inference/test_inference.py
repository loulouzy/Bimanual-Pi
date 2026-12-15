import hashlib
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import queue
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from x1_inference.core import (ObservationSource, defaults, models, contract,
                               validate_actions, checkpoints)
from x1_inference.policy import PolicyClient, pack, unpack
from x1_inference.controller import Controller
from x1_inference.motion_worker import guard_target
from x1_inference.serve import verify_checkpoint

METADATA = dict(robot_type='quanta_x1', action_mode='absolute', adapt_to_pi=False, dimension=14)


@pytest.mark.parametrize('output', [np.zeros((10, 14)), np.zeros((10, 7)), np.full((10, 14), np.nan)])
def test_model_warmup_requires_complete_finite_actions(output):
    from x1_inference.serve import warmup_policy

    def infer(observation):
        assert observation['state'].shape == (14,)
        assert observation['state'].dtype == np.float32
        assert set(observation['images']) == {'front', 'left', 'right'}
        assert all(image.shape == (224, 224, 3) and image.dtype == np.uint8
                   for image in observation['images'].values())
        return {'actions': output}

    if output.shape == (10, 14) and np.isfinite(output).all():
        warmup_policy(SimpleNamespace(infer=infer))
    else:
        with pytest.raises(ValueError, match='模型预热'):
            warmup_policy(SimpleNamespace(infer=infer))


def q_home(arm_models):
    return {side: np.clip(np.zeros(6), m.limits[:, 0] + .01, m.limits[:, 1] - .01)
            for side, m in arm_models.items()}


def populate(source, *, stamp=None):
    stamp = stamp or time.time_ns() - 20_000_000
    source.connected = True
    source.store.clock_uncertainty_s = .001
    arm_models = models()
    joints = q_home(arm_models)
    def add(stream, **data):
        source.ingest(dict(stream=stream, source_timestamp_ns=stamp, **data), b'')
    add('robot_state', data=dict(robot_state=1, error_msg=''))
    for side, q in joints.items():
        add('arm_state/' + side, names=[f'{side}_arm_joint{i}' for i in range(1, 7)], position=q.tolist())
        add('gripper_state/' + side, names=[side + '_arm_gripper'], position=[.765])
    for index, key in enumerate(('head', 'left_wrist', 'right_wrist')):
        image = np.zeros((60, 120, 3), np.uint8)
        image[:, :, index] = 200
        ok, image = cv2.imencode('.png', image)
        assert ok
        source.ingest(dict(stream='camera/' + key, source_timestamp_ns=stamp, suffix='.png'), image.tobytes())
    return stamp, joints


def test_observation_absolute_state_camera_order_and_training_letterbox():
    source = ObservationSource(defaults()['collection_config'])
    stamp, joints = populate(source)
    obs, actual_stamp = source.observation('Pour.', 14)
    assert actual_stamp == stamp
    np.testing.assert_allclose(obs['state'], [*joints['left'], .5, *joints['right'], .5])
    assert list(obs['images']) == ['front', 'left', 'right']
    for name, channel in [('front', 2), ('left', 1), ('right', 0)]:
        pixels = obs['images'][name]
        assert pixels.shape == (224, 224, 3)
        assert pixels.dtype == np.uint8
        assert pixels[:56].max() == 0
        assert pixels[100, 100, channel] == 200
    right, _ = source.observation('Pour.', 7, 'right')
    np.testing.assert_allclose(right['state'], [*joints['right'], .5])
    # No dependence on arm_command, Piper CAN, pairing or mirror settings.
    assert not any(name.startswith('piper') for name in source.store.history)


@pytest.mark.parametrize('fault', ['stale', 'protection', 'clock', 'camera', 'remote', 'skew'])
def test_observation_rejects_unhealthy_sensors(fault):
    source = ObservationSource(defaults()['collection_config'])
    populate(source, stamp=time.time_ns() - (3_000_000_000 if fault == 'stale' else 20_000_000))
    if fault == 'protection':
        source.store.history['robot_state'][-1][0]['data']['robot_state'] = 7
    elif fault == 'clock':
        source.store.clock_uncertainty_s = .5
    elif fault == 'camera':
        source.store.history.pop('camera/head')
    elif fault == 'remote':
        source.error('remote', '断流')
    elif fault == 'skew':
        source.store.history['camera/head'][-1][0]['aligned_timestamp_ns'] -= 130_000_000
    with pytest.raises(ValueError):
        source.observation('Pour.')


@pytest.mark.parametrize('change', [dict(robot_type='piper'), dict(action_mode='delta'),
                                   dict(adapt_to_pi=True), dict(dimension=32), dict(dimension=7)])
def test_contract_rejects_wrong_robot_or_unspecified_single_side(change):
    with pytest.raises(ValueError):
        contract(dict(METADATA, **change))
    assert contract(dict(METADATA, dimension=7, side='right')) == (7, 'right')


@pytest.mark.parametrize('bad', ['nan', 'shape', 'gripper', 'limit', 'empty', 'padded'])
def test_policy_action_validation(bad):
    arm_models = models()
    joints = q_home(arm_models)
    actions = np.tile([*joints['left'], .5, *joints['right'], .5], (10, 1))
    if bad == 'nan': actions[0, 0] = np.nan
    if bad == 'shape': actions = actions[0]
    if bad == 'gripper': actions[0, 6] = 1.01
    if bad == 'limit': actions[0, 0] = 99
    if bad == 'empty': actions = actions[:0]
    if bad == 'padded': actions = np.zeros((10, 32))
    with pytest.raises(ValueError):
        validate_actions(actions, 14, arm_models)


def test_motion_guard_rejects_jumps_and_distant_first_action():
    arm_models = models()
    measured = q_home(arm_models)['left']
    value = np.r_[measured, .5]
    guard_target(value, measured, None, arm_models['left'], .2, .04)
    value[0] += .1
    with pytest.raises(ValueError, match='跳变'):
        guard_target(value, measured, measured, arm_models['left'], .2, .04)
    value[0] += .2
    with pytest.raises(ValueError, match='偏离'):
        guard_target(value, measured, None, arm_models['left'], .2, .04)


def test_wire_compatibility_and_reject_object_arrays():
    data = dict(state=np.arange(14, dtype=np.float32), images=dict(front=np.ones((224, 224, 3), np.uint8)))
    result = unpack(pack(data))
    np.testing.assert_array_equal(result['state'], data['state'])
    np.testing.assert_array_equal(result['images']['front'], data['images']['front'])
    with pytest.raises(ValueError):
        pack(np.array([object()], dtype=object))
    with pytest.raises(RuntimeError, match='boom'):
        unpack('boom')


def test_wire_matches_official_openpi_codec():
    import importlib.util
    root = Path(__file__).resolve().parents[2]
    codec = root / 'third_party/openpi/packages/openpi-client/src/openpi_client/msgpack_numpy.py'
    if not codec.exists():
        pytest.skip('OpenPI source checkout unavailable')
    spec = importlib.util.spec_from_file_location('official_msgpack_numpy', codec)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    obs = dict(state=np.arange(14, dtype=np.float32), images=dict(front=np.zeros((224, 224, 3), np.uint8)))
    np.testing.assert_array_equal(official.unpackb(pack(obs))['state'], obs['state'])
    np.testing.assert_array_equal(unpack(official.packb(obs))['images']['front'], obs['images']['front'])


def test_checkpoint_filter_and_integrity(tmp_path):
    def create(name):
        path = tmp_path / name
        path.mkdir()
        (path / 'model.safetensors').write_bytes(b'model')
        (path / 'assets/local/test').mkdir(parents=True)
        (path / 'assets/local/test/norm_stats.json').write_bytes(b'{}')
        files = {name: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()) for name, data in
                 [('model.safetensors', b'model'), ('assets/local/test/norm_stats.json', b'{}')]}
        (path / 'inference_manifest.json').write_text(json.dumps(dict(files=files)))
        return path
    low, high = create('5000'), create('30000')
    create('.25000.upload')
    assert checkpoints(tmp_path) == [high, low]
    verify_checkpoint(low)
    (low / 'model.safetensors').write_bytes(b'wrong')
    with pytest.raises(ValueError, match='SHA256'):
        verify_checkpoint(low)


@pytest.fixture
def policy_server():
    from websockets.sync.server import serve
    received = []
    delay = [0.]
    def handler(ws):
        ws.send(pack(METADATA))
        try:
            for message in ws:
                obs = unpack(message)
                received.append(obs)
                time.sleep(delay[0])
                reply = (delay[1](obs, len(received)) if len(delay) > 1 else
                         dict(actions=np.tile(obs['state'], (10, 1))))
                ws.send(pack(reply))
        except Exception:
            pass
    server = serve(handler, '127.0.0.1', 0, compression=None)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f'ws://127.0.0.1:{server.socket.getsockname()[1]}', received, delay
    server.shutdown()
    thread.join(timeout=3)


def ready_controller(tmp_path, monkeypatch, endpoint):
    import x1_inference.controller as module
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    value = defaults()
    # Lifecycle regression scenarios use a fixed five-step prefix. The
    # production preset's full ten-step execution has its own coverage.
    value['execute_steps'] = 5
    # Exercise the selectable pre-P0 baseline in the original lifecycle/RTC regressions.
    value.update(condition_chunks=False, blend_chunks=False, pipeline_sync=False, track_velocity=False,
                 p0_field_revision=False, rtc_execute_steps=5, rtc_blend_ms=0)
    value['endpoint'] = endpoint
    value['rollout_root'] = str(tmp_path / 'rollouts')
    controller = Controller(value)
    populate(controller.source)
    controller.connect_policy()
    return controller


def test_real_websocket_preview_never_opens_motion(tmp_path, monkeypatch, policy_server):
    endpoint, received, delay = policy_server
    import x1_inference.controller as module
    monkeypatch.setattr(module, 'MotionProcess', lambda: pytest.fail('预览不允许打开控制进程'))
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.start('Pour.', ('left', 'right'), once=True)
    controller.thread.join(timeout=3)
    state = controller.snapshot()
    assert not state['error'] and not state['running']
    assert state['requests'] == 1 and state['commands'] == 0
    expected=received[0]['state'].copy()
    expected[[1,8]]=.015
    expected[[2,9]]=-.015
    np.testing.assert_allclose(state['prediction']['actions'][0], expected)
    np.testing.assert_allclose(received[0]['state'][[1,8]],[.01,.01])
    assert list(received[0]['images']) == ['front', 'left', 'right']
    controller.close()


def test_stage_preview_stops_sampling_when_request_finishes(tmp_path, monkeypatch, policy_server):
    endpoint, received, _ = policy_server
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.metadata['stage_arms'] = ['both']
    try:
        controller.start('Pour the soda water into the cup using both arms.', ('left', 'right'), once=True)
        controller.thread.join(timeout=3)
        assert not controller.thread.is_alive()
        assert controller.harness_thread is None
        assert controller.client is not None
        assert len(received) == 1
        assert received[0]['prompt'] == '[both arms] grasp the soda water with the left hand and the cup with the right hand'
    finally:
        controller.close()


def test_cancel_inflight_reply_is_never_published(tmp_path, monkeypatch, policy_server):
    endpoint, received, delay = policy_server
    delay[0] = .3
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.start('Pour.', ('left', 'right'))
    deadline = time.monotonic() + 2
    while not received and time.monotonic() < deadline:
        time.sleep(.01)
    controller.pause()
    controller.thread.join(timeout=3)
    assert controller.snapshot()['prediction'] is None
    assert controller.client is None
    controller.close()


def test_expired_reply_is_discarded(tmp_path, monkeypatch, policy_server):
    endpoint, received, delay = policy_server
    delay[0] = .1
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.settings['observation_ttl_s'] = .05
    controller.start('Pour.', ('left', 'right'), once=True)
    controller.thread.join(timeout=3)
    assert '过期' in controller.error
    assert controller.prediction is None and controller.client is None
    controller.close()


def test_response_timeout_requires_new_connection(tmp_path, monkeypatch, policy_server):
    endpoint, received, delay = policy_server
    delay[0] = .2
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.client.timeout = .03
    controller.start('Pour.', ('left', 'right'), once=True)
    controller.thread.join(timeout=3)
    assert controller.error and controller.client is None
    with pytest.raises(ValueError, match='连接策略'):
        controller.start('Pour.', ('left', 'right'))
    controller.close()


def test_worker_activation_discards_old_target_and_eof_stops_both_arms(monkeypatch):
    from x1_inference import motion_worker as module
    requests = queue.Queue()
    stopped = threading.Event()
    readings = q_home(models())
    calls = []
    class FakeRobot:
        def __init__(self, *a, **k):
            self.active = False
            self.feedback_recovery_stop = threading.Event()
            self.last_gripper_target = 0.
        def connect(self): calls.append('connect')
        def read_joints(self, side): return SimpleNamespace(joints=readings[side])
        def activate(self, should_continue):
            assert should_continue()
            self.active = True
            calls.append('activate')
        def send_joints(self, side, q): calls.append('send_' + side)
        def send_gripper_ratio(self, ratio): calls.append('grip')
        def close(self): calls.append('close')
    monkeypatch.setattr(module, 'X1Robot', FakeRobot)
    config = json.loads((Path(defaults()['collection_config']).parent.parent /
                         'piper_x1_teleop/config.left-live-wired.json').read_text())
    requests.put(dict(command='connect', config=config, sides=['left'], settings=defaults()))
    def action():
        return dict(command='action', sent_mono=time.monotonic(), observation_stamp=time.time_ns(),
                    target=dict(left=[*readings['left'], .5]))
    responses = []
    def emit(value):
        responses.append(value)
        if 'connected' in value:
            requests.put(action())
        elif 'discarded' in value:
            assert not any(c.startswith('send') for c in calls)
            requests.put(action())
        elif 'applied' in value:
            stopped.set()
    module.serve(requests, stopped, emit)
    assert calls == ['connect', 'activate', 'send_left', 'grip', 'close']
    assert responses[1]['discarded']


@pytest.mark.parametrize('cancel_at', ['feedback', 'joint', 'gripper_read'])
def test_worker_cancellation_between_blocking_operations(monkeypatch, cancel_at):
    from x1_inference import motion_worker as module
    requests = queue.Queue()
    stopped = threading.Event()
    measured = q_home(models())['left']
    calls = []
    class FakeRobot:
        def __init__(self, *a, **k):
            self.active = True
            self.feedback_recovery_stop = threading.Event()
            self.last_gripper_target = None
        def connect(self): pass
        def read_joints(self, side):
            calls.append('feedback')
            if cancel_at == 'feedback' and calls.count('feedback') == 2:
                stopped.set()
            return SimpleNamespace(joints=measured)
        def send_joints(self, side, q):
            calls.append('joint')
            if cancel_at == 'joint': stopped.set()
        def read_gripper(self):
            calls.append('gripper_read')
            if cancel_at == 'gripper_read': stopped.set()
            return .5
        def send_gripper_ratio(self, ratio): calls.append('grip_command')
        def close(self): calls.append('close')
    monkeypatch.setattr(module, 'X1Robot', FakeRobot)
    config = dict(robot_address='mock', rpc_timeout_s=.1, feedback_ssh_host='mock',
                  feedback_timeout_s=.5, max_tracking_error_rad=.12,
                  max_speed_rad_s=[.4]*6, max_accel_rad_s2=[1.2]*6)
    requests.put(dict(command='connect', config=config, sides=['left'], settings=defaults()))
    def emit(value):
        if value.get('connected'):
            requests.put(dict(command='action', sent_mono=time.monotonic(), observation_stamp=time.time_ns(),
                              target=dict(left=[*measured, .5])))
    module.serve(requests, stopped, emit)
    assert calls[-1] == 'close'
    assert 'grip_command' not in calls
    if cancel_at == 'feedback':
        assert 'joint' not in calls


def test_shared_control_lock_is_respected(tmp_path, monkeypatch):
    import fcntl
    from x1_inference.motion import MotionProcess
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path))
    path = tmp_path / f'piper-x1-live-{os.getuid()}.lock'
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        motion = MotionProcess()
        with pytest.raises(RuntimeError, match='占用'):
            motion.start({}, ('left',), defaults(), threading.Event())
        assert motion.process is None and motion.lock_file is None


def test_controller_will_not_restart_with_uncleaned_motion(tmp_path, monkeypatch, policy_server):
    controller = ready_controller(tmp_path, monkeypatch, policy_server[0])
    controller.motion = object()
    with pytest.raises(RuntimeError, match='完全结束'):
        controller.start('Pour.', ('left', 'right'), live=True)
    controller.motion = None
    controller.close()


def test_live_chunk_uses_physical_right_arm_and_only_requested_steps(tmp_path, monkeypatch, policy_server):
    from x1_inference import controller as module
    controller = ready_controller(tmp_path, monkeypatch, policy_server[0])
    commands = []
    class FakeMotion:
        def start(self, config, sides, settings, cancelled):
            assert sides == ('right',)
        def wait_for_prediction(self, cancelled, **kwargs): return {'waiting': True}
        def send(self, targets, stamp, cancelled):
            commands.append(targets)
            return dict(applied=dict(right=targets['right'][:6]))
        def close(self): pass
    monkeypatch.setattr(module, 'MotionProcess', FakeMotion)
    monkeypatch.setattr(module, 'base_robot_config', lambda source: dict(max_speed_rad_s=[.4]*6,max_accel_rad_s2=[1.2]*6))
    controller.start('Pour.', ('right',), live=True, once=True)
    controller.thread.join(timeout=3)
    assert not controller.error
    assert len(commands) == controller.settings['execute_steps'] == 5
    expected = controller.prediction['actions'][0][7:]
    for targets in commands:
        assert list(targets) == ['right']
        np.testing.assert_allclose(targets['right'], expected)
    controller.close()


def test_gui_safe_defaults_and_responsive_layout(tmp_path):
    from PyQt5 import QtWidgets as W
    from x1_inference.gui import Window
    app = W.QApplication.instance() or W.QApplication([])
    window = Window(settings=dict(weights_root=str(tmp_path)))
    window.show()
    app.processEvents()
    assert window.live.isChecked()
    assert not window.run_btn.isEnabled() and not window.once_btn.isEnabled()
    assert not window.controller.source.connected and window.controller.client is None
    assert window.prompt.currentText() == 'Pour the soda water into the cup using both arms.'
    for width, height in [(1450, 980), (1100, 780)]:
        window.resize(width, height)
        app.processEvents()
        assert window.table.width() > 300
        assert all(pane.image.width() > 200 for pane in window.cameras.values())
    populate(window.controller.source)
    window.controller.metadata = METADATA
    window.controller.client = SimpleNamespace(close=lambda: None)
    window.refresh()
    assert window.run_btn.isEnabled() and window.once_btn.isEnabled()
    assert window.table.item(6, 1).text() == '0.5000'
    window.controller.client = None
    window.controller.source.connected = False
    window.closed = True
    window.close()


def test_selected_checkpoint_and_owned_instance_checked_on_connect(tmp_path, monkeypatch, policy_server):
    endpoint, _, _ = policy_server
    controller = Controller(dict(defaults(), endpoint=endpoint))
    controller.settings['expected_checkpoint'] = str(tmp_path)
    with pytest.raises(ValueError, match='权重'):
        controller.connect_policy()
    assert controller.client is None
    monkeypatch.setitem(METADATA, 'checkpoint', str(tmp_path))
    controller.settings['expected_server_instance'] = 'owned-process'
    with pytest.raises(ValueError, match='实例'):
        controller.connect_policy()
    monkeypatch.setitem(METADATA, 'server_instance', 'owned-process')
    controller.connect_policy()
    controller.close()


def test_connection_cancelled_after_handshake_is_not_installed(monkeypatch):
    import x1_inference.controller as module
    stopped = threading.Event()
    closed = []
    class Client:
        metadata = METADATA
        def __init__(self, *a): stopped.set()
        def close(self): closed.append(True)
    monkeypatch.setattr(module, 'PolicyClient', Client)
    controller = Controller(defaults())
    with pytest.raises(RuntimeError, match='取消'):
        controller.connect_policy(cancelled=stopped)
    assert controller.client is None and closed


def test_task_deadline_cancels_inflight_policy_call(tmp_path, monkeypatch, policy_server):
    endpoint, received, delay = policy_server
    delay[0] = .5
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.settings['duration_s'] = .05
    controller.start('Pour.', ('left', 'right'))
    controller.thread.join(timeout=2)
    assert not controller.running and controller.cancelled.is_set()
    assert controller.client is None and controller.prediction is None
    assert '时限' in controller.message
    controller.close()


def test_old_deadline_callback_cannot_cancel_new_run():
    controller = Controller(defaults())
    old = controller.cancelled
    controller.cancelled = threading.Event()
    controller.running = True
    controller.pause('old deadline', expected_event=old)
    assert not controller.cancelled.is_set()
    controller.running = False
    controller.close()


def test_one_click_preparation_finishes_in_preview(tmp_path, monkeypatch, policy_server):
    from x1_inference import controller as module
    from x1_inference.startup import prepare
    endpoint, _, _ = policy_server
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.settings.update(stable_observation_s=0, endpoint='ws://remote.example:8000')
    monkeypatch.setattr(module, 'MotionProcess', lambda: pytest.fail('准备不能创建实机执行进程'))
    service = SimpleNamespace(snapshot=lambda: dict(alive=False, detail='外部服务'))
    progress = []
    prepare(controller, service, None, 'Pour.', ('left', 'right'), threading.Event(), progress.append)
    assert controller.requests == 1 and controller.commands == 0
    assert not controller.running and controller.snapshot()['mode'] == 'preview'
    assert progress[-1].startswith('准备完成')
    assert any('4/4' in message for message in progress)
    controller.close()


def test_preparation_rejects_wrong_existing_local_checkpoint(tmp_path, monkeypatch, policy_server):
    from x1_inference.startup import prepare
    controller = ready_controller(tmp_path, monkeypatch, policy_server[0])
    service = SimpleNamespace(snapshot=lambda: dict(alive=False, detail='外部服务'))
    with pytest.raises(ValueError, match='权重不一致'):
        prepare(controller, service, tmp_path, 'Pour.', ('left', 'right'), threading.Event(), lambda m: None)
    assert controller.requests == 0
    controller.close()


def test_preparation_cancel_during_dry_inference_discards_reply(tmp_path, monkeypatch, policy_server):
    from x1_inference.startup import prepare
    endpoint, received, delay = policy_server
    delay[0] = .4
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.settings.update(stable_observation_s=0, endpoint='ws://remote.example:8000')
    cancel = threading.Event()
    errors = []
    service = SimpleNamespace(snapshot=lambda: dict(alive=False, detail='外部服务'))
    def run():
        try:
            prepare(controller, service, None, 'Pour.', ('left', 'right'), cancel, lambda m: None)
        except RuntimeError as exc:
            errors.append(str(exc))
    thread = threading.Thread(target=run)
    thread.start()
    deadline = time.monotonic() + 2
    while not received and time.monotonic() < deadline:
        time.sleep(.005)
    cancel.set()
    thread.join(timeout=2)
    controller.thread.join(timeout=2)
    assert errors and '取消' in errors[0]
    assert controller.prediction is None and controller.commands == 0
    controller.close()


@pytest.mark.parametrize('fault', ['python_missing', 'openpi_incomplete', 'occupied', 'cancelled'])
def test_model_service_refuses_bad_launch_without_starting_process(tmp_path, monkeypatch, fault):
    from x1_inference import server as module
    path = tmp_path / '30000'
    path.mkdir()
    (path / 'model.safetensors').write_bytes(b'fake')
    (path / 'inference_manifest.json').write_text('{}')
    settings = defaults()
    if fault == 'python_missing':
        settings['policy_python'] = str(tmp_path / 'no-python')
    if fault == 'openpi_incomplete':
        settings['openpi_root'] = str(tmp_path / 'no-openpi')
    monkeypatch.setattr(module, 'listening', lambda s: fault == 'occupied')
    monkeypatch.setattr(module, 'probe_runtime', lambda s: pytest.fail('启动不应再同步探测环境'))
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *a, **k: pytest.fail('禁止创建服务进程'))
    cancel = threading.Event()
    if fault == 'cancelled': cancel.set()
    service = module.ModelService(tmp_path / 'logs')
    with pytest.raises(RuntimeError):
        service.start(settings, path, cancel)
    assert service.process is None


def test_model_service_stage_log_and_only_owned_process_cleanup(tmp_path, monkeypatch):
    from x1_inference import server as module
    checkpoint = tmp_path / '30000'
    checkpoint.mkdir()
    (checkpoint / 'model.safetensors').write_bytes(b'fake')
    (checkpoint / 'inference_manifest.json').write_text('{}')
    monkeypatch.setattr(module, 'listening', lambda s: False)
    calls = []
    class Process:
        pid = 1234
        returncode = None
        def poll(self): return self.returncode
        def terminate(self): calls.append('terminate-owned'); self.returncode = 0
        def wait(self, timeout): return self.returncode
    def launch(argv, **kwargs):
        assert argv[-2] == '--instance-id'
        calls.append('launch-owned')
        return Process()
    monkeypatch.setattr(module.subprocess, 'Popen', launch)
    service = module.ModelService(tmp_path / 'logs')
    service.start(dict(defaults(), policy_python=sys.executable), checkpoint)
    service.log_path.write_text('X1_SERVER_STAGE {"stage":"loading","detail":"加载中"}\n')
    assert service.snapshot()['stage'] == 'loading'
    assert service.snapshot()['checkpoint'] == str(checkpoint)
    service.stop()
    assert service.snapshot()['stage'] == 'stopped'
    assert calls == ['launch-owned', 'terminate-owned']


def test_model_service_monitor_never_blocks_environment_probe():
    from x1_inference.server import ModelService
    service = ModelService()
    locked, release = threading.Event(), threading.Event()
    def hold():
        with service.lock:
            locked.set()
            release.wait(timeout=2)
    thread = threading.Thread(target=hold)
    thread.start()
    locked.wait(timeout=1)
    start = time.monotonic()
    assert service.snapshot()['stage'] == 'checking'
    assert time.monotonic() - start < .2
    release.set()
    thread.join(timeout=1)


def test_gui_footer_and_preparation_are_visible_at_small_size(tmp_path):
    from PyQt5 import QtWidgets as W
    from x1_inference.gui import Window
    app = W.QApplication.instance() or W.QApplication([])
    window = Window(settings=dict(weights_root=str(tmp_path)))
    window.resize(1100, 780)
    window.show()
    app.processEvents()
    for widget in (window.pause_btn, window.run_btn, window.once_btn, window.prepare_btn):
        assert widget.isVisible() and not widget.visibleRegion().isEmpty()
    for label in window.metrics.values():
        assert label.height() >= 48
    assert window.duration_spin.value() == 300
    assert window.tabs.count() == 2
    assert set(window.metrics) == {'requests', 'latency', 'elapsed', 'rtc'}
    window.closed = True
    window.close()


def pump_until(app, predicate):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(.005)
    pytest.fail('Qt workflow did not finish')


def test_qt_prepare_is_background_cancelable_and_preserves_live_selection(tmp_path, monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_inference import gui
    monkeypatch.setattr(gui, 'SETTINGS', tmp_path / 'settings.json')
    started = threading.Event()
    errors = []
    def preparation(controller, service, checkpoint, prompt, sides, cancelled, progress):
        progress('等待模型加载')
        started.set()
        cancelled.wait(timeout=2)
        raise RuntimeError('已取消准备')
    monkeypatch.setattr(gui, 'prepare', preparation)
    monkeypatch.setattr(W.QMessageBox, 'warning', lambda *a: errors.append(a))
    app = W.QApplication.instance() or W.QApplication([])
    window = gui.Window(settings={})
    window.live.setChecked(True)
    window.prepare_preview()
    pump_until(app, started.is_set)
    assert window.busy and window.preparing and window.live.isChecked()
    assert not window.run_btn.isEnabled() and window.pause_btn.isEnabled()
    window.pause()
    pump_until(app, lambda: not window.busy)
    assert not window.preparing and not window.controller.running
    assert not errors and window.controller.motion is None
    window.closed = True
    window.close()


def test_qt_owned_ready_service_auto_connects_with_checkpoint_identity(tmp_path, monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_inference import gui
    path = tmp_path / '30000'
    path.mkdir()
    (path / 'model.safetensors').write_bytes(b'fake')
    (path / 'inference_manifest.json').write_text('{}')
    app = W.QApplication.instance() or W.QApplication([])
    window = gui.Window(settings=dict(weights_root=str(tmp_path)))
    snapshot = dict(stage='ready', detail='模型已就绪', alive=True, checkpoint=str(path),
                    instance='our-model', log_path=None)
    window.service = SimpleNamespace(process=SimpleNamespace(poll=lambda: None), snapshot=lambda: snapshot)
    calls = []
    def connect(cancelled=None):
        assert window.controller.settings['expected_checkpoint'] == str(path)
        assert window.controller.settings['expected_server_instance'] == 'our-model'
        calls.append('connect')
        window.controller.metadata = dict(METADATA, checkpoint=str(path), server_instance='our-model')
        window.controller.client = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(window.controller, 'connect_policy', connect)
    window.auto_connect = True
    window.auto_connect_deadline = time.monotonic() + 10
    window.refresh()
    pump_until(app, lambda: not window.busy)
    assert calls == ['connect'] and not window.auto_connect
    window.controller.disconnect_policy()
    window.closed = True
    window.close()


def test_qt_cancel_loading_ignores_late_ready_state(monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_inference import gui
    app = W.QApplication.instance() or W.QApplication([])
    window = gui.Window(settings={})
    snapshot = dict(stage='loading', detail='模型加载中', alive=True, checkpoint='unused', instance='our-model')
    window.service = SimpleNamespace(process=SimpleNamespace(poll=lambda: None), snapshot=lambda: snapshot)
    monkeypatch.setattr(window.controller, 'connect_policy', lambda **k: pytest.fail('取消后不能自动连接'))
    window.auto_connect = True
    window.auto_connect_deadline = time.monotonic() + 10
    window.pause()
    snapshot['stage'] = 'ready'
    window.refresh()
    assert not window.auto_connect and window.controller.client is None
    window.closed = True
    window.close()


def test_external_model_through_local_ssh_tunnel_needs_no_local_checkpoint(tmp_path, monkeypatch, policy_server):
    from x1_inference.startup import prepare
    controller = ready_controller(tmp_path, monkeypatch, policy_server[0])
    controller.settings.update(stable_observation_s=0, service_mode='external')
    service = SimpleNamespace(snapshot=lambda: dict(alive=False, detail='外部模型'))
    prepare(controller, service, None, 'Pour.', ('left', 'right'), threading.Event(), lambda m: None)
    assert controller.requests == 1 and controller.commands == 0
    assert 'expected_checkpoint' not in controller.settings
    controller.close()


def test_qt_external_model_mode_disables_local_loader_and_clears_local_identity(tmp_path, monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_inference import gui
    monkeypatch.setattr(gui, 'SETTINGS', tmp_path / 'settings.json')
    app = W.QApplication.instance() or W.QApplication([])
    window = gui.Window(settings={})
    window.controller.settings['expected_checkpoint'] = '/old/local/model'
    window.service_mode.setCurrentIndex(window.service_mode.findData('external'))
    window.capture_options()
    window.bind_expected_checkpoint()
    window.refresh()
    assert not window.serve_btn.isEnabled() and not window.checkpoint.isEnabled()
    assert 'expected_checkpoint' not in window.controller.settings
    assert window.settings['service_mode'] == 'external'
    window.closed = True
    window.close()


def test_gui_run_options_preserve_rate_and_steps_from_settings(tmp_path, monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_inference import gui
    monkeypatch.setattr(gui, 'SETTINGS', tmp_path / 'settings.json')
    monkeypatch.setattr(W.QMessageBox, 'warning', lambda *a: pytest.fail(str(a)))
    app = W.QApplication.instance() or W.QApplication([])
    original = gui.SettingsDialog
    def dialog(settings, parent):
        value = original(settings, parent)
        value.edits['fps'].setValue(20)
        value.edits['joint_limit_inset'].setValue(.025)
        value.edits['execute_steps'].setValue(3)
        value.exec_ = lambda: W.QDialog.Accepted
        return value
    monkeypatch.setattr(gui, 'SettingsDialog', dialog)
    window = gui.Window(settings={})
    window.edit_settings()
    window.capture_options()
    saved = json.loads(gui.SETTINGS.read_text())
    assert saved['fps'] == window.controller.settings['fps'] == 20
    assert saved['execute_steps'] == window.controller.settings['execute_steps'] == 3
    window.closed = True
    window.close()


@pytest.fixture
def streamed_controller(tmp_path, monkeypatch, policy_server):
    controller = ready_controller(tmp_path, monkeypatch, policy_server[0])
    stopped = threading.Event()
    def sensors():
        while not stopped.wait(.02):
            populate(controller.source)
    thread = threading.Thread(target=sensors, daemon=True)
    thread.start()
    yield controller, policy_server
    stopped.set()
    thread.join(timeout=2)
    controller.close()


@pytest.fixture
def recorded_motion(monkeypatch):
    import x1_inference.controller as module
    class Motion:
        process = None
        attempts, applied, responses = [], [], []
        waits = 0
        def start(self, *a): pass
        def wait_for_prediction(self, cancelled, **kwargs):
            type(self).waits += 1
            return {'waiting': True}
        def send(self, target, stamp, cancelled, *, tracking=None):
            type(self).attempts.append((target, stamp))
            reply = type(self).responses.pop(0) if type(self).responses else None
            if isinstance(reply, Exception): raise reply
            if reply is not None: return reply
            type(self).applied.append(target)
            return dict(applied={s: q[:6] for s, q in target.items()})
        def close(self): pass
    monkeypatch.setattr(module, 'MotionProcess', Motion)
    monkeypatch.setattr(module, 'base_robot_config', lambda s: dict(
        max_speed_rad_s=[.4]*6, max_accel_rad_s2=[1.2]*6, max_tracking_error_rad=.12))
    return Motion


@pytest.mark.parametrize('bad', ['nan', 'joint_limit', 'gripper', 'jump'])
def test_invalid_prediction_is_discarded_then_new_observation_resumes(streamed_controller, recorded_motion, bad):
    controller, (_, received, script) = streamed_controller
    def reply(obs, index):
        value = np.tile(obs['state'], (10, 1))
        if index == 1:
            if bad == 'nan': value[0, 0] = np.nan
            if bad == 'joint_limit': value[controller.settings['execute_steps']-1, 0] = 99
            if bad == 'gripper': value[0, 6] = 2
            if bad == 'jump': value[2, 0] += .36
        return dict(actions=value)
    script.append(reply)
    controller.start('Pour.', ('left', 'right'), live=True, once=True)
    controller.thread.join(timeout=3)
    assert not controller.running and not controller.error
    assert controller.requests == 2 and len(received) == 2
    # No legal prefix of the bad chunk was sent, including a jump at frame 2.
    assert len(recorded_motion.applied) == controller.settings['execute_steps']
    assert recorded_motion.waits >= 2
    events = [json.loads(line) for line in controller.log_file.read_text().splitlines()]
    rejected = next(e for e in events if 'rejected_at_ns' in e)
    valid = next(e for e in events if e['message'] == '策略返回')
    assert valid['observation_stamp'] > rejected['rejected_at_ns']
    assert all(np.isfinite(q).all() for target in recorded_motion.applied for q in target.values())


def test_worker_rejection_discards_remainder_and_replans(streamed_controller, recorded_motion):
    controller, (_, received, _) = streamed_controller
    recorded_motion.responses[:] = [None, dict(rejected=True, reason='目标偏差超限')]
    controller.start('Pour.', ('right',), live=True, once=True)
    controller.thread.join(timeout=3)
    assert not controller.error and controller.requests == 2
    assert len(recorded_motion.attempts) == 7  # one ACK, one reject, then five new actions
    assert len(recorded_motion.applied) == 6
    assert recorded_motion.attempts[2][1] > recorded_motion.attempts[1][1]


def test_recovery_can_replace_unreached_raw_prediction(streamed_controller, recorded_motion):
    controller, (_, _, script) = streamed_controller
    q = q_home(models())['right']
    last_sent = q.copy()
    last_sent[0] += .001
    recorded_motion.responses[:] = [dict(applied=dict(right=last_sent.tolist())),
                                   dict(rejected=True, reason='重新等待合法目标')]
    def reply(obs, n):
        value = np.tile(obs['state'], (10, 1))
        value[:, 7] += .15 if n == 1 else .01
        return dict(actions=value)
    script.append(reply)
    controller.start('Pour.', ('right',), live=True, once=True)
    controller.thread.join(timeout=3)
    assert not controller.error and controller.requests == 2
    assert len(recorded_motion.attempts) == 7


def test_waiting_for_legal_prediction_still_obeys_task_deadline(streamed_controller, recorded_motion):
    controller, (_, received, script) = streamed_controller
    script.append(lambda obs, n: dict(actions=np.full((10, 14), np.nan)))
    controller.settings['duration_s'] = .3
    controller.start('Pour.', ('left', 'right'), live=True)
    controller.thread.join(timeout=2)
    assert not controller.running and not controller.error
    assert '时限' in controller.message and len(received) >= 2
    assert not recorded_motion.attempts and controller.client is None


def test_pause_while_waiting_does_not_auto_resume_on_late_legal_reply(streamed_controller, recorded_motion):
    controller, (_, received, script) = streamed_controller
    release = threading.Event()
    def reply(obs, n):
        if n == 1: return dict(actions=np.full((10, 14), np.nan))
        release.wait(timeout=1)
        return dict(actions=np.tile(obs['state'], (10, 1)))
    script.append(reply)
    controller.start('Pour.', ('right',), live=True)
    end = time.monotonic() + 2
    while len(received) < 2 and time.monotonic() < end: time.sleep(.005)
    controller.cancelled.set()
    release.set()
    controller.pause()
    controller.thread.join(timeout=2)
    assert not controller.running and not recorded_motion.applied
    assert controller.client is None and controller.prediction is None


@pytest.mark.parametrize('fault', ['shape', 'feedback', 'rpc'])
def test_non_prediction_faults_never_auto_retry(streamed_controller, recorded_motion, fault):
    controller, (_, received, script) = streamed_controller
    if fault == 'shape':
        script.append(lambda obs, n: dict(actions=np.zeros((10, 32))))
    elif fault == 'feedback':
        def reply(obs, n):
            controller.source.error('remote', 'feedback disconnected')
            return dict(actions=np.full((10, 14), np.nan))
        script.append(reply)
    else:
        recorded_motion.responses.append(RuntimeError('SDK RPC failed'))
    controller.start('Pour.', ('right',), live=True)
    controller.thread.join(timeout=2)
    assert controller.error and not controller.running and len(received) == 1
    assert controller.client is None and not recorded_motion.applied


def test_wait_does_not_reinfer_with_frozen_cached_observation(tmp_path, monkeypatch, policy_server, recorded_motion):
    controller = ready_controller(tmp_path, monkeypatch, policy_server[0])
    policy_server[2].append(lambda obs, n: dict(actions=np.full((10, 14), np.nan)))
    controller.start('Pour.', ('right',), live=True)
    controller.thread.join(timeout=2)
    assert controller.error and len(policy_server[1]) == 1
    assert not recorded_motion.applied
    controller.close()


def sdk_wait_harness(monkeypatch):
    from x1_inference import motion_worker as module
    requests, stopped, lease = queue.Queue(), threading.Event(), module.InputLease()
    calls = []
    joints = q_home(models())
    class Robot:
        initial_active = True
        fault = None
        def __init__(self, *a, **k):
            self.active = self.initial_active
            self.feedback_recovery_stop = threading.Event()
            self.last_gripper_target = .765
            self.channels = SimpleNamespace(get_channel=lambda name: None)
        def connect(self): calls.append('connect')
        def read_joints(self, side):
            if self.fault: raise ValueError(self.fault)
            return SimpleNamespace(joints=joints[side].copy(), source_timestamp_ns=time.time_ns())
        def activate(self, should_continue):
            assert should_continue()
            self.active = True
            calls.append('activate')
        def send_joints(self, side, q):
            calls.append(('joint', side, q.copy()))
            joints[side] = q.copy()
        def send_gripper_ratio(self, q): calls.append(('gripper', q))
        def close(self): calls.append('close')
    monkeypatch.setattr(module, 'X1Robot', Robot)
    config = dict(robot_address='fake', rpc_timeout_s=.1, feedback_ssh_host='fake',
        feedback_timeout_s=.5, max_tracking_error_rad=.12,
        max_speed_rad_s=[.4]*6, max_accel_rad_s2=[1.2]*6)
    requests.put(dict(command='connect', config=config, sides=['left'],
                      settings=dict(defaults(),inference_trajectory='rate_limiter', task_deadline_mono=time.monotonic() + 3)))
    def action(offset=0):
        target = np.r_[joints['left'].copy(), .5]
        target[0] += offset
        return dict(command='action', sent_mono=time.monotonic(), observation_stamp=time.time_ns(),
                    target=dict(left=target.tolist()))
    def wait(recovery=True): return dict(command='wait_prediction', sent_mono=time.monotonic(), recovery=recovery)
    return module, requests, stopped, lease, calls, joints, Robot, action, wait


def keep_lease(lease, stopped):
    def tick():
        while not stopped.is_set():
            lease.touch()
            stopped.wait(.05)
    thread = threading.Thread(target=tick, daemon=True)
    thread.start()
    return thread


def test_worker_limits_distant_target_against_each_feedback_and_checks_raw_jump(monkeypatch):
    module, requests, stopped, lease, calls, joints, _, action, _ = sdk_wait_harness(monkeypatch)
    original = joints['left'][0]
    raw_goal = original + .8
    events = []

    def emit(event):
        events.append(event)
        if event.get('connected'):
            requests.put(action(raw_goal - joints['left'][0]))
        elif event.get('applied'):
            if sum(bool(e.get('applied')) for e in events) == 1:
                requests.put(action(raw_goal - joints['left'][0]))
            else:
                requests.put(action(original - .1 - joints['left'][0]))
        elif event.get('rejected'):
            stopped.set()

    module.serve(requests, stopped, emit, lease)
    clips = [e for e in events if e.get('event') == 'policy_delta_clipped']
    assert len(clips) == 2
    for clip in clips:
        assert clip['raw_target'][0] == pytest.approx(raw_goal)
        assert clip['limited_target'][0] - clip['measured'][0] == pytest.approx(.4)
    assert clips[1]['measured'][0] > clips[0]['measured'][0]
    positions = [entry[2][0] for entry in calls if isinstance(entry, tuple) and entry[0] == 'joint']
    assert len(positions) == 2
    assert all(0 < step <= .08 for step in np.diff([original, *positions]))
    assert '相邻策略目标跳变超限' in next(e['reason'] for e in events if e.get('rejected'))


def test_sdk_wait_over_500ms_keeps_connection_without_motion(monkeypatch):
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    ticker = keep_lease(lease, stopped)
    threads = []
    def emit(value):
        if value.get('connected'): requests.put(wait())
        elif value.get('waiting'):
            def later():
                stopped.wait(.65)
                assert not any(isinstance(c, tuple) for c in calls)
                requests.put(action(.02))
            thread = threading.Thread(target=later, daemon=True)
            threads.append(thread)
            thread.start()
        elif value.get('applied'): stopped.set()
    module.serve(requests, stopped, emit, lease)
    ticker.join(timeout=1)
    for thread in threads: thread.join(timeout=1)
    assert len([c for c in calls if isinstance(c, tuple) and c[0] == 'joint']) == 1
    assert calls[-1] == 'close'


def test_sdk_prediction_rejection_waits_then_accepts_new_target(monkeypatch):
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    Robot.initial_active = False
    ticker = keep_lease(lease, stopped)
    rejected = []
    def emit(value):
        if value.get('connected'):
            requests.put(action(99))
        elif value.get('rejected'):
            rejected.append(value)
            assert 'activate' not in calls
            def later():
                stopped.wait(.16)
                requests.put(action(.01))
            threading.Thread(target=later, daemon=True).start()
        elif value.get('discarded'):
            requests.put(action(.01))
        elif value.get('applied'):
            stopped.set()
    module.serve(requests, stopped, emit, lease)
    ticker.join(timeout=1)
    assert len(rejected) == 1 and calls.count('activate') == 1
    assert len([c for c in calls if isinstance(c, tuple) and c[0] == 'joint']) == 1


@pytest.mark.parametrize('fault', ['lease', 'feedback'])
def test_sdk_wait_does_not_recover_real_connection_or_feedback_fault(monkeypatch, fault):
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    def emit(value):
        if value.get('connected'): requests.put(wait())
        elif value.get('waiting'):
            if fault == 'lease': lease.last_seen -= 1
            else: Robot.fault = 'robot protection'
    with pytest.raises((TimeoutError, ValueError), match='保活|protection'):
        module.serve(requests, stopped, emit, lease)
    assert not any(isinstance(c, tuple) for c in calls) and calls[-1] == 'close'


def test_both_arms_validate_before_either_arm_is_sent(monkeypatch):
    import sys
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    first = requests.get_nowait()
    first['sides'] = ['left', 'right']
    requests.put(first)
    sdk = SimpleNamespace(LeftGripperControllerStub=lambda c: object(), RightGripperControllerStub=lambda c: object())
    monkeypatch.setitem(sys.modules, 'x2robot', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'x2robot.sdk', sdk)
    def emit(value):
        if value.get('connected'):
            request = action(.01)
            request['target']['right'] = [99., *joints['right'][1:], .5]
            requests.put(request)
        elif value.get('rejected'): stopped.set()
    module.serve(requests, stopped, emit, lease)
    assert not any(isinstance(c, tuple) for c in calls) and calls[-1] == 'close'


def test_resuming_after_wait_reseeds_acceleration_from_settled_feedback(monkeypatch):
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    ticker = keep_lease(lease, stopped)
    ack = []
    def emit(value):
        if value.get('connected'): requests.put(action(.15))
        elif value.get('applied'):
            ack.append(value)
            if len(ack) == 1: requests.put(wait())
            else: stopped.set()
        elif value.get('waiting'):
            def later():
                stopped.wait(.16)
                requests.put(action(.02))
            threading.Thread(target=later, daemon=True).start()
    module.serve(requests, stopped, emit, lease)
    ticker.join(timeout=1)
    first, second = [np.array(value['applied']['left']) for value in ack]
    assert np.max(np.abs(second - first)) <= 1.2 / 30**2 + 1e-10


def test_settling_requires_advancing_feedback_and_restarts_when_moving(monkeypatch):
    from x1_inference import motion_worker as module
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock.now)
    settled = module.SettledFeedback()
    q = q_home(models())['left']
    def observe(at, stamp, delta=0):
        clock.now = at
        return settled.observe(dict(left=SimpleNamespace(joints=q + delta, source_timestamp_ns=stamp)))
    assert not observe(0, 1_000_000_000)
    assert not observe(.2, 1_000_000_000)  # Cached timestamp cannot prove settling.
    assert observe(.21, 1_210_000_000)
    assert not observe(.22, 1_220_000_000, .02)
    assert not observe(.25, 1_250_000_000, .02)
    assert observe(.33, 1_330_000_000, .02)
    with pytest.raises(ValueError, match='回退'):
        observe(.34, 1_100_000_000, .02)


def test_normal_short_replan_does_not_reset_trajectory_velocity(monkeypatch):
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    original = joints['left'].copy()
    ack = []
    def emit(value):
        if value.get('connected'): requests.put(action(.02))
        elif value.get('applied'):
            ack.append(np.array(value['applied']['left']))
            if len(ack) == 1: requests.put(wait(recovery=False))
            else: stopped.set()
        elif value.get('waiting'): requests.put(action(.02))
    module.serve(requests, stopped, emit, lease)
    np.testing.assert_allclose(ack[0][0] - original[0], 1.2 / 30**2)
    np.testing.assert_allclose(ack[1][0] - ack[0][0], 2 * 1.2 / 30**2)


def test_trajectory_constraint_rejection_is_recoverable_before_any_send(monkeypatch):
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    original = module.RateLimiter
    proposed = []
    class Limiter(original):
        def propose(self, target, dt):
            proposed.append(True)
            if len(proposed) == 1: raise ValueError('deceleration would cross a joint limit')
            return super().propose(target, dt)
    monkeypatch.setattr(module, 'RateLimiter', Limiter)
    ticker = keep_lease(lease, stopped)
    def emit(value):
        if value.get('connected'): requests.put(action(.02))
        elif value.get('rejected'):
            assert '速度/加速度' in value['reason']
            assert not any(isinstance(c, tuple) for c in calls)
            def later():
                stopped.wait(.16)
                requests.put(action(.01))
            threading.Thread(target=later, daemon=True).start()
        elif value.get('applied'): stopped.set()
    module.serve(requests, stopped, emit, lease)
    ticker.join(timeout=1)
    assert len(proposed) == 2


def test_invalid_hardware_feedback_is_not_a_recoverable_prediction():
    from x1_inference.core import PredictionRejected
    model = models()['left']
    with pytest.raises(ValueError) as caught:
        guard_target(np.zeros(7), np.full(6, 99.), None, model, .2, .04)
    assert not isinstance(caught.value, PredictionRejected)


def test_lease_messages_are_not_queued_during_sdk_activation(monkeypatch):
    import io,sys
    from x1_inference import motion_worker as module
    messages = [dict(command='connect')]
    messages += [dict(command='lease', sent_mono=time.monotonic()) for _ in range(100)]
    messages.append(dict(command='action'))
    monkeypatch.setattr(sys, 'argv', ['motion_worker', '--lock-fd', '1'])
    monkeypatch.setattr(sys, 'stdin', io.StringIO(''.join(json.dumps(item) + '\n' for item in messages)))
    output = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', output)
    monkeypatch.setattr(module.signal, 'signal', lambda *a: None)
    def serve(requests, stopped, emit, lease):
        assert stopped.wait(timeout=1)
        assert requests.qsize() == 2
        assert requests.get_nowait()['command'] == 'connect'
        assert requests.get_nowait()['command'] == 'action'
        emit(dict(ok=True))
    monkeypatch.setattr(module, 'serve', serve)
    module.main()
    assert json.loads(output.getvalue()) == dict(ok=True)


@pytest.mark.parametrize('mode', ['preview', 'prepare'])
def test_preview_and_preparation_can_wait_for_first_legal_result(streamed_controller, monkeypatch, mode):
    from x1_inference import controller as module
    controller, (_, received, script) = streamed_controller
    script.append(lambda obs, n: dict(actions=np.full((10, 14), np.nan) if n == 1 else
                                     np.tile(obs['state'], (10, 1))))
    monkeypatch.setattr(module, 'MotionProcess', lambda: pytest.fail('干推理不得启动 SDK 执行'))
    if mode == 'preview':
        controller.start('Pour.', ('left', 'right'), once=True)
        controller.thread.join(timeout=3)
    else:
        from x1_inference.startup import prepare
        controller.settings.update(service_mode='external', stable_observation_s=0)
        service = SimpleNamespace(snapshot=lambda: dict(alive=False, detail='外部模型'))
        prepare(controller, service, None, 'Pour.', ('left', 'right'), threading.Event(), lambda m: None)
    assert not controller.error and controller.requests == 2
    assert controller.prediction is not None and controller.commands == 0


@pytest.mark.parametrize('fault', ['dimension', 'sdk', 'feedback'])
def test_non_prediction_faults_still_end_run_without_retry(streamed_controller, recorded_motion, fault):
    controller, (_, received, script) = streamed_controller
    if fault == 'dimension':
        script.append(lambda obs, n: dict(actions=np.zeros((10, 32))))
    elif fault == 'sdk':
        recorded_motion.responses[:] = [RuntimeError('SDK RPC failed')]
    else:
        def reply(obs, n):
            controller.source.error('remote', 'feedback disconnected')
            return dict(actions=np.full((10, 14), np.nan))
        script.append(reply)
    controller.start('Pour.', ('right',), live=True)
    controller.thread.join(timeout=3)
    assert not controller.running and controller.error
    assert len(received) == 1 and not recorded_motion.applied


def test_live_rollout_records_rejected_predictions_and_actual_execution(streamed_controller, recorded_motion, monkeypatch):
    from x1_inference.rollout import iter_events, load_observation, read_rollout
    controller, (_, received, script) = streamed_controller
    def replies(obs, index):
        actions = np.tile(obs['state'], (10, 1))
        if index == 1:
            actions[0, 0] = np.nan
        return dict(actions=actions)
    script.append(replies)
    original = recorded_motion.send
    def send(self, target, stamp, cancelled):
        reply = original(self, target, stamp, cancelled)
        self.on_event(dict(event='joint_ack', side='right', target=target['right'][:6],
                           context=self.context, ack_ns=time.time_ns()))
        return reply
    monkeypatch.setattr(recorded_motion,'send',send)
    controller.start('Pour.', ('right',), live=True, once=True)
    controller.thread.join(timeout=4)
    assert not controller.snapshot()['error'] and not controller.running
    path = Path(controller.latest_rollout)
    meta = read_rollout(path)
    assert meta['data_complete'] and meta['quality'] is None and meta['sides'] == ['right']
    events = list(iter_events(path))
    observations = [event for event in events if event['kind'] == 'policy_observation']
    assert len(observations) == 2
    assert set(observations[0]['provenance']) == {'robot_state','arm_state/left','arm_state/right',
        'gripper_state/left','gripper_state/right','camera/head','camera/left_wrist','camera/right_wrist'}
    arrays = load_observation(path, observations[0])
    np.testing.assert_array_equal(arrays['state'], received[0]['state'])
    np.testing.assert_array_equal(arrays['image_front'], received[0]['images']['front'])
    assert any(event['kind'] == 'prediction_rejected' and event['request_id']==1 for event in events)
    requests = [event for event in events if event['kind'] == 'action_request']
    assert len(requests) == controller.settings['execute_steps']
    assert all(event['request_id'] == 2 for event in requests)
    acks = [event for event in events if event['kind'] == 'sdk_event']
    assert len(acks) == len(requests)
    assert all(event['context']['request_id']==2 and event['event']=='joint_ack' for event in acks)
    assert events[-1]['kind'] == 'run_end'
    assert meta['counts']['final_observation'] == 1
    assert controller.source.recorder is None


def test_rollout_write_failure_before_send_stops_without_action(streamed_controller, recorded_motion, monkeypatch):
    from x1_inference.rollout import RolloutRecorder, read_rollout
    controller, _ = streamed_controller
    original = RolloutRecorder.event
    def event(self, kind, **data):
        if kind == 'action_request':
            self.fail('simulated disk full')
            return False
        return original(self,kind,**data)
    monkeypatch.setattr(RolloutRecorder,'event',event)
    controller.start('Pour.', ('right',), live=True, once=True)
    controller.thread.join(timeout=4)
    assert not controller.running and 'disk full' in controller.snapshot()['error']
    assert not recorded_motion.attempts
    assert read_rollout(controller.latest_rollout)['status'] == 'incomplete'
    assert controller.source.recorder is None


@pytest.mark.parametrize('live,record', [(False,True),(True,False)])
def test_preview_and_disabled_recording_do_not_create_rollouts(streamed_controller, recorded_motion, live, record):
    controller, _ = streamed_controller
    controller.settings['record_rollouts'] = record
    controller.start('Pour.', ('right',), live=live, once=True)
    controller.thread.join(timeout=4)
    assert not controller.running and not controller.snapshot()['error']
    assert controller.latest_rollout is None
    assert not Path(controller.settings['rollout_root']).exists()


def test_rollout_preserves_pause_and_does_not_auto_label_success(streamed_controller, recorded_motion):
    from x1_inference.rollout import read_rollout
    controller, (_, received, delay) = streamed_controller
    delay[0] = .25
    controller.start('Pour.', ('right',), live=True)
    end = time.monotonic()+3
    while not received and time.monotonic()<end:
        time.sleep(.005)
    controller.pause('operator finished trial')
    controller.thread.join(timeout=3)
    meta = read_rollout(controller.latest_rollout)
    assert meta['stop_reason']=='operator finished trial'
    assert meta['quality'] is None and meta['task_terminated'] is None
    assert not recorded_motion.attempts and meta['data_complete']


def test_old_rollout_error_does_not_cancel_new_run(tmp_path, monkeypatch, policy_server):
    controller = ready_controller(tmp_path, monkeypatch, policy_server[0])
    old = controller.cancelled
    controller.cancelled = threading.Event()
    controller.running = True
    controller.recording_failed('old writer failed',old)
    assert not controller.cancelled.is_set() and not controller.error
    controller.running = False
    controller.close()
    assert controller.client is None


def test_partial_sdk_failure_keeps_acknowledged_arm_telemetry(monkeypatch):
    from x1_inference import motion_worker as module
    requests = queue.Queue()
    stopped = threading.Event()
    readings = q_home(models())
    config = json.loads((Path(defaults()['collection_config']).parent.parent /
                         'piper_x1_teleop/config.left-live-wired.json').read_text())
    class Robot:
        def __init__(self, *args, **kwargs):
            self.feedback_recovery_stop = threading.Event()
            self.active = True
            self.last_gripper_target = .765
        def connect(self): pass
        def read_joints(self, side): return SimpleNamespace(joints=readings[side])
        def send_joints(self, side, target): raise RuntimeError('SDK link failed')
        def send_gripper_ratio(self, ratio): return True
        def close(self): pass
    # One physical arm already acknowledged before its subsequent gripper RPC fails.
    class PartialRobot(Robot):
        def send_joints(self, side, target): pass
        def send_gripper_ratio(self, ratio): raise RuntimeError('SDK gripper link failed')
    monkeypatch.setattr(module, 'X1Robot', PartialRobot)
    requests.put(dict(command='connect', config=config, sides=['left'], settings=defaults()))
    events = []
    def emit(value):
        events.append(value)
        if value.get('connected'):
            requests.put(dict(command='action', sent_mono=time.monotonic(), observation_stamp=time.time_ns(),
                context=dict(request_id=4, step_index=2), target=dict(left=[*readings['left'], .5])))
    with pytest.raises(RuntimeError, match='gripper link'):
        module.serve(requests, stopped, emit)
    ack = next(event for event in events if event.get('event') == 'joint_ack')
    assert ack['context'] == dict(request_id=4, step_index=2)
    assert ack['side']=='left' and ack['ack_ns'] >= ack['rpc_started_ns']
    np.testing.assert_array_equal(ack['target'], readings['left'])
    assert not any(event.get('event')=='gripper_ack' or 'applied' in event for event in events)


def test_unused_action_tail_does_not_block_valid_prefix_or_change_raw_prediction():
    from x1_inference.core import PredictionRejected
    arm_models = models()
    q = q_home(arm_models)
    actions = np.tile([*q['left'], .5, *q['right'], .5], (10, 1))
    actions[7, 6] = -.004
    actions[9, 7] = 99
    checked = validate_actions(actions, 14, arm_models, execute_steps=5)
    np.testing.assert_array_equal(checked, actions)
    with pytest.raises(PredictionRejected):
        validate_actions(actions, 14, arm_models, execute_steps=10)
    actions[4, 6] = -.004
    with pytest.raises(PredictionRejected, match='left 第 5 步'):
        validate_actions(actions, 14, arm_models, execute_steps=5)
    actions[4, 6] = .5
    actions[9, 0] = np.nan
    with pytest.raises(PredictionRejected, match='NaN'):
        validate_actions(actions, 14, arm_models, execute_steps=5)


def test_jump_rejection_reports_side_joint_and_exact_threshold():
    from x1_inference.core import PredictionRejected
    model = models()['left']
    measured = q_home({'left': model})['left']
    target = np.r_[measured, .5]
    target[2] -= .06
    with pytest.raises(PredictionRejected, match=r'left J3：0.0600 > 0.0400 rad'):
        guard_target(target, measured, measured, model, .2, .04, side='left')


def test_controller_executes_only_valid_prefix_and_retains_unexecuted_raw_tail(streamed_controller, recorded_motion):
    controller, (_, received, script) = streamed_controller
    def reply(obs, index):
        actions = np.tile(obs['state'], (10, 1))
        actions[7, 6] = -.004
        actions[9, 7] = 99
        return dict(actions=actions)
    script.append(reply)
    controller.start('Pour.', ('left', 'right'), live=True, once=True)
    controller.thread.join(timeout=3)
    assert not controller.running and not controller.error
    assert controller.requests == len(received) == 1
    assert len(recorded_motion.applied) == 5
    assert controller.prediction['actions'][7][6] == float(np.float32(-.004))
    assert controller.prediction['actions'][9][7] == 99
    assert all(0 <= target[side][6] <= 1 for target in recorded_motion.applied for side in target)


def test_replan_bridge_does_not_compare_new_policy_goal_to_lagging_ack(streamed_controller, recorded_motion):
    controller, (_, received, script) = streamed_controller
    q = q_home(models())['left']
    ack = q.copy()
    ack[0] += .001
    recorded_motion.responses[:] = [dict(applied=dict(left=ack.tolist())),
                                   dict(rejected=True, reason='等待新的合法预测')]
    def reply(obs, n):
        actions = np.tile(obs['state'], (10, 1))
        actions[:, 0] += .15 if n == 1 else .06
        return dict(actions=actions)
    script.append(reply)
    controller.start('Pour.', ('left',), live=True, once=True)
    controller.thread.join(timeout=3)
    assert not controller.error and not controller.running
    assert controller.requests == len(received) == 2
    assert len(recorded_motion.attempts) == 7


@pytest.mark.parametrize('recovery', [False, True])
def test_sdk_bridges_new_prediction_with_bounded_commands(monkeypatch, recovery):
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    initial = joints['left'].copy()
    ticker = keep_lease(lease, stopped)
    events, applied = [], []
    def emit(value):
        events.append(value)
        if value.get('connected'):
            requests.put(action(.02))
        elif value.get('applied'):
            applied.append(np.array(value['applied']['left']))
            if len(applied) == 1:
                requests.put(wait(recovery=recovery))
            else:
                stopped.set()
        elif value.get('waiting'):
            def later():
                if recovery:stopped.wait(.17)
                requests.put(action(.10))
            threading.Thread(target=later, daemon=True).start()
        elif value.get('rejected'):
            pytest.fail(value['reason'])
    module.serve(requests, stopped, emit, lease)
    ticker.join(timeout=1)
    assert len(applied) == 2
    expected = (1 if recovery else 2) * 1.2 / 30**2
    np.testing.assert_allclose(applied[1][0] - applied[0][0], expected)
    assert np.max(np.abs(applied[1]-applied[0])) < .04
    bridge = next(e for e in events if e.get('event') == 'replan_bridge')
    assert bridge['policy_target'][0] - bridge['previous_ack_or_initial'][0] == pytest.approx(.10)
    np.testing.assert_array_equal(bridge['applied_target'], applied[1])
    assert calls[-1] == 'close'


def test_sdk_keeps_raw_jump_guard_inside_same_prediction(monkeypatch):
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    rejected, applied = [], []
    def emit(value):
        if value.get('connected'):requests.put(action(.2))
        elif value.get('applied'):
            applied.append(value)
            requests.put(action(-.2))  # A >0.35 rad discontinuity inside one chunk.
        elif value.get('rejected'):
            rejected.append(value)
            stopped.set()
    module.serve(requests, stopped, emit, lease)
    assert len(applied) == len(rejected) == 1
    assert '跳变超限' in rejected[0]['reason']
    assert len([c for c in calls if isinstance(c,tuple) and c[0]=='joint']) == 1


def test_sdk_bridge_respects_tighter_command_step_setting(monkeypatch):
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    first = requests.get_nowait()
    first['settings'].update(max_step_rad=.001, fps=10)
    requests.put(first)
    initial = joints['left'].copy()
    def emit(value):
        if value.get('connected'):requests.put(wait(recovery=False))
        elif value.get('waiting'):requests.put(action(.06))
        elif value.get('applied'):stopped.set()
        elif value.get('rejected'):pytest.fail(value['reason'])
    module.serve(requests, stopped, emit, lease)
    sent = [c[2] for c in calls if isinstance(c,tuple) and c[0]=='joint']
    assert len(sent) == 1
    assert np.max(np.abs(sent[0]-initial)) <= .001 + 1e-12


def test_sdk_prechecks_limited_command_step_before_either_arm_sends(monkeypatch):
    import sys
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    first = requests.get_nowait()
    first['sides'] = ['left', 'right']
    requests.put(first)
    sdk = SimpleNamespace(LeftGripperControllerStub=lambda c: object(), RightGripperControllerStub=lambda c: object())
    monkeypatch.setitem(sys.modules, 'x2robot', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'x2robot.sdk', sdk)
    class BadLimiter(module.RateLimiter):
        def propose(self, target, dt):
            step = super().propose(target, dt)
            if target[0] - self.position[0] > .05:
                step.position[0] += .08
            return step
    monkeypatch.setattr(module, 'RateLimiter', BadLimiter)
    rejected = []
    def emit(value):
        if value.get('connected'):requests.put(wait(recovery=False))
        elif value.get('waiting'):
            request = action(.01)
            right = np.r_[joints['right'], .5]
            right[0] += .06
            request['target']['right'] = right.tolist()
            requests.put(request)
        elif value.get('rejected'):
            rejected.append(value)
            stopped.set()
    module.serve(requests, stopped, emit, lease)
    assert len(rejected) == 1 and '跳变超限' in rejected[0]['reason']
    assert not any(isinstance(c,tuple) for c in calls)


def test_parcel_preset_freshness_is_inference_only_and_uses_actual_sdk_age():
    from x1_inference.core import base_robot_config
    settings = defaults()
    assert settings['fps'] == 30 and settings['execute_steps'] == 10
    assert settings['duration_s'] == 300 and settings['response_timeout_s'] == 3
    assert settings['max_step_rad'] == .08 and settings['max_raw_jump_rad'] == .35
    assert settings['gripper_step_ratio'] == .1875
    source = ObservationSource(settings['collection_config'])
    original = Path(settings['collection_config']).read_bytes()
    source.configure_freshness(settings)
    populate(source, stamp=time.time_ns()-700_000_000)
    observation, _ = source.observation('Pour.')
    assert observation['state'].shape == (14,)
    config = base_robot_config(source)
    assert config['feedback_timeout_s'] == .75
    assert config['max_speed_rad_s'] == [.4]*6
    populate(source, stamp=time.time_ns()-800_000_000)
    # Use a new store so the older test sample is not hidden by the previous
    # fresh value; cameras can still be 0.8s old, arm feedback cannot.
    from x1_data_collection.core import SampleStore
    source.store = SampleStore(source.config)
    populate(source, stamp=time.time_ns()-800_000_000)
    with pytest.raises(ValueError):source.state()
    assert Path(settings['collection_config']).read_bytes() == original


def test_parcel_preset_executes_complete_available_horizon(streamed_controller, recorded_motion):
    controller, (_, received, _) = streamed_controller
    controller.settings['execute_steps'] = defaults()['execute_steps']
    controller.start('Pour.', ('left','right'), live=True, once=True)
    controller.thread.join(timeout=3)
    assert not controller.running and not controller.error
    assert len(received) == 1 and len(recorded_motion.applied) == 10


def test_parcel_settings_round_trip_preserves_distinct_raw_and_command_caps():
    from PyQt5 import QtWidgets as W
    from x1_inference.gui import SettingsDialog
    app = W.QApplication.instance() or W.QApplication([])
    settings = defaults()
    dialog = SettingsDialog(settings,None)
    result = dialog.value(settings)
    for name in ('fps','execute_steps','response_timeout_s','observation_ttl_s',
                 'arm_feedback_ttl_s','max_target_delta_rad','max_raw_jump_rad','max_step_rad','gripper_step_ratio'):
        assert result[name] == settings[name]
    assert dialog.edits['gripper_step_ratio'].maximum() == .1875
    assert dialog.edits['max_step_rad'].minimum() == .001
    dialog.close()


def free_port():
    import socket
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def test_listening_probe_does_not_connect_to_the_service():
    import socket
    from x1_inference.server import listening
    server = socket.socket()
    server.bind(('127.0.0.1', 0))
    server.listen()
    server.setblocking(False)
    port = server.getsockname()[1]
    try:
        assert listening(f'ws://127.0.0.1:{port}')
        with pytest.raises(BlockingIOError):
            server.accept()  # a connect-based probe would leave a handshake-less connection here
    finally:
        server.close()
    assert not listening(f'ws://127.0.0.1:{free_port()}')


def test_network_filesystem_detection_uses_longest_mount(tmp_path):
    from x1_inference.server import network_filesystem
    code = tmp_path / 'mnt/code/openpi'
    code.mkdir(parents=True)
    mounts = tmp_path / 'mounts'
    mounts.write_text(f'/dev/sda1 / ext4 rw 0 0\nuser@host:/code {tmp_path}/mnt/code fuse.sshfs rw 0 0\n')
    assert network_filesystem(code, mounts) == 'fuse.sshfs'
    mounts.write_text(f'/dev/sda1 / ext4 rw 0 0\nuser@host:/code {tmp_path}/mnt/code fuse.sshfs rw 0 0\n'
                      f'/dev/sdb1 {tmp_path}/mnt/code/openpi ext4 rw 0 0\n')
    assert network_filesystem(code, mounts) is None
    assert network_filesystem(tmp_path / 'missing', tmp_path / 'no-such-mounts') is None


def test_default_openpi_source_is_local_not_network_backed():
    from x1_inference.server import network_filesystem
    root = Path(defaults()['openpi_root'])
    assert (root / 'src/openpi').is_dir() and (root / 'pyproject.toml').is_file()
    assert network_filesystem(root) is None


def test_model_service_warns_when_openpi_source_is_network_backed(tmp_path, monkeypatch):
    from x1_inference import server as module
    checkpoint = tmp_path / '30000'
    checkpoint.mkdir()
    (checkpoint / 'model.safetensors').write_bytes(b'fake')
    (checkpoint / 'inference_manifest.json').write_text('{}')
    monkeypatch.setattr(module, 'listening', lambda s: False)
    monkeypatch.setattr(module, 'network_filesystem', lambda path: 'fuse.sshfs')
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *a, **k: SimpleNamespace(pid=1, poll=lambda: None))
    service = module.ModelService(tmp_path / 'logs')
    service.start(dict(defaults(), policy_python=sys.executable), checkpoint)
    assert '警告' in service.snapshot()['detail'] and 'sshfs' in service.snapshot()['detail']


def test_model_service_keeps_error_reason_after_process_exit(tmp_path, monkeypatch):
    from x1_inference import server as module
    checkpoint = tmp_path / '30000'
    checkpoint.mkdir()
    (checkpoint / 'model.safetensors').write_bytes(b'fake')
    (checkpoint / 'inference_manifest.json').write_text('{}')
    monkeypatch.setattr(module, 'listening', lambda s: False)
    process = SimpleNamespace(pid=1, returncode=None, poll=lambda: process.returncode)
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *a, **k: process)
    service = module.ModelService(tmp_path / 'logs')
    service.start(dict(defaults(), policy_python=sys.executable), checkpoint)
    service.log_path.write_text('X1_SERVER_STAGE {"stage":"loading","detail":"加载中"}\n'
                                'X1_SERVER_STAGE {"stage":"error","detail":"RuntimeError: 缺少模型依赖：jax"}\n')
    process.returncode = 1
    snapshot = service.snapshot()
    assert snapshot['stage'] == 'error' and '缺少模型依赖：jax' in snapshot['detail'] and not snapshot['alive']


def run_serve_main(monkeypatch, capsys, *, runtime=None, verify=None, load=None, tmp_path=None):
    """Drive serve.main with fakes; returns (stage events, started servers)."""
    import sys
    from x1_inference import serve
    started = []
    class FakeServer:
        def __init__(self, policy, host, port, metadata):
            started.append(metadata)
        def serve_forever(self):
            pass
    for name in ('openpi', 'openpi.serving', 'openpi.serving.websocket_policy_server'):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(WebsocketPolicyServer=FakeServer))
    monkeypatch.setattr(serve, 'check_runtime', runtime or (lambda device: None))
    monkeypatch.setattr(serve, 'load_modules', lambda: None)
    monkeypatch.setattr(serve, 'verify_checkpoint', verify or (lambda root: dict(step=1, files={})))
    monkeypatch.setattr(serve, 'load_checkpoint', load or (lambda root, device: object()))
    monkeypatch.setattr(serve, 'warmup_policy', lambda policy: None)
    monkeypatch.setattr(serve, 'wrap_policy', lambda policy: SimpleNamespace(rtc_metadata=lambda: dict(supported=True)))
    monkeypatch.setattr(sys, 'argv', ['serve', '--checkpoint', str(tmp_path or '.'), '--port', '1'])
    code = None
    try:
        serve.main()
    except SystemExit as exc:
        code = exc.code
    events = [json.loads(line.split(' ', 1)[1]) for line in capsys.readouterr().out.splitlines()
              if line.startswith('X1_SERVER_STAGE ')]
    return events, started, code


def test_serve_overlaps_checksum_with_model_load_and_reports_timings(tmp_path, monkeypatch, capsys):
    def slow_verify(root):
        time.sleep(.3)
        return dict(step=30000, files={})
    def slow_load(root, device):
        time.sleep(.3)
        return object()
    begin = time.monotonic()
    events, started, code = run_serve_main(monkeypatch, capsys, verify=slow_verify, load=slow_load, tmp_path=tmp_path)
    elapsed = time.monotonic() - begin
    assert code is None and len(started) == 1
    assert elapsed < .55, '校验与加载应并行，不应串行相加'
    assert [e['stage'] for e in events] == ['importing', 'loading', 'warming', 'ready']
    assert '冷启动' in events[-1]['detail'] and events[-1]['timings']['verify'] >= .3 and events[-1]['timings']['load'] >= .3
    assert all('elapsed_s' in e for e in events)


def test_serve_never_listens_after_checksum_failure_even_if_load_succeeds(tmp_path, monkeypatch, capsys):
    def bad_verify(root):
        raise ValueError('检查点 SHA256 不匹配：model.safetensors')
    events, started, code = run_serve_main(monkeypatch, capsys, verify=bad_verify, tmp_path=tmp_path)
    assert code == 1 and started == []
    assert events[-1]['stage'] == 'error' and 'SHA256' in events[-1]['detail']


def test_serve_reports_checksum_error_instead_of_load_error_when_both_fail(tmp_path, monkeypatch, capsys):
    def bad_verify(root):
        time.sleep(.1)
        raise ValueError('检查点 SHA256 不匹配：model.safetensors')
    def bad_load(root, device):
        raise RuntimeError('safetensors 解析失败')
    events, started, code = run_serve_main(monkeypatch, capsys, verify=bad_verify, load=bad_load, tmp_path=tmp_path)
    assert code == 1 and started == [] and 'SHA256' in events[-1]['detail']


def test_serve_runtime_failure_stops_before_loading(tmp_path, monkeypatch, capsys):
    def no_cuda(device):
        raise RuntimeError('所选环境无法使用 CUDA')
    def forbidden(root, device):
        pytest.fail('环境不满足时不应开始加载权重')
    events, started, code = run_serve_main(monkeypatch, capsys, runtime=no_cuda, load=forbidden, tmp_path=tmp_path)
    assert code == 1 and started == []
    assert [e['stage'] for e in events] == ['importing', 'error'] and 'CUDA' in events[-1]['detail']


def test_preparation_starts_model_service_before_connecting_cameras(tmp_path, monkeypatch, policy_server):
    from x1_inference import startup
    from x1_inference.controller import Controller
    import x1_inference.controller as module
    endpoint, _, _ = policy_server
    checkpoint = tmp_path / '30000'
    checkpoint.mkdir()
    monkeypatch.setitem(METADATA, 'checkpoint', str(checkpoint))
    monkeypatch.setitem(METADATA, 'server_instance', 'our-model')
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    value = defaults()
    value.update(execute_steps=5, endpoint=endpoint, rollout_root=str(tmp_path / 'rollouts'), stable_observation_s=0)
    controller = Controller(value)
    order = []
    monkeypatch.setattr(startup, 'listening', lambda e: False)
    def connect_cameras():
        order.append('camera')
        populate(controller.source)
    monkeypatch.setattr(controller.source, 'connect', connect_cameras)
    state = dict(alive=False)
    def start(settings, path, cancelled):
        order.append('service')
        state.update(alive=True)
    service = SimpleNamespace(start=start, snapshot=lambda: dict(
        alive=state['alive'], checkpoint=str(checkpoint.resolve()), instance='our-model', detail='模型加载中'))
    progress = []
    startup.prepare(controller, service, str(checkpoint), 'Pour.', ('left', 'right'), threading.Event(), progress.append)
    assert order == ['service', 'camera']
    assert progress[-1].startswith('准备完成') and '用时' in progress[-1]
    assert any('准备阶段耗时' in line for line in controller.logs)
    controller.close()


def test_device_side_load_builds_on_target_device_and_restores_stock_loader(monkeypatch):
    import contextlib
    import sys
    from x1_inference.serve import device_side_pytorch_load
    events = []
    class BaseModelConfig:
        def load_pytorch(self, train_config, weight_path):
            return 'stock'
    stock = BaseModelConfig.load_pytorch
    active = []
    @contextlib.contextmanager
    def device(name):
        active.append(name)
        try:
            yield
        finally:
            active.pop()
    class PI0Pytorch:
        def __init__(self, config):
            events.append(('construct', config, tuple(active)))
    def load_model(model, path, device='cpu'):
        events.append(('load', path, device))
    modules = {
        'torch': SimpleNamespace(device=device),
        'safetensors': SimpleNamespace(torch=SimpleNamespace(load_model=load_model)),
        'safetensors.torch': SimpleNamespace(load_model=load_model),
        'openpi': SimpleNamespace(),
        'openpi.models': SimpleNamespace(model=SimpleNamespace(BaseModelConfig=BaseModelConfig)),
        'openpi.models.model': SimpleNamespace(BaseModelConfig=BaseModelConfig),
        'openpi.models_pytorch': SimpleNamespace(pi0_pytorch=SimpleNamespace(PI0Pytorch=PI0Pytorch)),
        'openpi.models_pytorch.pi0_pytorch': SimpleNamespace(PI0Pytorch=PI0Pytorch),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    with device_side_pytorch_load('cuda:0'):
        model = BaseModelConfig().load_pytorch(SimpleNamespace(model='cfg'), '/w/model.safetensors')
    assert events == [('construct', 'cfg', ('cuda:0',)), ('load', '/w/model.safetensors', 'cuda:0')]
    assert isinstance(model, PI0Pytorch) and BaseModelConfig.load_pytorch is stock
    with pytest.raises(RuntimeError):
        with device_side_pytorch_load('cuda'):
            raise RuntimeError('load failed')
    assert BaseModelConfig.load_pytorch is stock


def test_recovery_after_rejection_is_not_deadlocked_by_steady_tracking_offset(monkeypatch):
    """Regression for a recorded live rollout: the same 0.0427 > 0.0400 rad rejection repeated 66 times."""
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    offset = .043  # measured settles this far from the last command, below max_tracking_error_rad
    connect = requests.get_nowait()
    connect['settings'].update(max_step_rad=.04, max_target_delta_rad=.2)  # the live-robot settings
    requests.put(connect)
    sent = {}
    def read(self, side):
        q = (sent.get('q', joints[side])).copy()
        q[0] -= offset if 'q' in sent else 0
        return SimpleNamespace(joints=q, source_timestamp_ns=time.time_ns())
    def send(self, side, q):
        calls.append(('joint', side, q.copy()))
        sent['q'] = q.copy()
    monkeypatch.setattr(Robot, 'read_joints', read)
    monkeypatch.setattr(Robot, 'send_joints', send)
    ticker = keep_lease(lease, stopped)
    events = []
    def near_measured(delta=.005):
        measured = read(None, 'left').joints
        target = np.r_[measured, .5]
        target[0] += delta
        return dict(command='action', sent_mono=time.monotonic(), observation_stamp=time.time_ns(),
                    target=dict(left=target.tolist()))
    def emit(value):
        events.append(value)
        if value.get('connected'): requests.put(near_measured())            # accepted -> limiter anchored at last command
        elif value.get('applied') and len([e for e in events if e.get('applied')]) == 1:
            requests.put(near_measured(99))                                   # rejected -> recovery wait
        elif value.get('rejected') and 'jump' not in str(value) and len([e for e in events if e.get('rejected')]) == 1:
            def later():
                stopped.wait(.35)                                             # let settled feedback hold 100 ms
                requests.put(near_measured())
            threading.Thread(target=later, daemon=True).start()
        elif value.get('rejected'):
            requests.put(near_measured())                                     # still recovering: retry
        elif value.get('applied'): stopped.set()
    def watchdog():
        stopped.wait(2.5)
        stopped.set()
    threading.Thread(target=watchdog, daemon=True).start()
    module.serve(requests, stopped, emit, lease)
    ticker.join(timeout=1)
    applied = [e for e in events if e.get('applied')]
    rejected = [e for e in events if e.get('rejected')]
    assert len(applied) == 2, f'recovery never succeeded; rejections: {[r["reason"] for r in rejected][:3]}'
    assert not any('相邻策略目标跳变超限' in r['reason'] for r in rejected)


def test_gripper_tolerance_clips_noise_but_still_rejects_real_violations():
    from x1_inference.core import PredictionRejected
    arm_models = models()
    actions = np.tile(np.r_[q_home(arm_models)['left'], .5, q_home(arm_models)['right'], .5], (10, 1))
    actions[2, 6], actions[3, 13] = -.03, 1.04
    with pytest.raises(PredictionRejected, match='夹爪'):
        validate_actions(actions, 14, arm_models, execute_steps=10)                    # strict by default
    clipped = validate_actions(actions, 14, arm_models, execute_steps=10, gripper_tolerance=.05)
    assert clipped[2, 6] == 0 and clipped[3, 13] == 1 and actions[2, 6] == -.03        # caller's data untouched
    tail = validate_actions(actions, 14, arm_models, execute_steps=5, gripper_tolerance=.05)
    actions[8, 6] = -.5
    assert validate_actions(actions, 14, arm_models, execute_steps=5, gripper_tolerance=.05)[8, 6] == -.5  # raw tail kept
    actions[8, 6] = .5
    actions[5, 6] = -.2
    with pytest.raises(PredictionRejected, match='夹爪'):
        validate_actions(actions, 14, arm_models, execute_steps=10, gripper_tolerance=.05)
    assert defaults()['gripper_tolerance'] == .05


def test_gui_default_execution_options_reach_the_controller(tmp_path, monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_inference import gui
    monkeypatch.setattr(gui, 'SETTINGS', tmp_path / 'settings.json')
    app = W.QApplication.instance() or W.QApplication([])
    window = gui.Window(settings=dict(weights_root=str(tmp_path)))
    assert window.rtc.isChecked() and window.live.isChecked()
    assert window.metrics['rtc'].text().endswith('未运行')
    calls = []
    monkeypatch.setattr(window.controller, 'start', lambda *a, **k: calls.append(k))
    window.rtc.setChecked(True)
    window.start_inference()
    window.start_inference(once=True)
    assert calls[0]['rtc'] is True and calls[0]['live'] is True
    assert calls[1]['rtc'] is False and calls[1]['live'] is False and calls[1]['once'] is True
    saved = json.loads((tmp_path / 'settings.json').read_text())
    assert not any('rtc_enabled' == key or key == 'rtc' for key in saved), 'RTC execution must not be remembered'
    window.closed = True
    window.close()


def test_settings_dialog_round_trips_rtc_options_with_integer_steps(tmp_path):
    from PyQt5 import QtWidgets as W
    from x1_inference.gui import SettingsDialog
    app = W.QApplication.instance() or W.QApplication([])
    original = defaults()
    dialog = SettingsDialog(original, None)
    dialog.edits['rtc_method'].setCurrentIndex(dialog.edits['rtc_method'].findData('guided'))
    dialog.edits['rtc_execute_steps'].setValue(6)
    dialog.edits['denoise_steps'].setValue(5)
    dialog.edits['rtc_beta'].setValue(8.5)
    result = dialog.value(original)
    assert result['rtc_method'] == 'guided' and result['rtc_beta'] == 8.5
    assert result['rtc_execute_steps'] == 6 and isinstance(result['rtc_execute_steps'], int)
    assert result['denoise_steps'] == 5 and isinstance(result['denoise_steps'], int)
    assert isinstance(result['rtc_delay_margin'], int) and result['preload_model'] is True


def test_model_service_passes_denoise_steps_to_the_server(tmp_path, monkeypatch):
    from x1_inference import server as module
    checkpoint = tmp_path / '30000'
    checkpoint.mkdir()
    (checkpoint / 'model.safetensors').write_bytes(b'fake')
    (checkpoint / 'inference_manifest.json').write_text('{}')
    monkeypatch.setattr(module, 'listening', lambda s: False)
    seen = []
    monkeypatch.setattr(module.subprocess, 'Popen', lambda argv, **k: seen.append(argv) or SimpleNamespace(pid=1, poll=lambda: None))
    service = module.ModelService(tmp_path / 'logs')
    service.start(dict(defaults(), policy_python=sys.executable, denoise_steps=5), checkpoint)
    argv = seen[0]
    assert argv[argv.index('--num-steps') + 1] == '5' and argv[-2] == '--instance-id'


def test_defaults_enable_smooth_p0_profile_and_dialog_exposes_p0_revision():
    from PyQt5 import QtWidgets as W
    from x1_inference.gui import SettingsDialog
    app = W.QApplication.instance() or W.QApplication([])
    cfg = defaults()
    assert cfg['p0_field_revision'] is True
    assert cfg['rtc_method'] == 'inpaint'
    assert cfg['rtc_execute_steps'] == 20
    assert cfg['rtc_reinfer_immediate'] is False
    assert cfg['rtc_blend_ms'] == 680
    assert cfg['harness_default_enabled'] is True
    assert cfg['pour_relaxed_timeout'] is True
    dialog = SettingsDialog(cfg, None)
    assert dialog.edits['p0_field_revision'].isChecked() is True
    dialog.edits['fps'].setValue(50)
    dialog.edits['command_fps'].setValue(50)
    saved = dialog.value(cfg)
    assert saved['fps'] == 50 and saved['command_fps'] == 50 and saved['p0_field_revision'] is True


def test_pour_relaxed_timeout_enables_pour_top_timeout_even_without_p0_flag(tmp_path, monkeypatch, policy_server):
    controller = ready_controller(tmp_path, monkeypatch, policy_server[0])
    controller.settings['p0_field_revision'] = False
    controller.settings['pour_relaxed_timeout'] = True
    controller.start('Pour the soda water into the cup using both arms.', ('left', 'right'),
                     live=False, once=True, harness=True, harness_stage='pour_soda_water')
    controller.thread.join(timeout=3)
    assert controller.harness is not None
    assert controller.harness.tracker.pour_top_timeout_s == 6.0
    assert controller.harness.tracker.pour_relaxed_timeout is True
    controller.close()


def test_warmup_expo_invokes_ranker_with_expected_synthetic_shapes():
    from x1_inference.serve import warmup_expo
    seen = []
    class StubRanker:
        def rank(self, obs, candidates, *, explore_scale=0.0):
            seen.append((obs['state'].shape, sorted(obs['images'].keys()),
                         obs['images']['front'].shape, candidates.shape, explore_scale))
            return {'scores': np.zeros((41, 8)), 'edited': np.zeros((41, 4, 10, 7))}
    warmup_expo(StubRanker())
    assert seen == [((14,), ['front', 'right'], (224, 224, 3), (4, 50, 14), 0.0)]


def test_inference_gui_upper_right_editor_button_launches_independently(tmp_path, monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_data_collection.core import load_config
    from x1_data_collection.tasks import SODA_WATER_TASKS
    from x1_inference.gui import Window

    cfg = load_config()
    cfg['output_root'] = str(tmp_path / 'x1_soda_water')
    cfg['default_task'] = SODA_WATER_TASKS['both']
    cfg_path = tmp_path / 'config.json'
    cfg_path.write_text(json.dumps(cfg))

    calls = []
    monkeypatch.setattr('x1_data_collection.trajectory_editor.launch_editor', lambda root: calls.append(root))
    app = W.QApplication.instance() or W.QApplication([])
    window = Window(settings=dict(weights_root=str(tmp_path), collection_config=str(cfg_path)))
    window.resize(1100, 780)
    window.show()
    app.processEvents()
    try:
        assert window.editor_btn.objectName() == 'openTrajectoryEditor'
        assert window.editor_btn.text() == '打开剪辑台'
        assert window.editor_btn.isVisible() and window.editor_btn.isEnabled()
        window.editor_btn.click()
        assert calls == [str((tmp_path / 'x1_soda_water').resolve())]

        window.busy = True
        window.refresh()
        assert window.editor_btn.isEnabled()
        window.editor_btn.click()
        assert calls[-1] == str((tmp_path / 'x1_soda_water').resolve())
    finally:
        window.timer.stop()
        window.close()
        app.processEvents()
