"""Paired simulation tests with injected leader samples; no hardware I/O."""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
mujoco = pytest.importorskip('mujoco')

from teleop.can_reader import LeaderSample
from teleop.config import load_config
from teleop.dual_mujoco import DualConfig, DualSession, SIDES, load_dual_config
from teleop.kinematics import ArmModel, MODELS
from teleop.mujoco_model import arm_mount, build_dual_scene
from teleop.mujoco_robot import DualMujocoWorld, MujocoArmPort

BASE = Path(__file__).resolve().parents[1]


def wait_for(predicate, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.005)
    raise AssertionError('timeout')


def test_dual_config_preserves_previous_simulation_settings_and_rejects_bad_routes(tmp_path):
    config = load_dual_config(BASE / 'config.dual-mujoco.json')
    previous = asdict(load_config(BASE / 'config.right-mujoco.json'))
    for side in SIDES:
        actual = asdict(config.configs[side])
        for field in previous.keys() - {'side', 'leader_can_interface', 'log_directory'}:
            assert actual[field] == previous[field]
    data = json.loads((BASE / 'config.dual-mujoco.json').read_text())
    data['base_config'] = str(BASE / 'config.right-mujoco.json')
    data['arms']['left']['interface'] = data['arms']['right']['interface']
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='同一 CAN'):
        load_dual_config(path)
    data['arms']['left']['interface'] = 'can1'
    data['base_config'] = str(BASE / 'config.right-live.json')
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='simulation_only'):
        load_dual_config(path)


def test_dual_scene_fk_matches_each_urdf_at_manufacturer_mount():
    xml, assets = build_dual_scene()
    model = mujoco.MjModel.from_xml_string(xml, assets)
    data = mujoco.MjData(model)
    assert model.nq == model.nu == 16
    rng = np.random.default_rng(20261106)
    for _ in range(15):
        expected = {}
        for side in SIDES:
            arm = ArmModel(MODELS / 'ex001_robot.urdf', f'{side}_arm_joint', True)
            q = rng.uniform(arm.limits[:, 0]*.7, arm.limits[:, 1]*.7)
            for index in range(6):
                j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_arm_joint{index+1}')
                data.qpos[model.jnt_qposadr[j]] = q[index]
            mount = arm_mount(side).copy()
            mount[:3, 3] += [0, 0, .75]
            expected[side] = mount @ arm.forward(q)
        mujoco.mj_forward(model, data)
        for side in SIDES:
            site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f'{side}_x1_j6_origin')
            assert data.site_xpos[site] == pytest.approx(expected[side][:3, 3], abs=1e-9)
            assert data.site_xmat[site].reshape(3, 3) == pytest.approx(expected[side][:3, :3], abs=1e-9)
    assert arm_mount('left')[1, 3] - arm_mount('right')[1, 3] == pytest.approx(.532)


def test_arm_and_gripper_ports_are_isolated_and_one_close_preserves_world():
    world = DualMujocoWorld(show_viewer=False)
    world.connect()
    ports = {s: MujocoArmPort(world, s) for s in SIDES}
    try:
        for port in ports.values():
            port.connect()
        left, right = ports['left'], ports['right']
        left.activate()
        with pytest.raises(RuntimeError, match='尚未开始'):
            right.send_joints('right', np.zeros(6))
        target = [.1, .08, -.1, .04, -.04, .06]
        left.send_joints('left', target)
        assert world.data.ctrl[right.actuator_ids] == pytest.approx(np.zeros(6))
        right.activate()
        left.send_gripper_ratio(.25)
        right.send_gripper_ratio(1.)
        wait_for(lambda: abs(left.read_gripper()-.024375)<.001 and abs(right.read_gripper()-.0975)<.001)
        wait_for(lambda: np.max(np.abs(left.read_joints('left').joints-target))<.01)
        assert world.data.ctrl[right.actuator_ids] == pytest.approx(np.zeros(6))
        # Opening a gripper can produce a tiny reaction at its own wrist.
        assert np.max(np.abs(right.read_joints('right').joints)) < .001
        left.close()
        with pytest.raises(RuntimeError, match='未连接'):
            left.read_joints('left')
        timestamp = right.read_joints('right').source_timestamp_ns
        wait_for(lambda: right.read_joints('right').source_timestamp_ns > timestamp)
        right.send_joints('right', target)
    finally:
        for port in ports.values():
            port.close()
        world.close()


class FakeReader:
    def __init__(self, interface, callback, on_error, max_age_s):
        self.callback = callback
        self.on_gripper = None
    def start(self): pass
    def close(self): pass
    def emit(self, sequence, q):
        self.callback(LeaderSample(tuple(q), sequence, time.monotonic(), ()))


def test_two_runtime_follow_input_gaps_grippers_and_pause_independently(tmp_path):
    config = load_dual_config(BASE / 'config.dual-mujoco.json')
    config = DualConfig({s: replace(c, log_directory=str(tmp_path / s), input_timeout_s=.15)
                         for s, c in config.configs.items()}, config.serials)
    session = DualSession(config, show_viewer=False, reader_factory=FakeReader, verify_devices=False)
    session.connect()
    try:
        wait_for(lambda: all(r.reader is not None and r.snapshot()['feedback'] is not None and
                            r.snapshot()['feedback'].source_advanced_at is not None for r in session.runtimes.values()))
        session.request_follow()
        q = np.deg2rad([0, 60, -90, 0, 0, 0])
        left, right = (session.runtimes[s] for s in SIDES)
        right.reader.emit(1, q)
        session.tick()
        wait_for(lambda: right.state == '跟随')
        assert left.state == '只读' and left.backend.commands == 0
        assert 'left' in session.pending
        left.reader.emit(1, q)
        session.tick()
        wait_for(lambda: left.state == '跟随')
        left.reader.on_gripper(.0175, time.monotonic())
        right.reader.on_gripper(.07, time.monotonic())
        grip_ids = {side: mujoco.mj_name2id(session.world.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                           f'{side}_arm_gripper_left_joint_servo') for side in SIDES}
        wait_for(lambda: session.world.data.ctrl[grip_ids['left']] > .01 and
                        session.world.data.ctrl[grip_ids['right']] > .04)
        for index in range(1, 45):
            a, b = q.copy(), q.copy()
            a[0], b[0] = index*.002, -index*.003
            left.reader.emit(index+1, a)
            if index < 12:
                right.reader.emit(index+1, b)
            time.sleep(.01)
        right_count, left_count = right.backend.commands, left.backend.commands
        for index in range(45, 55):
            left.reader.emit(index+1, a)
            time.sleep(.01)
        assert right.backend.commands == right_count
        assert left.backend.commands > left_count
        assert left.last_command[0] > .05 and right.last_command[0] < -.01
        right.reader.emit(99, b)
        wait_for(lambda: right.backend.commands > right_count)
        assert all(r.state == '跟随' for r in session.runtimes.values())
        # Distinct finger targets prove that each port addresses its own gripper.
        for side, ratio in (('left', .25), ('right', 1.)):
            idx = mujoco.mj_name2id(session.world.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                  f'{side}_arm_gripper_left_joint_servo')
            assert session.world.data.ctrl[idx] == pytest.approx(.04875*ratio)
        session.pause()
        wait_for(lambda: all(r.state == '暂停' for r in session.runtimes.values()))
        counts = [r.backend.commands for r in session.runtimes.values()]
        time.sleep(.05)
        assert counts == [r.backend.commands for r in session.runtimes.values()]
    finally:
        session.close()
        assert session.closed_event.wait(5), session.close_error


def test_dual_session_rejects_live_policy_even_if_constructed_without_loader():
    config = load_dual_config(BASE / 'config.dual-mujoco.json')
    configs = dict(config.configs)
    configs['left'] = replace(configs['left'], simulation_only=False)
    with pytest.raises(ValueError, match='simulation_only'):
        DualSession(DualConfig(configs, config.serials), show_viewer=False)


@pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='viewer requires X11')
def test_shared_dual_viewer_opens_and_closes_in_clean_process():
    code = '''
import time
from teleop.mujoco_robot import DualMujocoWorld
w = DualMujocoWorld(show_viewer=True)
try:
    w.connect()
    time.sleep(.3)
    assert w.viewer.is_running()
    assert w.model.nq == 16
finally:
    w.close()
'''
    result = subprocess.run([sys.executable, '-X', 'faulthandler', '-c', code],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
