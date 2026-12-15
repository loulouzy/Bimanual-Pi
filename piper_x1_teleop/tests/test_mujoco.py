"""MuJoCo model, controller path and viewer regressions without real hardware."""
import os
import subprocess
import sys
import time
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')
from teleop.can_reader import LeaderSample
from teleop.config import Config
from teleop.kinematics import ArmModel, MODELS
from teleop.mujoco_model import build_scene
from teleop.mujoco_robot import MujocoRobot
from teleop.runtime import Runtime


def wait_for(predicate, timeout=5):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError('condition did not become true')


@pytest.mark.parametrize('side', ['left', 'right'])
def test_mujoco_kinematics_match_x1_urdf(side):
    xml, assets = build_scene(side)
    model = mujoco.MjModel.from_xml_string(xml, assets)
    data = mujoco.MjData(model)
    arm = ArmModel(MODELS / 'ex001_robot.urdf', f'{side}_arm_joint', True)
    assert model.nq == 8 and model.nu == 8
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'x1_j6_origin')
    rng = np.random.default_rng(20261105)
    for _ in range(30):
        q = rng.uniform(arm.limits[:, 0] * .8, arm.limits[:, 1] * .8)
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        fk = arm.forward(q)
        assert data.site_xpos[site] - [0, 0, .3] == pytest.approx(fk[:3, 3], abs=1e-9)
        assert data.site_xmat[site].reshape(3, 3) == pytest.approx(fk[:3, :3], abs=1e-9)


def test_mujoco_moves_only_after_actuation_and_tracks_target():
    robot = MujocoRobot('left', show_viewer=False)
    robot.connect()
    try:
        original = robot.read_joints('left').joints
        target = original + np.array([.04, .04, -.04, .04, .04, .1])
        with pytest.raises(RuntimeError, match='尚未开始'):
            robot.send_joints('left', target)
        robot.activate()
        robot.send_joints('left', target)
        wait_for(lambda: np.max(np.abs(robot.read_joints('left').joints - target)) < .01)
        assert robot.commands == 1
        assert robot.read_joints('left').source_timestamp_ns is not None
        with pytest.raises(ValueError):
            robot.send_joints('left', [9] * 6)
    finally:
        robot.close()


class FakeReader:
    def __init__(self, interface, callback, error, max_age_s):
        self.callback = callback
    def start(self): pass
    def close(self): pass
    def emit(self, seq, q):
        self.callback(LeaderSample(tuple(q), seq, time.monotonic(), ()))


def test_real_leader_input_path_drives_mujoco_without_live_robot_gate(tmp_path):
    cfg = Config(leader_can_interface='can_test', live_motion_verified=False,
                 input_timeout_s=.5, log_directory=str(tmp_path))
    robot = MujocoRobot('left', show_viewer=False)
    runtime = Runtime(cfg, demo=False, backend=robot, reader_factory=FakeReader)
    runtime.connect()
    try:
        wait_for(lambda: runtime.reader is not None and runtime.snapshot()['feedback'] is not None)
        leader = np.deg2rad([0, 60, -90, 0, 0, 0])
        runtime.reader.emit(1, leader)
        runtime.align()
        wait_for(lambda: runtime.snapshot()['preview'] is not None and
                 runtime.snapshot()['feedback'].source_advanced_at is not None)
        runtime.follow()
        wait_for(lambda: runtime.snapshot()['state'] == '跟随')
        q0 = runtime.snapshot()['feedback'].joints.copy()
        for i in range(1, 51):
            q = leader.copy()
            q[3] = min(i * .002, .1)
            runtime.reader.emit(i+1, q)
            time.sleep(.02)
            assert runtime.snapshot()['state'] == '跟随', runtime.snapshot()['reason']
        assert robot.commands > 10
        assert np.max(np.abs(runtime.snapshot()['feedback'].joints - q0)) > .02
        runtime.pause()
        wait_for(lambda: runtime.snapshot()['state'] == '暂停')
        count = robot.commands
        time.sleep(.08)
        assert robot.commands == count
    finally:
        runtime.close()
        assert runtime.closed_event.wait(5)


@pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='Tk requires an X11 display')
def test_gui_manual_piper_slider_drives_mujoco(tmp_path):
    import tkinter as tk
    from teleop.gui import App
    root = tk.Tk()
    root.withdraw()
    app = App(root, Config(log_directory=str(tmp_path)), demo=True, sim_viewer=False, default_mujoco=True)
    def wait_gui(predicate):
        end = time.monotonic() + 6
        while time.monotonic() < end:
            root.update()
            if app.runtime and app.runtime.snapshot()['state'] == '故障':
                raise AssertionError(app.runtime.snapshot()['reason'])
            if predicate():
                return
            time.sleep(.01)
        raise AssertionError('GUI did not reach expected state')
    try:
        app.connect()
        wait_gui(lambda: app.runtime.snapshot()['state'] == '只读' and
                 app.runtime.snapshot()['leader'] is not None and app.runtime.snapshot()['feedback'] is not None)
        app.invoke('align')
        wait_gui(lambda: app.runtime.snapshot()['preview'] is not None and
                 app.runtime.snapshot()['feedback'].source_advanced_at is not None)
        q0 = app.runtime.snapshot()['feedback'].joints.copy()
        app.invoke('follow')
        wait_gui(lambda: app.runtime.snapshot()['state'] == '跟随')
        # A full-range click is smoothed into leader motion, rather than faulting.
        app.manual_vars[3].set(30)
        app.manual_changed()
        wait_gui(lambda: np.linalg.norm(app.runtime.snapshot()['feedback'].joints-q0) > .015)
        assert app.runtime.backend.commands > 0
        app.invoke('pause')
        wait_gui(lambda: app.runtime.snapshot()['state'] == '暂停')
    finally:
        if app.runtime:
            app.runtime.close()
            assert app.runtime.closed_event.wait(5)
        root.destroy()


@pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='viewer requires an X11 display')
def test_viewer_opens_and_closes_in_clean_process():
    script = """
import time
from teleop.mujoco_robot import MujocoRobot
r = MujocoRobot('left', show_viewer=True)
try:
    r.connect()
    time.sleep(.3)
    assert r.viewer.is_running()
finally:
    r.close()
"""
    result = subprocess.run([sys.executable, '-X', 'faulthandler', '-c', script],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr


def test_direct_simulation_holds_on_input_gap_and_resumes_without_rate_limits(tmp_path):
    cfg = Config(side='right', leader_can_interface='can_test', simulation_only=True,
                 input_timeout_s=.15, rate_hz=100, log_directory=str(tmp_path),
                 max_speed_rad_s=(.0001,)*6, max_accel_rad_s2=(.0001,)*6)
    robot = MujocoRobot('right', show_viewer=False)
    runtime = Runtime(cfg, backend=robot, reader_factory=FakeReader)
    runtime.connect()
    try:
        wait_for(lambda: runtime.reader is not None and runtime.snapshot()['feedback'] is not None)
        q = np.deg2rad([0,60,-90,0,0,0])
        runtime.reader.emit(1,q)
        runtime.align()
        wait_for(lambda: runtime.snapshot()['preview'] is not None and runtime.snapshot()['feedback'].source_advanced_at is not None)
        runtime.follow()
        wait_for(lambda: runtime.snapshot()['state']=='跟随')
        time.sleep(.3)
        assert runtime.snapshot()['state']=='跟随'
        count=robot.commands
        time.sleep(.1)
        assert robot.commands==count
        q[3]+=.05
        runtime.reader.emit(2,q)
        wait_for(lambda: robot.commands>count)
        wait_for(lambda: np.max(np.abs(runtime.snapshot()['last_command']))>.01)
        assert runtime.snapshot()['last_command']==pytest.approx(runtime.snapshot()['preview'].target)
        assert runtime.snapshot()['state']=='跟随'
    finally:
        runtime.close()
        assert runtime.closed_event.wait(5)


def test_gripper_opens_closes_and_clamps_to_urdf_travel():
    robot = MujocoRobot('right', show_viewer=False)
    robot.connect()
    try:
        with pytest.raises(RuntimeError):
            robot.send_gripper(.04)
        robot.activate()
        robot.send_gripper_ratio(.5)
        wait_for(lambda: abs(robot.read_gripper()-.04875)<.001)
        robot.send_gripper_ratio(1.2)
        wait_for(lambda: abs(robot.read_gripper()-.0975)<.001)
        robot.send_gripper_ratio(0.)
        wait_for(lambda: abs(robot.read_gripper())<.001)
    finally:
        robot.close()


@pytest.mark.parametrize("direct", [False, True])
def test_live_policy_resumes_after_gap_with_limited_targets(tmp_path, direct, monkeypatch):
    cfg=Config(side='right',leader_can_interface='test',continuous_follow=True,direct_joint_targets=direct,
               live_motion_verified=True,input_timeout_s=.15,log_directory=str(tmp_path))
    if direct:
        def forbidden(*args, **kwargs):
            raise AssertionError('direct target must bypass limiter, including its 100 ms guard')
        monkeypatch.setattr('teleop.runtime.RateLimiter.step', forbidden)
    robot=MujocoRobot('right',show_viewer=False)
    robot.simulated=False  # Exercise real policy with a physics backend, no hardware.
    r=Runtime(cfg,backend=robot,reader_factory=FakeReader)
    r.connect()
    try:
        wait_for(lambda:r.reader is not None and r.snapshot()['feedback'] is not None)
        q=np.deg2rad([0,60,-90,0,0,0]);r.reader.emit(1,q);r.align()
        wait_for(lambda:r.snapshot()['preview'] is not None and r.snapshot()['feedback'].source_advanced_at is not None)
        r.follow();wait_for(lambda:r.snapshot()['state']=='跟随')
        time.sleep(.3);count=robot.commands;time.sleep(.1)
        assert robot.commands==count and r.snapshot()['state']=='跟随'
        old=r.snapshot()['last_command'].copy();q[3]+=.1;r.reader.emit(2,q)
        wait_for(lambda:robot.commands>count)
        if direct:
            assert r.snapshot()['last_command']==pytest.approx(r.snapshot()['preview'].target)
        else:
            assert np.max(np.abs(r.snapshot()['last_command']-old))<.02
        assert r.snapshot()['state']=='跟随'
    finally:
        r.close();assert r.closed_event.wait(5)


def test_large_target_reanchors_before_sending_and_keeps_following(tmp_path):
    cfg=Config(side='right',leader_can_interface='test',continuous_follow=True,auto_resync=True,
               direct_joint_targets=True,live_motion_verified=True,input_timeout_s=.5,log_directory=str(tmp_path))
    robot=MujocoRobot('right',show_viewer=False);robot.simulated=False
    r=Runtime(cfg,backend=robot,reader_factory=FakeReader);r.connect()
    try:
        wait_for(lambda:r.reader is not None and r.snapshot()['feedback'] is not None)
        q=np.deg2rad([0,60,-90,0,0,0]);r.reader.emit(1,q)
        wait_for(lambda:r.snapshot()['feedback'].source_advanced_at is not None)
        r.align_and_follow();wait_for(lambda:r.snapshot()['state']=='跟随')
        generation=r.generation;q[0]=.8;r.reader.emit(2,q)
        wait_for(lambda:r.generation>generation)
        assert r.snapshot()['state']=='跟随'
        assert abs(r.snapshot()['last_command'][0])<.01
        q[0]+=.02;r.reader.emit(3,q)
        wait_for(lambda:r.snapshot()['last_command'][0]>.01)
        assert r.snapshot()['state']=='跟随'
    finally:
        r.close();assert r.closed_event.wait(5)


def test_resumption_reanchors_even_small_unobserved_input_motion(tmp_path):
    cfg=Config(side='right',leader_can_interface='test',continuous_follow=True,auto_resync=True,
               direct_joint_targets=True,live_motion_verified=True,input_timeout_s=.15,log_directory=str(tmp_path))
    robot=MujocoRobot('right',show_viewer=False);robot.simulated=False
    r=Runtime(cfg,backend=robot,reader_factory=FakeReader);r.connect()
    try:
        wait_for(lambda:r.reader is not None and r.snapshot()['feedback'] is not None)
        q=np.deg2rad([0,60,-90,0,0,0]);r.reader.emit(1,q)
        wait_for(lambda:r.snapshot()['feedback'].source_advanced_at is not None)
        r.align_and_follow();wait_for(lambda:r.snapshot()['state']=='跟随')
        time.sleep(.3);generation=r.generation
        q[0]=.1;r.reader.emit(2,q)
        wait_for(lambda:r.generation>generation)
        assert abs(r.snapshot()['last_command'][0])<.01
        q[0]+=.02;r.reader.emit(3,q)
        wait_for(lambda:r.snapshot()['last_command'][0]>.01)
        assert r.snapshot()['state']=='跟随'
    finally:r.close();assert r.closed_event.wait(5)
