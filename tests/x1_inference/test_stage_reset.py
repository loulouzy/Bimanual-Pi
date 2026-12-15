import json
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from x1_inference.core import defaults, models
from x1_inference.initial_pose import ACCEL_RAD_S2, JERK_RAD_S3, MIN_DURATION_S, SIDES, SPEED_RAD_S
from x1_inference.initial_pose_worker import execute_open_right_gripper, execute_waypoints, serve
from x1_inference.motion_worker import InputLease
from x1_inference.stage_reset import (
    DEFAULT_POUR_START_POSE,
    ReverseWaypointPlan,
    build_pour_return_plan,
    extract_pour_trajectory,
    simplify_reverse_waypoints,
    validate_waypoints,
)


def config():
    return dict(
        robot_address='127.0.0.1:50051',
        rpc_timeout_s=1.0,
        feedback_ssh_host='',
        feedback_timeout_s=0.3,
        max_speed_rad_s=[0.4] * 6,
        max_accel_rad_s2=[1.2] * 6,
        max_tracking_error_rad=0.12,
    )


def pour_start_pose():
    return {s: np.array(DEFAULT_POUR_START_POSE['joints'][s], dtype=float) for s in SIDES}


class FastEvent(threading.Event):
    def wait(self, timeout=None):
        time.sleep(min(timeout or 0, 0.0001))
        return self.is_set()


class FakeArmRobot:
    def __init__(self, start):
        self.q = {s: np.asarray(start[s], dtype=float).copy() for s in SIDES}
        self.activated = 0
        self.sent = []
        self.gripper_sent = []
        self.cancel_on_send = None
        self.stamp = 1_000_000_000

    def read_joints(self, side):
        self.stamp += 10_000_000
        return SimpleNamespace(joints=self.q[side].copy(), source_timestamp_ns=self.stamp)

    def activate(self, should_continue):
        assert should_continue()
        self.activated += 1

    def send_joints(self, side, q):
        self.sent.append((side, q.copy()))
        self.q[side] = q.copy()
        if self.cancel_on_send:
            self.cancel_on_send.set()

    def send_gripper_ratio(self, ratio):
        self.gripper_sent.append(ratio)
        raise AssertionError('Arm replay must never command any gripper')


class FakeRightGripperRobot:
    def __init__(self, initial_ratio=0.30, step_ratio=0.15):
        self.ratio = float(initial_ratio)
        self.step_ratio = float(step_ratio)
        self.activated = 0
        self.active = False
        self.last_gripper_target = None
        self.sent_ratios = []
        self.joint_commands = []
        self.cancel_on_send = None

    def activate(self, should_continue):
        assert should_continue()
        self.activated += 1
        self.active = True

    def read_gripper(self):
        return self.ratio

    def send_gripper_ratio(self, ratio):
        assert self.active
        prev = self.last_gripper_target / 1.53 if self.last_gripper_target is not None else self.ratio
        nxt = float(np.clip(ratio, prev - self.step_ratio, prev + self.step_ratio))
        self.last_gripper_target = nxt * 1.53
        self.ratio = nxt
        self.sent_ratios.append(nxt)
        if self.cancel_on_send:
            self.cancel_on_send.set()
        return True

    def send_joints(self, side, q):
        self.joint_commands.append((side, q))
        raise AssertionError('Right gripper release must never send arm joints')


def _make_synthetic_rollout(root: Path, name: str, points12: np.ndarray, *, initial_stage='grasp_soda_and_cup', transition_idx=None):
    rdir = root / name
    rdir.mkdir(parents=True, exist_ok=True)
    t0 = 1_795_315_300_000_000_000
    (rdir / 'rollout.json').write_text(json.dumps({'schema': 'x1_rollout_v1', 'initial_stage': initial_stage}))
    with (rdir / 'events.jsonl').open('w') as fe:
        if transition_idx is not None:
            fe.write(json.dumps({
                'kind': 'stage_transition',
                'time_ns': t0 + transition_idx * 100_000_000,
                'from_stage': 'grasp_soda_and_cup',
                'to_stage': 'pour_soda_water',
            }) + '\n')
    with (rdir / 'samples.jsonl').open('w') as fs:
        for i, row in enumerate(points12):
            ts = t0 + i * 100_000_000
            fs.write(json.dumps({'kind': 'sensor', 'sample': {
                'stream': 'arm_state/left',
                'aligned_timestamp_ns': ts,
                'position': row[:6].tolist(),
            }}) + '\n')
            fs.write(json.dumps({'kind': 'sensor', 'sample': {
                'stream': 'arm_state/right',
                'aligned_timestamp_ns': ts,
                'position': row[6:12].tolist(),
            }}) + '\n')
    return rdir


def test_default_pour_start_pose_passes_joint_limits():
    arm_models = models()
    for side in SIDES:
        q = arm_models[side].validate(DEFAULT_POUR_START_POSE['joints'][side])
        assert q.shape == (6,)


@pytest.mark.parametrize('reduced_limits', [False, True])
def test_reverse_waypoint_plan_bounds_and_convex_hull(reduced_limits):
    start = pour_start_pose()
    mid = {
        'left': start['left'] + np.array([0.45, -0.30, -0.30, 0.35, 0.0, 0.25]),
        'right': start['right'] + np.array([0.25, 0.30, -0.20, -0.30, 0.0, 0.0]),
    }
    end = {
        'left': start['left'] + np.array([-0.10, 0.05, -0.10, -0.10, 0.0, -0.05]),
        'right': start['right'].copy(),
    }
    cfg = config()
    if reduced_limits:
        cfg['max_speed_rad_s'][1] = 0.12
        cfg['max_accel_rad_s2'][0] = 0.20

    plan = ReverseWaypointPlan([start, mid, end], cfg)
    assert plan.duration >= MIN_DURATION_S
    for stamps in (plan._times, np.arange(0.0, plan.duration + 1e-9, 1.0 / 30.0)):
        dt = stamps[1] - stamps[0]
        for side in SIDES:
            traj = np.array([plan.at(t)[side] for t in stamps])
            lo = np.minimum.reduce([start[side], mid[side], end[side]])
            hi = np.maximum.reduce([start[side], mid[side], end[side]])
            assert np.all(traj >= lo - 1e-12)
            assert np.all(traj <= hi + 1e-12)
            vel = np.diff(traj, axis=0) / dt
            acc = np.diff(vel, axis=0) / dt
            jrk = np.diff(acc, axis=0) / dt
            assert np.all(np.max(np.abs(vel), axis=0) <= plan.speed + 1e-4)
            assert np.all(np.max(np.abs(acc), axis=0) <= plan.accel + 1e-3)
            assert np.max(np.abs(jrk)) <= JERK_RAD_S3 + 2e-2
            np.testing.assert_allclose(plan.at(0.0)[side], start[side], atol=1e-12)
            np.testing.assert_allclose(plan.at(plan.duration + 1.0)[side], end[side], atol=1e-12)
            assert np.max(np.abs(vel[0])) < 2e-2
            assert np.max(np.abs(vel[-1])) < 2e-2
    summary = plan.summary()
    assert not summary['gripper_commands'] and not summary['lift_commands']


def test_simplify_reverse_waypoints_removes_oscillation_loops():
    base = np.concatenate([pour_start_pose()['left'], pour_start_pose()['right']])
    p_start = base.copy()
    p_mid = base.copy()
    p_mid[0] += 0.6
    p_mid[7] -= 0.4
    loop_up = p_mid.copy(); loop_up[2] -= 0.45
    loop_dn = p_mid.copy(); loop_dn[2] += 0.05

    pts = [p_start]
    for alpha in np.linspace(0.1, 1.0, 10):
        pts.append((1 - alpha) * p_start + alpha * p_mid)
    for _ in range(3):
        for alpha in np.linspace(0.2, 1.0, 5):
            pts.append((1 - alpha) * p_mid + alpha * loop_up)
        for alpha in np.linspace(0.2, 1.0, 5):
            pts.append((1 - alpha) * loop_up + alpha * loop_dn)
    pts.append(p_mid.copy())
    rev = np.array(pts[::-1])
    raw_dist = float(np.sum(np.max(np.abs(np.diff(rev, axis=0)), axis=1)))
    simplified = simplify_reverse_waypoints(rev, loop_tol=0.20, min_step=0.04)
    sc_dist = float(np.sum(np.max(np.abs(np.diff(simplified, axis=0)), axis=1)))
    assert sc_dist < raw_dist * 0.45
    np.testing.assert_allclose(simplified[0], rev[0])
    np.testing.assert_allclose(simplified[-1], rev[-1])


def test_build_plan_supports_stage_transition_and_direct_pour_start_and_fallback(tmp_path):
    base = np.concatenate([pour_start_pose()['left'], pour_start_pose()['right']])
    pre_grasp = base.copy(); pre_grasp[0] += 0.35; pre_grasp[1] -= 0.30
    pour_pose = base.copy(); pour_pose[0] -= 0.35; pour_pose[1] -= 0.30; pour_pose[5] += 1.20; pour_pose[7] -= 0.25
    mid_pose = 0.5 * (base + pour_pose); mid_pose[2] -= 0.20

    # Round 1: grasp_soda_and_cup -> pour_soda_water (at idx 5) -> mid -> pour_pose
    seq1 = np.vstack([
        np.linspace(pre_grasp, base, 6),
        np.linspace(base, mid_pose, 8)[1:],
        np.linspace(mid_pose, pour_pose, 8)[1:],
    ])
    r1 = _make_synthetic_rollout(tmp_path, 'rollout_001', seq1, initial_stage='grasp_soda_and_cup', transition_idx=5)

    # Near pour_pose -> reverse_replay back to `base` (NOT pre_grasp!)
    cur_near = {'left': pour_pose[:6] + 0.02, 'right': pour_pose[6:12] - 0.01}
    plan1 = build_pour_return_plan(cur_near, config(), rollout_path=r1)
    assert plan1['mode'] == 'reverse_replay'
    assert plan1['waypoint_count'] > 2
    np.testing.assert_allclose(plan1['target']['left'], base[:6], atol=1e-6)
    np.testing.assert_allclose(plan1['target']['right'], base[6:12], atol=1e-6)

    # Round 2: started directly at `pour_soda_water` (rollout.json initial_stage == 'pour_soda_water', no events transition)
    seq2 = np.vstack([
        np.linspace(base, mid_pose, 8),
        np.linspace(mid_pose, pour_pose, 8)[1:],
    ])
    r2 = _make_synthetic_rollout(tmp_path, 'rollout_002', seq2, initial_stage='pour_soda_water', transition_idx=None)
    extracted2 = extract_pour_trajectory(r2)
    assert extracted2 is not None and extracted2['origin'] == 'initial_stage'
    plan2 = build_pour_return_plan(cur_near, config(), rollout_root=tmp_path)
    assert plan2['mode'] == 'reverse_replay'
    assert plan2['source_rollout'] == 'rollout_002'

    # Robot far from rollout -> clean direct_quintic fallback targeting rollout's pour_start
    cur_far = {'left': pre_grasp[:6], 'right': pre_grasp[6:12]}
    plan_far = build_pour_return_plan(cur_far, config(), rollout_path=r2)
    assert plan_far['mode'] == 'direct_quintic'
    assert plan_far['waypoint_count'] == 2
    np.testing.assert_allclose(plan_far['target']['left'], base[:6], atol=1e-6)

    # Already at target -> already_at_target
    cur_at = {'left': base[:6] + 0.005, 'right': base[6:12] - 0.005}
    plan_at = build_pour_return_plan(cur_at, config(), rollout_path=r2)
    assert plan_at['already_at_target'] is True and plan_at['mode'] == 'already_at_target'


def test_execute_waypoints_reaches_target_and_guards_start_drift():
    end = pour_start_pose()
    mid = {'left': end['left'] + np.array([0.25, -0.15, -0.10, 0.15, 0.0, 0.0]),
           'right': end['right'] + np.array([0.10, -0.25, -0.10, 0.15, 0.0, 0.0])}
    start = {'left': end['left'] + np.array([0.50, -0.25, -0.20, 0.30, 0.0, 0.0]),
             'right': end['right'] + np.array([0.20, -0.50, -0.15, 0.30, 0.0, 0.0])}
    waypoints = [start, mid, end]

    robot = FakeArmRobot(start)
    stopped = FastEvent()
    lease = InputLease()
    done = threading.Event()
    def keep_alive():
        while not done.wait(0.02):
            lease.touch()
    t = threading.Thread(target=keep_alive, daemon=True)
    t.start()
    events = []
    try:
        result = execute_waypoints(robot, waypoints, config(), stopped, lease, events.append,
                                   time.monotonic() + 15, metadata={'source_rollout': 'r_test', 'mode': 'reverse_replay'})
    finally:
        done.set(); t.join(timeout=1)

    assert result['initial_pose_complete'] and robot.activated == 1
    assert not robot.gripper_sent
    for side in SIDES:
        np.testing.assert_allclose(robot.q[side], end[side], atol=1e-6)
        samples = np.array([q for s, q in robot.sent if s == side])
        assert np.max(np.abs(np.diff(samples, axis=0))) <= SPEED_RAD_S / 30.0 + 1e-6

    # Reject if robot drifted > 0.08 rad from preview start
    drifted = {s: start[s].copy() for s in SIDES}
    drifted['left'][0] += 0.15
    robot_drifted = FakeArmRobot(drifted)
    lease2 = InputLease()
    with pytest.raises(RuntimeError, match='偏离预览起点'):
        execute_waypoints(robot_drifted, waypoints, config(), FastEvent(), lease2, lambda e: None, time.monotonic() + 5)
    assert robot_drifted.activated == 0 and not robot_drifted.sent


def test_execute_waypoints_tolerates_loaded_bottle_gravity_sag_but_blocks_hard_obstruction():
    end = pour_start_pose()
    start = {'left': end['left'] + np.array([0.45, -0.20, -0.20, 0.35, 0.0, 0.0]),
             'right': end['right'] + np.array([0.15, -0.35, -0.10, 0.20, 0.0, 0.0])}
    waypoints = [start, end]

    class ModuleLoadedRobot(FakeArmRobot):
        def __init__(self, start_q, sag_mid=0.095, sag_end=0.035):
            super().__init__(start_q)
            self.sag_mid = sag_mid
            self.sag_end = sag_end
        def send_joints(self, side, q):
            super().send_joints(side, q)
            if side == 'left':
                # Simulate gravity sag on left_J4 while carrying the module:
                # 0.095 rad mid-motion (exceeds old 0.08 empty-hand cap, within 0.12 live limit),
                # 0.035 rad at rest (exceeds old 0.02 empty-hand settle tol, within 0.06 loaded tol).
                at_end = np.allclose(q, end['left'], atol=1e-6, rtol=0)
                self.q['left'][3] = q[3] + (self.sag_end if at_end else self.sag_mid)

    robot = ModuleLoadedRobot(start, sag_mid=0.095, sag_end=0.035)
    lease = InputLease()
    done = threading.Event()
    def keep_alive():
        while not done.wait(0.02):
            lease.touch()
    t = threading.Thread(target=keep_alive, daemon=True)
    t.start()
    try:
        result = execute_waypoints(robot, waypoints, config(), FastEvent(), lease, lambda e: None, time.monotonic() + 15)
        assert result['initial_pose_complete']
    finally:
        done.set(); t.join(timeout=1)

    # Hard obstruction (> 0.12 rad) still aborts immediately and names the joint
    robot_blocked = ModuleLoadedRobot(start, sag_mid=0.14, sag_end=0.035)
    lease2 = InputLease()
    done2 = threading.Event()
    t2 = threading.Thread(target=lambda: [lease2.touch() for _ in iter(lambda: not done2.wait(0.02), False)], daemon=True)
    t2.start()
    try:
        with pytest.raises(RuntimeError, match=r'left J4.*跟踪误差过大'):
            execute_waypoints(robot_blocked, waypoints, config(), FastEvent(), lease2, lambda e: None, time.monotonic() + 15)
    finally:
        done2.set(); t2.join(timeout=1)


def test_execute_open_right_gripper_steps_smoothly_and_never_moves_joints():
    robot = FakeRightGripperRobot(initial_ratio=0.30, step_ratio=0.15)
    stopped = FastEvent()
    lease = InputLease()
    done = threading.Event()
    def keep_alive():
        while not done.wait(0.02):
            lease.touch()
    t = threading.Thread(target=keep_alive, daemon=True)
    t.start()
    events = []
    try:
        result = execute_open_right_gripper(robot, 0.90, stopped, lease, events.append, time.monotonic() + 10)
    finally:
        done.set(); t.join(timeout=1)

    assert result['right_gripper_open_complete'] and robot.activated == 1
    assert result['measured_ratio'] == pytest.approx(0.90, abs=1e-6)
    assert len(robot.sent_ratios) == 4  # 0.30 -> 0.45 -> 0.60 -> 0.75 -> 0.90
    assert np.all(np.diff(robot.sent_ratios) <= 0.15 + 1e-9)
    assert not robot.joint_commands

    # Already open skips activation completely
    robot_open = FakeRightGripperRobot(initial_ratio=0.88)
    result_open = execute_open_right_gripper(robot_open, 0.90, FastEvent(), InputLease(), lambda e: None, time.monotonic() + 5)
    assert result_open['already_open'] and result_open['commands'] == 0 and robot_open.activated == 0


def test_serve_enforces_structural_isolation_between_arm_and_right_gripper(monkeypatch):
    import x1_inference.initial_pose_worker as worker
    created = []

    class StubRobot:
        def __init__(self, *args, **kwargs):
            created.append(kwargs)
            self.feedback_recovery_stop = threading.Event()
            self.last_gripper_target = None
            self.ratio = 0.89
        def connect(self): pass
        def read_gripper(self): return self.ratio
        def close(self): pass

    monkeypatch.setattr(worker, 'X1Robot', StubRobot)

    # Right gripper session rejects dual-arm replay_waypoints
    req_q = queue.Queue()
    req_q.put(dict(command='connect', config=config(), sides=('right',), settings={'gripper_side': 'right'}))
    req_q.put(dict(command='replay_waypoints', waypoints=[], sent_mono=time.monotonic()))
    with pytest.raises(ValueError, match='仅允许 open_right_gripper'):
        serve(req_q, FastEvent(), lambda e: None, InputLease())
    assert created[-1]['gripper_side'] == 'right' and created[-1]['controlled_side'] == 'right'

    # Dual-arm session rejects open_right_gripper and sets gripper_side=None
    req_q2 = queue.Queue()
    req_q2.put(dict(command='connect', config=config(), sides=('left', 'right'), settings={}))
    req_q2.put(dict(command='open_right_gripper', target_ratio=0.90, sent_mono=time.monotonic()))
    with pytest.raises(ValueError, match='无效或过期'):
        serve(req_q2, FastEvent(), lambda e: None, InputLease())
    assert created[-1]['gripper_side'] is None


def test_controller_and_gui_pour_reset_and_right_gripper_release(tmp_path, monkeypatch):
    from PyQt5 import QtWidgets as W
    import x1_inference.controller as ctrl_mod
    import x1_inference.initial_pose as pose_mod
    from x1_inference import gui

    monkeypatch.setattr(ctrl_mod, 'ROOT', tmp_path)
    monkeypatch.setattr(gui, 'SETTINGS', tmp_path / 'settings.json')
    app = W.QApplication.instance() or W.QApplication([])

    calls = []
    class FakeProcess:
        process = None
        def start(self, cfg, sides, settings, cancelled):
            calls.append(('start', sides, settings.get('gripper_side')))
        def replay_waypoints(self, waypoints, cancelled, *, allow_j3_recovery=False, metadata=None):
            assert allow_j3_recovery
            calls.append(('replay', len(waypoints), metadata.get('mode')))
            return dict(initial_pose_complete=True, commands=10, measured=waypoints[-1])
        def open_right_gripper(self, cancelled, *, target_ratio=0.90):
            calls.append(('open_right_gripper', target_ratio))
            return dict(right_gripper_open_complete=True, measured_ratio=0.90, target_ratio=target_ratio, commands=4)
        def close(self):
            calls.append(('close',))

    monkeypatch.setattr(pose_mod, 'InitialPoseProcess', FakeProcess)

    window = gui.Window(settings={})
    window.controller.latest_rollout = '/tmp/fake_rollout'
    start = pour_start_pose()
    poured = {
        'left': start['left'] + np.array([-0.3, -0.2, -0.2, 0.2, 0.0, 0.8]),
        'right': start['right'] + np.array([0.1, -0.3, -0.1, 0.2, 0.0, 0.0]),
    }
    fake_plan = dict(
        mode='reverse_replay',
        already_at_target=False,
        reason='沿最近轨迹原路反向回放',
        source_rollout='rollout_test',
        waypoints=[{s: poured[s].tolist() for s in SIDES}, {s: start[s].tolist() for s in SIDES}],
        target={s: start[s].tolist() for s in SIDES},
        duration_s=5.2,
        waypoint_count=2,
        left_gripper=0.35,
        right_gripper=0.31,
    )
    monkeypatch.setattr(window.controller, 'preview_return_to_pour_start', lambda: fake_plan)

    jobs = []
    monkeypatch.setattr(window, 'worker', lambda name, fn: jobs.append((name, fn)))

    # 1. Cancel confirmation -> nothing runs
    monkeypatch.setattr(W.QMessageBox, 'question', lambda *a: W.QMessageBox.No)
    window.return_to_pour_start()
    window.release_right_gripper()
    assert not jobs

    # 2. Confirm pour reset -> shows cup warning, runs worker, keeps latest_rollout, switches harness_start to 'pour_soda_water'
    prompts = []
    monkeypatch.setattr(W.QMessageBox, 'question', lambda *a: prompts.append(a[2]) or W.QMessageBox.Yes)
    window.return_to_pour_start()
    assert '可能仍抓着塑料杯' in prompts[0] and '原路反向回放' in prompts[0]
    assert jobs[0][0] == 'pour_reset'
    res = jobs[0][1]()
    window.worker_done('pour_reset', res)
    assert window.harness_start.currentData() == 'pour_soda_water'
    assert window.controller.latest_rollout == '/tmp/fake_rollout'

    # 3. Confirm right gripper release -> shows cup-hold warning, runs worker, keeps latest_rollout
    window.release_right_gripper()
    assert '用手扶住杯子' in prompts[1] and '左夹爪保持夹紧' in prompts[1]
    assert jobs[1][0] == 'right_gripper_open'
    res2 = jobs[1][1]()
    window.worker_done('right_gripper_open', res2)
    assert window.controller.latest_rollout == '/tmp/fake_rollout'

    assert ('start', ('left', 'right'), None) in calls
    assert ('start', ('right',), 'right') in calls
    assert ('open_right_gripper', 0.90) in calls
    window.closed = True
    window.close()
