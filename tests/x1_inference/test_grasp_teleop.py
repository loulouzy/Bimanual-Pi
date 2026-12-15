"""Tests for Partial-State DAgger mode: grasp-only right-arm leader teleop + left-arm policy."""
from pathlib import Path
import queue
import threading
import time
import numpy as np
import pytest

from x1_inference.core import PredictionRejected, defaults, models, validate_actions
from x1_inference.stage_tracker import StageTracker

try:
    from test_inference import policy_server, ready_controller, recorded_motion  # noqa: F401
    from test_rtc_pipeline import rtc_controller  # noqa: F401
except Exception:
    pass


def test_validate_actions_active_sides_ignores_unexecuted_right_overshoot():
    arms = models()
    low_r = arms['right'].limits[:, 0]
    row = np.zeros((5, 14), dtype=float)
    row[:, 0:6] = 0.0
    row[:, 6] = 0.5
    # Right arm J2 violates tolerance (below lower limit by 0.20 rad > 0.05 tolerance)
    row[:, 7:13] = 0.0
    row[:, 8] = low_r[1] - 0.20
    row[:, 13] = 0.5

    # Default (both sides active): MUST reject
    with pytest.raises(PredictionRejected):
        validate_actions(row, 14, arms, joint_limit_tolerance=0.05, joint_limit_inset=0.02)

    # Active sides = ('left',) during grasp teleop: accepts left arm & clips right safely
    clips = []
    out = validate_actions(row, 14, arms, joint_limit_tolerance=0.05, joint_limit_inset=0.02,
                           joint_clips=clips, active_sides=('left',))
    assert out.shape == (5, 14)
    assert out[0, 8] >= low_r[1] + 0.02 - 1e-9
    assert all(c['side'] == 'left' for c in clips)

    # Left arm violation MUST STILL reject when active_sides=('left',)
    bad_left = row.copy()
    bad_left[:, 1] = arms['left'].limits[1, 0] - 0.20
    with pytest.raises(PredictionRejected):
        validate_actions(bad_left, 14, arms, joint_limit_tolerance=0.05, joint_limit_inset=0.02,
                         active_sides=('left',))


def test_stage_tracker_require_right_grasp_holds_until_settled_and_steady():
    fps = 30
    tracker = StageTracker(arm='both', fps=fps, require_right_grasp_s=1.0)
    tick_counter = [0]

    def step(*, l_grip=0.30, r_grip=0.0, r_j2=1.9):
        tick_counter[0] += 1
        st = np.zeros(14, dtype=float)
        st[6], st[8], st[13] = l_grip, r_j2, r_grip
        return tracker.update(st)

    # Left opens and grasps soda water cleanly
    for _ in range(10):
        assert step(l_grip=0.86, r_grip=0.0) is None
    for _ in range(10):
        assert step(l_grip=0.32, r_grip=0.0) is None
    assert tracker.left_grasped and not tracker.right_grasped
    assert tracker.stage == 'grasp_soda_and_cup'

    # Human opens right gripper (> 0.60) to reach plastic cup
    for _ in range(15):
        assert step(l_grip=0.32, r_grip=0.90) is None
    assert tracker.stage == 'grasp_soda_and_cup'

    # Human closes right gripper on cup (0.34), but actively lifts for 1.5 s -> must NOT interrupt lift!
    for i in range(45):
        assert step(l_grip=0.32, r_grip=0.34, r_j2=2.0 - i * 0.005) is None
    assert tracker.stage == 'grasp_soda_and_cup'

    # Human holds cup steady (~0.5 s) after >= 1.0 s grasp -> hands off cleanly to pour_soda_water!
    handed_off = None
    for _ in range(25):
        tr = step(l_grip=0.32, r_grip=0.34, r_j2=1.78)
        if tr is not None:
            handed_off = tr
            break
    assert handed_off is not None
    assert tracker.stage == 'pour_soda_water'


def test_pour_relaxed_timeout_toggle_behavior():
    fps = 30
    # 1. Strict mode (default False): wobbling 1.60 -> 1.40 -> 1.60 resets strict peak-0.10 window and does NOT fire!
    strict = StageTracker(arm='both', fps=fps, pour_top_timeout_s=8.0, pour_relaxed_timeout=False)
    strict._go('pour_soda_water', 'test')
    st = np.zeros(14, dtype=float)
    st[6], st[13] = 0.30, 0.34
    for i in range(fps * 12):
        st[5] = 1.60 if (i // (fps * 3)) % 2 == 0 else 1.40
        assert strict.update(st) is None
    assert strict.stage == 'pour_soda_water'

    # 2. Relaxed mode (True): cumulative J6 >= 1.1 rad for 8.0 s fires pour_top_timeout even while wobbling 1.30–1.60!
    relaxed = StageTracker(arm='both', fps=fps, pour_top_timeout_s=8.0, pour_relaxed_timeout=True)
    relaxed._go('pour_soda_water', 'test')
    fired_tick = None
    # First 1.0 s below 1.1 rad (climbing up) should not accumulate
    for _ in range(fps):
        st[5] = 0.9
        assert relaxed.update(st) is None
    # Now wobble between 1.30 and 1.60 rad -> should fire right at 8.0 s (240 ticks)!
    for i in range(fps * 9):
        st[5] = 1.60 if (i // 30) % 2 == 0 else 1.30
        tr = relaxed.update(st)
        if tr is not None:
            fired_tick = i + 1
            assert tr[2] == 'place_soda_and_cup' and tr[3] == 'pour_top_timeout'
            break
    assert fired_tick == fps * 8
    assert relaxed.stage == 'place_soda_and_cup'


def test_motion_worker_grasp_teleop_handoff_lifecycle(monkeypatch):
    """Verify policy -> grasp right teleop -> policy handoff and fencing without hardware."""
    pytest.importorskip('ruckig')
    from piper_x1_teleop.teleop.robot import JointFeedback
    from x1_inference import motion_worker

    class FakeGripperStub:
        def __init__(self):
            self.pos = 0.0

        def get_position(self, timeout=0.3):
            return type('R', (), {'position': self.pos})()

        def set_position(self, req, timeout=0.3):
            self.pos = req.position
            return type('R', (), {'is_success': True, 'error_code': 0})()

    class FakeRobot:
        def __init__(self, *args, **kwargs):
            self.active = False
            self.last_gripper_target = 0.0
            self.last_gripper_send = 0.0
            self.gripper_max_step_ratio = 0.2
            self.feedback_recovery_stop = threading.Event()
            self.q = {'left': np.zeros(6), 'right': np.zeros(6)}
            self.sent = []
            self.gripper = FakeGripperStub()
            self.channels = type('C', (), {'get_channel': lambda _s, _n: None})()

        def connect(self):
            pass

        def activate(self, should_continue=lambda: True):
            self.active = True

        def read_joints(self, side):
            return JointFeedback(self.q[side].copy(), time.time_ns())

        def read_gripper(self):
            return 0.0

        def send_joints(self, side, pos):
            self.q[side] = np.asarray(pos, dtype=float).copy()
            self.sent.append((side, self.q[side].copy()))

        def send_gripper_ratio(self, ratio):
            self.last_gripper_target = float(ratio) * 1.53
            self.last_gripper_send = time.monotonic()
            return True

        def close(self):
            self.active = False

    class FakeTeleop:
        def __init__(self, settings, robot, gripper_proxy, activate_lock, stopped, emit):
            self.engaged = False
            self.connected = False
            self.closed = False
            self.transitions = []
            self._emit = emit
            self._robot = robot

        def connect(self):
            self.connected = True

        def check_healthy(self):
            pass

        def set_engaged(self, active, *, limiters, previous, tracking_guard):
            active = bool(active)
            if active == self.engaged:
                return
            self.engaged = active
            self.transitions.append(active)
            limiters.pop('right', None)
            previous.pop('right', None)
            tracking_guard._since.pop('right', None)
            self._emit(dict(event='teleop_handoff', side='right', active=active))
            if active:
                # Simulate human moving right arm to a new desktop cup position during grasp!
                self._robot.q['right'] = np.array([0.25, 1.4, -0.8, -0.7, 0.1, -0.05])
                self._emit(dict(event='joint_ack', side='right', target=self._robot.q['right'].tolist(),
                                ack_ns=time.time_ns(), source='leader_teleop'))

        def status_summary(self):
            return dict(engaged=self.engaged, state='跟随' if self.engaged else '暂停', reason='',
                        acquiring=False, leader_side='left', interface='can1',
                        last_command=self._robot.q['right'].tolist())

        def close(self):
            self.closed = True

    created_robot = []
    created_teleop = []

    def make_robot(*a, **kw):
        r = FakeRobot(*a, **kw)
        created_robot.append(r)
        return r

    def make_teleop(*a, **kw):
        t = FakeTeleop(*a, **kw)
        created_teleop.append(t)
        return t

    monkeypatch.setattr(motion_worker, 'X1Robot', make_robot)
    import sys, types
    fake_sdk = types.ModuleType('x2robot.sdk')
    fake_sdk.LeftGripperControllerStub = lambda _ch: FakeGripperStub()
    fake_sdk.RightGripperControllerStub = lambda _ch: FakeGripperStub()
    monkeypatch.setitem(sys.modules, 'x2robot', types.ModuleType('x2robot'))
    monkeypatch.setitem(sys.modules, 'x2robot.sdk', fake_sdk)

    reqs = queue.Queue()
    emitted = queue.Queue()
    stopped = threading.Event()
    lease = motion_worker.InputLease()

    cfg = dict(robot_address='mock', rpc_timeout_s=0.3, feedback_ssh_host='',
               feedback_timeout_s=0.5, max_tracking_error_rad=0.12,
               max_speed_rad_s=[0.4]*6, max_accel_rad_s2=[1.2]*6)
    st = dict(defaults(), grasp_right_teleop=True, inference_max_speed_rad_s=[1.5]*6,
              inference_max_accel_rad_s2=[7.5]*6, inference_max_jerk_rad_s3=[75.]*6)

    th = threading.Thread(
        target=motion_worker.serve,
        args=(reqs, stopped, emitted.put, lease),
        kwargs={'teleop_factory': make_teleop},
        daemon=True,
    )
    th.start()

    def next_reply(want_key):
        events = []
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            msg = emitted.get(timeout=1.0)
            if msg.get('error'):
                raise AssertionError(f"Worker error: {msg['error']}")
            if want_key in msg:
                return msg, events
            events.append(msg)
        raise TimeoutError(f'Timed out waiting for {want_key}')

    try:
        reqs.put(dict(command='connect', config=cfg, sides=['left', 'right'], settings=st))
        next_reply('connected')
        assert created_teleop[0].connected

        # 1. Activation in grasp_soda_and_cup with right teleop engaged
        now_ns = time.time_ns()
        reqs.put(dict(command='action', target={'left': [0.]*7},
                      observation_stamp=now_ns, sent_mono=time.monotonic(), teleop_right=True))
        next_reply('activated')

        # 2. Grasp action -> ONLY left arm sent by policy, right arm teleoperated
        reqs.put(dict(command='action', target={'left': [0.01, 0, 0, 0, 0, 0, 0.45]},
                      observation_stamp=time.time_ns(), sent_mono=time.monotonic(), teleop_right=True))
        rep, evs = next_reply('applied')
        assert set(rep['applied']) == {'left'}
        assert rep['teleop_right']['engaged'] is True

        # 3. Leave grasp_soda_and_cup -> wait_prediction(teleop_right=False) disengages & resets right limiter
        reqs.put(dict(command='wait_prediction', sent_mono=time.monotonic(), recovery=False, teleop_right=False))
        rep, _ = next_reply('waiting')
        assert rep['teleop_right']['engaged'] is False

        # 4. Pour action anchored at human's new right-arm pose -> succeeds cleanly!
        reqs.put(dict(command='action',
                      target={'left': [0.02, 0, 0, 0, 0, 0, 0.35],
                              'right': [0.26, 1.4, -0.8, -0.7, 0.1, -0.05, 0.34]},
                      observation_stamp=time.time_ns(), sent_mono=time.monotonic(), teleop_right=False))
        rep, _ = next_reply('applied')
        assert set(rep['applied']) == {'left', 'right'}
        assert created_teleop[0].transitions == [True, False]
    finally:
        stopped.set()
        th.join(timeout=3.0)
        assert created_teleop[0].closed


def test_controller_grasp_teleop_rtc_handoff_end_to_end(rtc_controller, recorded_motion, monkeypatch):
    """End-to-end Controller._rtc_loop check: grasp_soda_and_cup (left-only + right teleop) -> pour_soda_water."""
    from test_rtc_pipeline import rtc_reply, run_for

    controller, (_, received, script) = rtc_controller
    controller.metadata['expo_preview'] = True
    controller.metadata['rtc'] = dict(controller.metadata['rtc'], action_horizon=50, soft_inpaint=True, partial_dims=True)
    controller.settings.update(
        p0_field_revision=True, pipeline_sync=True, rtc_execute_steps=10,
        grasp_right_teleop=True, expo_live=True, joint_limit_tolerance=0.05, joint_limit_inset=0.02,
    )
    script[0] = 0.03

    def reply(obs, index):
        out = rtc_reply(obs, index)
        acts = np.tile(obs['state'], (50, 1))
        if 'grasp the soda water' in obs['prompt']:
            # Simulate policy predicting wild/OOD right arm targets far from human's cup position!
            acts[:, 7:13] = np.array([0.0, -0.30, 0.0, 0.0, 0.0, 0.0])
        out['actions'] = acts
        return out

    script.append(reply)
    recorded_motion.applied, recorded_motion.attempts, recorded_motion.responses = [], [], []
    recorded_motion.waits = 0

    sent_log = []
    wait_log = []

    def send(motion, target, stamp, cancelled, *, tracking=None, teleop_right=False):
        sent_log.append((tuple(sorted(target.keys())), bool(teleop_right)))
        if len(sent_log) == 5:
            # Leave grasp_soda_and_cup -> pour_soda_water!
            controller.harness.override('pour_soda_water')
        return dict(applied={s: v[:6] for s, v in target.items()},
                    teleop_right=dict(engaged=bool(teleop_right), state='跟随' if teleop_right else '暂停', reason=''))

    def wait_for_prediction(motion, cancelled, *, recovery=False, teleop_right=False):
        wait_log.append(bool(teleop_right))
        return dict(waiting=True, teleop_right=dict(engaged=bool(teleop_right), state='跟随' if teleop_right else '暂停', reason=''))

    monkeypatch.setattr(recorded_motion, 'send', send)
    monkeypatch.setattr(recorded_motion, 'wait_for_prediction', wait_for_prediction)

    controller.start('Pour the soda water into the cup using both arms.', ('left', 'right'),
                     live=True, rtc=True, harness=True, harness_stage='grasp_soda_and_cup')
    run_for(controller, 1.4)
    assert not controller.error, f'Unexpected controller error: {controller.error}'

    # 1. grasp_soda_and_cup: ONLY left arm sent to policy worker, teleop_right=True (OOD right NOT rejected!)
    assert (('left',), True) in sent_log
    # 2. pour_soda_water: back to both arms, teleop_right=False after grasp!
    first_grasp_idx = sent_log.index((('left',), True))
    after_grasp = sent_log[first_grasp_idx + 1:]
    assert (('left', 'right'), False) in after_grasp
    # 3. Left-only RTC dims=7 was sent during grasp, and expo_samples was skipped during teleop!
    grasp_reqs = [r for r in received if 'grasp the soda water' in r.get('prompt', '')]
    assert grasp_reqs, 'Expected at least one grasp policy request'
    assert all('expo_samples' not in r for r in grasp_reqs)
    assert any((r.get('rtc') or {}).get('dims') == 7 for r in grasp_reqs)
