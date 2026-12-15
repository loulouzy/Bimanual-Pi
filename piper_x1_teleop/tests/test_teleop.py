import math
import json
import struct
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from teleop.can_reader import JointAssembler, LeaderSample
from teleop.config import Config
from teleop.kinematics import WristMapper
from teleop.runtime import RateLimiter, Runtime
from teleop.robot import JointFeedback


Q0 = np.deg2rad([0, 60, -90, 0, 0, 0])


def wait_for(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.005)
    raise AssertionError('condition did not become true')


def test_can_requires_all_new_frames_and_retains_oldest_actual_arrival():
    a = JointAssembler(max_span_s=.05, max_age_s=.2)
    wall = 10_000_000_000
    pack = lambda a, b: struct.pack('>ii', a, b)
    assert a.feed(0x155, pack(90000, -90000), wall, wall + 5_000_000, 20.) is None
    assert a.feed(0x156, pack(0, 30000), wall + 1_000_000, wall + 6_000_000, 20.001) is None
    sample = a.feed(0x157, pack(-10000, 0), wall + 2_000_000, wall + 7_000_000, 20.002)
    assert sample.joints == pytest.approx((math.pi/2, -math.pi/2, 0, math.pi/6, -math.pi/18, 0))
    assert sample.sequence == 1
    assert sample.received_at == pytest.approx(19.995)
    assert a.feed(0x155, pack(0, 0), wall + 3_000_000, wall + 8_000_000, 20.003) is None
    with pytest.raises(ValueError, match='stale'):
        a.feed(0x156, pack(0, 0), wall, wall + 500_000_000, 20.5)
    assert not a.pending


def test_can_rejects_partial_invalid_and_out_of_order_cycles():
    a = JointAssembler(max_span_s=.05, max_age_s=.2)
    pack = lambda x: struct.pack('>ii', x, x)
    assert a.feed(0x155, pack(0), 1_000_000_000, 1_000_000_000, 1) is None
    assert a.feed(0x156, pack(0), 1_100_000_000, 1_100_000_000, 1.1) is None
    assert a.feed(0x157, pack(0), 1_101_000_000, 1_101_000_000, 1.101) is None
    assert a.feed(0x155, pack(0), 1_102_000_000, 1_102_000_000, 1.102) is not None
    with pytest.raises(ValueError):
        a.feed(0x155, pack(999999), 1_103_000_000, 1_103_000_000, 1.103)
    assert a.feed(0x155, pack(0), 1_200_000_000, 1_200_000_000, 1.2) is None
    assert a.feed(0x156, pack(0), 1_201_000_000, 1_201_000_000, 1.201) is None
    assert a.feed(0x157, pack(0), 1_202_000_000, 1_202_000_000, 1.202) is not None
    with pytest.raises(ValueError, match='out-of-order'):
        a.feed(0x155, pack(0), 1_201_000_000, 1_203_000_000, 1.203)


@pytest.mark.parametrize('side', ['left', 'right'])
def test_relative_alignment_and_wrist_compensation(side):
    mapper = WristMapper(side, max_solver_step=1.0)
    mapper.align(Q0, Q0)
    baseline = mapper.solve(Q0)
    assert baseline.target == pytest.approx(Q0, abs=1e-8)
    leader = Q0.copy()
    leader[3] += math.radians(30)
    result = mapper.solve(leader)
    assert result.target[:3] == pytest.approx(Q0[:3], abs=1e-9)
    assert result.orientation_error_rad < 1e-6
    assert math.degrees(result.target[5]) == pytest.approx(29.91, abs=.1)
    assert math.degrees(result.target[4]) == pytest.approx(2.50, abs=.1)


def test_relative_first_axes_and_base_frame_calibration():
    follower = Q0 + np.deg2rad([5, 5, -5, 0, 0, 0])
    mapper = WristMapper('left', scales=(-1, .5, 1), base_rpy_deg=(0, 0, 30), max_solver_step=1.0)
    mapper.align(Q0, follower)
    assert mapper.desired_orientation(Q0) == pytest.approx(mapper.x1.forward(follower)[:3, :3])
    leader = Q0 + np.deg2rad([3, 4, -2, 0, 0, 0])
    result = mapper.solve(leader)
    assert result.target[:3] == pytest.approx(follower[:3] + np.deg2rad([-3, 2, -2]))


def test_mapping_rejects_unreachable_and_outside_limits():
    mapper = WristMapper('left', max_orientation_error=1e-12, max_solver_step=.0001)
    mapper.align(Q0, Q0)
    moved = Q0.copy()
    moved[3] += .05
    with pytest.raises(ValueError):
        mapper.solve(moved)
    outside = Q0.copy()
    outside[1] = 9
    with pytest.raises(ValueError, match='limits'):
        mapper.solve(outside)


def test_near_zero_wrist_reference_does_not_stall_solver():
    follower = Q0.copy()
    follower[3:] = [1e-14, -1e-14, 1e-14]
    mapper = WristMapper('left')
    mapper.align(Q0, follower)
    leader = Q0.copy()
    leader[3] = .03
    result = mapper.solve(leader)
    assert result.orientation_error_rad < 1e-5
    assert abs(result.target[5]) > .01


def test_limiter_enforces_velocity_acceleration_and_limits_on_reversal():
    lower, upper = np.full(6, -1.), np.full(6, 1.)
    lim = RateLimiter(np.zeros(6), np.full(6, .15), np.full(6, .5), np.column_stack((lower, upper)))
    prev_v = np.zeros(6)
    for i in range(200):
        lim.step(np.full(6, .2 if i < 100 else -.2), .02)
        assert np.max(np.abs(lim.velocity)) <= .15 + 1e-12
        assert np.max(np.abs(lim.velocity - prev_v)) <= .01 + 1e-12
        assert np.all(lim.position <= upper) and np.all(lim.position >= lower)
        prev_v = lim.velocity.copy()
    with pytest.raises(ValueError):
        lim.step(np.full(6, 2), .02)
    with pytest.raises(ValueError):
        lim.step(np.zeros(6), .2)


class FakeRobot:
    simulated = False
    def __init__(self):
        self.q = Q0.copy()
        self.commands = []
        self.activation_started = threading.Event()
        self.activation_continue = threading.Event()
        self.activation_continue.set()
        self.closed = False
        self.fail_read = False
        self.fail_send = False
        self.fail_close = False
        self.stamp_mode = 'advance'
        self.send_started = threading.Event()
        self.send_continue = threading.Event()
        self.send_continue.set()
    def connect(self): pass
    def read_joints(self, side):
        if self.fail_read:
            raise TimeoutError('read timeout')
        stamp = time.time_ns() if self.stamp_mode == 'advance' else (None if self.stamp_mode == 'missing' else 12345)
        return JointFeedback(self.q.copy(), stamp)
    def activate(self, should_continue=lambda: True):
        self.activation_started.set()
        self.activation_continue.wait(2)
    def send_joints(self, side, q):
        self.send_started.set()
        self.send_continue.wait(2)
        if self.fail_send:
            raise TimeoutError('send response lost')
        self.q = np.asarray(q).copy()
        self.commands.append(self.q.copy())
    def close(self):
        if self.fail_close:
            raise RuntimeError('close failed')
        self.closed = True


class FakeReader:
    def __init__(self, interface, callback, error, max_age_s):
        self.callback, self.error = callback, error
    def start(self): pass
    def close(self): pass
    def emit(self, q=Q0, age=0, sequence=1):
        self.callback(LeaderSample(tuple(q), sequence, time.monotonic()-age, ()))


def make_runtime(*, verified=True, timeout=.4, log_directory='logs'):
    config = Config(leader_can_interface='can_test', live_motion_verified=verified,
                    input_timeout_s=timeout, feedback_timeout_s=.3, log_directory=str(log_directory))
    fake = FakeRobot()
    runtime = Runtime(config, backend=fake, reader_factory=FakeReader)
    runtime.connect()
    wait_for(lambda: runtime.snapshot()['feedback'] is not None and runtime.reader is not None)
    runtime.reader.emit()
    return runtime, fake


def shutdown(runtime):
    runtime.close()
    assert runtime.closed_event.wait(3)


def test_preview_is_read_only_and_unverified_live_follow_is_rejected():
    runtime, fake = make_runtime(verified=False)
    try:
        runtime.align()
        wait_for(lambda: runtime.snapshot()['preview'] is not None)
        assert not fake.commands and not fake.activation_started.is_set()
        with pytest.raises(RuntimeError, match='验证'):
            runtime.follow()
        assert not fake.commands and not fake.activation_started.is_set()
    finally:
        shutdown(runtime)


def test_stale_leader_faults_and_never_resumes_or_sends_old_commands():
    runtime, fake = make_runtime(timeout=.15)
    try:
        runtime.align()
        wait_for(lambda: runtime.snapshot()['preview'] is not None)
        runtime.follow()
        wait_for(lambda: len(fake.commands) >= 1)
        wait_for(lambda: runtime.snapshot()['state'] == '故障')
        count = len(fake.commands)
        runtime.reader.emit(sequence=2)
        time.sleep(.08)
        assert len(fake.commands) == count
        assert runtime.snapshot()['state'] == '故障'
    finally:
        shutdown(runtime)


def test_pause_while_activation_in_flight_does_not_send_joint_command():
    runtime, fake = make_runtime(timeout=1)
    fake.activation_continue.clear()
    try:
        runtime.align()
        wait_for(lambda: runtime.snapshot()['preview'] is not None)
        runtime.follow()
        assert fake.activation_started.wait(1)
        runtime.pause()
        fake.activation_continue.set()
        wait_for(lambda: runtime.snapshot()['state'] == '暂停')
        assert runtime.snapshot()['state'] == '暂停'
        assert not fake.commands
    finally:
        fake.activation_continue.set()
        shutdown(runtime)


def test_feedback_timeout_faults_and_revokes_following():
    runtime, fake = make_runtime(timeout=1)
    try:
        runtime.align()
        wait_for(lambda: runtime.snapshot()['preview'] is not None)
        runtime.follow()
        wait_for(lambda: len(fake.commands) > 0)
        fake.fail_read = True
        wait_for(lambda: runtime.snapshot()['state'] == '故障')
        count = len(fake.commands)
        time.sleep(.06)
        assert len(fake.commands) == count
    finally:
        shutdown(runtime)


def test_missing_feedback_source_stamp_rejects_follow():
    runtime, fake = make_runtime(timeout=1)
    try:
        fake.stamp_mode = 'missing'
        wait_for(lambda: runtime.snapshot()['feedback'].source_timestamp_ns is None)
        runtime.align()
        wait_for(lambda: runtime.snapshot()['preview'] is not None)
        with pytest.raises(RuntimeError, match='时间戳'):
            runtime.follow()
        assert not fake.activation_started.is_set() and not fake.commands
    finally:
        shutdown(runtime)


def test_frozen_feedback_source_stamp_faults_during_follow():
    runtime, fake = make_runtime(timeout=1)
    try:
        runtime.align()
        wait_for(lambda: runtime.snapshot()['preview'] is not None and
                 runtime.snapshot()['feedback'].source_advanced_at is not None)
        runtime.follow()
        wait_for(lambda: len(fake.commands) > 0)
        fake.stamp_mode = 'frozen'
        wait_for(lambda: runtime.snapshot()['state'] == '故障')
        assert '时间戳' in runtime.snapshot()['reason']
        count = len(fake.commands)
        time.sleep(.06)
        assert len(fake.commands) == count
    finally:
        shutdown(runtime)


def test_pause_waits_for_in_flight_command_before_reporting_paused():
    runtime, fake = make_runtime(timeout=1)
    fake.send_continue.clear()
    try:
        runtime.align()
        wait_for(lambda: runtime.snapshot()['preview'] is not None)
        runtime.follow()
        assert fake.send_started.wait(1)
        runtime.pause()
        assert runtime.snapshot()['state'] == '暂停中'
        fake.send_continue.set()
        wait_for(lambda: runtime.snapshot()['state'] == '暂停')
        count = len(fake.commands)
        time.sleep(.06)
        assert len(fake.commands) == count
    finally:
        fake.send_continue.set()
        shutdown(runtime)


def test_invalid_leader_input_faults_preview_without_sending():
    runtime, fake = make_runtime(timeout=1)
    try:
        runtime.align()
        wait_for(lambda: runtime.snapshot()['preview'] is not None)
        bad = Q0.copy()
        bad[1] = 9
        runtime.reader.emit(q=bad, sequence=2)
        wait_for(lambda: runtime.snapshot()['state'] == '故障')
        assert not fake.commands
    finally:
        shutdown(runtime)


def test_failed_send_faults_and_log_retains_uncertain_attempt(tmp_path):
    runtime, fake = make_runtime(timeout=1, log_directory=tmp_path)
    fake.fail_send = True
    try:
        runtime.align()
        wait_for(lambda: runtime.snapshot()['preview'] is not None and
                 runtime.snapshot()['feedback'].source_advanced_at is not None)
        runtime.follow()
        wait_for(lambda: runtime.snapshot()['state'] == '故障')
        assert '状态可能未知' in runtime.snapshot()['reason']
        path = runtime.snapshot()['log_path']
    finally:
        shutdown(runtime)
    events = [json.loads(line) for line in open(path, encoding='utf-8')]
    assert any(item['event'] == 'command_attempt' for item in events)
    assert not any(item['event'] == 'command_accepted' for item in events)
    assert any(item['event'] == 'fault' for item in events)


def test_config_rejects_nonfinite_and_invalid_interlocks():
    with pytest.raises(ValueError):
        Config(max_speed_rad_s=(1, 1, float('nan'), 1, 1, 1))
    with pytest.raises(ValueError):
        Config(live_motion_verified='true')
    with pytest.raises(ValueError):
        Config(leader_can_interface='can0;bad')
    with pytest.raises(ValueError, match='模拟主臂'):
        Runtime(Config(live_motion_verified=True), demo=True, backend=FakeRobot())


def test_close_failure_is_visible_and_can_be_retried():
    runtime, fake = make_runtime(timeout=1)
    fake.fail_close = True
    runtime.close()
    wait_for(lambda: runtime.snapshot()['state'] == '关闭失败')
    assert not runtime.closed_event.is_set()
    fake.fail_close = False
    runtime.close()
    assert runtime.closed_event.wait(3)
    assert fake.closed


def test_simulation_profile_cannot_connect_real_backend():
    class RealBackend:
        simulated = False
    with pytest.raises(ValueError, match='仅用于仿真'):
        Runtime(Config(simulation_only=True), backend=RealBackend())


def test_smooth_follower_tracks_reversals_with_bounded_velocity_acceleration():
    limits = np.tile([-2., 2.], (6, 1))
    fast = RateLimiter(np.zeros(6), [1.2]*6, [4.]*6, limits, response_time=.08)
    slow = RateLimiter(np.zeros(6), [.15]*6, [.5]*6, limits)
    fast_errors, slow_errors = [], []
    old_velocity = np.zeros(6)
    for i in range(1600):
        desired = np.full(6, .3 * np.sin(i * .01 * 1.5)) if i < 1200 else np.zeros(6)
        q = fast.step(desired, .01)
        assert np.max(np.abs(fast.velocity)) <= 1.2 + 1e-10
        assert np.max(np.abs(fast.velocity-old_velocity)) <= .04 + 1e-10
        old_velocity = fast.velocity.copy()
        slow_q = slow.step(desired, .01)
        if 200 < i < 1200:
            fast_errors.append(np.max(np.abs(q-desired)))
            slow_errors.append(np.max(np.abs(slow_q-desired)))
    assert np.mean(fast_errors) < np.mean(slow_errors) * .4
    assert np.max(np.abs(q)) < 1e-5


def test_simulation_accepts_measured_piper_beyond_urdf_but_bounds_x1():
    m = WristMapper('right', max_solver_step=float('inf'), best_effort=True)
    ref = np.array([-.0086917397,0,0,.325172293,-.069149945,-.110741141])
    m.align(ref, np.zeros(6))
    observed = np.array([.013770648,.371737677,-.864129966,-.294437045,.987681824,2.104378386])
    for q in (observed, np.array([0,-.05,-3.1,0,0,2.5]), ref):
        result = m.solve(q)
        assert np.all(result.target >= m.x1.limits[:,0]-1e-9)
        assert np.all(result.target <= m.x1.limits[:,1]+1e-9)
        assert np.isfinite(result.orientation_error_rad)
    strict = WristMapper('right')
    strict.align(ref,np.zeros(6))
    with pytest.raises(ValueError, match='outside'):
        strict.solve(observed)
    with pytest.raises(ValueError):
        m.solve([0,0,0,0,0,float('nan')])


def test_piper_gripper_units_and_closed_encoder_offset():
    from teleop.can_reader import decode_gripper
    assert decode_gripper(struct.pack('>iHBB',60000,1000,1,0)) == pytest.approx(.06)
    assert decode_gripper(struct.pack('>iHBB',-100,1000,1,0)) == 0.
    with pytest.raises(ValueError):
        decode_gripper(struct.pack('>iHBB',60000,1000,1,1))


@pytest.mark.parametrize('raw_target,expected',[(-2147483648,0.),(-5000,0.),(35000,.5),
                                              (102300,1.),(2147483647,1.)])
def test_protocol_target_saturation_keeps_actual_runtime_output_bounded(raw_target,expected):
    from types import SimpleNamespace
    from teleop.can_reader import decode_gripper
    sent=[]
    backend=SimpleNamespace(simulated=True,send_gripper_ratio=lambda ratio:sent.append(ratio) or True)
    runtime=Runtime(Config(leader_gripper_full_open_m=.07),demo=True,backend=backend)
    now=time.monotonic()
    runtime.state='跟随'
    runtime.leader=SimpleNamespace(received_at=now)
    runtime.gripper=(decode_gripper(struct.pack('>iHBB',raw_target,1000,1,0)),now)
    runtime._ticks=lambda period:iter([now])
    runtime._fresh_locked=lambda *args,**kwargs:None
    runtime._command_gripper()
    assert sent==pytest.approx([expected])
    assert all(0<=ratio<=1 for ratio in sent)


def test_gripper_read_timeout_does_not_stop_arm_feedback(tmp_path):
    from teleop.robot import DemoRobot
    class Backend(DemoRobot):
        broken = True
        def read_gripper(self):
            if self.broken:
                time.sleep(.15)
                raise TimeoutError('gripper RPC timeout')
            return .5
    b=Backend();r=Runtime(Config(log_directory=str(tmp_path)),demo=True,backend=b)
    r.connect()
    try:
        wait_for(lambda:bool(r.snapshot()['gripper_feedback_error']))
        before=r.snapshot()['feedback'].received_at
        time.sleep(.2)
        assert r.snapshot()['state']=='只读'
        assert r.snapshot()['feedback'].received_at>before+.1
        assert r.snapshot()['gripper_feedback'] is None
        b.broken=False
        wait_for(lambda:r.snapshot()['gripper_feedback']==.5)
        assert not r.snapshot()['gripper_feedback_error']
    finally:
        r.close();assert r.closed_event.wait(3)


def test_tracking_error_transient_persistent_and_large_errors():
    from teleop.runtime import TrackingErrorMonitor
    m=TrackingErrorMonitor(.12,.3)
    m.check(.132,10.)
    m.check(.14,10.2)
    m.check(.05,10.25)
    m.check(.14,11.)
    with pytest.raises(RuntimeError):m.check(.14,11.31)
    m=TrackingErrorMonitor(.12,.3)
    with pytest.raises(RuntimeError):m.check(.51,0.)
    with pytest.raises(RuntimeError):TrackingErrorMonitor(.12,0).check(.13,0.)


def test_atomic_alignment_starts_without_waiting_for_gui_preview(tmp_path):
    from teleop.robot import DemoRobot
    r=Runtime(Config(log_directory=str(tmp_path)),demo=True,backend=DemoRobot())
    r.connect()
    try:
        wait_for(lambda:r.snapshot()['leader'] is not None and r.snapshot()['feedback'] is not None and r.snapshot()['feedback'].source_advanced_at is not None)
        r.align_and_follow()
        wait_for(lambda:r.snapshot()['state']=='跟随')
        wait_for(lambda:r.backend.commands>0)
    finally:
        r.close();assert r.closed_event.wait(3)


def test_resync_uses_actual_pose_and_replaces_inflight_mapping(tmp_path):
    from teleop.runtime import Feedback, Preview
    from teleop.robot import DemoRobot
    r=Runtime(Config(auto_resync=True,log_directory=str(tmp_path)),backend=DemoRobot())
    now=time.monotonic();actual=np.deg2rad([10,30,-40,5,10,-5])
    r.leader=LeaderSample(tuple(Q0),1,now,())
    r.feedback=Feedback(actual,now,0.,1,now)
    r.state='只读';r.align()
    old=r.mapper;generation=r.generation
    with r.lock:q=r._resync_locked('test jump')
    assert q==pytest.approx(actual)
    assert r.mapper is not old and r.generation>generation
    assert r.mapper.solve(Q0).target==pytest.approx(actual,abs=1e-6)
