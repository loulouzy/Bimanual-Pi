"""Fixed mapping and startup behavior, with passive/fake input and fake output."""
import json
import struct
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from teleop.can_reader import JointAssembler, LeaderSample, PassiveCANReader, SO_TIMESTAMPNS
from teleop.config import Config
from teleop.gui import App, TRAJECTORY_MODES
from teleop.robot import JointFeedback
from teleop.runtime import RateLimiter, Runtime


def wait_for(predicate, timeout=5):
    until = time.monotonic()+timeout
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(.003)
    raise AssertionError('timeout')


class Reader:
    def __init__(self, interface, callback, on_error, max_age_s):
        self.callback = callback
    def start(self): pass
    def close(self): pass
    def emit(self, q=(.3, .8, -1., 0., 0., 0.), age=0., sequence=1):
        self.callback(LeaderSample(tuple(q), sequence, time.monotonic()-age, ()))


class Backend:
    simulated = False
    def __init__(self):
        self.q = np.array([0., .6, -.9, 0., 0., 0.])
        self.commands = []
        self.activations = 0
    def connect(self): pass
    def close(self): pass
    def read_joints(self, side): return JointFeedback(self.q.copy(), time.time_ns())
    def activate(self, should_continue=lambda:True):
        assert should_continue()
        self.activations += 1
    def send_joints(self, side, q):
        self.q = q.copy()
        self.commands.append(q.copy())


def connected(tmp_path, mode='legacy', input_timeout=5.):
    if mode == 'ruckig':
        pytest.importorskip('ruckig')
    cfg = Config(leader_can_interface='fake', trajectory_mode=mode, mapping_mode='absolute',
                 direct_joint_targets=True, continuous_follow=True, live_motion_verified=True,
                 max_speed_rad_s=(.4,)*6, max_accel_rad_s2=(1.2,)*6,
                 auto_resync=True, continuous_resync=True, rate_hz=100,
                 input_timeout_s=input_timeout, log_directory=str(tmp_path))
    b = Backend()
    r = Runtime(cfg, backend=b, reader_factory=Reader)
    r.connect()
    wait_for(lambda:r.reader is not None and r.feedback is not None and r.feedback.source_advanced_at is not None)
    return r, b


def close(r):
    r.close()
    assert r.closed_event.wait(3)


def test_identical_stationary_can_payloads_are_new_samples_only_on_new_frames():
    a = JointAssembler()
    for cycle in range(300):
        for i in range(3):
            stamp = 1_000_000_000+cycle*5_000_000+i*100_000
            sample = a.feed(0x155+i, struct.pack('>ii', 0, 10000), stamp, stamp, stamp/1e9)
        assert sample.sequence == cycle+1
        assert sample.received_at == pytest.approx(1+cycle*.005)
    # No timer, cache publication, or payload comparison manufactures frames.
    assert a.sequence == 300 and not a.pending


def test_reader_diagnostics_distinguish_partial_frames_and_preserve_age(monkeypatch):
    import teleop.can_reader as module
    packets = [(0x155, struct.pack('>ii', 0, 1000))]
    class Socket:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def setsockopt(self, *args): pass
        def bind(self, *args): pass
        def settimeout(self, *args): pass
        def recvmsg(self, *args):
            if not packets:
                raise OSError('end of diagnostic test')
            canid, data = packets.pop(0)
            sec, ns = divmod(time.time_ns(), 1_000_000_000)
            return (struct.pack('=IB3x8s', canid, 8, data),
                    [(module.socket.SOL_SOCKET, SO_TIMESTAMPNS, struct.pack('@ll', sec, ns))], 0, None)
    monkeypatch.setattr(module.socket, 'socket', lambda *args: Socket())
    samples = []
    reader = PassiveCANReader('fake', samples.append, lambda error:None)
    reader._run()
    first = reader.diagnostics()
    later = reader.diagnostics(time.monotonic()+1.)
    assert first['joint_frame_counts'] == {'0x155':1, '0x156':0, '0x157':0}
    assert first['complete_samples'] == 0 and samples == []
    assert later['joint_frame_age_s']['0x155'] >= 1.
    assert later['joint_frame_age_s']['0x156'] is None


@pytest.mark.parametrize('mode', ['legacy', 'ruckig'])
def test_explicit_start_waits_for_fresh_input_without_activating_or_using_cache(tmp_path, mode):
    r, b = connected(tmp_path, mode)
    try:
        r.follow()
        assert r.snapshot()['follow_waiting'] and b.activations == 0 and b.commands == []
        r.reader.emit(age=10.)
        time.sleep(.04)
        assert r.follow_waiting and b.activations == 0 and b.commands == []
        assert '过期' in r.snapshot()['leader_input_status']
        r.reader.emit(sequence=2)
        wait_for(lambda:len(b.commands)>2)
        assert not r.follow_waiting and b.activations == 1
        assert r.mapper.reference[0] == pytest.approx(np.zeros(6))
        assert r.mapper.reference[1] == pytest.approx(np.zeros(6))
    finally:
        close(r)


@pytest.mark.parametrize('action', ['pause', 'close'])
def test_waiting_start_can_be_cancelled_and_never_starts_later(tmp_path, action):
    r, b = connected(tmp_path)
    try:
        r.follow()
        getattr(r, action)()
        if action == 'pause':
            wait_for(lambda:r.state == '暂停')
            r.reader.emit()
            time.sleep(.05)
        else:
            assert r.closed_event.wait(3)
        assert not r.follow_waiting and b.activations == 0 and b.commands == []
    finally:
        close(r)


def test_legacy_fixed_mapping_acquires_smoothly_and_restarts_without_changing_zero(tmp_path):
    r, b = connected(tmp_path)
    try:
        start = b.q.copy()
        r.reader.emit()
        r.follow()
        wait_for(lambda:len(b.commands)>4)
        assert r.acquiring and np.max(np.abs(b.commands[0]-start)) < .001
        assert r.preview.target[:3] == pytest.approx([.3, .8, -1.])
        wait_for(lambda:not r.acquiring)
        assert b.q[:3] == pytest.approx([.3, .8, -1.], abs=1e-6)
        assert r.joint_planner is None  # Legacy hands off to direct follow.
        r.pause(); wait_for(lambda:r.state == '暂停')
        b.q[0] = -.1
        wait_for(lambda:abs(r.feedback.joints[0]+.1)<1e-9)
        count = len(b.commands)
        r.reader.emit(sequence=2)
        r.follow()
        wait_for(lambda:len(b.commands)>count+2)
        assert r.acquiring and abs(b.commands[count][0]+.1)<.001
        assert r.preview.target[:3] == pytest.approx([.3, .8, -1.])
        assert r.mapper.reference[1] == pytest.approx(np.zeros(6))
    finally:
        close(r)
    events = [json.loads(line) for line in r.event_log.path.read_text().splitlines()]
    steps = [e for e in events if e['event']=='command_attempt' and e['trajectory_velocity'] is not None]
    assert len(steps)>50
    assert max(np.max(np.abs(e['trajectory_velocity'])) for e in steps) <= .4+1e-9
    assert max(np.max(np.abs(e['trajectory_acceleration'])) for e in steps) <= 1.2+1e-9
    assert not any(e['event']=='automatic_resync' for e in events)


def test_legacy_gap_and_large_target_resume_with_bounded_steps(tmp_path):
    r, b = connected(tmp_path, input_timeout=.15)
    try:
        r.reader.emit(q=b.q)
        r.follow()
        wait_for(lambda:len(b.commands)>2 and not r.acquiring)
        r.reader.emit(q=(.6,.8,-1.,0.,0.,0.), sequence=2)
        wait_for(lambda:r.acquiring and b.q[0]>.0001)
        time.sleep(.2)
        count = len(b.commands)
        previous = r.last_command.copy()
        time.sleep(.04)
        assert len(b.commands)==count and r.joint_planner is None
        r.reader.emit(q=(.8,.8,-1.,0.,0.,0.), sequence=3)
        wait_for(lambda:len(b.commands)>count+2)
        assert np.max(np.abs(b.commands[count]-previous)) <= .4*.01+1e-9
        assert r.mapper.reference[0] == pytest.approx(np.zeros(6))
        assert r.preview.target[0] == pytest.approx(.8)
    finally:
        close(r)


def test_startup_limiter_state_is_only_committed_on_ack():
    p = RateLimiter(np.zeros(6), [.4]*6, [1.2]*6, np.tile([-2.,2.], (6,1)), response_time=.08)
    step = p.propose(np.ones(6), .01)
    assert np.array_equal(p.position, np.zeros(6))
    assert np.array_equal(p.velocity, np.zeros(6))
    assert np.array_equal(p.propose(np.ones(6), .01).position, step.position)
    p.commit(step)
    assert np.array_equal(p.position, step.position)


@pytest.mark.parametrize('mode', ['legacy', 'ruckig'])
def test_comparison_gui_hides_alignment_in_both_fixed_modes(mode):
    class Widget:
        def __init__(self): self.visible = True; self.options = {}
        def pack_forget(self): self.visible = False
        def configure(self, **kw): self.options.update(kw)
    text = {}
    app = object.__new__(App)
    app.live_compare, app.config = True, Config()
    app.trajectory_mode = SimpleNamespace(get=lambda: next(k for k,v in TRAJECTORY_MODES.items() if v==mode))
    app.align_btn, app.follow_btn = Widget(), Widget()
    app.trajectory_detail = SimpleNamespace(set=lambda value:text.update(detail=value))
    app.update_trajectory_detail()
    assert not app.align_btn.visible and app.follow_btn.options['text']=='开始主从跟随'
    assert '固定零位映射' in text['detail']
