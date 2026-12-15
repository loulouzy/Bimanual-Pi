import numpy as np
import pytest

from x1_inference.chunk_trajectory import TrackingReference, condition_chunk, fuse_rows
from x1_inference.core import PredictionRejected, defaults
from x1_inference.rtc import Chunk, configured_method
from x1_inference.tracking_planner import TrackingJointPlanner
from test_inference import recorded_motion, policy_server  # noqa: F401
from test_rtc_pipeline import rtc_controller, run_for, events_of  # noqa: F401


def test_spikes_steps_and_grippers():
    rng = np.random.default_rng(2)
    raw = rng.normal(0, .002, (50, 14))
    raw[:, 6::7] = rng.random((50, 2))
    raw[6, 5] += .42
    raw[18:, 8] += .2
    rows, report = condition_chunk(raw, 14, None)
    assert len(rows) == 18 and report['repaired_values'] == 1
    assert report['max_fit_delta_rad'] <= .025 + 1e-12
    assert abs(rows[6, 5]) < .01 and raw[6, 5] > .4
    np.testing.assert_array_equal(rows[:, 6::7], raw[:18, 6::7])
    raw[-1, 6] = np.nan
    with pytest.raises(PredictionRejected):
        condition_chunk(raw, 14, None)


def test_left_wrist_threshold_and_short_chunks():
    raw = np.zeros((10, 7))
    raw[5:, 5] = .08
    assert len(condition_chunk(raw, 7, 'right')[0]) == 5
    assert len(condition_chunk(raw, 7, 'left')[0]) == 10
    assert len(condition_chunk(raw[:1], 7, 'right')[0]) == 1


@pytest.mark.parametrize('overlap', [0, 1, 5, 12])
def test_time_aligned_fusion_with_short_or_exhausted_tail(overlap):
    old = np.tile(np.arange(20)[:, None] * .002, (1, 7))
    new = old[:12].copy() + .1
    chunk = Chunk(1, old, 0, 100, 100, 0, 8 + overlap)
    frozen = min(overlap, 2)
    fused = fuse_rows(chunk, 108, new, frozen)
    np.testing.assert_allclose(fused[:frozen], old[8:8 + frozen])
    np.testing.assert_allclose(fused[-1], new[-1])
    assert abs(fused[0, 0] - old[7, 0]) < .004
    assert np.all(fused[frozen:, 6] == new[frozen:, 6])


def test_reference_and_certified_moving_endpoint():
    rows = np.zeros((20, 7))
    rows[:, 0] = np.arange(20) * .001
    ref = TrackingReference(rows, 30)
    p, v, a = ref.sample(4, .2, 50)
    assert (p[0], v[0], a[0]) == pytest.approx((.0048, .03, 0))
    assert not ref.sample(19, 0, 50)[1].any()
    planner = TrackingJointPlanner(np.zeros(6), [1.5]*6, [7.5]*6, [75.]*6, [[-1, 1]]*6)
    # Known feasible constant-speed trajectory and unchanged state until ACK.
    planner.velocity[0] = .03
    step = planner.propose_tracking(rows[1, :6], 1/30, v, np.zeros(6))
    assert step.velocity[0] == pytest.approx(.03) and step.position[0] == pytest.approx(.001)
    assert step._continuation is None and planner.position[0] == 0.
    planner.commit(step)
    assert planner.position[0] == step.position[0]


@pytest.mark.parametrize('with_rtc', [False, True])
def test_h50_pipeline_progress_and_recovery(rtc_controller, recorded_motion, with_rtc):
    controller, (_, received, script) = rtc_controller
    controller.settings.update({k: defaults()[k] for k in ('condition_chunks','blend_chunks','pipeline_sync','track_velocity')})
    controller.metadata['action_horizon'] = 50
    controller.metadata['rtc'] = dict(controller.metadata['rtc'], action_horizon=50)
    controller.settings['rtc_method'] = 'auto'
    assert configured_method(controller.settings, controller.metadata['rtc']) == 'inpaint'
    script[0] = .09
    script.append(lambda obs, idx: dict(actions=np.tile(obs['state'], (50, 1))))
    if with_rtc:
        recorded_motion.responses[:] = [dict(rejected=True, reason='synthetic rejection')]
    controller.start('Pour.', ('right',), live=True, rtc=with_rtc)
    run_for(controller, 3.9 if with_rtc else 2.2)
    assert not controller.error
    events = events_of(controller)
    sends = [e for e in events if e['kind'] == 'action_request']
    assert all(len(e['tracking']['right']['velocity']) == 6 for e in sends)
    assert any(e['first_row'] >= 2 for e in events if e['kind'] == 'rtc_switch' and not e['cold_start'])
    if with_rtc:
        modes = [e['execution_mode'] for e in events if e['kind'] == 'execution_mode_change']
        assert modes == ['rtc', 'async', 'rtc']
        ordinary = [i for i, obs in enumerate(received) if 'rtc' not in obs]
        assert len(ordinary) == 3
        assert 'prev_request_id' not in received[ordinary[-1] + 1]['rtc']
        assert any('prev_request_id' in o.get('rtc', {}) for o in received[ordinary[-1] + 2:])
    else:
        assert all('rtc' not in obs for obs in received)
        assert len(received) >= 3
        assert np.max(np.diff([e['time_ns'] for e in sends])) < 100_000_000
        assert recorded_motion.waits == 1


def test_grasp_pipeline_discards_inflight_old_prompt(rtc_controller, recorded_motion):
    controller, (_, received, script) = rtc_controller
    controller.settings.update({k: defaults()[k] for k in ('condition_chunks','blend_chunks','pipeline_sync','track_velocity')})
    controller.metadata['action_horizon'] = 50
    controller.metadata['rtc'] = dict(controller.metadata['rtc'], action_horizon=50)
    script[0] = .07
    def reply(obs, index):
        if index == 3:
            controller.harness.override('pour_soda_water', 'test stage change')
        return dict(actions=np.tile(obs['state'], (50, 1)))
    script.append(reply)
    controller.start('Pour.', ('right',), live=True, rtc=True, harness=True, harness_stage='grasp_soda_and_cup')
    run_for(controller, 1.6)
    assert not controller.error
    events = events_of(controller)
    assert all('rtc' not in o for o in received[:3]) and 'rtc' in received[3]
    assert 'prev_request_id' not in received[3]['rtc']
    assert any(e['kind'] == 'rtc_drop' and e['request_id'] == 3 for e in events)
    assert not any(e['kind'] == 'action_request' and e['request_id'] == 3 for e in events)


def test_worker_passes_derivatives_and_marks_ack(monkeypatch):
    from test_inference import sdk_wait_harness
    module, requests, stopped, lease, calls, joints, Robot, action, wait = sdk_wait_harness(monkeypatch)
    first = requests.get_nowait()
    first['settings']['inference_trajectory'] = 'ruckig'
    requests.put(first)
    ack = []
    def emit(event):
        if event.get('connected') or event.get('discarded'):
            # Constant jerk from rest reaches these three values at one tick.
            dt = 1 / 30
            item = action(6 * dt**3 / 6)
            item['tracking'] = dict(left=dict(velocity=[3 * dt**2]+[0]*5, acceleration=[6 * dt]+[0]*5))
            requests.put(item)
        if event.get('event') == 'joint_ack':
            ack.append(event)
        if event.get('applied'):
            stopped.set()
    module.serve(requests, stopped, emit, lease)
    assert len(ack) == 1 and ack[0]['moving_endpoint']
    assert ack[0]['planned_velocity_rad_s'][0] == pytest.approx(3 / 30**2)


def test_moving_endpoint_near_joint_boundary_stays_certified():
    planner = TrackingJointPlanner([.98]+[0]*5, [1.5]*6, [7.5]*6, [75.]*6, [[-1, 1]]*6)
    for _ in range(30):
        step = planner.propose_tracking([1.]+[0]*5, 1/30, [.5]+[0]*5, [0]*6)
        assert step.position[0] <= 1 + 1e-9
        assert abs(step.acceleration[0] - planner.acceleration[0]) <= 75 / 30 + 1e-8
        planner.commit(step)
    assert abs(planner.velocity[0]) < 1e-8


def test_condition_chunk_scales_correction_per_joint():
    from scipy.interpolate import make_lsq_spline
    x = np.arange(50, dtype=float)
    raw = np.zeros((50, 7))
    raw[:, 5] = .048 * np.cos(x * np.pi)
    raw[:, 6] = x / 49
    out, _ = condition_chunk(raw, 7, 'left')
    knots = np.r_[np.zeros(4), np.arange(6, 46, 6), np.full(4, 49)]
    weights = np.ones(50)
    weights[0] = 100
    delta = make_lsq_spline(x, raw[:, 5], knots, w=weights)(x) - raw[:, 5]
    assert np.max(np.abs(delta)) > .025
    np.testing.assert_allclose(out[:, 5] - raw[:, 5], delta * .025 / np.max(np.abs(delta)))
    np.testing.assert_array_equal(out[:, 6], raw[:, 6])


def test_absolute_hf_and_measured_lag():
    from x1_inference.rollout_acceptance import hf_rms, physical_metrics
    fps = 30
    t = np.arange(300) / fps
    q = np.tile((.02 * np.sin(2*np.pi*5*t))[:, None], (1, 6))
    labels = [('rtc','grasp')]*150 + [('async','grasp')]*150
    q[150:] *= .25
    bands = hf_rms(t, q, labels, fps)
    expected = .02 * np.sin(2*np.pi*5/fps) * fps / np.sqrt(2)
    assert bands['rtc']['rms_rad_s'][0] == pytest.approx(expected, rel=.01)
    assert bands['async']['rms_rad_s'][0] == pytest.approx(expected/4, rel=.01)
    mt = np.arange(2500)/250
    trajectory = lambda x: np.tile(np.sin(2*np.pi*.8*x)[:,None], (1,6))
    physical = physical_metrics(t, trajectory(t), labels, (mt, trajectory(mt-.09)), fps)
    assert physical['best_tracking_lag_ms'] == 90 and physical['gaps_over_100ms'] == 0


def test_field_conditioning_preserves_frozen_boundary_and_detects_free_jump():
    raw = np.zeros((50, 14))
    raw[6:, 2] = .23
    raw[17:, 2] += .25
    raw[:, 6] = np.linspace(0, 1, 50)
    rows, report = condition_chunk(raw, 14, None, free_start=6)
    assert report['valid_prefix'] == 17
    np.testing.assert_array_equal(rows[:6], raw[:6])
    np.testing.assert_array_equal(rows[:, 6], raw[:17, 6])
