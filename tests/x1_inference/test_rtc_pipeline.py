import json
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import threading
import time

import numpy as np
import pytest

from test_inference import METADATA, policy_server, populate, ready_controller, recorded_motion  # noqa: F401
from x1_inference.replay_rtc_recovery import RtcRecovery
from x1_inference.rtc import Chunk, DelayEstimator, RtcPipeline, handover_jump

FPS, H = 30, 10


# ------------------------------------------------------------------ scheduling logic (no I/O)
def simulate(delay, *, horizon=H, min_execute=5, margin=0, ticks=900):
    """Drive the pipeline the way the controller does; a response takes ``delay`` ticks."""
    pipe = RtcPipeline(horizon, FPS, min_execute=min_execute, margin=margin)
    inflight, number, warm = None, 0, None
    for tick in range(ticks):
        if inflight and inflight['arrive'] <= tick:
            first = tick - inflight['obs_tick']
            pipe.estimator.add(delay / FPS)
            inflight = None
            if first < horizon:
                pipe.install(Chunk(number, np.zeros((horizon, 14)), 0, tick - first, tick, first,
                                   first + pipe.validated_rows(first)))
        if pipe.due(tick, inflight is not None):
            number += 1
            pipe.build_request('s', number, tick)
            pipe.mark_launched(tick)
            inflight = dict(obs_tick=tick, arrive=tick + delay)
        pipe.note_row(tick)
        if tick == 60:
            warm = dict(pipe.stats)
    steady = ticks - 61
    return pipe, (pipe.stats['rows'] - warm['rows']) / steady, pipe.stats['underrun_ticks'] - warm['underrun_ticks']


@pytest.mark.parametrize('delay', [1, 3, 4, 5])
def test_pipeline_never_starves_when_delay_fits_the_window(delay):
    pipe, duty, underrun_ticks = simulate(delay)
    assert duty == 1.0 and underrun_ticks == 0, (duty, underrun_ticks)
    assert pipe.window()[0]


@pytest.mark.parametrize('delay,duty', [(6, 4 / 6), (7, 3 / 7), (8, 2 / 8), (9, 1 / 9)])
def test_pipeline_duty_matches_h_minus_d_over_max_s_d_when_window_is_too_small(delay, duty):
    pipe, measured, underrun_ticks = simulate(delay)
    assert measured == pytest.approx(duty, abs=.02) and underrun_ticks > 0
    ok, message = pipe.window()
    assert not ok and '动作窗' in message or '执行间隔' in message


def test_pipeline_cannot_run_when_delay_reaches_the_horizon():
    pipe, duty, _ = simulate(10)
    assert duty == 0 and pipe.stats['switches'] == 0     # every chunk is already expired on arrival


def test_longer_horizon_restores_full_duty_at_the_measured_delays():
    for delay in (6, 12):                                 # the d seen on the real robot (best / slow case)
        assert simulate(delay, horizon=50)[1] == 1.0, delay


def test_h50_replanning_respects_the_fresh_execution_window():
    pipe = RtcPipeline(50, FPS, min_execute=50, observation_ttl_s=1.5)
    pipe.mark_launched(0)
    pipe.estimator.add(12 / FPS)
    assert pipe.usable_horizon == 43
    assert pipe.execute_steps() == 31
    assert pipe.validated_rows(first_row=12) == 31
    assert pipe.window() == (True, '')
    pipe.install(Chunk(1, np.zeros((50, 14)), 0, 0, 12, 12, 43))
    assert not pipe.due(30, inflight=False)
    assert pipe.due(31, inflight=False)


def test_first_request_has_no_reference_then_references_the_current_chunk():
    pipe = RtcPipeline(H, FPS, min_execute=5, margin=1)
    request, delay, execute = pipe.build_request('abc', 1, 100)
    assert delay is None and execute == 5 and 'prev_request_id' not in request and request['k0'] == 0
    pipe.estimator.add(.12)                               # 4 steps -> d = 4 + margin 1
    pipe.install(Chunk(1, np.zeros((H, 14)), 0, obs_tick=100, arrival_tick=104, first_row=4, valid_rows=10))
    request, delay, execute = pipe.build_request('abc', 2, 105)
    assert (request['prev_request_id'], request['k0'], request['delay'], request['execute']) == (1, 5, 5, 5)
    assert pipe.estimator.base_steps() == 4 and delay == 5 and request['session'] == 'abc' and request['method'] == 'inpaint' and 'beta' not in request
    late, *_ = pipe.build_request('abc', 3, 100 + H)      # reference chunk already fully consumed: no overlap
    assert 'prev_request_id' not in late and late['delay'] == 0
    guided = RtcPipeline(H, FPS, method='guided', beta=8.).build_request('abc', 1, 0)[0]
    assert guided['method'] == 'guided' and guided['beta'] == 8.


def test_immediate_reinference_waits_only_for_the_inflight_request():
    pipe = RtcPipeline(50, FPS, method='guided', immediate=True, blend_steps=12)
    pipe.mark_launched(0)
    pipe.estimator.add(7 / FPS)
    pipe.install(Chunk(1, np.zeros((50, 14)), 0, 0, 5, 5, 20))
    assert not pipe.due(5, inflight=True)
    assert pipe.due(5, inflight=False)
    request, _, _ = pipe.build_request('s', 2, obs_tick=5)
    assert request['blend_steps'] == 12 and request['prev_request_id'] == 1


def test_frozen_delay_is_clamped_to_what_remains_of_the_reference():
    pipe = RtcPipeline(H, FPS, margin=1)
    pipe.estimator.add(.3)                                # 9 steps + 1
    pipe.install(Chunk(1, np.zeros((H, 14)), 0, 0, 10, 9, 10))
    request, delay, _ = pipe.build_request('s', 2, 8)
    assert delay == 10 and request['k0'] == 8 and request['delay'] == 2


def test_guidance_uses_only_the_live_validated_overlap():
    pipe = RtcPipeline(50, FPS, method='guided', blend_steps=21)
    pipe.estimator.add(.4)
    pipe.install(Chunk(1, np.zeros((50, 14)), 0, 0, 11, 11, 28))
    request, _, _ = pipe.build_request('s', 2, 12, launch_tick=13)
    assert request['prev_request_id'] == 1 and request['delay'] == 13
    assert request['blend_steps'] == 16
    exhausted, _, _ = pipe.build_request('s', 3, 26, launch_tick=28)
    assert 'prev_request_id' not in exhausted and exhausted['delay'] == 0


def test_margin_widens_the_frozen_prefix_but_does_not_stretch_the_cycle():
    wide, tight = RtcPipeline(H, FPS, margin=2), RtcPipeline(H, FPS, margin=0)
    for pipe in (wide, tight):
        pipe.estimator.add(.2)                            # 6 steps
    assert wide.execute_steps() == tight.execute_steps() == 6
    assert wide.delay_steps() == 8 and tight.delay_steps() == 6
    assert wide.window() == tight.window() == (False, wide.window()[1]) and '延迟 6' in wide.window()[1]


def test_row_selection_only_returns_validated_rows_in_time_order():
    pipe = RtcPipeline(H, FPS)
    assert pipe.row_for(0) is None
    chunk = Chunk(7, np.arange(H * 14, dtype=float).reshape(H, 14), 0, obs_tick=50, arrival_tick=53, first_row=3, valid_rows=8)
    pipe.install(chunk)
    assert pipe.row_for(52) is None and pipe.row_for(58) is None          # before arrival index / past validated rows
    assert [pipe.row_for(t)[1] for t in range(53, 58)] == [3, 4, 5, 6, 7]
    assert pipe.status(54)['buffer_rows'] == 4


def test_underrun_is_reported_once_per_gap_and_not_before_the_first_chunk():
    pipe = RtcPipeline(H, FPS)
    assert [pipe.note_row(t) for t in range(3)] == [None] * 3 and pipe.stats['underruns'] == 0
    pipe.install(Chunk(1, np.zeros((H, 14)), 0, 0, 3, 3, 5))
    marks = [pipe.note_row(t) for t in range(3, 9)]
    assert marks == [None, None, 'underrun_start', None, None, None]
    pipe.install(Chunk(2, np.zeros((H, 14)), 0, 6, 9, 3, 6))
    assert pipe.note_row(9) == 'underrun_end' and pipe.stats['underruns'] == 1 and pipe.stats['underrun_ticks'] == 4
    pipe.reset()
    assert pipe.row_for(9) is None and pipe.note_row(10) is None            # reset: waiting for a fresh start, not an underrun


def test_delay_estimator_uses_p90_in_whole_steps_plus_margin():
    estimator = DelayEstimator(FPS, margin=1)
    assert estimator.steps() is None
    for age in [.1] * 17 + [.3] * 3:                      # p90 = 0.3 s = exactly 9 steps, +1 margin
        estimator.add(age)
    assert estimator.steps() == 10
    steady = DelayEstimator(FPS, margin=0)
    for _ in range(20):
        steady.add(.1)                                    # 0.1 * 30 = 3.0000000000000004 must not round up to 4
    assert steady.steps() == 3
    mixed = DelayEstimator(FPS, margin=1)
    for age in [.1] * 18 + [.3, .5]:                      # two slow outliers only move the interpolated p90 a little
        mixed.add(age)
    assert mixed.steps() == 5
    mixed.add(-1)
    mixed.add(100)
    assert len(mixed.ages) == 20 and max(mixed.ages) <= .5   # nonsense ages are ignored


def test_handover_jump_checks_only_executed_joints_and_ignores_grippers():
    previous, new = np.zeros(14), np.zeros(14)
    new[6], new[13] = 1., 1.                              # grippers
    new[2], new[9] = .03, .5                              # left J3 and right J3
    assert handover_jump(previous, new, ('left',), 14, None) == pytest.approx(.03)
    assert handover_jump(previous, new, ('left', 'right'), 14, None) == pytest.approx(.5)
    assert handover_jump(previous[:7], new[:7], ('right',), 7, 'right') == pytest.approx(.03)


def test_rtc_recovery_waits_for_bilateral_feedback_after_command_ack():
    plan = RtcRecovery(0., ('left', 'right'), 14, .06, max_step_rad=.08)
    measured = np.zeros(14)
    waypoint = measured.copy()
    waypoint[[5, 12]] = .2
    plan.accept(1, 19, 6, waypoint, 0.)
    assert plan.decision(measured, 0.) == 'send'
    plan.acknowledge({'left': waypoint[:6], 'right': waypoint[7:13]})
    measured[5] = .2
    assert plan.decision(measured, .1) == 'wait'
    measured[12] = .18
    assert plan.decision(measured, .2) == 'resume'


def test_rtc_replans_from_measured_progress_with_a_residual_tracking_offset():
    plan = RtcRecovery(0., ('left', 'right'), 14, .06, max_step_rad=.08)
    row = np.zeros(14)
    measured = row.copy()
    measured[[3, 5, 9]] = [.0464, .2687, .0676]
    plan.accept(1, 15, 5, row, 0.)
    assert plan.decision(measured, 0.) == 'send'
    measured[[3, 5]] = [.0766, .0764]
    plan.acknowledge({'left': row[:6]})
    assert plan.decision(measured, .1) != 'replan'
    plan.acknowledge({'left': row[:6], 'right': row[7:13]})
    assert plan.decision(measured, .2) == 'wait'  # right arm still frozen
    measured[9] = .032
    measured[5] = .081
    assert plan.decision(measured, .3) == 'wait'  # outside one bounded step
    measured[5] = .0764
    plan.acknowledge({'left': [-.09, 0, 0, 0, 0, 0], 'right': row[7:13]})
    assert plan.decision(measured, .35) == 'wait'  # last command too far ahead
    plan.acknowledge({'left': row[:6], 'right': row[7:13]})
    assert plan.decision(measured, .4) == 'replan'


def test_rtc_completed_command_with_tracking_offset_replans_after_measured_motion():
    plan = RtcRecovery(0., ('left', 'right'), 14, .06, max_step_rad=.08)
    row = np.zeros(14)
    measured = row.copy()
    measured[[3, 8, 9]] = [.018, .074, .068]
    plan.accept(1, 44, 5, row, 0.)
    assert plan.decision(measured, 0.) == 'send'
    plan.acknowledge({'left': row[:6], 'right': row[7:13]})
    measured[[3, 8]] = [.0451, .002]
    assert plan.decision(measured, .1) == 'wait'  # right J3 still frozen
    measured[9] = .057
    assert plan.decision(measured, .2) == 'wait'  # moved, still too far from its goal
    measured[9] = .008
    plan.acknowledge({'left': [.01, 0, 0, 0, 0, 0], 'right': row[7:13]})
    assert plan.decision(measured, .3) == 'send'  # limiter has another step to send
    plan.acknowledge({'left': row[:6], 'right': row[7:13]})
    assert plan.decision(measured, .4) == 'replan'


def test_rtc_retargets_once_when_pending_joint_blocks_other_measured_progress():
    plan = RtcRecovery(0., ('left', 'right'), 14, .06, max_step_rad=.08)
    row = np.zeros(14)
    measured = row.copy()
    measured[[3, 5, 10]] = [.0572, .074, .0568]
    plan.accept(1, 53, 0, row, 0.)
    assert plan.decision(measured, 0.) == 'send'
    plan.acknowledge({'left': [0., 0., 0., .0171, 0., .0200],
                      'right': [0., 0., 0., .0100, 0., 0.]})
    measured[[3, 5, 10]] = [.0778, .0302, .0434]
    assert plan.decision(measured, .2) == 'wait'
    assert plan.decision(measured, .5) == 'retarget'

    # A second stuck waypoint cannot get another refresh within this recovery.
    plan.accept(2, 54, 0, row, .6)
    measured[[3, 5, 10]] = [.0572, .074, .0568]
    assert plan.decision(measured, .6) == 'send'
    plan.acknowledge({'left': [0., 0., 0., .0171, 0., .0200],
                      'right': [0., 0., 0., .0100, 0., 0.]})
    measured[[3, 5, 10]] = [.0778, .0302, .0434]
    with pytest.raises(RuntimeError, match='RTC 恢复未见实测进展'):
        plan.decision(measured, 1.1)


# ------------------------------------------------------------------ controller with a fake policy server
RTC_METADATA = dict(supported=True, methods=['inpaint', 'guided'], action_horizon=H, action_dims=14, model_dims=32)


@pytest.fixture
def rtc_controller(tmp_path, monkeypatch, policy_server):
    monkeypatch.setitem(METADATA, 'rtc', RTC_METADATA)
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


def rtc_reply(obs, index, *, shift=None):
    actions = np.tile(obs['state'], (10, 1))
    offset = shift(index) if shift else 0
    if np.any(offset):
        actions = actions + offset
    rtc = obs.get('rtc')
    return dict(actions=actions, **({} if rtc is None else dict(rtc=dict(applied='prev_request_id' in rtc, request_id=rtc['request_id']))))


def run_for(controller, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and controller.running:
        time.sleep(.02)
    controller.pause()
    controller.thread.join(timeout=3)


def events_of(controller):
    path = controller.latest_rollout
    return [json.loads(line) for line in open(f'{path}/events.jsonl')] if path else []


def test_rtc_preview_pipelines_requests_and_never_touches_the_robot(rtc_controller, monkeypatch):
    import x1_inference.controller as module
    monkeypatch.setattr(module, 'MotionProcess', lambda: pytest.fail('预览不得创建执行进程'))
    controller, (_, received, script) = rtc_controller
    script.append(rtc_reply)
    controller.start('Pour.', ('left', 'right'), live=False, rtc=True)
    run_for(controller, 1.2)
    assert not controller.error and controller.commands == 0
    assert len(received) >= 4
    sessions = {r['rtc']['session'] for r in received}
    assert len(sessions) == 1 and [r['rtc']['request_id'] for r in received][:4] == [1, 2, 3, 4]
    assert 'prev_request_id' not in received[0]['rtc'] and received[0]['rtc']['k0'] == 0
    for earlier, later in zip(received, received[1:]):
        assert later['rtc']['prev_request_id'] == earlier['rtc']['request_id']
        assert later['rtc']['k0'] >= 1 and later['rtc']['delay'] >= 1 and later['rtc']['execute'] >= 5
    status = controller.snapshot()['rtc']
    assert status['switches'] >= 3 and status['rejected'] == 0 and status['method'] == 'inpaint'


def test_rtc_live_sends_time_indexed_rows_without_stop_and_go(rtc_controller, recorded_motion):
    controller, (_, received, script) = rtc_controller
    script.append(rtc_reply)
    recorded_motion.applied, recorded_motion.attempts, recorded_motion.responses = [], [], []
    recorded_motion.waits = 0
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    run_for(controller, 1.3)
    assert not controller.error
    assert 25 <= len(recorded_motion.applied) <= 45, 'about 30 Hz for 1.3 s, minus the startup request'
    assert recorded_motion.waits <= 3, 'continuous execution must not re-enter the wait state every chunk'
    events = events_of(controller)
    kinds = {e['kind'] for e in events}
    assert {'rtc_request', 'rtc_switch', 'policy_response', 'action_request', 'action_response'} <= kinds
    requests = [e for e in events if e['kind'] == 'action_request']
    by_request = {}
    for e in requests:
        by_request.setdefault(e['request_id'], []).append(e['step_index'])
    for rows in by_request.values():
        assert rows == sorted(rows) and len(set(rows)) == len(rows)
    meta = json.load(open(f'{controller.latest_rollout}/rollout.json'))
    assert meta['execution_mode'] == 'rtc' and meta['rtc']['method'] == 'inpaint' and meta['schema'] == 'x1_rollout_v1'


def test_rtc_is_ignored_for_single_shot_preview(rtc_controller):
    controller, (_, received, script) = rtc_controller
    script.append(rtc_reply)
    controller.start('Pour.', ('left', 'right'), live=False, once=True, rtc=True)
    controller.thread.join(timeout=3)
    assert len(received) == 1 and 'rtc' not in received[0] and controller.snapshot()['rtc'] is None


def test_rtc_refuses_a_server_that_does_not_advertise_it(tmp_path, monkeypatch, policy_server):
    controller = ready_controller(tmp_path, monkeypatch, policy_server[0])
    with pytest.raises(ValueError, match='不支持 RTC'):
        controller.start('Pour.', ('left', 'right'), live=False, rtc=True)
    controller.close()


def test_rtc_refuses_unsupported_method(rtc_controller):
    controller, _ = rtc_controller
    controller.settings['rtc_method'] = 'telepathy'
    with pytest.raises(ValueError, match='RTC 方法'):
        controller.start('Pour.', ('left', 'right'), live=False, rtc=True)


def test_rtc_sdk_activation_discards_the_stale_chunk_without_error(rtc_controller, recorded_motion):
    controller, (_, received, script) = rtc_controller
    script.append(rtc_reply)
    recorded_motion.applied, recorded_motion.attempts, recorded_motion.waits = [], [], 0
    recorded_motion.responses = [dict(activated=True, discarded=True)]
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    run_for(controller, 1.0)
    assert not controller.error and len(recorded_motion.applied) >= 5
    assert controller.snapshot()['rtc']['resets'] == 1


def test_rtc_keeps_sending_time_indexed_rows_when_legal_targets_lead_feedback(rtc_controller, recorded_motion, monkeypatch):
    controller, (_, _, script) = rtc_controller
    initial, _ = controller.source.state(dtype=np.float64)
    original_send = recorded_motion.send
    limit = controller.settings['max_target_delta_rad']

    def reply(obs, index):
        result = rtc_reply(obs, index)
        lead = result['actions'][:, 0]
        lead[:] += limit + .04
        if index == 1:
            lead[:4] = obs['state'][0] + np.array([.09, .16, .23, limit - .04])
        return result

    def send(motion, target, stamp, cancelled):
        response = original_send(motion, target, stamp, cancelled)
        if target['left'][0] > initial[0] + .08:
            response['applied']['left'][0] = initial[0] + .09
        return response

    script.append(reply)
    monkeypatch.setattr(recorded_motion, 'send', send)
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    run_for(controller, 1.25)
    assert not controller.error
    events = events_of(controller)
    commands = [e for e in events if e['kind'] == 'action_request' and e['request_id'] == 1]
    assert [e['step_index'] for e in commands[:5]] == [0, 1, 2, 3, 4]
    assert not any(e['kind'] == 'rtc_fallback' for e in events)



def test_rtc_stale_response_is_dropped_at_arrival_not_fatal(rtc_controller, recorded_motion):
    controller, (_, received, script) = rtc_controller
    script.append(rtc_reply)
    controller.settings['observation_ttl_s'] = .3
    recorded_motion.applied, recorded_motion.attempts, recorded_motion.responses = [], [], []
    rtc_controller[1][2][0] = .45                         # every answer arrives older than the TTL
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    run_for(controller, 1.6)
    assert not controller.error and recorded_motion.applied == []
    status = controller.snapshot()['rtc']
    assert status['dropped'] >= 1 and status['switches'] == 0
    reasons = [e['reason'] for e in events_of(controller) if e['kind'] == 'rtc_drop']
    assert reasons and all(r.startswith('观测已过期（') for r in reasons), reasons   # refused on arrival, never installed


def test_rtc_stage_change_discards_previous_prompt_and_starts_at_row_zero(rtc_controller, recorded_motion, monkeypatch):
    controller, (_, received, script) = rtc_controller
    changed = threading.Event()
    monkeypatch.setattr(controller, 'policy_prompt', lambda _: 'Pour.' if changed.is_set() else 'Grasp.')

    def reply(obs, index):
        if index == 2:
            changed.set()
        return rtc_reply(obs, index)

    script[0] = .055
    script.append(reply)
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    run_for(controller, 1.25)
    assert not controller.error
    assert received[1]['rtc']['prev_request_id'] == 1
    fresh = next(obs for obs in received if obs['prompt'] == 'Pour.')
    assert 'prev_request_id' not in fresh['rtc']
    events = events_of(controller)
    change = next(e for e in events if e['kind'] == 'rtc_prompt_change')
    assert any(e['kind'] == 'rtc_drop' and e['request_id'] == 2 for e in events)
    commands = [e for e in events if e['kind'] == 'action_request' and e['time_ns'] > change['time_ns']]
    assert commands[0]['request_id'] == fresh['rtc']['request_id'] and commands[0]['step_index'] == 0
    assert all(e['request_id'] >= commands[0]['request_id'] for e in commands)


def test_continuous_rtc_suspends_for_grasp_and_resumes_with_a_fresh_chunk(rtc_controller, recorded_motion):
    controller, (_, received, script) = rtc_controller
    grasp_requests = []

    def reply(obs, index):
        if index == 2:
            controller.harness_step(-1)
        if 'grasp the soda water' in obs['prompt']:
            grasp_requests.append(index)
            if len(grasp_requests) == 2:
                controller.harness_step(1)
        return rtc_reply(obs, index)

    script[0] = .055
    script.append(reply)
    controller.start('Pour the soda water into the cup using both arms.', ('left', 'right'),
                     live=True, rtc=True, harness=True, harness_stage='pour_soda_water')
    run_for(controller, 1.7)
    assert not controller.error
    assert len(grasp_requests) == 2 and all('rtc' not in received[i - 1] for i in grasp_requests)
    resumed_pour = next(obs for obs in received[grasp_requests[-1]:] if 'lift both and pour' in obs['prompt'])
    assert 'prev_request_id' not in resumed_pour['rtc']
    events = events_of(controller)
    modes = [e for e in events if e['kind'] == 'execution_mode_change']
    assert [e['execution_mode'] for e in modes] == ['rtc', 'sync', 'rtc']
    observations = [e for e in events if e['kind'] == 'policy_observation']
    assert [e['request_id'] for e in observations] == list(range(1, 1 + len(observations)))
    assert all(e['observation_stamp_ns'] > time_ns for e, time_ns in (
        (observations[grasp_requests[0] - 1], modes[1]['time_ns']),
        (observations[grasp_requests[-1]], modes[2]['time_ns'])))
    assert any(e['kind'] == 'rtc_drop' and e['request_id'] == 2 for e in events)
    commands = [e for e in events if e['kind'] == 'action_request']
    grasp_rows = [e for e in commands if e['request_id'] == grasp_requests[0]]
    assert len(grasp_rows) >= 2 and [e['step_index'] for e in grasp_rows] == list(range(len(grasp_rows)))
    assert all(e['time_ns'] < modes[2]['time_ns'] for e in grasp_rows)
    assert not any(e['request_id'] in (2, grasp_requests[1]) for e in commands)
    assert next(e for e in commands if e['request_id'] == resumed_pour['rtc']['request_id'])['step_index'] == 0


@pytest.mark.parametrize('prefetched_shift', [.24, .65])
def test_grasp_prefetch_overlaps_old_rows_and_checks_feedback(rtc_controller, recorded_motion, prefetched_shift):
    controller, (_, received, script) = rtc_controller
    controller.settings['execute_steps'] = 10
    script[0] = .09
    script.append(lambda obs, i: rtc_reply(obs, i, shift=lambda _: np.r_[.02 if i == 1 else
                  prefetched_shift if i == 2 else .24, np.zeros(13)]))
    controller.start('Pour.', ('left', 'right'), live=True, harness=True, harness_stage='grasp_soda_and_cup')
    run_for(controller, 1.2)
    assert not controller.error and all('rtc' not in obs for obs in received)
    events = events_of(controller)
    prefetch = next(e for e in events if e['kind'] == 'sync_prefetch')
    assert prefetch['request_id'] == 2 and prefetch['after_step_index'] == 4
    commands = [e for e in events if e['kind'] == 'action_request']
    assert prefetch['time_ns'] < max(e['time_ns'] for e in commands if e['request_id'] == 1)
    if prefetched_shift > controller.settings['max_target_delta_rad']:
        assert any(e['kind'] == 'sync_prefetch_drop' and e['request_id'] == 2 for e in events)
        assert not any(e['request_id'] == 2 for e in commands)
        assert any(e['request_id'] == 3 for e in commands)
    else:
        i = next(e for e in events if e['kind'] == 'sync_grasp_handoff')
        assert i['request_id'] == 2
        new = [e for e in commands if e['request_id'] == 2]
        assert new[0]['target']['left'][0] - received[1]['state'][0] == pytest.approx(.075)
        assert new[3]['target']['left'][0] - received[1]['state'][0] == pytest.approx(.24)


def test_rtc_rejects_a_discontinuous_new_chunk_and_keeps_following_the_current_one(rtc_controller):
    controller, (_, received, script) = rtc_controller
    controller.settings['max_raw_jump_rad'] = .05           # only the handover check can object to a +0.1 rad shift
    jump = np.zeros(14)
    jump[[0, 7]] = .1                                       # J1 of both arms: inside limits, above the handover bound
    script.append(lambda obs, index: rtc_reply(obs, index, shift=lambda i: jump if i == 3 else 0))
    controller.start('Pour.', ('left', 'right'), live=False, rtc=True)
    run_for(controller, 1.2)
    assert not controller.error
    status = controller.snapshot()['rtc']
    assert status['rejected'] == 1 and status['switches'] >= 3, status
    log = [json.loads(line) for line in open(controller.log_file)]
    refusal = [e for e in log if e['message'].startswith('RTC 新动作块被拒绝')]
    assert len(refusal) == 1 and refusal[0]['request_id'] == 3 and '拼接处目标跳变超限' in refusal[0]['reason']
    accepted = [e for e in log if e['message'] == '策略返回']
    assert 3 not in [e.get('request_id') for e in accepted] and len(accepted) >= 3


def test_rtc_exhausted_seam_switches_to_sync_with_fresh_observation(rtc_controller, recorded_motion):
    controller, (_, _, script) = rtc_controller
    controller.settings['max_raw_jump_rad'] = .05
    def reply(obs, index):
        result = rtc_reply(obs, index)
        # Both goals are individually near feedback, but the reversal cannot
        # be spliced directly onto the old trajectory.
        result['actions'][:, 0] += .03 if index == 1 else -.03
        return result

    script[0] = .175  # Launch while the old chunk is live, then arrive after its buffer ends.
    script.append(reply)
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    run_for(controller, 1.5)
    assert not controller.error
    events = events_of(controller)
    fallback = next(e for e in events if e['kind'] == 'rtc_fallback')
    assert '拼接' in fallback['reason']
    rid = fallback['request_id']
    assert not any(e['kind'] == 'action_request' and e['request_id'] == rid for e in events)
    observation = next(e for e in events if e['kind'] == 'policy_observation' and e['request_id'] > rid)
    assert observation['observation_stamp_ns'] > fallback['time_ns']
    assert any(e['kind'] == 'action_response' and e['request_id'] == observation['request_id']
               and e['response'].get('applied') for e in events)


@pytest.mark.parametrize('with_stage', [False, True])
def test_rtc_sdk_rejection_switches_directly_to_fresh_sync_actions(rtc_controller, recorded_motion, with_stage):
    controller, (_, received, script) = rtc_controller
    recorded_motion.applied, recorded_motion.attempts = [], []
    recorded_motion.responses = [dict(rejected=True, reason='相邻策略目标跳变超限（测试）')]
    shift = np.zeros(14)
    shift[[0, 7]] = .05
    sync_count = 0

    def reply(obs, index):
        nonlocal sync_count
        if 'rtc' not in obs:
            sync_count += 1
            if with_stage and sync_count == 2:
                controller.harness.override('place_soda_and_cup', '测试阶段推进')
            return rtc_reply(obs, index)
        return rtc_reply(obs, index, shift=lambda _: 0 if 'place the cup on the tray' in obs['prompt'] else shift)

    script.append(reply)
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True, harness=with_stage,
                     **({'harness_stage': 'pour_soda_water'} if with_stage else {}))
    run_for(controller, 1.75)
    assert not controller.error
    events = events_of(controller)
    fallback = next(e for e in events if e['kind'] == 'rtc_fallback')
    assert '相邻策略目标跳变超限' in fallback['reason']
    assert fallback['stage'] == ('pour_soda_water' if with_stage else None)
    commands = [e for e in events if e['kind'] == 'action_request']
    sent = [e['step_index'] for e in commands if e['request_id'] == fallback['request_id']]
    assert sent == [0]
    assert not any(e['kind'].startswith('rtc_recovery') for e in events)
    observations = [e for e in events if e['kind'] == 'policy_observation']
    first_sync = next(e for e in observations if e['time_ns'] > fallback['time_ns'])
    assert 'rtc' not in received[first_sync['request_id'] - 1]
    assert first_sync['observation_stamp_ns'] > fallback['time_ns']
    assert [e['step_index'] for e in commands if e['request_id'] == first_sync['request_id']] == list(
        range(controller.settings['execute_steps']))
    modes = [e['execution_mode'] for e in events if e['kind'] == 'execution_mode_change']
    assert modes == (['rtc', 'sync', 'rtc'] if with_stage else ['rtc', 'sync'])
    if with_stage:
        first_place = next(obs for obs in received if 'place the cup on the tray' in obs['prompt'])
        assert 'prev_request_id' not in first_place['rtc']


def test_rtc_worker_fault_does_not_fall_back_to_sync(rtc_controller, recorded_motion):
    controller, (_, _, script) = rtc_controller
    script.append(rtc_reply)
    recorded_motion.responses = [RuntimeError('left 实测跟踪误差过大')]
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    controller.thread.join(timeout=2)
    assert controller.error == 'left 实测跟踪误差过大'
    assert not any(e['kind'] == 'rtc_fallback' for e in events_of(controller))


def test_rtc_sdk_rejection_drains_inflight_reply_before_sync(rtc_controller, recorded_motion, monkeypatch):
    controller, (_, received, script) = rtc_controller
    original_send = recorded_motion.send
    script[0] = .10
    script.append(rtc_reply)

    def send(motion, *args):
        if motion.context['request_id'] == 1 and len(received) > 1:
            return dict(rejected=True, reason='测试动作被拒')
        return original_send(motion, *args)

    monkeypatch.setattr(recorded_motion, 'send', send)
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    run_for(controller, 1.50)
    assert not controller.error
    events = events_of(controller)
    fallback = next(e for e in events if e['kind'] == 'rtc_fallback')
    discard = next(e for e in events if e['kind'] == 'rtc_drop' and e['time_ns'] > fallback['time_ns'])
    assert discard['request_id'] == 2
    first_sync = next(e for e in events if e['kind'] == 'policy_observation' and e['request_id'] > 2)
    assert first_sync['observation_stamp_ns'] > discard['time_ns']
    assert 'rtc' not in received[first_sync['request_id'] - 1]
    assert any(e['kind'] == 'action_response' and e['request_id'] == first_sync['request_id']
               and e['response'].get('applied') for e in events)


def test_rtc_holds_and_recovers_when_the_delay_exceeds_the_window(rtc_controller, recorded_motion):
    controller, (_, received, script) = rtc_controller
    script.append(rtc_reply)
    rtc_controller[1][2][0] = .23                        # ~8 steps of delay with a 10 step window
    recorded_motion.applied, recorded_motion.attempts, recorded_motion.responses = [], [], []
    recorded_motion.waits = 0
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    run_for(controller, 2.4)
    assert not controller.error and len(recorded_motion.applied) >= 2
    status = controller.snapshot()['rtc']
    assert status['underruns'] >= 1 and not status['window_ok'] and recorded_motion.waits >= 2
    kinds = [(e['kind'], e.get('state')) for e in events_of(controller)]
    assert ('rtc_underrun', 'underrun_start') in kinds and ('rtc_underrun', 'underrun_end') in kinds


def test_live_rtc_with_no_usable_rows_continues_in_sync(rtc_controller, recorded_motion):
    controller, (_, received, script) = rtc_controller
    script[0] = .37  # Later than the 10-step RTC window, but within the observation TTL.
    script.append(rtc_reply)
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    run_for(controller, 1.45)
    assert not controller.error and len(received) >= 2
    assert 'rtc' in received[0] and 'rtc' not in received[1]
    events = events_of(controller)
    fallback = next(e for e in events if e['kind'] == 'rtc_fallback')
    assert fallback['request_id'] == 1 and '动作行' in fallback['reason']
    action = next(e for e in events if e['kind'] == 'action_request')
    assert action['request_id'] == 2 and action['step_index'] == 0
    assert action['observation_stamp_ns'] > fallback['time_ns']


def test_rtc_short_chunk_from_the_server_never_indexes_past_its_end(rtc_controller, recorded_motion):
    controller, (_, received, script) = rtc_controller
    script.append(lambda obs, index: dict(rtc_reply(obs, index), actions=np.tile(obs['state'], (6, 1))))   # 6 rows, horizon says 10
    recorded_motion.applied, recorded_motion.attempts, recorded_motion.responses = [], [], []
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    run_for(controller, 1.0)
    assert not controller.error, controller.error
    assert len(recorded_motion.applied) >= 3
    for e in events_of(controller):
        if e['kind'] == 'action_request':
            assert e['step_index'] < 6


@pytest.mark.parametrize('failures', [1, 3])
def test_field_retries_keep_old_rows_and_only_fall_back_on_third_failure(
        rtc_controller, recorded_motion, failures):
    controller, (_, received, script) = rtc_controller
    controller.metadata['rtc'] = dict(controller.metadata['rtc'], soft_inpaint=True, action_horizon=50)
    controller.settings.update(p0_field_revision=True, pipeline_sync=True, condition_chunks=True,
                               blend_chunks=True, track_velocity=True, rtc_execute_steps=20)
    script[0] = .035
    def reply(obs, index):
        actions = np.tile(obs['state'], (50, 1))
        if 2 <= index < 2 + failures:
            actions[:, 0] = np.nan
        return dict(rtc_reply(obs, index), actions=actions)
    script.append(reply)
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True, harness=True, harness_stage='pour_soda_water')
    run_for(controller, 2.2)
    assert not controller.error
    events = events_of(controller)
    rejected = [e for e in events if e['kind'] == 'rtc_block_failure']
    assert [e['consecutive'] for e in rejected] == list(range(1, failures+1))
    assert any(e['kind'] == 'action_request' and e['request_id'] == 1 and
               e['time_ns'] > rejected[0]['time_ns'] for e in events)
    assert sum(e['kind']=='rtc_fallback' for e in events) == int(failures == 3)
    req = next(obs['rtc'] for obs in received if 'prev_request_id' in obs.get('rtc', {}))
    assert req['execute'] == 20 and req['blend_steps'] == 20


@pytest.mark.parametrize('manual', [False, True])
def test_field_stage_handoff_bounds_old_tail_and_never_references_old_prompt(
        rtc_controller, recorded_motion, monkeypatch, manual):
    controller, (_, received, script) = rtc_controller
    controller.metadata['rtc'] = dict(controller.metadata['rtc'], action_horizon=50, soft_inpaint=True)
    controller.settings.update(p0_field_revision=True, pipeline_sync=True, rtc_execute_steps=20)
    script[0] = .055
    script.append(lambda obs, index: dict(rtc_reply(obs, index), actions=np.tile(obs['state'], (50, 1))))
    send = recorded_motion.send
    def change_stage(motion, *args, **kwargs):
        result = send(motion, *args, **kwargs)
        if len(recorded_motion.applied) == 4:
            if manual:
                controller.harness.override('place_soda_and_cup')
            else:
                with controller.harness.lock:
                    controller.harness.tracker._go('place_soda_and_cup', 'L_J6 back from 1.65')
        return result
    monkeypatch.setattr(recorded_motion, 'send', change_stage)
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True, harness=True, harness_stage='pour_soda_water')
    run_for(controller, 1.35)
    assert not controller.error
    events = events_of(controller)
    change = next(e for e in events if e['kind'] == 'rtc_prompt_change')
    assert change['retained_tail'] is (not manual)
    fresh = next(e for e in received if e['prompt'] == change['prompt'])
    assert 'prev_request_id' not in fresh['rtc']
    commands = [e for e in events if e['kind'] == 'action_request' and e['time_ns'] > change['time_ns']]
    old = [e for e in commands if e['request_id'] < fresh['rtc']['request_id']]
    assert bool(old) is (not manual)
    assert all(e['time_ns'] - change['time_ns'] < 350e6 for e in old)
    assert any(e['request_id'] == fresh['rtc']['request_id'] for e in commands)


def test_soft_inpaint_never_references_unvalidated_prefix_or_tail():
    pipe = RtcPipeline(50, 30, method='inpaint', min_execute=20, blend_steps=20)
    pipe.estimator.add(.12)
    pipe.install(Chunk(1, np.zeros((50, 14)), 0, 0, 6, 6, 35))
    early, _, _ = pipe.build_request('test', 2, 5, launch_tick=7)
    assert 'prev_request_id' not in early
    late, _, _ = pipe.build_request('test', 3, 24, launch_tick=26)
    assert late['prev_request_id'] == 1 and late['blend_steps'] == 11


def test_recap_p0_field_revision_preserves_advantage_prefix_across_stage_changes(rtc_controller, recorded_motion):
    controller, (_, received, script) = rtc_controller
    prefix = 'Advantage: positive. '
    controller.metadata.update(recap=True, advantage_prefix=prefix)
    controller.settings['p0_field_revision'] = True
    controller.settings['pipeline_sync'] = True
    stepped = threading.Event()

    def reply(obs, index):
        if index == 2 and not stepped.is_set():
            stepped.set()
            controller.harness_step(1)
        return rtc_reply(obs, index)

    script[0] = .055
    script.append(reply)
    controller.start('Pour the soda water into the cup using both arms.', ('left', 'right'),
                     live=True, rtc=True, harness=True, harness_stage='pour_soda_water')
    run_for(controller, 1.3)
    assert not controller.error
    prompts = [obs['prompt'] for obs in received]
    assert prompts, 'expected at least one policy request'
    assert all(p.startswith(prefix) and not p.startswith(prefix + prefix) for p in prompts), prompts
    assert any('lift both and pour' in p for p in prompts), prompts
    assert any('place the cup on the tray' in p for p in prompts), prompts
    changes = [e for e in events_of(controller) if e['kind'] == 'rtc_prompt_change']
    assert changes, 'expected stage transition prompt change'
    assert all(e['previous_prompt'].startswith(prefix) and e['prompt'].startswith(prefix) for e in changes), changes
