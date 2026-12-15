import numpy as np

from x1_inference.cup_grasp import CupGrasp
from x1_inference.harness import StageHarness


def pose(j2=1.50):
    # Centered inside calibrated soda-water cup_grasp POSE_MIN..POSE_MAX box
    return np.array([0.] * 7 + [-0.05, j2, -0.60, -0.90, 0.05, -0.01, .94])


def test_three_distinct_blocks_and_dwell_change_only_the_gripper():
    state = pose()
    grip = np.r_[np.full(35, .94), np.full(15, .36)]
    cup = CupGrasp()
    for i in range(79):
        stamp = round(i*1e9/30)
        assert not cup.observe(state, stamp)
        if i == 71:
            cup.plan(1, grip)
            cup.plan(1, grip)
        if i == 72:
            cup.plan(2, grip)
        if i == 73:
            cup.plan(3, grip)
        target, event = cup.command(3, .94, state, stamp)
        assert target == (.36 if i >= 75 else .94)
        if i == 75:
            assert event['consecutive_blocks'] == 3
        else:
            assert event is None
    # New measurements and a stage change invalidate permission to close.
    assert cup.command(3, .94, pose(2.14), stamp) == (.94, None)
    assert cup.command(3, .94, state, stamp + int(.3e9)) == (.94, None)


def test_gaps_unconfirmed_or_open_predictions_do_not_commit():
    state = pose()
    cup = CupGrasp()
    for i in range(91):
        cup.observe(state, round(i*1e9/30))
    for rid in (2, 2, 4, 5):
        cup.plan(rid, np.array([.92,.4]))
    assert cup.command(5, .94, state, 3_000_000_000) == (.94,None)
    cup.plan(6, np.array([.92,.91]))
    cup.plan(7, np.array([.92,.4]))
    cup.plan(8, np.array([.92,.4]))
    assert cup.command(8,.94,state,3_000_000_000) == (.94,None)
    cup.observe(state, 4_000_000_000)
    assert cup.since == 4_000_000_000 and cup.votes == 0


def test_outside_pose_and_wait_warn_once_only_and_option_off_is_baseline():
    for enabled in (True, False):
        events = []
        h = StageHarness('both', fps=30, cup_grasp_assist=enabled, right_grasp_timeout_s=2,
                         on_event=lambda kind, **data: events.append((kind, data)))
        h.override('grasp_soda_and_cup')
        q = pose(2.14)
        for tick in range(183):
            stamp = round(tick*1e9/30)
            h.feed(q, stamp=stamp)
            h.cup_plan(tick, h.prompt(), np.array([.94,.41]))
            assert h.cup_command(tick,.94,q,stamp) == (.94,None)
        alarms = [e for k,e in events if k=='stage_alarm']
        assert [e['code'] for e in alarms] == (['right_grasp','cup_pose','cup_wait'] if enabled else ['right_grasp'])
        assert all(e['advisory_only'] for e in alarms)
        h.override('pour_soda_water')
        assert h.cup_command(182,.94,q,stamp) == (.94,None)


def test_grasp_alarms_continue_controller_loop_even_with_pause_selected():
    import threading
    from unittest.mock import Mock

    from x1_inference.controller import Controller

    controller = Mock()
    controller.settings = {'fps': 30, 'harness_alarm_pause': True}
    controller.mode = 'live'
    controller.harness_stop.is_set.return_value = False
    stop = threading.Event()
    ticks = iter(range(1111))

    def sample(*args, **kwargs):
        tick = next(ticks)
        if tick == 1110:
            stop.set()
        return pose(2.14), round(tick * 1e9 / 30)

    controller.source.state.side_effect = sample
    controller.lock = threading.Lock()
    controller.logs = []
    controller.log_file = None
    controller.rollout.closed = False
    controller.log = Controller.log.__get__(controller)
    harness = StageHarness('both', cup_grasp_assist=True,
                           on_event=Controller._harness_event.__get__(controller))
    harness.override('grasp_soda_and_cup')
    Controller._harness_loop(controller, harness, stop)
    assert {a['code'] for a in harness.alarms} == {'cup_pose', 'cup_wait', 'right_grasp', 'timeout'}
    assert harness.stage == 'grasp_soda_and_cup' and harness.samples == 1111
    recorded = [call.kwargs for call in controller.rollout.event.call_args_list if call.args == ('stage_alarm',)]
    assert [event['code'] for event in recorded] == [alarm['code'] for alarm in harness.alarms]
    assert all(event['message'] and event['advisory_only'] for event in recorded)
    controller.pause.assert_not_called()


def test_send_row_records_and_sends_only_right_gripper_change(monkeypatch):
    import threading
    from unittest.mock import Mock

    from x1_inference.controller import Controller

    q = pose()
    controller = Mock()
    controller.source.store.lock = threading.Lock()
    controller.cancelled = threading.Event()
    controller.lock = threading.Lock()
    controller.harness = harness = StageHarness('both', cup_grasp_assist=True)
    harness.override('grasp_soda_and_cup')
    now = 4_000_000_000
    monkeypatch.setattr('x1_inference.controller.time.time_ns', lambda: now)
    for i in range(91):
        harness.feed(q, stamp=now - round((90-i)*1e9/30))
    for rid in range(3):
        harness.cup_plan(rid, harness.prompt(), np.array([.94, .34]))
    recorder = Mock(error=None)
    controller.source.state.return_value = (q, now)
    controller.motion.send.return_value = {'applied': {}}
    controller.commands = 0
    controller.last_gripper_targets = {}
    Controller._send_row(controller, q, 2, 8, now, ('left','right'), 14, None, recorder)
    sent = controller.motion.send.call_args.args[0]
    np.testing.assert_equal(sent['left'], q[:7])
    np.testing.assert_equal(sent['right'][:6], q[7:13])
    assert sent['right'][6] == .34 and q[13] == .94
    assert controller.last_gripper_targets == {'left': sent['left'][6], 'right': .34}
    event = recorder.event.call_args_list[0]
    assert event.args == ('action_request',)
    assert event.kwargs['target'] == sent and event.kwargs['policy_right_gripper'] == .94
    assert controller._harness_event.call_args.args == ('cup_grasp_commit',)


def test_cup_plan_accepts_recap_advantage_prefixed_prompt():
    q = pose()
    h = StageHarness('both', fps=30, cup_grasp_assist=True)
    h.override('grasp_soda_and_cup')
    now = 4_000_000_000
    for i in range(91):
        h.feed(q, stamp=now - round((90 - i) * 1e9 / 30))
    # Wrong stage even with RECAP prefix must not count as a vote.
    h.cup_plan(0, 'Advantage: positive. [both arms] lift both and pour the soda water into the cup', np.array([.94, .34]))
    assert h.cup.votes == 0
    # Matching grasp prompt with RECAP prefix must register all 3 votes and commit.
    for rid in range(1, 4):
        h.cup_plan(rid, 'Advantage: positive. ' + h.prompt(), np.array([.94, .34]))
    assert h.cup.votes == 3
    target, event = h.cup_command(3, .94, q, now)
    assert target == .34 and event is not None and event['consecutive_blocks'] == 3
