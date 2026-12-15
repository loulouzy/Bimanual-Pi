import time

import numpy as np
import pytest

from test_inference import METADATA, policy_server, populate, ready_controller  # noqa: F401
from x1_inference.harness import StageHarness, arm_from_prompt


def state(**values):
    s = np.zeros(14)
    for key, value in values.items():
        s[dict(lj1=0, j3=2, j6=5, grip=6, rj1=7, rgrip=13)[key]] = value
    return s


def test_arm_from_prompt():
    assert arm_from_prompt('Pour the soda water into the cup using both arms.') == 'both'
    assert arm_from_prompt('Pick up the cup using one arm.') == 'one'


def test_single_stage_rtc_preview_stops_without_requesting_pour(tmp_path, monkeypatch, policy_server):
    endpoint, received, _ = policy_server
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.metadata['stage_arms'] = ['both']
    controller.metadata['rtc'] = dict(supported=True, methods=['inpaint'], action_horizon=10, action_dims=14)
    read_state = controller.source.state
    grips = [0.90, 0.90]

    def read_with_test_grips(sides, now=None, *, dtype=np.float32):
        values, stamp = read_state(sides, now, dtype=dtype)
        values[6] = grips[0]
        values[13] = grips[1]
        return values, stamp

    monkeypatch.setattr(controller.source, 'state', read_with_test_grips)
    try:
        controller.start('Pour the soda water into the cup using both arms.', ('left', 'right'),
                         rtc=True, harness_stage='grasp_soda_and_cup', single_stage=True)
        deadline = time.monotonic() + 2
        while not received and time.monotonic() < deadline:
            populate(controller.source)
            time.sleep(.02)
        assert received
        grips[0], grips[1] = 0.32, 0.34
        controller.thread.join(timeout=3)
        assert not controller.thread.is_alive()
        snapshot = controller.snapshot()
        assert not snapshot['error'] and snapshot['commands'] == 0
        assert snapshot['harness']['finished'] and snapshot['harness']['stage'] == 'grasp_soda_and_cup'
        assert '单阶段运行结束' in snapshot['message']
        assert {obs['prompt'] for obs in received} == {
            '[both arms] grasp the soda water with the left hand and the cup with the right hand'
        }
    finally:
        controller.close()


def test_timeout_alarm_fires_once_per_stage_and_clears_on_transition():
    events = []
    h = StageHarness('both', fps=10, timeouts=dict(grasp_soda_and_cup=1.0),
                     on_event=lambda k, **d: events.append(k))
    for _ in range(25):
        h.feed(state(grip=0.0, rgrip=0.0))
    assert [a['code'] for a in h.snapshot()['alarms']] == ['timeout']
    assert events.count('stage_alarm') == 1
    for _ in range(4):
        h.feed(state(grip=0.88, rgrip=0.88))
    for _ in range(5):
        h.feed(state(grip=0.32, rgrip=0.34))
    snap = h.snapshot()
    assert snap['stage'] == 'pour_soda_water' and snap['alarms'] == []
    assert 'stage_transition' in events


def test_right_hand_not_grasping_alarm_fires_in_grasp_stage():
    h = StageHarness('both', fps=10, right_grasp_timeout_s=1.0)
    for _ in range(15):
        h.feed(state(grip=0.32, rgrip=0.85))
    assert [a['code'] for a in h.snapshot()['alarms']] == ['right_grasp']


def test_override_step_and_prompt():
    h = StageHarness('both')
    assert h.prompt() == '[both arms] grasp the soda water with the left hand and the cup with the right hand'
    h.step(1)
    assert h.prompt() == '[both arms] lift both and pour the soda water into the cup'
    h.step(1)
    assert h.prompt() == '[both arms] place the cup on the tray, put the soda water back on the left, and return'
    h.step(-1); h.step(-1); h.step(-1)
    assert h.snapshot()['stage'] == 'grasp_soda_and_cup'
    h.external_alarm('vlm', 'cup missing')
    assert h.snapshot()['alarms'][0]['code'] == 'external_vlm'
    h.acknowledge()
    assert h.snapshot()['alarms'] == []


def test_controller_sends_stage_prompts_and_follows_overrides(tmp_path, monkeypatch, policy_server):
    endpoint, received, delay = policy_server
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.start('Pour the soda water into the cup using both arms.', ('left', 'right'), harness=True)
    deadline = time.monotonic() + 5
    while not received and time.monotonic() < deadline:
        populate(controller.source); time.sleep(.05)
    assert received[0]['prompt'] == '[both arms] grasp the soda water with the left hand and the cup with the right hand'
    controller.harness_step(1)
    count = len(received)
    while len(received) <= count + 1 and time.monotonic() < deadline + 5:
        populate(controller.source); time.sleep(.05)
    assert received[-1]['prompt'] == '[both arms] lift both and pour the soda water into the cup'
    snap = controller.snapshot()['harness']
    assert snap['stage'] == 'pour_soda_water' and snap['samples'] > 0
    controller.pause()
    controller.thread.join(timeout=5)
    controller.close()


def test_controller_without_harness_keeps_task_prompt(tmp_path, monkeypatch, policy_server):
    endpoint, received, delay = policy_server
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.start('Pour the soda water into the cup using both arms.', ('left', 'right'), once=True)
    controller.thread.join(timeout=5)
    assert received[0]['prompt'] == 'Pour the soda water into the cup using both arms.'
    assert controller.snapshot()['harness'] is None
    controller.close()


def test_controller_harness_start_stage(tmp_path, monkeypatch, policy_server):
    endpoint, received, delay = policy_server
    controller = ready_controller(tmp_path, monkeypatch, endpoint)
    controller.start('Pour the soda water into the cup using both arms.', ('left', 'right'), once=True,
                     harness=True, harness_stage='pour_soda_water')
    controller.thread.join(timeout=5)
    assert received[0]['prompt'] == '[both arms] lift both and pour the soda water into the cup'
    controller.close()


def test_field_pour_timeout_requires_a_continuous_measured_plateau():
    harness = StageHarness('both', fps=10, pour_top_timeout_s=8.)
    harness.override('pour_soda_water')
    st = np.zeros(14)
    # An eight second climb is not eight seconds at the top.
    for level in np.linspace(.81, 1.6, 81):
        st[5] = level
        harness.feed(st)
    assert harness.stage == 'pour_soda_water'
    st[5] = 1.3
    harness.feed(st)
    st[5] = 1.60
    for _ in range(80):
        harness.feed(st)
    assert harness.stage == 'pour_soda_water'
    transition, alarms = harness.feed(st)
    assert transition[2:] == ('place_soda_and_cup', 'pour_top_timeout')
    assert [a['code'] for a in alarms] == ['pour_top_timeout']
