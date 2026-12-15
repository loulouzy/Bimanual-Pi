import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from x1_inference.core import (defaults,models,validate_actions,PredictionRejected,joint_inset_safety,
                               ObservationSource,base_robot_config)
from piper_x1_teleop.teleop.runtime import RateLimiter
from test_inference import (policy_server,populate,ready_controller,streamed_controller,recorded_motion,q_home)
from test_rtc_pipeline import rtc_controller,rtc_reply,run_for,events_of


def raw_actions():
    q=q_home(models())
    return np.tile([*q['left'],.5,*q['right'],.5],(10,1))


@pytest.mark.parametrize('value,expected', [(-.004,.015),(.0011,.015),(0.,.015)])
def test_joint_tolerance_inset_prefix_and_source_immutability(value,expected):
    raw=raw_actions();raw[0,8]=value;raw[6,8]=-.05;raw[0,5]=1.744
    original=raw.copy();clips=[]
    result=validate_actions(raw,14,models(),execute_steps=5,joint_limit_tolerance=.03,
                            joint_limit_inset=.015,joint_clips=clips)
    assert result[0,8]==expected and result[0,5]==pytest.approx(1.745-.015)
    np.testing.assert_array_equal(raw,original)
    np.testing.assert_array_equal(result[5:],original[5:])
    change=next(c for c in clips if c['side']=='right' and c['joint']=='J2' and c['step_index']==0)
    assert change['raw_value']==value and change['clipped_value']==expected
    assert change['overshoot_rad']==max(0,-value)
    with pytest.raises(PredictionRejected):
        validate_actions(raw,14,models(),execute_steps=10,joint_limit_tolerance=.03,joint_limit_inset=.015)


def test_large_violation_and_measured_feedback_stay_strict():
    from x1_inference.core import guard_target
    raw=raw_actions();raw[0,8]=-.05
    with pytest.raises(PredictionRejected,match='right.*J2.*0.050000'):
        validate_actions(raw,14,models(),joint_limit_tolerance=.03,joint_limit_inset=.015)
    m=models()['right'];measured=q_home({'right':m})['right'];measured[1]=-.004
    with pytest.raises(ValueError) as caught:
        guard_target(np.r_[q_home({'right':m})['right'],.5],measured,None,m,.35,.08)
    assert not isinstance(caught.value,PredictionRejected)


@pytest.mark.parametrize('mode', ['sync', 'rtc'])
def test_feedback_above_j3_limit_stops_before_prediction_or_sdk(
        streamed_controller, rtc_controller, recorded_motion, monkeypatch, mode):
    controller, (_, received, _) = rtc_controller if mode == 'rtc' else streamed_controller
    original_state = controller.source.state

    def recorded_feedback(*args, **kwargs):
        state, stamp = original_state(*args, **kwargs)
        state[2] = 0.0005750656127929688
        return state, stamp

    monkeypatch.setattr(controller.source, 'state', recorded_feedback)
    controller.start('Pour.', ('left', 'right'), live=True, rtc=mode == 'rtc')
    controller.thread.join(timeout=3)
    assert not controller.running
    assert '左臂 J3 实测关节反馈越界：+0.000575 rad，允许范围 [-2.7925, 0] rad' in controller.error
    assert not received and not recorded_motion.attempts and controller.commands == 0


def test_inset_bound_uses_actual_effective_speed_and_rejects_insufficient_setting():
    settings=dict(defaults(),inference_trajectory='rate_limiter');source=ObservationSource(settings['collection_config']);cfg=base_robot_config(source)
    safety=joint_inset_safety(cfg,settings)
    assert safety['single_step_overshoot_bound_rad']==pytest.approx(.4/30)
    assert safety['braking_distance_rad'][1]==pytest.approx(.4**2/(2*1.2))
    assert safety['inset_rad'] > safety['single_step_overshoot_bound_rad']
    with pytest.raises(ValueError,match='内缩'):
        joint_inset_safety(cfg,dict(settings,joint_limit_inset=.01))
    tight=joint_inset_safety(cfg,dict(settings,max_step_rad=.005))
    assert tight['single_step_overshoot_bound_rad']==pytest.approx(.005)


@pytest.mark.parametrize('start_speed', np.linspace(0,.4,9))
def test_actual_limiter_approaches_inset_without_fault_and_zero_control_reproduces(start_speed):
    settings=dict(defaults(),inference_trajectory='rate_limiter');source=ObservationSource(settings['collection_config']);cfg=base_robot_config(source)
    safety=joint_inset_safety(cfg,settings);m=models()['right']
    def simulate(inset):
        q=q_home({'right':m})['right'];q[1]=.3
        limiter=RateLimiter(q,safety['effective_speed_rad_s'],cfg['max_accel_rad_s2'],m.limits)
        limiter.velocity[1]=-start_speed;target=q.copy();target[1]=inset;minimum=.3
        for _ in range(1200):
            limiter.step(target,1/settings['fps'])
            minimum=min(minimum,limiter.position[1])
        return minimum
    assert simulate(settings['joint_limit_inset']) >= 0
    with pytest.raises(ValueError,match='deceleration would cross a joint limit'):
        simulate(0.)


@pytest.mark.parametrize('mode',['sync','rtc'])
def test_joint_clipped_event_both_paths_and_original_response_preserved(streamed_controller,rtc_controller,
                                                                       recorded_motion,mode):
    controller,(_,received,script)=rtc_controller if mode=='rtc' else streamed_controller
    def reply(obs,index):
        result=rtc_reply(obs,index);result['actions'][:,8]=-.004
        return result
    script.append(reply)
    controller.start('Pour.',('left','right'),live=True,rtc=mode=='rtc',once=mode=='sync')
    if mode=='rtc':run_for(controller,.6)
    else:controller.thread.join(timeout=3)
    assert not controller.error and recorded_motion.applied
    events=[json.loads(l) for l in Path(controller.latest_rollout,'events.jsonl').read_text().splitlines()]
    changes=[e for e in events if e['kind']=='joint_clipped']
    assert changes and changes[0]['request_id'] >= 1
    assert len({e['request_id'] for e in changes}) == len(changes)
    for change in changes:
        joint=next(j for j in change['joints'] if j['side']=='right' and j['joint']=='J2')
        assert joint['count']==change['rows']
        assert joint['max_correction_rad']==pytest.approx(.019)
        assert joint['max_overshoot_rad']==pytest.approx(.004)
        assert change['changed_values']==sum(j['count'] for j in change['joints'])
    if mode=='rtc':
        windows={e['request_id']:(e['first_row'],e['rows']) for e in events if e['kind']=='rtc_switch'}
        for change in changes:
            assert (change['first_row'],change['rows'])==windows[change['request_id']]
    response=next(e for e in events if e['kind']=='policy_response')
    assert response['result']['actions'][0][8]==pytest.approx(-.004)
    assert all(target['right'][1]==.015 for target in recorded_motion.applied)
    assert not any(e['kind']=='gripper_clipped' for e in events)


@pytest.mark.parametrize('mode',['sync','rtc'])
def test_stalled_stops_at_limit_both_paths(streamed_controller,rtc_controller,recorded_motion,mode):
    controller,(_,received,script)=rtc_controller if mode=='rtc' else streamed_controller
    controller.settings['max_consecutive_rejections']=3
    def reply(obs,index):
        result=rtc_reply(obs,index);result['actions'][:,8]=-.08
        return result
    script.append(reply)
    controller.start('Pour.',('left','right'),live=True,rtc=mode=='rtc')
    controller.thread.join(timeout=3)
    assert not controller.running and '连续 3 次预测被拒' in controller.error
    assert controller.stop_reason=='stalled' and len(received)==3
    assert controller.snapshot()['consecutive_rejections']==3
    assert not recorded_motion.applied
    meta=json.loads(Path(controller.latest_rollout,'rollout.json').read_text())
    assert meta['stop_reason']=='stalled' and meta['data_complete']
    events=[json.loads(l) for l in Path(controller.latest_rollout,'events.jsonl').read_text().splitlines()]
    assert len([e for e in events if e['kind']=='stalled'])==1


@pytest.mark.parametrize('mode',['sync','rtc'])
def test_one_ack_resets_stall_counter_both_paths(streamed_controller,rtc_controller,recorded_motion,mode):
    controller,(_,received,script)=rtc_controller if mode=='rtc' else streamed_controller
    controller.settings['max_consecutive_rejections']=3
    def reply(obs,index):
        result=rtc_reply(obs,index)
        if index!=3:result['actions'][:,8]=-.08
        return result
    script.append(reply)
    controller.start('Pour.',('left','right'),live=True,rtc=mode=='rtc')
    controller.thread.join(timeout=4)
    assert not controller.running and controller.stop_reason=='stalled'
    assert len(received)>=6 and recorded_motion.applied
    if mode=='sync':assert len(received)==6
    events=[json.loads(l) for l in Path(controller.latest_rollout,'events.jsonl').read_text().splitlines()]
    refusals=[e['consecutive_rejections'] for e in events if e['kind']=='prediction_rejected']
    assert refusals[:2]==[1,2] and 1 in refusals[2:] and refusals[-1]==3


def test_joint_ack_immediately_resets_rejections_and_underrun_does_not(streamed_controller):
    controller,_=streamed_controller
    controller.reject_prediction('test',raw_actions(),request_id=1)
    assert controller.snapshot()['consecutive_rejections']==1
    controller.log('RTC 缓冲不足')
    assert controller.snapshot()['consecutive_rejections']==1
    controller.sdk_event(dict(event='joint_ack',side='right',target=[0]*6),None)
    assert controller.snapshot()['consecutive_rejections']==0
    assert '已连续拒绝' not in controller.message  # GUI reads the current counter, never stale message text.


@pytest.mark.parametrize('mode',['sync','rtc'])
def test_repeated_sdk_refusals_also_stop_as_stalled(streamed_controller,rtc_controller,recorded_motion,mode):
    controller,(_,received,script)=rtc_controller if mode=='rtc' else streamed_controller
    controller.settings['max_consecutive_rejections']=3
    recorded_motion.responses[:]=[dict(rejected=True,reason='SDK 轨迹约束测试拒绝') for _ in range(10)]
    script.append(rtc_reply)
    controller.start('Pour.',('left','right'),live=True,rtc=mode=='rtc')
    controller.thread.join(timeout=4)
    assert not controller.running and controller.stop_reason=='stalled'
    assert controller.snapshot()['consecutive_rejections']==3
    assert len(recorded_motion.attempts)==3 and not recorded_motion.applied
    assert 'SDK 轨迹约束测试拒绝' in controller.error
