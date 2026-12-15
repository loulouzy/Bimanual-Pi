"""Inference overrides and time-indexed parent validation; no hardware required."""
from copy import deepcopy
import numpy as np
import pytest

from x1_inference.core import (defaults, models, validate_actions, validate_execution_chunk,
    inference_motion_limits, joint_inset_safety, PredictionRejected)
from x1_inference.motion_worker import serve
from piper_x1_teleop.teleop.runtime import RateLimiter
from test_inference import q_home, streamed_controller, recorded_motion, policy_server, ready_controller, populate
from test_rtc_pipeline import rtc_controller, rtc_reply, run_for, events_of


def config():
    return dict(max_speed_rad_s=[.4]*6,max_accel_rad_s2=[1.2]*6)


def chunk():
    q=q_home(models())
    state=np.array([*q['left'],.5,*q['right'],.5])
    state[10]=.3
    return state,np.tile(state,(10,1))


def test_legacy_time_index_allows_planned_wrist_rotation_but_keeps_first_row_and_raw_jump_strict():
    state,actions=chunk();settings=defaults()
    # 0.8 rad/s over 9 ticks, plus a starting lead of .18 rad.
    actions[:,10]+= .18+np.arange(10)*.8/30
    validate_execution_chunk(actions,state,('left','right'),14,None,models(),settings,legacy_delta_check=True)
    with pytest.raises(PredictionRejected,match='第 9 行.*允许值 0.4000'):
        validate_execution_chunk(actions,state,('left','right'),14,None,models(),
                                 dict(settings,plausible_speed_rad_s=0),legacy_delta_check=True)
    jumping=actions.copy();jumping[1,10]=jumping[0,10]-.36
    with pytest.raises(PredictionRejected,match='相邻策略目标跳变超限'):
        validate_execution_chunk(jumping,state,('right',),14,None,models(),settings)
    actions[0,10]=state[10]+.4
    validate_execution_chunk(actions,state,('right',),14,None,models(),settings,legacy_delta_check=True)
    actions[0,10]=state[10]+.4001
    with pytest.raises(PredictionRejected,match='第 0 行.*允许值 0.4000'):
        validate_execution_chunk(actions,state,('right',),14,None,models(),settings,legacy_delta_check=True)
    actions[0,10]=state[10];actions[1,10]=state[10]+.36
    with pytest.raises(PredictionRejected,match='相邻策略目标跳变超限'):
        validate_execution_chunk(actions,state,('right',),14,None,models(),settings)


@pytest.mark.parametrize('key,cap',[('inference_max_speed_rad_s',1.5),('inference_max_accel_rad_s2',7.5)])
@pytest.mark.parametrize('bad',['over','nan','zero','short'])
def test_inference_limits_reject_invalid_vectors(key,cap,bad):
    value={'over':[cap+.001]*6,'nan':[float('nan')]*6,'zero':[0]*6,'short':[.1]*5}[bad]
    with pytest.raises(ValueError,match='采集上限'):
        inference_motion_limits(config(),dict(defaults(),**{key:value}))


@pytest.mark.parametrize('speed,accel,inset,profile',[(.4,1.2,.015,'default'),(.8,3.,.03,'A'),(1.5,7.5,.055,'B')])
def test_profile_safety_and_limiter_simulation(speed,accel,inset,profile):
    cfg=config();before=deepcopy(cfg)
    settings=dict(defaults(),inference_trajectory='rate_limiter',inference_max_speed_rad_s=[speed]*6,
                  inference_max_accel_rad_s2=[accel]*6,joint_limit_inset=inset)
    safety=joint_inset_safety(cfg,settings)
    assert cfg==before and safety['profile']==profile
    assert safety['single_step_overshoot_bound_rad']==pytest.approx(speed/30)
    with pytest.raises(ValueError,match='内缩'):
        joint_inset_safety(cfg,dict(settings,joint_limit_inset=speed/30))
    arms=models();zero_errors=0
    # Both boundary directions, all three joints seen touching limits in the data.
    for side,joint,upper in [('right',1,False),('left',1,False),('left',5,True)]:
        m=arms[side];direction=1 if upper else -1;edge=m.limits[joint,int(upper)]
        for velocity in np.linspace(0,speed,21):
            for margin in [inset,0.]:
                q=q_home({side:m})[side];q[joint]=edge-direction*.3
                limiter=RateLimiter(q,safety['effective_speed_rad_s'],safety['accel_rad_s2'],m.limits)
                limiter.velocity[joint]=direction*velocity
                goal=q.copy();goal[joint]=edge-direction*margin
                try:
                    for _ in range(240):limiter.step(goal,1/30)
                except ValueError as exc:
                    assert margin==0 and 'deceleration would cross a joint limit' in str(exc)
                    zero_errors+=1
    assert zero_errors==63


@pytest.mark.parametrize('value,valid',[(-.05,True),(-.050001,False)])
def test_new_tolerance_boundary(value,valid):
    state,raw=chunk();raw[:,8]=value
    if valid:
        out=validate_actions(raw,14,models(),execute_steps=10,joint_limit_tolerance=defaults()['joint_limit_tolerance'],
                             joint_limit_inset=.015)
        assert out[0,8]==.015 and raw[0,8]==value
    else:
        with pytest.raises(PredictionRejected):
            validate_actions(raw,14,models(),joint_limit_tolerance=defaults()['joint_limit_tolerance'])


@pytest.mark.parametrize('mode',['sync','rtc'])
def test_both_paths_pass_distant_policy_goal_to_worker_for_limiting(streamed_controller,rtc_controller,recorded_motion,mode):
    controller,(_,received,script)=rtc_controller if mode=='rtc' else streamed_controller
    controller.settings['execute_steps']=10
    def reply(obs,index):
        result=rtc_reply(obs,index)
        # Too far from feedback even on the first row, but legal and continuous.
        result['actions'][:,0] += .45
        result['actions'][:,10]=obs['state'][10]-.13-np.arange(10)*.8/30
        return result
    script.append(reply)
    controller.start('Pour.',('left','right'),live=True,rtc=mode=='rtc',once=mode=='sync')
    if mode=='rtc':run_for(controller,.6)
    else:controller.thread.join(timeout=3)
    assert not controller.error and recorded_motion.applied
    assert recorded_motion.attempts[0][0]['left'][0] - received[0]['state'][0] == pytest.approx(.45)
    events=events_of(controller)
    assert not any(e['kind']=='prediction_rejected' for e in events)
    assert any(e['kind']=='joint_clipped' and e['first_row']+e['rows']==10 for e in events)
    safety=next(e for e in events if e['kind']=='joint_limit_safety')
    assert safety['profile']=='default' and safety['effective_speed_rad_s']==[.4]*6


def test_sync_50hz_interpolates_without_shortening_the_policy_prefix(streamed_controller, recorded_motion):
    controller, (_, _, script) = streamed_controller
    controller.settings.update(command_fps=50, execute_steps=5)

    def reply(obs, index):
        result = rtc_reply(obs, index)
        result['actions'][:, 0] += .02 * np.arange(10)
        result['actions'][:, 6] = .40 + .02 * np.arange(10)
        return result

    script.append(reply)
    controller.start('Pour.', ('left', 'right'), live=True, once=True)
    controller.thread.join(timeout=3)
    assert not controller.error and not controller.running
    events = events_of(controller)
    commands = [e for e in events if e['kind'] == 'action_request']
    raw = next(e['result']['actions'] for e in events if e['kind'] == 'policy_response')
    assert [e['sample_index'] for e in commands] == list(range(9))
    assert [e['step_index'] for e in commands] == [0, 0, 1, 1, 2, 3, 3, 4, 4]
    for command in commands:
        row = command['step_index']
        weight = command['sample_index'] * 30 % 50 / 50
        expected = raw[row][0] + weight * (raw[min(row + 1, 4)][0] - raw[row][0])
        assert command['target']['left'][0] == pytest.approx(expected)
        assert command['target']['left'][6] == pytest.approx(raw[row][6])
    assert (commands[-1]['monotonic_ns'] - commands[0]['monotonic_ns']) / 1e9 >= .145


@pytest.mark.parametrize('policy_fps', [30, 50])
def test_rtc_50hz_preserves_requested_model_timing(rtc_controller, recorded_motion, policy_fps):
    controller, (_, _, script) = rtc_controller
    controller.settings.update(fps=policy_fps, command_fps=50)

    def reply(obs, index):
        result = rtc_reply(obs, index)
        result['actions'][:, 0] += .012 * np.arange(10)
        return result

    script.append(reply)
    controller.start('Pour.', ('left', 'right'), live=True, rtc=True)
    run_for(controller, .9)
    assert not controller.error
    events = events_of(controller)
    first = next(e for e in events if e['kind'] == 'rtc_switch')
    commands = [e for e in events if e['kind'] == 'action_request' and e['request_id'] == first['request_id']]
    assert len(commands) >= 5 and commands[0]['step_index'] == 0
    raw = next(e['result']['actions'] for e in events if e['kind'] == 'policy_response'
               and e['request_id'] == first['request_id'])
    assert commands[0]['target']['left'][0] == pytest.approx(raw[0][0])
    if policy_fps == 50:
        for command in commands:
            assert 'sample_index' not in command
            assert command['target']['left'][0] == pytest.approx(raw[command['step_index']][0])
        return
    assert len({e['sample_index'] for e in commands}) == len(commands)
    interpolated = [e for e in commands[1:] if e['step_index'] + 1 < first['rows']
                    and e['sample_index'] * 30 % 50]
    assert interpolated
    for command in interpolated:
        row = command['step_index']
        assert raw[row][0] < command['target']['left'][0] < raw[row + 1][0]


def test_50hz_policy_sequence_sends_one_command_per_row(streamed_controller, recorded_motion):
    controller, (_, _, script) = streamed_controller
    controller.settings.update(fps=50, command_fps=50, execute_steps=5)
    script.append(rtc_reply)
    controller.start('Pour.', ('left', 'right'), live=True, once=True)
    controller.thread.join(timeout=3)
    assert not controller.error and not controller.running
    events = events_of(controller)
    commands = [e for e in events if e['kind'] == 'action_request']
    assert [e['step_index'] for e in commands] == list(range(5))
    assert all('sample_index' not in e for e in commands)
    safety = next(e for e in events if e['kind'] == 'joint_limit_safety')
    assert safety['dt_s'] == pytest.approx(.02)


def test_settings_roundtrip_vectors_and_target_delta():
    from PyQt5 import QtWidgets as W
    from x1_inference.gui import SettingsDialog
    app=W.QApplication.instance() or W.QApplication([])
    settings=defaults();dialog=SettingsDialog(settings,None)
    dialog.edits['inference_max_speed_rad_s'].setText('0.8,0.8,0.8,0.8,0.8,0.8')
    dialog.edits['inference_max_accel_rad_s2'].setText('3,3,3,3,3,3')
    dialog.edits['joint_limit_inset'].setValue(.03)
    dialog.edits['max_target_delta_rad'].setValue(.38)
    dialog.edits['command_fps'].setValue(50)
    result=dialog.value(settings)
    assert result['inference_max_speed_rad_s']==[.8]*6
    assert result['inference_max_accel_rad_s2']==[3.]*6
    assert result['max_target_delta_rad']==.38
    assert result['fps'] == 30 and result['command_fps'] == 50
    dialog.edits['fps'].setValue(50)
    assert dialog.value(settings)['fps'] == 50
    dialog.edits['inference_max_speed_rad_s'].setText('1,2')
    with pytest.raises(ValueError):dialog.value(settings)
    dialog.close()


@pytest.mark.parametrize('key,value',[('inference_max_speed_rad_s',1.501),('inference_max_accel_rad_s2',7.501)])
def test_over_training_cap_rejected_before_start(streamed_controller,recorded_motion,key,value):
    controller,_=streamed_controller
    controller.settings[key]=[value]*6
    with pytest.raises(ValueError,match='采集上限'):
        controller.start('Pour.',('left','right'),live=True)
    assert not controller.running and not recorded_motion.attempts


@pytest.mark.parametrize('command_fps,dt', [(0, 1/30), (50, 1/50)])
def test_sdk_worker_uses_inference_override_without_mutating_shared_limits(monkeypatch, command_fps, dt):
    from test_inference import sdk_wait_harness
    module,requests,stopped,lease,calls,joints,Robot,action,wait=sdk_wait_harness(monkeypatch)
    request=requests.get_nowait();original=deepcopy(request['config'])
    request['settings'].update(command_fps=command_fps,inference_trajectory='rate_limiter',inference_max_speed_rad_s=[.8,.7,.6,.5,.4,.3],
                               inference_max_accel_rad_s2=[3.,2.8,2.6,2.4,2.2,2.])
    requests.put(request);seen=[];events=[];base=module.RateLimiter
    class SpyLimiter(base):
        def __init__(self,position,speed,accel,limits):
            seen.append((list(speed),list(accel)))
            super().__init__(position,speed,accel,limits)
    monkeypatch.setattr(module,'RateLimiter',SpyLimiter)
    def emit(value):
        events.append(value)
        if value.get('connected'):requests.put(action(.2))
        if value.get('applied'):stopped.set()
    module.serve(requests,stopped,emit,lease)
    assert seen==[([.8,.7,.6,.5,.4,.3],[3.,2.8,2.6,2.4,2.2,2.])]
    target=next(c[2] for c in calls if isinstance(c,tuple) and c[0]=='joint')
    assert target[0]==pytest.approx(3. * dt**2)
    assert request['config']==original
    ack=next(e for e in events if e.get('event')=='joint_ack')
    assert ack['tracking_error_rad']==0 and ack['tracking_margin_rad']==.12
    assert ack['previous_command'][0]==ack['measured_before_rpc'][0]==0
    assert ack['target'][0]>0 and ack['feedback_source_timestamp_ns']>0
    assert ack['sample_dt_s'] == pytest.approx(dt)
