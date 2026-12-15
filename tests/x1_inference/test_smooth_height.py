import json
from pathlib import Path
from types import SimpleNamespace
import threading
import time
import numpy as np
import pytest

from x1_inference.core import defaults,models,joint_inset_safety,inference_motion_limits
from x1_inference.motion_worker import new_planner
from x1_inference.height import check_lift,LiftConfirmationRequired
from x1_inference.scene import overlay,reference_frame,letterbox
from test_inference import (policy_server,streamed_controller,recorded_motion,q_home,sdk_wait_harness,pump_until)


def snapshot(position=.304,**kwargs):
    return dict(status='ok',position_m=position,read_at_ns=time.time_ns(),robot_address='test',**kwargs)


def test_ruckig_defaults_and_braking_distance_diagnostic():
    s=dict(defaults(),inference_max_speed_rad_s=[1.5]*6,inference_max_accel_rad_s2=[7.5]*6,joint_limit_inset=.055)
    cfg=dict(max_speed_rad_s=[.4]*6,max_accel_rad_s2=[1.2]*6)
    proof=joint_inset_safety(cfg,s)
    assert s['inference_trajectory']=='ruckig' and s['denoise_steps']==10 and s['rtc_default_enabled']
    assert proof['braking_distance_zero_acceleration_rad']==pytest.approx([.225]*6)
    assert not proof['inset_is_braking_distance'] and 'exact_polynomial' in proof['guard']
    with pytest.raises(ValueError):inference_motion_limits(cfg,dict(s,inference_max_jerk_rad_s3=[76]*6))


@pytest.mark.parametrize('side,j,upper',[('right',1,False),('left',1,False),('left',5,True)])
def test_ruckig_retarget_path_and_jerk_and_ack_state(side,j,upper):
    from piper_x1_teleop.teleop.trajectory import trajectory_position_bounds
    s=dict(defaults(),inference_max_speed_rad_s=[1.5]*6,inference_max_accel_rad_s2=[7.5]*6,joint_limit_inset=.055)
    motion=inference_motion_limits(dict(max_speed_rad_s=[.4]*6,max_accel_rad_s2=[1.2]*6),s)
    model=models()[side];q=np.mean(model.limits,axis=1);direction=1 if upper else -1
    edge=model.limits[j,int(upper)];q[j]=edge-direction*.3
    planner=new_planner(q,motion,model.limits);previous_a=np.zeros(6)
    for k in range(150):
        target=q.copy();target[j]=edge-direction*(.055 if k<40 or k>90 else .25)
        before=(planner.position.copy(),planner.velocity.copy(),planner.acceleration.copy())
        step=planner.propose(target,1/30)
        # Unsent/rejected proposal does not move the ACKed planning state.
        for old,current in zip(before,[planner.position,planner.velocity,planner.acceleration]):np.testing.assert_array_equal(old,current)
        assert np.max(np.abs(step.acceleration-previous_a))<=75/30+1e-7
        bounds=trajectory_position_bounds(step._continuation.trajectory,step._continuation.held_axes,step._continuation.hold_position) if step._continuation else np.c_[step.position,step.position]
        assert np.all(bounds[:,0]>=model.limits[:,0]-1e-8) and np.all(bounds[:,1]<=model.limits[:,1]+1e-8)
        planner.commit(step);previous_a=step.acceleration


def test_sdk_ruckig_commits_after_ack_and_failure_keeps_previous_state(monkeypatch):
    module,requests,stopped,lease,calls,joints,Robot,action,wait=sdk_wait_harness(monkeypatch)
    first=requests.get_nowait();first['settings']['inference_trajectory']='ruckig';requests.put(first)
    made=[];factory=module.new_planner
    def create(*args):p=factory(*args);made.append(p);return p
    monkeypatch.setattr(module,'new_planner',create)
    def fail(self,side,q):raise RuntimeError('joint RPC failed')
    monkeypatch.setattr(Robot,'send_joints',fail)
    def emit(value):
        if value.get('connected'):requests.put(action(.2))
    with pytest.raises(RuntimeError,match='joint RPC failed'):module.serve(requests,stopped,emit,lease)
    assert len(made)==1 and made[0].position[0]==0 and made[0].velocity[0]==0 and made[0].acceleration[0]==0


def test_height_gate_requires_fresh_matching_confirmation(monkeypatch):
    import x1_inference.height as h
    monkeypatch.setattr(h,'read_lift_snapshot',lambda _:snapshot(.32))
    with pytest.raises(LiftConfirmationRequired) as caught:check_lift({},defaults())
    approved=caught.value.report
    assert approved['warning'] and not approved['confirmed']
    assert check_lift({},defaults(),approved)['confirmed']
    monkeypatch.setattr(h,'read_lift_snapshot',lambda _:snapshot(.322))
    with pytest.raises(LiftConfirmationRequired):check_lift({},defaults(),approved)
    monkeypatch.setattr(h,'read_lift_snapshot',lambda _:snapshot(.32))
    with pytest.raises(LiftConfirmationRequired):check_lift({},defaults(),dict(approved,read_at_ns=time.time_ns()-31_000_000_000))
    with pytest.raises(LiftConfirmationRequired):check_lift({},dict(defaults(),lift_reference_m=.305),approved)


def test_unknown_height_is_not_accepted_as_aligned(monkeypatch):
    import x1_inference.height as h
    monkeypatch.setattr(h,'read_lift_snapshot',lambda _:dict(status='unknown',position_m=None,error='RPC down',read_at_ns=time.time_ns()))
    with pytest.raises(LiftConfirmationRequired) as e:check_lift({},defaults())
    assert e.value.report['warning'] and e.value.report['position_m'] is None
    assert check_lift({},defaults(),e.value.report)['confirmed']


@pytest.mark.parametrize('position,warning',[(.309,False),(.30901,True),(.299,False),(.29899,True)])
def test_height_five_mm_threshold(monkeypatch,position,warning):
    import x1_inference.height as h
    monkeypatch.setattr(h,'read_lift_snapshot',lambda _:snapshot(position))
    if warning:
        with pytest.raises(LiftConfirmationRequired):check_lift({},defaults())
    else:assert not check_lift({},defaults())['warning']


def test_controller_height_before_motion_and_rollout_records_confirmation(streamed_controller,recorded_motion,monkeypatch):
    import x1_inference.height as h
    c,_=streamed_controller
    monkeypatch.setattr(h,'read_lift_snapshot',lambda _:snapshot(.32))
    with pytest.raises(LiftConfirmationRequired) as e:c.start('Pour.',('left','right'),live=True,once=True)
    assert not recorded_motion.attempts and not c.running
    c.start('Pour.',('left','right'),live=True,once=True,lift_approval=e.value.report)
    c.thread.join(3)
    assert not c.error
    meta=json.loads(Path(c.latest_rollout,'rollout.json').read_text())
    assert meta['lift_start']['position_m']==.32 and meta['lift_start']['confirmed']


def test_pause_during_height_preflight_cannot_start_motion(streamed_controller,recorded_motion,monkeypatch):
    import x1_inference.height as h
    c,_=streamed_controller;cancel=threading.Event()
    def read(_):cancel.set();return snapshot()
    monkeypatch.setattr(h,'read_lift_snapshot',read)
    with pytest.raises(RuntimeError,match='已取消'):c.start('Pour.',('left','right'),live=True,preflight_cancel=cancel)
    assert not c.running and not recorded_motion.attempts


def test_scene_native_reference_and_mix_no_hardware(tmp_path, monkeypatch):
    import cv2
    from x1_inference import initial_pose, scene
    raw = tmp_path / 'raw_ep'
    (raw / 'images').mkdir(parents=True)
    native = np.full((720, 1280, 3), 42, np.uint8)
    ok, buf = cv2.imencode('.png', native)
    assert ok
    (raw / 'images' / 'head_0.png').write_bytes(buf.tobytes())
    (raw / 'metadata.json').write_text(json.dumps({'storage_format': 'legacy_files'}))
    (raw / 'frames.jsonl').write_text(json.dumps({
        'timestamp_ns': 123456789,
        'images': {'head': 'images/head_0.png'},
    }) + '\n')
    ds = tmp_path / 'dataset'
    ds.mkdir()
    (ds / 'x1_editor_conversion.json').write_text(json.dumps({
        'episodes': [{'episode_index': 33, 'source': str(raw), 'first_timestamp_ns': 123456789}],
    }))
    poses_data = json.loads(initial_pose.POSES.read_text())
    poses_data['dataset'] = str(ds)
    poses_file = tmp_path / 'initial_poses.json'
    poses_file.write_text(json.dumps(poses_data))
    monkeypatch.setattr(scene, 'POSES', poses_file)
    monkeypatch.setattr(initial_pose, 'POSES', poses_file)
    frame, meta = reference_frame('Pour the soda water into the cup using both arms.')
    assert frame.shape == (720, 1280, 3) and meta['episode_index'] == 33 and meta['pixels'] == 'native'
    a=np.full((5,6,3),100,np.uint8);b=np.zeros_like(a)
    assert np.all(overlay(a,b,.5)==50)
    with pytest.raises(ValueError):overlay(a,np.zeros((6,6,3),np.uint8),.5)
    assert letterbox(np.ones((720,1280,3),np.uint8)).shape==(224,224,3)


def test_readonly_lift_worker_only_calls_get(monkeypatch):
    from x1_data_collection.lift_worker import read_position
    calls=[]
    class Lift:
        def get_lift_position(self,timeout):calls.append(timeout);return SimpleNamespace(position=.304)
    assert read_position(Lift())==.304 and calls==[.5]
    with pytest.raises(ValueError):read_position(SimpleNamespace(get_lift_position=lambda **k:SimpleNamespace(position=float('nan'))))


def test_lift_movement_only_issues_lift_rpc_and_is_cancelable():
    from x1_inference.lift_worker import execute_lift
    from x1_inference.motion_worker import InputLease
    from x2robot.sdk import LiftPosition
    stopped=threading.Event();lease=InputLease();events=[];calls=[]
    class Lift:
        position=.32
        def get_lift_position(self,timeout):return SimpleNamespace(position=self.position)
        def set_lift_position(self,message,timeout):
            calls.append(message.position);self.position=message.position
            return SimpleNamespace(is_success=True)
    robot=SimpleNamespace(activate=lambda go:go())
    result=execute_lift(robot,Lift(),.304,stopped,lease,events.append)
    assert calls==[.304] and result['position_m']==.304
    assert [e['event'] for e in events].count('lift_position')==3
    calls.clear();events.clear();lift=Lift()
    def emit(e):
        events.append(e)
        if e['event']=='lift_command_ack':stopped.set()
    with pytest.raises(RuntimeError,match='已取消'):execute_lift(robot,lift,.304,stopped,lease,emit)
    assert calls==[.304,.304] and events[-1]['event']=='lift_cancel_hold_ack'


def test_gui_height_confirmation_decline_never_starts_operation(tmp_path,monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_inference import gui
    monkeypatch.setattr(gui,'SETTINGS',tmp_path/'settings.json')
    app=W.QApplication.instance() or W.QApplication([]);w=gui.Window(settings=dict(weights_root=str(tmp_path)))
    calls=[]
    def op(approval):
        calls.append(approval);raise LiftConfirmationRequired(dict(snapshot(.32),reference_m=.304,tolerance_m=.005,delta_m=.016,warning=True))
    monkeypatch.setattr(W.QMessageBox,'question',lambda *args:W.QMessageBox.No)
    w.height_operation('prepare',op)
    pump_until(app,lambda:len(calls)==1 and not w.busy)
    assert calls==[None] and not w.controller.running and not w.controller.lift_report.get('confirmed',False)
    w.closed=True;w.close()


def test_gui_settings_roundtrip_ruckig_height_precision():
    from PyQt5 import QtWidgets as W
    from x1_inference.gui import SettingsDialog
    app=W.QApplication.instance() or W.QApplication([]);s=defaults();d=SettingsDialog(s,None)
    result=d.value(s)
    assert result['lift_reference_m']==.304 and result['lift_warning_tolerance_m']==.005
    assert result['inference_trajectory']=='ruckig' and result['inference_max_jerk_rad_s3']==[75.]*6
    d.close()


def test_motion_metrics_distinguish_2hz_from_steady_motion():
    from x1_inference.motion_analysis import metrics
    t=np.arange(1200)/30
    moving=np.zeros((len(t),6));moving[:,0]=.1*np.sin(2*np.pi*2*t)
    steady=np.zeros_like(moving);steady[:,0]=.1*t
    a=metrics(t,moving)['filtered_7frames'][0];b=metrics(t,steady)['filtered_7frames'][0]
    assert a['speed_reversals_per_s']>3.8 and b['speed_reversals_per_s']==0
    assert a['pulse_2hz_velocity_amplitude_rad_s']>.7 and b['pulse_2hz_velocity_amplitude_rad_s']<1e-5


def test_motion_analysis_excludes_intervention_without_joining_gaps():
    from x1_inference.motion_analysis import metrics
    t=np.arange(300)/30;q=np.zeros((len(t),6));q[t>=5,0]=.2
    full=metrics(t,q)['filtered_7frames'][0]['acceleration_step_rad_s2']['max']
    masked=metrics(t,q,exclude=[(4.7,5.3)])['filtered_7frames'][0]['acceleration_step_rad_s2']['max']
    assert full>1 and masked<1e-8
    with pytest.raises(ValueError):metrics(t,q,exclude=[(0,20)])


def test_paused_height_confirmation_and_declined_lift_button_never_move(tmp_path,monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_inference import gui
    monkeypatch.setattr(gui,'SETTINGS',tmp_path/'settings.json')
    app=W.QApplication.instance() or W.QApplication([]);w=gui.Window(settings=dict(weights_root=str(tmp_path)))
    w.preparation_cancel.set()
    monkeypatch.setattr(W.QMessageBox,'question',lambda *args:pytest.fail('paused preflight must not ask to continue'))
    w.worker_done('prepare',LiftConfirmationRequired(dict(snapshot(.32),reference_m=.304,tolerance_m=.005,delta_m=.016,warning=True)))
    monkeypatch.setattr(W.QMessageBox,'question',lambda *args:W.QMessageBox.No)
    monkeypatch.setattr(w.controller,'move_lift_to_reference',lambda *args:pytest.fail('must not move on decline'))
    w.move_lift()
    assert w.controller.motion is None and not w.controller.running
    w.closed=True;w.close()


def test_lift_feedback_guard_fails_before_mode_change_or_lift_command():
    from x1_inference.lift_worker import execute_lift
    from x1_inference.motion_worker import InputLease
    calls=[]
    robot=SimpleNamespace(activate=lambda *_:calls.append('activate'))
    lift=SimpleNamespace(get_lift_position=lambda **k:calls.append('read'),set_lift_position=lambda *a,**k:calls.append('move'))
    def guard():raise RuntimeError('robot protective stop')
    with pytest.raises(RuntimeError,match='protective stop'):
        execute_lift(robot,lift,.304,threading.Event(),InputLease(),lambda e:None,feedback_check=guard)
    assert not calls
