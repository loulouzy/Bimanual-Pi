"""Assignment tests use simulated CAN and SDK; no hardware motion."""
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import time

import numpy as np
import pytest

from teleop.arm_pairing import ARM_PAIRINGS, leader_side_for, pairing_label, save_arm_pairing
from teleop.dual_live import DualLiveSession, SharedX1Connection, load_dual_live_config
from test_dual_live import FakeRobot, Reader, close, wait_for, fake_adapter_identity

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config_file(tmp_path):
    data=json.loads((PROJECT/'config.dual-live.json').read_text())
    data['arm_pairing']='same_side'
    data['motion_direction']='native'
    data['base_config']=str(PROJECT/'config.left-live-wired.json')
    data['arms']={side:dict(interface='fake_'+side,serial=side.upper()) for side in ('left','right')}
    path=tmp_path/'dual.json';path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize('mode',['legacy','ruckig'])
@pytest.mark.parametrize('pairing',['same_side','cross_side'])
def test_loader_changes_only_leader_assignment_and_keeps_robot_specific_model(config_file,mode,pairing):
    before=json.loads(config_file.read_text())
    cfg=load_dual_live_config(config_file,mode,arm_pairing=pairing)
    assert cfg.arm_pairing==pairing
    for robot,c in cfg.configs.items():
        source=leader_side_for(robot,pairing)
        assert c.side==robot and c.leader_can_interface=='fake_'+source
        assert c.leader_can_serial==source.upper()
        assert c.mapping_mode=='absolute' and c.trajectory_mode==mode
        assert c.leader_reference_rad==c.follower_reference_rad==(0.,)*6
    assert json.loads(config_file.read_text())==before  # Loading never rewrites physical identities.


def test_saved_mode_is_validated_and_preserves_physical_can_identities(config_file):
    before=json.loads(config_file.read_text())
    save_arm_pairing(config_file,'cross_side')
    cfg=load_dual_live_config(config_file)
    assert cfg.arm_pairing=='cross_side'
    after=json.loads(config_file.read_text())
    assert after['arms']==before['arms'] and after['base_config']==before['base_config']
    assert after['arm_pairing']=='cross_side'
    with pytest.raises(ValueError):save_arm_pairing(config_file,'mirror_angles')
    assert json.loads(config_file.read_text())==after


@pytest.mark.parametrize('pairing',['same_side','cross_side'])
def test_joints_and_grippers_follow_the_same_physical_master(config_file,pairing,monkeypatch):
    import x2robot.sdk as sdk
    cfg=load_dual_live_config(config_file,arm_pairing=pairing)
    targets={side:[] for side in ('left','right')}
    for side,name in (('left','LeftGripperControllerStub'),('right','RightGripperControllerStub')):
        def factory(channel,s=side):
            return SimpleNamespace(get_position=lambda **kw:SimpleNamespace(position=0.),
                set_position=lambda msg,**kw:(targets[s].append(msg.position) or SimpleNamespace(is_success=True)))
        monkeypatch.setattr(sdk,name,factory)
    transport=SharedX1Connection(cfg);transport.robot=FakeRobot()
    s=DualLiveSession(cfg,transport=transport,reader_factory=Reader,verify_devices=False)
    s.connect()
    try:
        wait_for(lambda:all(r.reader is not None and r.feedback is not None for r in s.runtimes.values()))
        readers={c.leader_can_interface:s.runtimes[side].reader for side,c in cfg.configs.items()}
        readers['fake_left'].emit(q=(.2,.8,-1.,0.,0.,0.))
        readers['fake_left'].on_gripper(.07,time.monotonic())
        readers['fake_right'].emit(q=(-.2,.7,-1.,0.,0.,0.))
        readers['fake_right'].on_gripper(.014,time.monotonic())
        s.request_follow()
        wait_for(lambda:all(len(v)>2 for v in transport.robot.sent.values()) and all(targets.values()))
        for robot in ('left','right'):
            source=leader_side_for(robot,pairing)
            assert np.sign(transport.robot.sent[robot][-1][0])==(1 if source=='left' else -1)
            assert targets[robot][-1]==pytest.approx(1.53 if source=='left' else .306)
            assert s.runtimes[robot].backend.controlled_side==robot
            assert s.status()['arms'][robot]['leader_side']==source
        assert s.status()['arm_pairing']==pairing
    finally:close(s)
    rows=[json.loads(x) for x in Path(s.runtimes['left'].event_log.path).read_text().splitlines()]
    route=next(x for x in rows if x['event']=='arm_pairing')
    assert route['leader_side']==leader_side_for('left',pairing) and route['robot_side']=='left'


def test_single_robot_arm_waits_for_its_assigned_master_only(config_file):
    cfg=load_dual_live_config(config_file,arm_pairing='cross_side')
    transport=SharedX1Connection(cfg);transport.robot=FakeRobot()
    s=DualLiveSession(cfg,transport=transport,reader_factory=Reader,verify_devices=False)
    s.connect()
    try:
        wait_for(lambda:all(r.reader is not None and r.feedback is not None for r in s.runtimes.values()))
        s.request_follow(('left',))
        s.runtimes['right'].reader.emit()  # Physical LEFT leader is not assigned to robot left.
        time.sleep(.04)
        assert not any(transport.robot.sent.values())
        s.runtimes['left'].reader.emit()
        wait_for(lambda:len(transport.robot.sent['left'])>1)
        assert not transport.robot.sent['right']
    finally:close(s)


@pytest.mark.skipif(not os.environ.get('DISPLAY'),reason='Tk display required')
def test_gui_switch_requires_complete_disconnect_and_never_starts_following(config_file):
    import tkinter as tk
    from teleop.dual_live_gui import DualLiveApp
    class Session:
        def __init__(self,cfg):
            self.config=cfg;self.closed_event=threading.Event();self.closing=False;self.close_error='';self.calls=[]
        def connect(self):self.calls.append('connect')
        def request_follow(self,sides):self.calls.append(('follow',sides))
        def status(self):return dict(arms={},failure_reason='',wait_reason='')
        def close(self):self.closing=True;self.calls.append('close')
    root=tk.Tk();root.withdraw();app=DualLiveApp(root,config_file,session_factory=Session)
    try:
        app.pairing.set(pairing_label('cross_side'));app.change_pairing()
        assert app._pairing_mode=='cross_side' and app.session is None
        assert 'Piper 右主臂' in app.arm_panels['left']['text']
        app.connect();app.refresh()
        s=app.session
        assert s.config.arm_pairing=='cross_side' and s.calls==['connect']
        assert str(app.pairing_control['state'])=='disabled'
        app.pairing.set(pairing_label('same_side'));app.change_pairing()
        assert app._pairing_mode=='cross_side' and app.pairing.get()==pairing_label('cross_side')
        app.disconnect();app.pairing.set(pairing_label('same_side'));app.change_pairing()
        assert app._pairing_mode=='cross_side'  # Closing alone is not a completed command fence.
        s.closed_event.set()
        app.pairing.set(pairing_label('same_side'));app.change_pairing();app.refresh()
        assert app._pairing_mode=='same_side'
        assert str(app.pairing_control['state'])=='readonly'
        assert not any(isinstance(c,tuple) for c in s.calls)
        assert load_dual_live_config(config_file).arm_pairing=='same_side'
    finally:root.destroy()
