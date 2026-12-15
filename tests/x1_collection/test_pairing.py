import json
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from x1_data_collection.collector import Collector
from x1_data_collection.core import EpisodeWriter, SampleStore, load_config, validate_episode
from x1_data_collection.export import export_npz
from piper_x1_teleop.teleop.arm_pairing import leader_side_for


@pytest.fixture
def config(tmp_path):
    cfg=load_config();cfg.update(output_root=str(tmp_path),min_free_gb=.001,arm_pairing='cross_side',storage_format='legacy_files')
    return cfg


@pytest.mark.parametrize('pairing',['same_side','cross_side'])
def test_collector_routes_can_and_physical_provenance_together(config,monkeypatch,pairing):
    config['arm_pairing']=pairing
    class Remote:
        def __init__(self,*a):pass
        def start(self):pass
        def close(self):pass
    sources=[]
    class Piper:
        def __init__(self,side,spec,callback,on_error):
            self.side,self.spec,self.callback=side,spec,callback;sources.append(self)
        def start(self):
            physical=next(s for s,spec in config['arms'].items() if spec==self.spec)
            self.callback(dict(stream='piper_gripper/'+self.side,source_timestamp_ns=time.time_ns(),
                               opening_m=.07 if physical=='left' else .014,
                               interface=self.spec['interface'],usb_serial=self.spec['serial']),b'')
        def close(self):pass
    monkeypatch.setattr('x1_data_collection.collector.RemoteSource',Remote)
    monkeypatch.setattr('x1_data_collection.collector.PiperSource',Piper)
    monkeypatch.setattr('x1_data_collection.collector.calibrate_clock',lambda _:dict(offset_ns=0,uncertainty_s=.001))
    c=Collector(config)
    try:
        c.connect()
        for robot in ('left','right'):
            leader=leader_side_for(robot,pairing)
            source=next(s for s in sources if s.side==robot)
            assert source.spec==config['arms'][leader]
            sample=c.store.history['piper_gripper/'+robot][-1][0]
            assert sample['leader_side']==leader and sample['robot_side']==robot
            assert sample['arm_pairing']==pairing
            assert sample['opening_m']==pytest.approx(.07 if leader=='left' else .014)
        with pytest.raises(RuntimeError,match='断开'):c.set_arm_pairing('same_side')
        c.disconnect();c.set_arm_pairing('same_side')
        assert c.config['arm_pairing']=='same_side' and not c.store.history
    finally:c.close()


def test_wrong_or_missing_leader_provenance_blocks_cross_side_samples(config):
    store=SampleStore(config)
    base=dict(stream='piper_gripper/left',source_timestamp_ns=time.time_ns(),opening_m=.07)
    with pytest.raises(ValueError,match='物理主臂'):store.ingest(base)
    with pytest.raises(ValueError,match='侧别'):store.ingest(dict(base,leader_side='left'))
    with pytest.raises(ValueError,match='模式'):store.ingest(dict(base,leader_side='right',arm_pairing='same_side'))
    assert not store.history
    store.ingest(dict(base,leader_side='right',robot_side='left',arm_pairing='cross_side'))


def test_wrong_motion_direction_rejects_action_and_leader_samples(config):
    config['motion_direction']='mirror_lateral'
    store=SampleStore(config)
    for stream,value in [('piper_gripper/left',dict(opening_m=.07)),
                         ('piper_joints/left',dict(position=[0.]*6)),
                         ('arm_command/left',dict(position=[0.]*6))]:
        with pytest.raises(ValueError,match='运动方向'):
            store.ingest(dict(stream=stream,source_timestamp_ns=time.time_ns(),
                              leader_side='right',robot_side='left',motion_direction='native',**value))
    assert not store.history


def test_cross_side_episode_and_export_keep_robot_order_and_exchange_gripper_action(config):
    store=SampleStore(config);store.clock_uncertainty_s=.001
    writer=EpisodeWriter(config['output_root'],config,'左右交换示教',('left','right'),{})
    _,image=cv2.imencode('.png',np.zeros((12,12,3),np.uint8))
    start=time.time_ns()
    for i in range(config['fps']+3):
        now=start+round(i*1e9/config['fps']);stamp=now-20_000_000
        def add(stream,**data):return store.ingest(dict(stream=stream,source_timestamp_ns=stamp,**data))
        add('robot_state',data=dict(robot_state=0,error_msg=''))
        for robot in ('left','right'):
            leader=leader_side_for(robot,'cross_side')
            provenance=dict(leader_side=leader,robot_side=robot,arm_pairing='cross_side')
            add('arm_state/'+robot,names=[f'{robot}_arm_joint{j}' for j in range(1,7)],position=[.1]*6)
            add('gripper_state/'+robot,names=[robot+'_arm_gripper'],position=[.765])
            add('arm_command/'+robot,position=[.3 if robot=='left' else .4]*6,publisher_gid='sdk:test',**provenance)
            add('piper_joints/'+robot,position=[.2 if leader=='left' else -.2]*6,**provenance)
            add('piper_gripper/'+robot,opening_m=.07 if leader=='left' else .014,**provenance)
        for key in config['cameras']:
            store.ingest(dict(stream='camera/'+key,source_timestamp_ns=stamp,path=f'images/{key}/{stamp}.png'),image.tobytes())
        for items in store.history.values():
            meta,payload=items[-1];assert writer.submit('event',meta,payload)
        assert writer.submit('frame',store.frame(now))
    result=writer.close()
    assert result['usable'],result
    assert writer.meta['arm_pairing']=='cross_side'
    assert writer.meta['leader_by_robot_arm']==dict(left='right',right='left')
    with np.load(export_npz(writer.path),allow_pickle=False) as data:
        assert data['action'][:,0]==pytest.approx([.3]*(config['fps']+3))
        assert data['action'][:,7]==pytest.approx([.4]*(config['fps']+3))
        assert data['action'][:,6]==pytest.approx([.2]*(config['fps']+3))
        assert data['action'][:,13]==pytest.approx([1.]*(config['fps']+3))
    rows=[json.loads(line) for line in (writer.path/'frames.jsonl').read_text().splitlines()]
    rows[0]['sources']['piper_gripper/left']['leader_side']='left'
    (writer.path/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert any('主从对应关系' in x for x in validate_episode(writer.path,writer.meta)['errors'])


def test_pairing_is_passed_explicitly_to_follow_worker(tmp_path,monkeypatch):
    # Reuse the existing real-local-IPC exercise, adding an explicit mode check.
    import subprocess,sys
    from x1_data_collection.follow import FollowController
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(tmp_path))
    monkeypatch.setenv('PIPER_TELEOP_PYTHON',sys.executable)
    cfg=load_config();cfg['arm_pairing']='cross_side'
    cfg['motion_direction']='mirror_lateral'
    control=FollowController(cfg,Path(__file__).resolve().parents[2]/'x1_data_collection/config.json')
    native=subprocess.Popen;launched=[]
    script='''import sys,json
for line in sys.stdin:
 r=json.loads(line)
 if r['command']=='close':break
 print(json.dumps({'kind':'status','data':{'arms':{},'arm_pairing':'cross_side'}}),flush=True)
'''
    def spawn(args,**kwargs):
        launched.append(args);return native([sys.executable,'-u','-c',script],**kwargs)
    monkeypatch.setattr('x1_data_collection.follow.subprocess.Popen',spawn)
    try:
        control.start(('right',))
        index=launched[0].index('--arm-pairing')
        assert launched[0][index+1]=='cross_side'
        assert launched[0][launched[0].index('--motion-direction')+1]=='mirror_lateral'
        cfg['arm_pairing']='same_side'
        with pytest.raises(RuntimeError,match='完全断开'):control.start(('left',))
    finally:control.close()
