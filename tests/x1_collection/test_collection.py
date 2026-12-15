from copy import deepcopy
import json
from pathlib import Path
import struct
import time

import cv2
import numpy as np
import pytest

from x1_data_collection.core import EpisodeWriter, SampleStore, load_config, validate_episode
from x1_data_collection.export import export_npz


@pytest.fixture
def config(tmp_path):
    cfg = load_config()
    cfg['storage_format'] = 'legacy_files'  # Keep corruption tests covering legacy episodes too.
    cfg['arm_pairing'] = 'same_side'
    cfg['output_root'] = str(tmp_path)
    cfg['min_free_gb'] = .001
    return cfg


def populate(store, now, sides=('left','right'), age=.02):
    stamp = now-int(age*1e9)
    def add(stream, **data):
        return store.ingest(dict(stream=stream,source_timestamp_ns=stamp,**data))
    add('robot_state',data={'robot_state':0,'error_msg':''})
    for side in sides:
        add('arm_state/'+side,names=[f'{side}_arm_joint{i}' for i in range(1,7)],position=[.1]*6)
        add('arm_command/'+side,position=[.2]*6,publisher_gid='abc')
        add('gripper_state/'+side,names=[side+'_arm_gripper'],position=[.765])
        add('piper_gripper/'+side,opening_m=.03)
        add('piper_joints/'+side,position=[.4]*6)
    ok, image = cv2.imencode('.png',np.zeros((16,16,3),np.uint8))
    for key in store.config['cameras']:
        store.ingest(dict(stream='camera/'+key,source_timestamp_ns=stamp,path=f'images/{key}/{stamp}.png'),image.tobytes())


def prepared(config):
    store = SampleStore(config)
    store.clock_uncertainty_s = .001
    now = time.time_ns()
    populate(store,now)
    return store,now


def test_action_state_are_independent_and_grippers_are_normalized(config):
    store,now = prepared(config)
    frame = store.frame(now)
    grip = .03/config['gripper_full_open_m']
    assert frame['action'] == pytest.approx([.2]*6+[grip]+[.2]*6+[grip])
    assert frame['observation.state'] == pytest.approx([.1]*6+[.5]+[.1]*6+[.5])


def test_physical_piper_opening_above_full_open_calibration_is_still_recordable(config):
    store,now=prepared(config)
    store.ingest(dict(stream='piper_gripper/left',source_timestamp_ns=now-1,opening_m=.1))
    assert store.frame(now)['action'][6]==1.
    assert store.history['piper_gripper/left'][-1][0]['opening_m']==.1


def test_gripper_state_small_closed_zero_offset_is_accepted_and_clamped(config):
    store,now=prepared(config)
    store.ingest(dict(stream='gripper_state/right',source_timestamp_ns=now-1,
                      names=['right_arm_gripper'],position=[-0.0654]))
    assert store.frame(now)['observation.state'][13]==0.
    with pytest.raises(ValueError,match='夹爪开度越界'):
        store.ingest(dict(stream='gripper_state/right',source_timestamp_ns=now-1,
                          names=['right_arm_gripper'],position=[-0.2]))


def test_managed_sdk_targets_do_not_mix_with_external_ros_targets(config):
    from x1_data_collection.collector import Collector
    c=Collector(config)
    try:
        c.set_sdk_actions(True)
        now=time.time_ns()
        c.ingest(dict(stream='arm_command/left',source_timestamp_ns=now,position=[.2]*6,publisher_gid='sdk:test'),b'')
        c.ingest(dict(stream='arm_command/left',source_timestamp_ns=None,remote_receive_ns=now+1,
                      remote_ros_now_ns=now+1,position=[.9]*6,publisher_gid='other'),b'')
        assert c.store.history['arm_command/left'][-1][0]['position']==[.2]*6
        assert c.store.history['ros_arm_command/left'][-1][0]['position']==[.9]*6
        c.set_sdk_actions(False)
        assert 'arm_command/left' not in c.store.history
    finally:c.close()


def test_missing_action_never_falls_back_to_state(config):
    store,now = prepared(config)
    del store.history['arm_command/right']
    with pytest.raises(ValueError,match='arm_command/right'):
        store.frame(now)


def test_one_arm_does_not_require_other_leader(config):
    store = SampleStore(config)
    store.clock_uncertainty_s = .001
    now = time.time_ns()
    populate(store,now,('left',))
    assert len(store.frame(now,('left',))['action']) == 7


def test_causal_selection_rejects_future_samples(config):
    store,now = prepared(config)
    old = store.frame(now)['action']
    store.ingest(dict(stream='arm_command/left',source_timestamp_ns=now+10**9,position=[.9]*6))
    assert store.frame(now)['action'] == old


def test_stale_source_blocked(config):
    store,now = prepared(config)
    with pytest.raises(ValueError,match='过期'):
        store.frame(now+10**9)


def test_camera_skew_blocked(config):
    store,now = prepared(config)
    sample,_ = store.history['camera/head'][-1]
    sample['aligned_timestamp_ns'] = now-int(.18e9)
    with pytest.raises(ValueError,match='时间差'):
        store.frame(now)


def test_camera_alignment_uses_real_history_within_existing_limits(config):
    store=SampleStore(config);store.clock_uncertainty_s=.001
    now=time.time_ns()
    populate(store,now,age=.18)
    for key in ('left_wrist','right_wrist'):
        store.ingest(dict(stream='camera/'+key,source_timestamp_ns=now-int(.01e9),
                          path=f'images/{key}/new.png'),b'new')
    frame=store.frame(now)
    stamps=[frame['sources']['camera/'+key]['aligned_timestamp_ns'] for key in config['cameras']]
    assert max(stamps)-min(stamps)<=config['max_camera_skew_s']*1e9
    assert all(0 <= (now-stamp)/1e9 <= config['camera_max_age_s'] for stamp in stamps)
    assert frame['images']['left_wrist']!= 'images/left_wrist/new.png'
    assert frame['sources']['camera/left_wrist'] in [sample for sample,_ in store.history['camera/left_wrist']]
    with pytest.raises(ValueError,match='过期'):
        store.frame(now+int(.04e9))


@pytest.mark.parametrize('bad',[float('nan'),float('inf')])
def test_nonfinite_action_rejected(config,bad):
    store = SampleStore(config)
    with pytest.raises(ValueError,match='有限数'):
        store.ingest(dict(stream='arm_command/left',source_timestamp_ns=time.time_ns(),position=[bad]*6))


def test_wrong_joint_order_rejected(config):
    store = SampleStore(config)
    with pytest.raises(ValueError,match='顺序'):
        store.ingest(dict(stream='arm_state/left',source_timestamp_ns=time.time_ns(),names=['wrong']*6,position=[0]*6))


def test_remote_clock_translation_and_stale_header(config):
    store = SampleStore(config)
    store.offset_ns = 50_000_000
    now = time.time_ns()
    result = store.ingest(dict(stream='arm_command/left',source_timestamp_ns=None,
        remote_receive_ns=now+50_000_000,remote_ros_now_ns=now+50_000_000,position=[.2]*6))
    assert result['aligned_timestamp_ns']==now
    with pytest.raises(ValueError,match='过期'):
        store.ingest(dict(stream='camera/head',source_timestamp_ns=now-10**9,
            remote_receive_ns=now,remote_ros_now_ns=now))


def test_clock_uncertainty_and_robot_protection_block(config):
    store,now = prepared(config)
    store.clock_uncertainty_s = .5
    with pytest.raises(ValueError,match='时钟'):
        store.frame(now)
    store.clock_uncertainty_s = .001
    store.history['robot_state'][-1][0]['data']['robot_state'] = 7
    with pytest.raises(ValueError,match='保护'):
        store.frame(now)


def make_episode(config):
    store = SampleStore(config)
    store.clock_uncertainty_s = .001
    writer = EpisodeWriter(config['output_root'],config,'倒入配料',('left','right'),{})
    start = time.time_ns()
    for i in range(config['fps']+3):
        now = start+round(i*1e9/config['fps'])
        populate(store,now)
        for items in store.history.values():
            meta,payload = items[-1]
            assert writer.submit('event',meta,payload)
        assert writer.submit('frame',store.frame(now))
    result = writer.close()
    return writer,result


def test_roundtrip_disk_validation_and_npz(config):
    writer,result = make_episode(config)
    assert result['usable']
    target = export_npz(writer.path)
    with np.load(target,allow_pickle=False) as data:
        assert data['action'].shape==(33,14)
        assert data['observation.state'].dtype==np.float32
        assert not np.array_equal(data['action'],data['observation.state'])
        assert data['task'].item()=='倒入配料'
        assert all((writer.path/p).is_file() for p in data['observation.images.front'])


def test_corrupted_image_and_forged_action_fail_validation(config):
    writer,_ = make_episode(config)
    rows = [json.loads(l) for l in (writer.path/'frames.jsonl').open()]
    rows[0]['action'] = rows[0]['observation.state']
    (writer.path/rows[0]['images']['head']).unlink()
    (writer.path/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    check = validate_episode(writer.path,writer.meta)
    assert '帧图像缺失' in check['errors']
    assert '动作与独立控制目标不一致' in check['errors']
    with pytest.raises(ValueError,match='验证失败'):
        export_npz(writer.path)


def test_short_and_rejected_episode_not_exportable(config):
    writer = EpisodeWriter(config['output_root'],config,'test',('left',),{})
    result = writer.close('unusable','Piper 断流')
    assert not result['usable']
    assert 'Piper 断流' in json.loads((writer.path/'validation.json').read_text())['errors']
    with pytest.raises(ValueError,match='可训练'):
        export_npz(writer.path)


def test_writer_overflow_marks_unusable(config):
    writer = EpisodeWriter(config['output_root'],config,'test',('left',),{})
    import queue
    original = writer.queue.put_nowait
    writer.queue.put_nowait = lambda *_: (_ for _ in ()).throw(queue.Full())
    assert not writer.submit('event',{'stream':'test'})
    writer.queue.put_nowait = original
    result = writer.close()
    assert not result['usable']
    assert '队列' in result['stop_reason']


def test_selected_source_loss_automatically_preserves_unusable_episode(config,monkeypatch):
    from x1_data_collection.collector import Collector
    monkeypatch.setattr('x1_data_collection.collector.calibrate_clock',lambda _: {'offset_ns':0,'uncertainty_s':.001})
    config['fps'] = 60
    collector = Collector(config)
    collector.connected = True
    now = time.time_ns()
    collector.store.clock_uncertainty_s = .001
    populate(collector.store,now-int(config['alignment_delay_s']*1e9),sides=('left',))
    collector.start_episode('Test stream interruption',('left',))
    path = collector.writer.path
    collector.error('piper_gripper/left','设备断开')
    deadline = time.monotonic()+3
    while time.monotonic()<deadline:
        if (path/'validation.json').exists():
            break
        time.sleep(.01)
    collector.close()
    meta = json.loads((path/'episode.json').read_text())
    assert meta['status']=='complete' and meta['usable']==False
    assert '设备断开' in meta['stop_reason']


def test_unselected_arm_error_does_not_stop_single_arm_episode(config,monkeypatch):
    from x1_data_collection.collector import Collector
    monkeypatch.setattr('x1_data_collection.collector.calibrate_clock',lambda _: {'offset_ns':0,'uncertainty_s':.001})
    collector = Collector(config)
    collector.connected = True
    collector.store.clock_uncertainty_s = .001
    populate(collector.store,time.time_ns()-int(config['alignment_delay_s']*1e9),sides=('left',))
    collector.start_episode('Test the left arm',('left',))
    collector.error('piper_gripper/right','未连接')
    assert collector.failure==''
    collector.close()


def test_disk_error_still_writes_validation_and_incomplete_status_is_not_exportable(config):
    writer = EpisodeWriter(config['output_root'],config,'磁盘故障测试',('left',),{})
    writer.submit('event',dict(stream='camera/head',path='missing_directory/no.png'),b'test')
    deadline = time.monotonic()+2
    while not writer.error and time.monotonic()<deadline:
        time.sleep(.01)
    meta = writer.close()
    assert not meta['usable'] and '写盘失败' in meta['stop_reason']
    assert (writer.path/'validation.json').exists()


def test_collector_recording_with_preroll_images_roundtrips(config,monkeypatch):
    from x1_data_collection.collector import Collector
    monkeypatch.setattr('x1_data_collection.collector.calibrate_clock',lambda _: {'offset_ns':0,'uncertainty_s':.001})
    c = Collector(config)
    c.connected = True
    c.store.clock_uncertainty_s = .001
    def feed(now):
        staging = SampleStore(config)
        populate(staging,now)
        for items in staging.history.values():
            meta,payload = items[-1]
            meta = dict(meta)
            if meta['stream'].startswith('camera/'):
                meta['suffix'] = '.png'
            c.ingest(meta,payload)
    now = time.time_ns()
    for i in range(31):
        feed(now-10**9+round(i*1e9/30))
    c.start_episode('Record a complete buffered episode',('left','right'))
    path = c.writer.path
    deadline = time.monotonic()+1.2
    while time.monotonic()<deadline:
        feed(time.time_ns())
        time.sleep(.02)
    result = c.stop_episode()
    c.close()
    assert result['usable'], (path/'validation.json').read_text()
    assert result['frames']>=30
    assert json.loads((path/'episode.json').read_text())['task_language']=='en'
    assert export_npz(path).exists()
