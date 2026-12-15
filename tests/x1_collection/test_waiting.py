import json
import time

import numpy as np
import pytest

from x1_data_collection.core import EpisodeWriter, HOLDABLE_PREFIXES, SampleStore, load_config, validate_episode
from x1_data_collection.collector import Collector
from x1_data_collection.export import export_npz
from tests.x1_collection.test_collection import populate


@pytest.fixture
def config(tmp_path):
    cfg=load_config()
    cfg['storage_format']='legacy_files'
    cfg['arm_pairing']='same_side'  # Waiting tests use the same-side synthetic source fixture.
    cfg['output_root']=str(tmp_path)
    cfg['min_free_gb']=.001
    return cfg


def observations(store,now):
    stage=SampleStore(store.config)
    populate(stage,now)
    for stream,items in stage.history.items():
        if not stream.startswith(HOLDABLE_PREFIXES):
            meta,payload=items[-1]
            store.ingest(meta,payload)


def waiting_store(config,now):
    store=SampleStore(config)
    store.clock_uncertainty_s=.001
    populate(store,now-int(60e9))
    observations(store,now)
    return store


def test_long_wait_preserves_original_command_and_leader_timestamps(config):
    now=time.time_ns()
    store=waiting_store(config,now)
    originals={s:items[-1][0]['aligned_timestamp_ns'] for s,items in store.history.items()
               if s.startswith(HOLDABLE_PREFIXES)}
    frame=store.frame(now)
    assert set(frame['held_sources'])==set(originals)
    assert frame['action'][:6]==[.2]*6
    assert frame['observation.state'][:6]==[.1]*6
    for stream,stamp in originals.items():
        assert frame['sources'][stream]['aligned_timestamp_ns']==stamp
        assert frame['held_sources'][stream]['age_s']>60


def test_resumed_commands_are_selected_causally_after_wait(config):
    now=time.time_ns()
    store=waiting_store(config,now)
    before=store.frame(now,('left',))
    new_stamp=now+10_000_000
    store.ingest(dict(stream='arm_command/left',source_timestamp_ns=new_stamp,position=[.6]*6,publisher_gid='abc'))
    store.ingest(dict(stream='piper_gripper/left',source_timestamp_ns=new_stamp,opening_m=.05))
    store.ingest(dict(stream='piper_joints/left',source_timestamp_ns=new_stamp,position=[.7]*6))
    assert store.frame(now,('left',))['action']==before['action']
    observations(store,now+40_000_000)
    after=store.frame(now+40_000_000,('left',))
    assert after['action']==pytest.approx([.6]*6+[.05/config['gripper_full_open_m']])
    assert after['held_sources']=={}


@pytest.mark.parametrize('stream',['arm_command/left','piper_gripper/left','piper_joints/left'])
def test_wait_policy_does_not_invent_a_never_received_sample(config,stream):
    now=time.time_ns()
    store=waiting_store(config,now)
    del store.history[stream]
    with pytest.raises(ValueError,match='尚无数据'):
        store.frame(now)


def waiting_episode(config):
    now=time.time_ns()
    store=waiting_store(config,now)
    writer=EpisodeWriter(config['output_root'],config,'等待下一步双臂操作决策',('left','right'),{})
    for i in range(config['fps']+3):
        stamp=now+round(i*1e9/config['fps'])
        if i:
            observations(store,stamp)
        for stream,items in store.history.items():
            if i and stream.startswith(HOLDABLE_PREFIXES):
                continue
            meta,payload=items[-1]
            assert writer.submit('event',meta,payload)
        assert writer.submit('frame',store.frame(stamp))
    result=writer.close()
    return writer,result


def test_waiting_episode_remains_trainable_and_export_retains_hold_labels(config):
    writer,result=waiting_episode(config)
    assert result['usable']
    assert result['held_frames']==33
    check=json.loads((writer.path/'validation.json').read_text())
    assert check['errors']==[] and check['held_stream_frame_counts']['arm_command/left']==33
    with np.load(export_npz(writer.path),allow_pickle=False) as data:
        assert data['action_held'].shape==(33,14)
        assert data['action_held'].all()
        assert data['leader_waiting'].all()
        assert (data['action_source_age_s']>60).all()


def test_hold_labels_do_not_bypass_live_robot_feedback_freshness(config):
    writer,_=waiting_episode(config)
    rows=[json.loads(l) for l in (writer.path/'frames.jsonl').open()]
    sample=rows[0]['sources']['arm_state/left']
    sample['aligned_timestamp_ns']-=int(60e9)
    rows[0]['held_sources']['arm_state/left']=dict(aligned_timestamp_ns=sample['aligned_timestamp_ns'],
                                                age_s=(rows[0]['timestamp_ns']-sample['aligned_timestamp_ns'])/1e9)
    (writer.path/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    errors=validate_episode(writer.path,writer.meta)['errors']
    assert '源时间戳过期或使用了未来数据: arm_state/left' in errors


def test_wait_annotation_cannot_be_removed_without_validation_failure(config):
    writer,_=waiting_episode(config)
    rows=[json.loads(l) for l in (writer.path/'frames.jsonl').open()]
    rows[0]['held_sources'].pop('arm_command/left')
    (writer.path/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert any('标注缺失' in error for error in validate_episode(writer.path,writer.meta)['errors'])


def test_collector_keeps_recording_without_leader_updates_and_seeds_old_provenance(config,monkeypatch):
    monkeypatch.setattr('x1_data_collection.collector.calibrate_clock',lambda _:dict(offset_ns=0,uncertainty_s=.001))
    c=Collector(config)
    c.connected=True
    c.store.clock_uncertainty_s=.001
    now=time.time_ns()
    populate(c.store,now-int(60e9))
    for i in range(31):
        observations(c.store,now-int(1e9)+round(i*1e9/30))
    c.start_episode('Wait for the next leader action',('left','right'))
    path=c.writer.path
    deadline=time.monotonic()+1.2
    try:
        while time.monotonic()<deadline:
            stage=SampleStore(config)
            populate(stage,time.time_ns())
            for stream,items in stage.history.items():
                if not stream.startswith(HOLDABLE_PREFIXES):
                    meta,payload=items[-1]
                    if stream.startswith('camera/'):
                        meta=dict(meta,suffix='.png')
                    c.ingest(meta,payload)
            time.sleep(.02)
        assert c.writer is not None and not c.failure
        result=c.stop_episode()
        assert result['usable'],(path/'validation.json').read_text()
        assert result['held_frames']>=30
        events=[json.loads(l) for l in (path/'events.jsonl').open()]
        old=[e for e in events if e['stream'].startswith(HOLDABLE_PREFIXES)]
        assert len(old)==6
        assert all(e['aligned_timestamp_ns']<now-int(50e9) for e in old)
    finally:
        c.close()
