"""Camera jitter skips real samples without ending an otherwise live recording."""
import json
import time
import pytest

from x1_data_collection.collector import Collector
from x1_data_collection.core import CameraFrameUnavailable, SampleStore, load_config, validate_episode
from x1_data_collection.storage import EpisodeReader
from tests.x1_collection.test_collection import populate


@pytest.fixture(params=['legacy_files','mcap_zstd'])
def capture(tmp_path,monkeypatch,request):
    config=load_config()
    config.update(output_root=str(tmp_path),min_free_gb=.001,arm_pairing='same_side',storage_format=request.param)
    monkeypatch.setattr('x1_data_collection.collector.calibrate_clock',lambda _:dict(offset_ns=0,uncertainty_s=.001))
    c=Collector(config)
    # Drive the actual sampling method with deterministic timestamps. All writes
    # still go through the real asynchronous writer and final quality validator.
    c.stop_event.set();c.thread.join(1)
    c.connected=True;c.store.clock_uncertainty_s=.001
    base=time.time_ns()
    def feed(index,head=True,camera_age=.02,protection=False):
        now=base+round(index*1e9/config['fps'])
        target=now-round(config['alignment_delay_s']*1e9)
        stage=SampleStore(config);populate(stage,target,sides=('left',))
        for stream,items in stage.history.items():
            if stream=='camera/head' and not head:continue
            meta,payload=items[-1];meta=dict(meta)
            if stream.startswith('camera/'):
                stamp=target-round(camera_age*1e9)
                meta.update(source_timestamp_ns=stamp,suffix='.png')
            if stream=='robot_state' and protection:
                meta['data']=dict(robot_state=7,error_msg='protective stop')
            c.ingest(meta,payload)
        return now
    feed(0,camera_age=.18)
    with monkeypatch.context() as mp:
        mp.setattr('x1_data_collection.collector.time.time_ns',lambda:base)
        c.start_episode('Test a temporary camera gap',('left',))
    writer=c.writer
    c._sample_once(base,100.)
    yield c,writer,base,feed
    c.close()


def tick(c,feed,index,**kwargs):
    now=feed(index,**kwargs)
    c._sample_once(now,100.+index/c.config['fps'])


def test_one_camera_skip_recovers_in_same_episode_and_keeps_valid_frames(capture):
    c,writer,base,feed=capture
    tick(c,feed,1,head=False)
    assert c.writer is writer and c.camera_wait and writer.camera_skipped_frames==1
    for i in range(2,36):tick(c,feed,i)
    assert c.writer is writer and c.camera_wait is None and writer.skipped_frames==0
    result=c.stop_episode()
    assert result['usable'],(writer.path/'validation.json').read_text()
    assert result['camera_skipped_frames']==1 and result['frames']==35
    assert result['camera_gaps'][0]['status']=='recovered'
    with EpisodeReader(writer.path) as reader:
        rows=list(reader.rows());events=list(reader.rows('event'))
    assert base+round(1e9/c.config['fps'])-round(c.config['alignment_delay_s']*1e9) not in [r['timestamp_ns'] for r in rows]
    gaps=[e for e in events if e['stream']=='recording/camera_gap']
    assert [e['phase'] for e in gaps]==['started','recovered']
    assert validate_episode(writer.path,result)['errors']==[]


def test_longer_but_recovered_gap_does_not_stop_or_bypass_continuity_quality(capture):
    c,writer,_,feed=capture
    for i in range(1,7):tick(c,feed,i,head=False)
    assert c.writer is writer and writer.camera_skipped_frames==6
    for i in range(7,40):tick(c,feed,i)
    assert c.writer is writer
    result=c.stop_episode()
    report=json.loads((writer.path/'validation.json').read_text())
    assert not result['usable'] and '帧时间戳不连续' in report['errors']
    assert result['camera_skipped_frames']==6 and result['skipped_frames']==0
    assert '质量检查' in c.message


def test_persistent_camera_loss_stops_after_grace_and_reports_original_reason(capture):
    c,writer,_,feed=capture
    tick(c,feed,1,head=False)
    assert c.writer is writer
    for i in range(2,67):
        tick(c,feed,i,head=False)
        if c.writer is None:break
    assert c.writer is None
    meta=json.loads((writer.path/'episode.json').read_text())
    assert not meta['usable'] and '相机数据连续 2.' in meta['stop_reason']
    assert 'camera/head' in meta['stop_reason'] and meta['camera_gaps'][0]['status']=='timeout'
    assert '停止原因' in c.message


def test_robot_protection_during_camera_wait_stops_immediately(capture):
    c,writer,_,feed=capture
    tick(c,feed,1,head=False)
    tick(c,feed,2,head=False,protection=True)
    assert c.writer is None
    meta=json.loads((writer.path/'episode.json').read_text())
    assert '保护' in meta['stop_reason'] and meta['camera_gaps'][0]['status']=='recording_ended'


def test_manual_stop_during_camera_gap_closes_gap_and_preserves_diagnostics(capture):
    c,writer,_,feed=capture
    tick(c,feed,1,head=False)
    result=c.stop_episode('unusable','user stop')
    assert c.writer is None and c.camera_wait is None
    assert result['camera_gaps'][0]['status']=='recording_ended'
    assert result['camera_skipped_frames']==1 and result['stop_reason']=='user stop'


def test_writer_error_during_camera_wait_does_not_prevent_finalization(capture):
    c,writer,_,feed=capture
    tick(c,feed,1,head=False)
    writer.error='写盘失败: simulated'
    tick(c,feed,2,head=False)
    assert c.writer is None and c.camera_wait is None
    meta=json.loads((writer.path/'episode.json').read_text())
    assert not meta['usable'] and '写盘失败' in meta['stop_reason']


def test_camera_skew_is_retryable_but_robot_staleness_is_not(tmp_path):
    config=load_config();config['arm_pairing']='same_side'
    store=SampleStore(config);store.clock_uncertainty_s=.001
    now=time.time_ns();populate(store,now,sides=('left',))
    store.history['camera/head'][-1][0]['aligned_timestamp_ns']=now-round(.18e9)
    with pytest.raises(CameraFrameUnavailable,match='时间差'):store.frame(now,('left',))
    del store.history['camera/head']
    with pytest.raises(CameraFrameUnavailable,match='尚无数据'):store.frame(now,('left',))
    with pytest.raises(ValueError,match='robot_state') as err:store.frame(now+10**9,('left',))
    assert not isinstance(err.value,CameraFrameUnavailable)


def test_camera_gap_timeout_must_be_finite_and_positive(tmp_path):
    for value in (0,-1,float('inf'),float('nan')):
        config=load_config();config['camera_gap_timeout_s']=value
        path=tmp_path/'config.json';path.write_text(json.dumps(config))
        with pytest.raises(ValueError,match='camera_gap_timeout_s'):load_config(path)
