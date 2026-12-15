"""Protocol boundaries, clock conversion, quarantine and immutable stop causes."""
import json
import socket
import struct
import time

import pytest

from piper_x1_teleop.teleop.can_reader import decode_gripper,decode_gripper_command,CAN_FRAME,SO_TIMESTAMPNS
from x1_data_collection.core import SampleStore,SourceSampleRejected,load_config
from x1_data_collection.sources import PiperSource
from x1_data_collection.storage import EpisodeReader
from test_camera_gaps import capture,tick


@pytest.mark.parametrize('target',[-2147483648,-5000,0,98300,102300,2147483647])
def test_protocol_target_is_not_a_physical_travel_limit(target):
    raw=struct.pack('>iHBB',target,1000,1,0)
    command=decode_gripper_command(raw)
    assert command['target_opening_um']==target
    assert command['opening_m']==max(0.,target/1e6)
    assert decode_gripper(raw)==command['opening_m']


@pytest.mark.parametrize('raw',[b'bad',struct.pack('>iHBB',60000,5001,1,0),
    struct.pack('>iHBB',60000,1000,4,0),struct.pack('>iHBB',60000,1000,1,0xAE)])
def test_malformed_or_maintenance_frames_are_not_used_as_targets(raw):
    with pytest.raises(ValueError,match='invalid gripper frame'):
        decode_gripper_command(raw)


def test_actual_can_source_audits_bad_frame_then_delivers_valid_target(monkeypatch):
    import x1_data_collection.sources as module
    received=[];errors=[]
    source=PiperSource('right',dict(interface='can1',serial='test'),
                       lambda meta,payload:received.append(meta),lambda *v:errors.append(v))
    messages=iter([struct.pack('>iHBB',102300,1000,1,0xAE),struct.pack('>iHBB',102300,1000,1,0)])
    class Socket:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def setsockopt(self,*args):pass
        def bind(self,*args):pass
        def settimeout(self,*args):pass
        def recvmsg(self,*args):
            try:raw=next(messages)
            except StopIteration:
                source.stop.set();raise socket.timeout()
            sec,ns=divmod(time.time_ns(),10**9)
            return CAN_FRAME.pack(0x159,8,raw),[(socket.SOL_SOCKET,SO_TIMESTAMPNS,struct.pack('@ll',sec,ns))],0,None
    monkeypatch.setattr(module.socket,'socket',lambda *args:Socket())
    source._run()
    assert errors==[]
    assert [m['stream'] for m in received]==['source/rejected','piper_gripper/right']
    assert received[0]['raw_hex']=='00018f9c03e801ae'
    assert received[0]['rejected_fields']['set_zero']==0xAE
    assert received[1]['opening_m']==.1023


def test_fresh_source_order_survives_delayed_wall_ros_clock_reads():
    cfg=load_config();cfg['arm_pairing']='same_side'
    store=SampleStore(cfg);store.offset_ns=1_000_000
    now=time.time_ns()
    def sample(stamp,wall,ros,system=True):
        return dict(stream='arm_state/left',source_timestamp_ns=stamp,remote_receive_ns=wall,
            remote_ros_now_ns=ros,source_clock_system=system,
            names=[f'left_arm_joint{i}' for i in range(1,7)],position=[.1]*6)
    first=store.ingest(sample(now,now+20_000_000,now+20_000_000))
    second=store.ingest(sample(now+4_000_000,now+24_000_000,now+34_000_000))
    assert second['aligned_timestamp_ns']-first['aligned_timestamp_ns']==4_000_000
    assert second['source_timestamp_ns']==now+4_000_000
    assert second['aligned_timestamp_ns']==now+3_000_000
    with pytest.raises(SourceSampleRejected):store.ingest(dict(second))
    with pytest.raises(ValueError,match='大幅回退'):
        store.ingest(sample(now-100_000_000,now+25_000_000,now+25_000_000))


def test_legacy_pair_jitter_is_quarantined_instead_of_retimestamped():
    store=SampleStore(load_config());now=time.time_ns()
    first=dict(stream='camera_info/head',source_timestamp_ns=now,remote_receive_ns=now,
               remote_ros_now_ns=now)
    accepted=store.ingest(first)
    with pytest.raises(SourceSampleRejected) as exc:
        store.ingest(dict(first,source_timestamp_ns=now+4_000_000,
                          remote_receive_ns=now+4_000_000,remote_ros_now_ns=now+14_000_000))
    assert exc.value.details['backward_ns']==6_000_000
    assert store.history['camera_info/head'][-1][0]==accepted


def test_real_raw_target_above_100mm_is_recorded_with_bounded_action(capture):
    c,writer,base,feed=capture
    now=base-round(c.config['alignment_delay_s']*1e9)-1
    raw=struct.pack('>iHBB',102300,1000,1,0)
    c.ingest(dict(stream='piper_gripper/left',source_timestamp_ns=now,raw_hex=raw.hex(),
                  can_id='0x159',**decode_gripper_command(raw)),b'')
    frame=c.store.frame(base-round(c.config['alignment_delay_s']*1e9),('left',))
    assert frame['action'][6]==1.
    assert frame['sources']['piper_gripper/left']['opening_m']==.1023
    assert frame['sources']['piper_gripper/left']['target_opening_um']==102300
    assert frame['sources']['piper_gripper/left']['normalization_saturated']
    for index in range(1,36):tick(c,feed,index)
    result=c.stop_episode()
    assert result['usable']
    assert result['saturated_gripper_counts']['piper_gripper/left']==1


def test_one_duplicate_is_audited_and_recording_recovers(capture):
    c,writer,base,feed=capture
    original=dict(c.store.history['arm_state/left'][-1][0])
    c.ingest(original,b'')
    assert c.writer is writer and 'arm_state/left' in c.source_rejections
    assert not c.failure
    for index in range(1,36):tick(c,feed,index)
    result=c.stop_episode()
    assert result['usable'] and result['source_rejected_counts']=={'arm_state/left':1}
    with EpisodeReader(writer.path) as reader:
        audit=[e for e in reader.rows('event') if e['stream'].startswith('source/')]
    assert [e['stream'] for e in audit]==['source/rejected','source/recovered']
    assert audit[0]['source_timestamp_ns']==original['source_timestamp_ns']
    assert audit[0]['backward_ns']==0


def test_persistent_invalid_gripper_cannot_hide_behind_hold_last_policy(capture):
    c,writer,base,feed=capture
    bad=dict(stream='source/rejected',source_stream='piper_gripper/left',
             reason='invalid gripper frame: set_zero=174',raw_hex='00018f9c03e801ae',
             category='gripper_protocol',source_timestamp_ns=base)
    c.ingest(bad,b'')
    pending=c.source_rejections['piper_gripper/left']
    c._sample_once(base+33_333_333,pending['started_mono']+.51)
    assert c.writer is None
    meta=json.loads((writer.path/'episode.json').read_text())
    assert '持续未恢复' in meta['stop_reason'] and 'set_zero=174' in meta['stop_reason']
    assert meta['stop_diagnostic']['raw_hex']==bad['raw_hex']


def test_first_fatal_cause_and_raw_details_survive_later_errors(capture):
    c,writer,base,feed=capture
    c.error('robot_state','protective stop',dict(raw_code=7))
    c.error('arm_state/left','late clock error')
    c._sample_once(base+33_333_333,101.)
    meta=json.loads((writer.path/'episode.json').read_text())
    assert meta['stop_reason']=='robot_state: protective stop'
    assert meta['stop_diagnostic']['raw_code']==7
    c.error('remote','later transport failure')
    assert c.last_stop_reason=='robot_state: protective stop'


def test_nonfinite_fault_is_saved_without_corrupting_final_json(capture):
    c,writer,base,feed=capture
    meta=dict(c.store.history['arm_state/left'][-1][0])
    meta.update(source_timestamp_ns=base,position=[float('nan')]*6)
    c.ingest(meta,b'')
    c._sample_once(base+33_333_333,101.)
    result=json.loads((writer.path/'episode.json').read_text())
    assert not result['usable'] and result['stop_diagnostic']['position'][0]=='nan'


def test_unselected_source_quarantine_does_not_stop_one_arm_capture(capture):
    c,writer,base,feed=capture
    c.reject_sample('piper_gripper/right','bad unselected input',dict(raw_hex='bad'))
    pending=c.source_rejections['piper_gripper/right']
    now=feed(1)
    c._sample_once(now,pending['started_mono']+.6)
    assert c.writer is writer and not c.failure


def test_forged_command_value_and_untyped_overrange_are_rejected():
    cfg=load_config();cfg['arm_pairing']='same_side';store=SampleStore(cfg)
    raw=struct.pack('>iHBB',102300,1000,1,0)
    with pytest.raises(ValueError,match='原始 CAN'):
        store.ingest(dict(stream='piper_gripper/left',source_timestamp_ns=time.time_ns(),
            can_id='0x159',raw_hex=raw.hex(),source_kind='piper_gripper_command',opening_m=.05))
    with pytest.raises(ValueError,match='越界'):
        store.ingest(dict(stream='piper_gripper/left',source_timestamp_ns=time.time_ns(),opening_m=.1023))
