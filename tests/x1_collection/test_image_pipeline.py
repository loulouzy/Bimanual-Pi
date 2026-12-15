"""Real subscriber callbacks without ROS, control clients or camera hardware."""
import ast
import json
import io
from pathlib import Path
import queue
import struct
import time
from types import SimpleNamespace

import pytest

from x1_data_collection.core import load_config
from x1_data_collection.wire import WirePackets, SourceRateLimiter


def callbacks():
    tree = ast.parse((Path(__file__).parents[2]/'x1_data_collection/remote_source.py').read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ('image', 'image_received')]
    sent = []
    class Compressed:
        pass
    clock = SimpleNamespace(value=1_000_000_000)
    namespace = dict(CONFIG=dict(fps=30, cameras={'head':{'topic':'/head'}}),
        time=SimpleNamespace(time_ns=lambda:clock.value, monotonic=lambda:clock.value/1e9),
        CompressedImage=Compressed, last_stamp={},image_rates={'head':SourceRateLimiter(30)},
        image_counts={'head':dict(received=0,input_queue_dropped=0,rate_limited=0,duplicate=0)},
        send=lambda *args,**kwargs:sent.append((args,kwargs)),
        queue=queue,image_queues={'head':queue.Queue(maxsize=3)},
        node=SimpleNamespace(get_clock=lambda:SimpleNamespace(
            now=lambda:SimpleNamespace(nanoseconds=clock.value))))
    exec(compile(ast.Module(body=functions,type_ignores=[]),'subscriber-callbacks','exec'),namespace)
    def message(stamp):
        msg = Compressed()
        msg.header = SimpleNamespace(stamp=SimpleNamespace(sec=stamp//10**9,nanosec=stamp%10**9),frame_id='head')
        msg.data = b'\xff\xd8original-jpeg'
        return msg
    return namespace, clock, sent, message


def test_worker_wakeup_jitter_does_not_discard_valid_source_frames():
    ns, clock, sent, message = callbacks()
    previous_worker = None
    old_accepted = 0
    for index in range(120):
        source = 10**9 + round(index*1e9/30)
        # Adjacent source frames reach processing in a burst after scheduling jitter.
        clock.value = source + (18_000_000 if index%2 == 0 else 0)
        if previous_worker is None or clock.value-previous_worker >= .9e9/30:
            old_accepted += 1
            previous_worker = clock.value
        ns['image']('head',message(source),source,source)
    assert old_accepted == 60
    assert len(sent) == 120
    assert all(args[2] == b'\xff\xd8original-jpeg' for args,_ in sent)
    assert ns['image_counts']['head']['rate_limited'] == 0
    assert sent[-1][1]['image_pipeline']['callback_ns'] == source
    assert sent[-1][1]['image_pipeline']['encode_finished_ns'] == clock.value


def test_faster_source_remains_rate_limited_and_duplicates_are_rejected():
    ns, clock, sent, message = callbacks()
    for index in range(120):
        ns['image']('head',message(10**9+round(index*1e9/60)))
    assert len(sent) == 61  # one extra frame allowed by the two-frame burst capacity
    assert ns['image_counts']['head']['rate_limited'] == 59
    stamp = ns['last_stamp']['head']
    ns['image']('head',message(stamp))
    ns['image']('head',message(stamp-1))
    assert len(sent) == 61
    assert ns['image_counts']['head']['duplicate'] == 2


def test_source_stamp_jitter_at_nominal_rate_preserves_frames():
    gate = SourceRateLimiter(30)
    # Nominal exposures have alternating 17/50 ms timestamp spacing.
    stamps = [10**9+round(index*1e9/30)+(8_000_000 if index%2==0 else -8_000_000)
              for index in range(300)]
    assert all(gate.accept(stamp) for stamp in stamps)
    assert not gate.accept(stamps[-1])


def test_input_fifo_absorbs_short_bursts_and_counts_overflow():
    ns, clock, sent, message = callbacks()
    for index in range(4):
        ns['image_received']('head',message(10**9+index))
    pending = ns['image_queues']['head']
    assert pending.qsize() == 3
    assert [pending.get_nowait()[0].header.stamp.nanosec for _ in range(3)] == [1,2,3]
    assert ns['image_counts']['head']['received'] == 4
    assert ns['image_counts']['head']['input_queue_dropped'] == 1


def test_wire_fifo_buffers_bursts_with_bounded_memory_fairness_and_state_priority():
    packets = WirePackets(['camera/head','camera/wrist'],event_burst=2,image_depth=3)
    for index in range(5):
        packets.put('camera/head',str(index).encode(),b'original')
    packets.put('camera/wrist',b'wrist',b'jpeg')
    for index in range(3):
        packets.put('state',b'state'+str(index).encode(),b'')
    assert packets.image_dropped == {'camera/head':2,'camera/wrist':0}
    assert [packets.get()[0] for _ in range(7)] == [
        b'state0',b'state1',b'2',b'state2',b'wrist',b'3',b'4']
    with pytest.raises(queue.Empty):
        packets.get(timeout=0)


def test_batching_preserves_events_and_has_a_bounded_idle_wait():
    packets = WirePackets([])
    for index in range(100):
        packets.put('state',str(index).encode(),b'')
    assert len(packets.get_batch()) == 64
    assert [meta for meta,_ in packets.get_batch()] == [str(index).encode() for index in range(64,100)]
    packets.put('state',b'only',b'')
    started = time.monotonic()
    assert packets.get_batch() == [(b'only',b'')]
    assert time.monotonic()-started < .2


def test_binary_batch_writer_handles_partial_writes_without_corruption():
    tree = ast.parse((Path(__file__).parents[2]/'x1_data_collection/remote_source.py').read_text())
    function = next(node for node in tree.body if isinstance(node,ast.FunctionDef)
                    and node.name=='write_packets')
    class Finished(Exception):
        pass
    class PartialOutput(io.BytesIO):
        def write(self,value):
            return super().write(value[:7])
    class Packets:
        image_dropped = {'camera/head':3}
        called = False
        def get_batch(self):
            if self.called:
                raise Finished()
            self.called = True
            return [(b'{"stream":"arm_state/left","position":[1,2]}',b''),
                    (b'{"stream":"camera/head","image_pipeline":{"received":5}}',b'\xff\xd8original')]
    def finish(code):
        raise Finished()
    output = PartialOutput()
    ns = dict(packets=Packets(),out=output,json=json,struct=struct,time=time,
              os=SimpleNamespace(_exit=finish))
    exec(compile(ast.Module(body=[function],type_ignores=[]),'binary-writer','exec'),ns)
    with pytest.raises(Finished):
        ns['write_packets']()
    output.seek(0)
    decoded = []
    while output.tell()<len(output.getvalue()):
        header_size,payload_size = struct.unpack('!II',output.read(8))
        decoded.append((json.loads(output.read(header_size)),output.read(payload_size)))
    assert decoded[0] == ({'stream':'arm_state/left','position':[1,2]},b'')
    assert decoded[1][1] == b'\xff\xd8original'
    assert decoded[1][0]['image_pipeline'] == {'received':5,'wire_queue_dropped':3}
    assert decoded[1][0]['wire_send_ns']>0


@pytest.mark.parametrize('depth',[0,9,1.5,True])
def test_invalid_queue_depth_is_rejected(tmp_path,depth):
    config = load_config()
    config['camera_queue_depth'] = depth
    path = tmp_path/'config.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='camera_queue_depth'):
        load_config(path)
    with pytest.raises(ValueError):
        WirePackets([],image_depth=depth)
