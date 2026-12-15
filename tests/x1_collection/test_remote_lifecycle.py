"""Binary framing and scoped read-only subscriber lifetime; no ROS/hardware."""
import json
import io
import os
from pathlib import Path
import subprocess
import sys
import threading
import queue
import struct
import pytest
from x1_data_collection.wire import compress_wire, WirePackets

from x1_data_collection.sources import RemoteSource


def test_wire_queue_keeps_latest_images_without_discarding_state_events():
    packets=WirePackets(['camera/head','camera/wrist'],max_events=2,event_burst=2,image_depth=1)
    for i in range(100):
        packets.put('camera/head',b'image-meta',bytes([i]))
    packets.put('camera/wrist',b'wrist-meta',b'original-jpeg')
    packets.put('arm_state/left',b'state-1',b'')
    packets.put('arm_state/left',b'state-2',b'')
    with pytest.raises(queue.Full):
        packets.put('arm_state/left',b'state-3',b'',timeout=0)
    assert packets.get()==(b'state-1',b'')
    packets.put('arm_state/left',b'state-3',b'')
    assert packets.get()==(b'state-2',b'')
    assert packets.get()==(b'image-meta',bytes([99]))
    assert packets.get()==(b'state-3',b'')
    assert packets.get()==(b'wrist-meta',b'original-jpeg')
    with pytest.raises(queue.Empty):packets.get(timeout=0)


@pytest.mark.parametrize('depth,expected',[(1,[b'first',b'latest']),
                                         (3,[b'first',b'superseded',b'latest'])])
def test_slow_png_decode_does_not_block_states_or_accumulate_old_images(monkeypatch,tmp_path,depth,expected):
    import x1_data_collection.sources as module
    started,release,state_ready,last_image= (threading.Event() for _ in range(4))
    received=[];errors=[]
    def packet(stream,payload):
        meta=json.dumps(dict(stream=stream)).encode()
        return struct.pack('!II',len(meta),len(payload))+meta+payload
    first=packet('camera/head',b'first')
    wire=io.BytesIO(first+packet('arm_state/left',b'state')+
                    packet('camera/head',b'superseded')+packet('camera/head',b'latest'))
    def decode(meta,payload):
        if payload==b'first':
            started.set()
            assert release.wait(2)
        return payload
    def receive(meta,payload):
        received.append((meta['stream'],payload))
        if meta['stream']=='arm_state/left':state_ready.set()
        if payload==b'latest':last_image.set()
    source=RemoteSource({'camera_queue_depth':depth},receive,lambda *v:errors.append(v),tmp_path/'unused.log')
    def read(size):
        if wire.tell()==len(first):assert started.wait(1)
        value=wire.read(size)
        if len(value)!=size:raise EOFError('probe complete')
        return value
    source._read=read
    monkeypatch.setattr(module,'unpack_payload',decode)
    try:
        source._run()
        assert state_ready.is_set()
        assert received==[('arm_state/left',b'state')]
        release.set()
        assert last_image.wait(1)
        assert received[1:]==[('camera/head',payload) for payload in expected]
        assert errors==[('remote','probe complete')]
    finally:
        release.set();source.close()
    assert all(not t.is_alive() for t in source.image_threads)


@pytest.mark.parametrize('compressed',[False,True])
def test_remote_source_preserves_binary_frames_and_closes_its_subscriber(monkeypatch, tmp_path,compressed):
    native = subprocess.Popen
    child_file = tmp_path/'child.pid'
    header=dict(stream='mock/image')
    payload=b'abc'
    if compressed:
        header.update(wire_compression='zstd',wire_uncompressed_bytes=len(payload))
        payload=compress_wire(payload)
    worker = f'''import os,json,struct,sys,time
open({str(child_file)!r},'w').write(str(os.getpid()))
h=json.dumps({header!r}).encode()
payload={payload!r}
sys.stdout.buffer.write(struct.pack('!II',len(h),len(payload))+h+payload);sys.stdout.buffer.flush()
time.sleep(60)
'''
    commands = []
    def popen(command, **kwargs):
        import shlex
        commands.append(command)
        arguments = shlex.split(command[-1])
        # docker exec -i container python3 -u -c RUNNER source token env binary
        runner, token = arguments[7], arguments[9]
        return native([sys.executable, '-u', '-c', runner, worker, token, '/proc/self/environ', 'binary'],
                      env=dict(os.environ, PYTHONPATH='.', LD_LIBRARY_PATH='/usr/lib'), **kwargs)
    monkeypatch.setattr('x1_data_collection.sources.subprocess.Popen', popen)
    received, errors, ready = [], [], threading.Event()
    def receive(meta, payload):
        received.append((meta, payload));ready.set()
    source = RemoteSource(dict(ssh_host='fake-host', container='mock-container'), receive,
                          lambda *v: errors.append(v), tmp_path/'remote.log')
    try:
        source.start()
        assert ready.wait(3)
        assert received == [(header, b'abc')]
        assert not errors
        assert 'source /opt/xr/bot/setup.bash' not in commands[0][-1]
    finally:
        source.close();source.close()
    assert source.process.poll() is not None
    pid = int(child_file.read_text())
    assert not Path(f'/proc/{pid}').exists()
    assert not errors
    assert 'preparing_sdk_environment' in (tmp_path/'remote.log').read_text()
