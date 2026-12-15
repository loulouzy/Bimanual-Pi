"""Read-only SSH and SocketCAN transports, independent of teleoperation."""
import json
from pathlib import Path
import queue
import select
import shlex
import socket
import struct
import subprocess
import threading
import time
from uuid import uuid4

from piper_x1_teleop.teleop.feedback_runner import RUNNER
from .wire import decompress_wire
from piper_x1_teleop.teleop.can_reader import (
    CAN_FRAME, SO_TIMESTAMPNS, JOINT_IDS, GRIPPER_ID, JointAssembler, adapter_serial, decode_gripper_command)


def ssh_args(host):
    if not host or host.startswith('-') or any(c.isspace() for c in host):
        raise ValueError('SSH 主机名无效')
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
            '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=2', host]


def calibrate_clock(host):
    code = "import sys,time\nprint('READY',flush=True)\nfor line in sys.stdin: print(time.time_ns(),flush=True)"
    p = subprocess.Popen(ssh_args(host) + ['python3 -u -c ' + shlex.quote(code)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    def read(timeout):
        if not select.select([p.stdout], [], [], timeout)[0]:
            raise RuntimeError('跨机时钟测量超时，请检查机器人有线网络与 SSH')
        result = p.stdout.readline().strip()
        if not result:
            raise RuntimeError('SSH 时钟测量断开')
        return result
    try:
        if read(8) != 'READY':
            raise RuntimeError('SSH 时钟测量响应异常')
        probes = []
        for _ in range(7):
            start = time.time_ns()
            p.stdin.write('clock\n')
            p.stdin.flush()
            remote = int(read(2))
            end = time.time_ns()
            probes.append(dict(offset_ns=remote-(start+end)//2, uncertainty_s=(end-start)/2e9))
        best = min(probes, key=lambda x: x['uncertainty_s'])
        return dict(**best, measured_ns=time.time_ns(), method='7 SSH round trips; minimum RTT midpoint', probes=probes)
    finally:
        p.terminate()
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def unpack_payload(meta,payload):
    if meta.get('wire_compression')=='zstd':
        payload = decompress_wire(payload,meta.get('wire_uncompressed_bytes'))
    if 'wire_image_shape' in meta:
        import cv2
        import numpy as np
        shape = meta['wire_image_shape']
        if (not isinstance(shape,list) or len(shape) not in (2,3) or
                any(not isinstance(n,int) or n<=0 for n in shape) or
                (len(shape)==3 and shape[2] not in (1,3,4)) or
                int(np.prod(shape,dtype=np.int64))!=len(payload) or meta.get('suffix')!='.png'):
            raise ValueError('无损图像传输像素尺寸无效')
        image = np.frombuffer(payload,np.uint8).reshape(shape)
        ok,encoded = cv2.imencode('.png',image,[cv2.IMWRITE_PNG_COMPRESSION,0])
        if not ok:
            raise ValueError('本机无损 PNG 编码失败')
        payload = encoded.tobytes()
    return payload


class RemoteSource:
    def __init__(self, config, callback, on_error, log_path):
        self.config, self.callback, self.on_error = config, callback, on_error
        self.stop = threading.Event()
        self.process = None
        self.thread = None
        self.lease_thread = None
        self.image_queues = {}
        self.image_threads = []
        self.image_dropped = {}
        self.close_lock = threading.Lock()
        self.log_path = Path(log_path)

    def start(self):
        cfg = self.config
        remote = Path(__file__).with_name('remote_source.py').read_text().replace('__CONFIG_JSON__', repr(json.dumps(cfg)))
        remote = Path(__file__).with_name('wire.py').read_text()+'\n'+remote
        token = 'piper-feedback-collection-' + uuid4().hex
        # Keep diagnostics on stderr: stdout is exclusively binary image/state frames.
        cmd = 'docker exec -i ' + shlex.quote(cfg['container']) + ' python3 -u -c ' + ' '.join(
            shlex.quote(value) for value in (RUNNER, remote, token, '/proc/1/environ', 'binary'))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open('ab') as log:
            self.process = subprocess.Popen(ssh_args(cfg['ssh_host']) + [cmd], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=log)
        self.thread = threading.Thread(target=self._run, daemon=True, name='x1-readonly-stream')
        self.thread.start()
        self.lease_thread = threading.Thread(target=self._lease, daemon=True, name='x1-readonly-lease')
        self.lease_thread.start()

    def _lease(self):
        try:
            while not self.stop.is_set():
                self.process.stdin.write(b'alive\n')
                self.process.stdin.flush()
                if self.stop.wait(1):
                    break
        except (OSError, ValueError):
            pass  # The receive thread reports the closed stream.

    def _read(self, size):
        data = bytearray()
        while len(data) < size:
            part = self.process.stdout.read(size-len(data))
            if not part:
                raise EOFError('X1 SSH 数据流已关闭，请查看连接日志')
            data.extend(part)
        return bytes(data)

    def _run(self):
        try:
            while not self.stop.is_set():
                header_size, payload_size = struct.unpack('!II', self._read(8))
                if not 0 < header_size <= 1024*1024 or payload_size > 32*1024*1024:
                    raise ValueError('X1 数据流报文长度异常')
                meta = json.loads(self._read(header_size))
                payload = self._read(payload_size)
                if meta.get('stream','').startswith('camera/'):
                    self._queue_image(meta,payload)
                else:
                    self.callback(meta,unpack_payload(meta,payload))
        except Exception as exc:
            if not self.stop.is_set():
                self.on_error('remote', str(exc))

    def _queue_image(self,meta,payload):
        # Keep the SSH reader available for states; absorb short image bursts
        # in a bounded FIFO while a camera worker decompresses/encodes pixels.
        stream = meta['stream']
        meta = dict(meta, image_pipeline=dict(meta.get('image_pipeline',{}),
                                             wire_received_ns=time.time_ns()))
        if stream not in self.image_queues:
            pending = self.image_queues[stream] = queue.Queue(maxsize=self.config.get('camera_queue_depth',3))
            self.image_dropped[stream] = 0
            thread = threading.Thread(target=self._image_worker,args=(stream,pending),
                                      daemon=True,name='x1-decode-'+stream.split('/',1)[1])
            self.image_threads.append(thread)
            thread.start()
        pending = self.image_queues[stream]
        try:
            pending.put_nowait((meta,payload))
        except queue.Full:
            try:
                pending.get_nowait()
                self.image_dropped[stream] += 1
            except queue.Empty:
                pass
            pending.put_nowait((meta,payload))

    def _image_worker(self,stream,pending):
        while not self.stop.is_set():
            try:
                meta,payload = pending.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                started_ns = time.time_ns()
                payload = unpack_payload(meta,payload)
                if not self.stop.is_set():
                    meta = dict(meta, image_pipeline=dict(meta.get('image_pipeline',{}),
                        local_queue_dropped=self.image_dropped[stream],
                        decode_started_ns=started_ns, decode_finished_ns=time.time_ns()))
                    self.callback(meta,payload)
            except Exception as exc:
                if not self.stop.is_set():
                    self.on_error(stream,str(exc))

    def close(self):
        with self.close_lock:
            self.stop.set()
            if self.lease_thread is not None:
                self.lease_thread.join(timeout=.2)
            if self.process is not None:
                if self.lease_thread is None or not self.lease_thread.is_alive():
                    try:
                        self.process.stdin.close()
                    except (OSError, ValueError):
                        pass
                # EOF allows the remote supervisor to reap only our subscriber.
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
            if self.thread is not None and self.thread is not threading.current_thread():
                self.thread.join(timeout=2)
            for thread in self.image_threads:
                if thread is not threading.current_thread():
                    thread.join(timeout=2)


class PiperSource:
    def __init__(self, side, spec, callback, on_error):
        self.side, self.spec, self.callback, self.on_error = side, spec, callback, on_error
        self.stop = threading.Event()
        self.thread = None

    def start(self):
        if self.thread is not None and self.thread.is_alive():
            return
        interface = self.spec['interface']
        if adapter_serial(interface) != self.spec['serial']:
            raise ValueError(self.side + ' CAN USB 序列号不匹配')
        if not int((Path('/sys/class/net')/interface/'flags').read_text(), 16) & 1:
            raise ValueError(interface + ' 未启用')
        self.thread = threading.Thread(target=self._run, daemon=True, name='collect-piper-' + self.side)
        self.thread.start()

    def _run(self):
        try:
            assembler = JointAssembler()
            frames = {}
            with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as sock:
                mask = socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG | socket.CAN_SFF_MASK
                sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                                b''.join(struct.pack('=II', i, mask) for i in (*JOINT_IDS, GRIPPER_ID)))
                sock.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMPNS, 1)
                sock.bind((self.spec['interface'],))
                sock.settimeout(.1)
                while not self.stop.is_set():
                    try:
                        packet, ancillary, flags, _ = sock.recvmsg(CAN_FRAME.size, 128)
                    except socket.timeout:
                        continue
                    if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(packet) != CAN_FRAME.size:
                        raise ValueError('CAN 帧/时间戳截断')
                    times = [struct.unpack('@ll', b[:struct.calcsize('@ll')]) for level, kind, b in ancillary
                             if level == socket.SOL_SOCKET and kind == SO_TIMESTAMPNS]
                    if len(times) != 1:
                        raise ValueError('缺少 CAN 内核时间戳')
                    sec, ns = times[0]
                    stamp = sec*10**9+ns
                    can_id, length, data = CAN_FRAME.unpack(packet)
                    if length != 8:
                        raise ValueError('CAN 数据长度异常')
                    base = dict(source_timestamp_ns=stamp, interface=self.spec['interface'],
                                usb_serial=self.spec['serial'], can_id=hex(can_id), raw_hex=data.hex())
                    if can_id == GRIPPER_ID:
                        try:
                            command = decode_gripper_command(data)
                        except ValueError as exc:
                            target,effort,status,set_zero=struct.unpack('>iHBB',data)
                            self.callback(dict(base,stream='source/rejected',
                                source_stream='piper_gripper/'+self.side,reason=str(exc),
                                rejected_fields=dict(target_opening_um=target,effort=effort,
                                    status=status,set_zero=set_zero),category='gripper_protocol'),b'')
                            continue
                        self.callback(dict(base,stream='piper_gripper/'+self.side,**command),b'')
                    elif can_id in JOINT_IDS:
                        frames[can_id] = base
                        sample = assembler.feed(can_id, data, stamp, time.time_ns(), time.monotonic())
                        if sample is not None:
                            self.callback(dict(base, stream='piper_joints/' + self.side,
                                source_timestamp_ns=min(sample.kernel_timestamps_ns),
                                position=list(sample.joints), kernel_timestamps_ns=list(sample.kernel_timestamps_ns),
                                frames=[dict(frames[i]) for i in JOINT_IDS]), b'')
        except Exception as exc:
            if not self.stop.is_set():
                for prefix in ('piper_gripper/', 'piper_joints/'):
                    self.on_error(prefix + self.side, str(exc))

    def close(self):
        self.stop.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1)
