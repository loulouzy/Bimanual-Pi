"""Receive Piper V2 master joint frames without sending on CAN.

The joint decoder is based on the existing Parcel Flip project. A sample is
published only for three new, time-coherent frames; a held gripper value is not
required for an arm sample; gripper frames have a separate timestamped callback.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import socket
import struct
import threading
import time

JOINT_IDS = (0x155, 0x156, 0x157)
GRIPPER_ID = 0x159


def decode_gripper_command(data):
    """Parse 0x159 *target* fields; it is not measured physical travel.

    Protocol: agilexrobotics/piper_sdk msg_v2/transmit/arm_gripper_ctrl.py.
    Target saturation belongs to the consumer; never forward zeroing/control flags.
    """
    if len(data) != 8:
        raise ValueError(f'invalid gripper frame: length={len(data)}, expected=8')
    opening, effort, status, zero = struct.unpack('>iHBB', data)
    fields = dict(target_opening_um=opening,effort=effort,status=status,set_zero=zero)
    if effort>5000 or status not in (0,1,2,3) or zero!=0:
        raise ValueError('invalid gripper frame: '+str(fields))
    return dict(fields,opening_m=max(0.,opening/1e6),source_kind='piper_gripper_command')


def decode_gripper(data):
    # All consumers normalize this target and clip to their output limits.
    # Keep recorder and follow semantics identical at the protocol boundary.
    return decode_gripper_command(data)['opening_m']
CAN_FRAME = struct.Struct('=IB3x8s')
SO_TIMESTAMPNS = getattr(socket, 'SO_TIMESTAMPNS', 35)


@dataclass(frozen=True)
class LeaderSample:
    joints: tuple[float, ...]
    sequence: int
    # Oldest of the three kernel-receive times in this host's monotonic clock.
    received_at: float
    kernel_timestamps_ns: tuple[int, ...]


class JointAssembler:
    def __init__(self, max_span_s=0.05, max_age_s=0.2):
        self.max_span_s = max_span_s
        self.max_age_s = max_age_s
        self.pending = {}
        self.sequence = 0
        self.last_stamp_ns = 0

    def reset(self):
        self.pending.clear()
        self.last_stamp_ns = 0

    def feed(self, can_id: int, data: bytes, stamp_ns: int, now_wall_ns: int, now_mono: float):
        if can_id not in JOINT_IDS:
            return None
        age = (now_wall_ns - stamp_ns) / 1e9
        if len(data) != 8 or stamp_ns <= 0 or age < 0 or age > self.max_age_s:
            self.reset()
            raise ValueError('invalid or stale CAN frame')
        values = struct.unpack('>ii', data)
        if any(abs(v) > 360000 for v in values):
            self.reset()
            raise ValueError('invalid joint angle in CAN frame')
        if stamp_ns <= self.last_stamp_ns:
            self.reset()
            raise ValueError('out-of-order CAN frame')
        # An old partial group cannot be combined with a new cycle.
        self.pending = {key: item for key, item in self.pending.items()
                        if (stamp_ns - item[0]) / 1e9 <= self.max_span_s}
        self.pending[can_id] = (stamp_ns, values, now_mono - age)
        if any(key not in self.pending for key in JOINT_IDS):
            return None
        frames = [self.pending[k] for k in JOINT_IDS]
        stamps = [f[0] for f in frames]
        if (max(stamps) - min(stamps)) / 1e9 > self.max_span_s:
            self.pending.clear()
            raise ValueError('CAN joint cycle spans too long')
        self.pending.clear()
        self.last_stamp_ns = max(stamps)
        self.sequence += 1
        positions = tuple(math.radians(value / 1000) for frame in frames for value in frame[1])
        return LeaderSample(positions, self.sequence, min(frame[2] for frame in frames), tuple(stamps))


def adapter_serial(interface):
    """Read USB identity so reconnection cannot silently exchange arm roles."""
    path = Path('/sys/class/net') / interface / 'device'
    if not path.exists():
        raise RuntimeError(f'{interface} 未连接')
    device = path.resolve()
    for parent in (device, *device.parents):
        serial = parent / 'serial'
        if serial.is_file():
            return serial.read_text().strip()
    raise RuntimeError(f'{interface} 无法读取 USB 序列号')


def discover_can():
    """List current CAN names and sysfs USB paths, without changing them."""
    result = []
    for entry in sorted(Path('/sys/class/net').glob('can*')):
        try:
            result.append((entry.name, str((entry / 'device').resolve())))
        except OSError:
            result.append((entry.name, 'unknown'))
    return result


class PassiveCANReader:
    def __init__(self, interface: str, callback, on_error, max_age_s=0.2):
        if not interface or any(not (c.isalnum() or c in '_-') for c in interface):
            raise ValueError('a valid CAN interface must be selected')
        self.interface, self.callback, self.on_error = interface, callback, on_error
        self.on_gripper = None
        self.assembler = JointAssembler(max_age_s=max_age_s)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name='piper-can', daemon=True)
        self.stats_lock = threading.Lock()
        self.frame_counts = {i: 0 for i in (*JOINT_IDS, GRIPPER_ID)}
        self.frame_times = {}
        self.complete_samples = 0
        self.last_sample_at = None
        self.last_error = ''

    def diagnostics(self, now=None):
        now = time.monotonic() if now is None else now
        with self.stats_lock:
            return dict(interface=self.interface, running=self.thread.is_alive(),
                        joint_frame_counts={hex(i): self.frame_counts[i] for i in JOINT_IDS},
                        joint_frame_age_s={hex(i): now-self.frame_times[i] if i in self.frame_times else None
                                           for i in JOINT_IDS},
                        gripper_frames=self.frame_counts[GRIPPER_ID],
                        complete_samples=self.complete_samples,
                        last_sample_age_s=now-self.last_sample_at if self.last_sample_at is not None else None,
                        last_error=self.last_error)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=1.0)

    def _run(self):
        try:
            with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as sock:
                # CAN_ERR_FLAG in a filter mask selects the kernel's error-frame
                # subscription path. Match standard data frames using EFF/RTR
                # flags only; errors are controlled separately by CAN_RAW_ERR_FILTER.
                mask = socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG | socket.CAN_SFF_MASK
                filters = b''.join(struct.pack('=II', i, mask) for i in (*JOINT_IDS, GRIPPER_ID))
                sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
                sock.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMPNS, 1)
                sock.bind((self.interface,))
                sock.settimeout(0.1)
                while not self.stop_event.is_set():
                    try:
                        packet, ancillary, flags, _ = sock.recvmsg(CAN_FRAME.size, 128)
                    except socket.timeout:
                        continue
                    now_mono, now_wall_ns = time.monotonic(), time.time_ns()
                    if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(packet) != CAN_FRAME.size:
                        raise ValueError('incomplete CAN frame or timestamp')
                    stamps = [struct.unpack('@ll', data[:struct.calcsize('@ll')])
                              for level, kind, data in ancillary
                              if level == socket.SOL_SOCKET and kind == SO_TIMESTAMPNS]
                    if len(stamps) != 1:
                        raise ValueError('kernel CAN timestamp missing')
                    seconds, nanos = stamps[0]
                    can_id, length, data = CAN_FRAME.unpack(packet)
                    stamp_ns = seconds * 1_000_000_000 + nanos
                    if can_id in self.frame_counts:
                        with self.stats_lock:
                            self.frame_counts[can_id] += 1
                            self.frame_times[can_id] = now_mono - (now_wall_ns-stamp_ns)/1e9
                    if can_id == GRIPPER_ID:
                        age = (now_wall_ns - (seconds * 1_000_000_000 + nanos)) / 1e9
                        if length == 8 and 0 <= age <= self.assembler.max_age_s:
                            try:
                                opening = decode_gripper(data)
                            except ValueError:
                                continue
                            if self.on_gripper is not None:
                                self.on_gripper(opening, now_mono - age)
                        continue
                    if can_id not in JOINT_IDS:
                        continue
                    sample = self.assembler.feed(can_id, data[:length], seconds * 1_000_000_000 + nanos,
                                                 now_wall_ns, now_mono)
                    if sample is not None:
                        with self.stats_lock:
                            self.complete_samples += 1
                            self.last_sample_at = sample.received_at
                        self.callback(sample)
        except (OSError, ValueError, struct.error) as exc:
            self.assembler.reset()
            with self.stats_lock:
                self.last_error = str(exc)
            if not self.stop_event.is_set():
                self.on_error(f'CAN {self.interface}: {exc}')
