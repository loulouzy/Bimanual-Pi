"""Executed over SSH inside the existing robot container; subscribes only.

Wire: network-order uint32 JSON length, uint32 payload length, JSON, payload.
No SDK/control clients or ROS publishers are created here.
"""
import json
import os
import queue
import signal
import struct
import sys
import threading
import time
import uuid

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.convert import message_to_ordereddict
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from std_msgs.msg import Float64MultiArray
from x2robot_msgs.msg import RobotArmState

CONFIG = json.loads(__CONFIG_JSON__)
out = sys.stdout.buffer
cv2.setNumThreads(1)
image_depth = CONFIG.get('camera_queue_depth', 3)
packets = WirePackets(('camera/'+key for key in CONFIG['cameras']), image_depth=image_depth)
image_queues = {key: queue.Queue(maxsize=image_depth) for key in CONFIG['cameras']}
image_qos = QoSProfile(depth=image_depth, reliability=ReliabilityPolicy.BEST_EFFORT)
subs = []
last_stamp = {}
image_counts = {key: dict(received=0, input_queue_dropped=0, rate_limited=0, duplicate=0)
                for key in CONFIG['cameras']}
image_rates = {key: SourceRateLimiter(CONFIG['fps']) for key in CONFIG['cameras']}


def send(stream, msg, payload=b'', **extra):
    now = time.time_ns()
    stamp = (msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
             if hasattr(msg, 'header') else None)
    meta = dict(stream=stream, remote_receive_ns=now, source_timestamp_ns=stamp,
                remote_ros_now_ns=node.get_clock().now().nanoseconds,
                source_clock_system=not node.get_clock().ros_time_is_active, **extra)
    data = json.dumps(meta, ensure_ascii=False, allow_nan=False).encode()
    packets.put(stream, data, payload, timeout=1)


def write_packets():
    try:
        while True:
            pieces = []
            for data,payload in packets.get_batch():
                meta = json.loads(data)
                if meta['stream'].startswith('camera/'):
                    meta['wire_send_ns'] = time.time_ns()
                    meta['image_pipeline']['wire_queue_dropped'] = packets.image_dropped[meta['stream']]
                    data = json.dumps(meta, ensure_ascii=False, allow_nan=False).encode()
                pieces.extend((struct.pack('!II',len(data),len(payload)),data,payload))
            pending = memoryview(b''.join(pieces))
            while pending:
                written = out.write(pending)
                if not written:
                    raise BrokenPipeError('图像数据流写入中断')
                pending = pending[written:]
            out.flush()
    except Exception:
        os._exit(1)


def image_received(key, msg):
    image_counts[key]['received'] += 1
    received = (msg, time.time_ns(), node.get_clock().now().nanoseconds)
    q = image_queues[key]
    try:
        q.put_nowait(received)
    except queue.Full:
        # Absorb a short burst, then drop oldest rather than accumulate latency.
        try:
            q.get_nowait()
            image_counts[key]['input_queue_dropped'] += 1
        except queue.Empty:
            pass
        q.put_nowait(received)


def image_worker(key):
    while True:
        msg, received_ns, ros_received_ns = image_queues[key].get()
        image(key, msg, received_ns, ros_received_ns)


def image(key, msg, received_ns=None, ros_received_ns=None):
    stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
    previous = last_stamp.get(key)
    if previous is not None and stamp <= previous:
        image_counts[key]['duplicate'] += 1
        return
    last_stamp[key] = stamp
    # Limit average source rate, allowing one-frame bursts. Neither worker
    # wakeups nor jitter in consecutive source stamps should halve the FPS.
    if not image_rates[key].accept(stamp):
        image_counts[key]['rate_limited'] += 1
        return
    encode_started_ns = time.time_ns()
    try:
        wire_metadata = {}
        if isinstance(msg, CompressedImage):
            payload = bytes(msg.data)
            suffix = '.png' if payload.startswith(b'\x89PNG') else '.jpg'
            if suffix == '.jpg' and not payload.startswith(b'\xff\xd8'):
                raise ValueError('相机压缩格式不是 JPEG/PNG')
        else:
            channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}.get(msg.encoding)
            if channels is None:
                raise ValueError('不支持的相机编码: ' + msg.encoding)
            arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
            arr = arr[:, :msg.width*channels].reshape(msg.height, msg.width, channels)
            if msg.encoding == 'rgb8':
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            elif msg.encoding == 'rgba8':
                arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
            suffix = '.png' if CONFIG['raw_image_format'] == 'png' else '.jpg'
            if suffix=='.png':
                # Fast, lossless pixel transfer; the workstation builds PNG.
                payload = arr.tobytes()
                wire_metadata = dict(wire_compression='zstd',wire_uncompressed_bytes=len(payload),
                                     wire_image_shape=list(arr.shape))
                payload = compress_wire(payload)
            else:
                ok, encoded = cv2.imencode(suffix,arr,[cv2.IMWRITE_JPEG_QUALITY,CONFIG['jpeg_quality']])
                if not ok:
                    raise ValueError('图像编码失败')
                payload = encoded.tobytes()
        send('camera/' + key, msg, payload, suffix=suffix,
             topic=CONFIG['cameras'][key]['topic'], frame_id=msg.header.frame_id,
             image_encoding='png' if suffix=='.png' else 'jpeg',
             source_encoding=getattr(msg,'encoding',getattr(msg,'format','compressed')),
             source_pixels_lossless=suffix=='.png',
             native_payload_preserved=isinstance(msg,CompressedImage),
             image_pipeline=dict(image_counts[key], callback_ns=received_ns,
                 callback_ros_ns=ros_received_ns, encode_started_ns=encode_started_ns,
                 encode_finished_ns=time.time_ns()), **wire_metadata)
    except Exception as exc:
        send('error', None, reason=key + ': ' + str(exc))


def joints(stream, msg):
    stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
    if stamp <= last_stamp.get(stream, 0):
        return
    last_stamp[stream] = stamp
    send(stream, msg, names=list(msg.name), position=list(msg.position),
         velocity=list(msg.velocity), effort=list(msg.effort))


def command(stream, msg, info):
    get = info.get if isinstance(info, dict) else lambda key, default=None: getattr(info,key,default)
    send(stream, msg, position=list(msg.data),
         publisher_gid=bytes(get('publisher_gid',[])).hex(),
         dds_source_timestamp_ns=get('source_timestamp'))


def stop(*_):
    raise SystemExit(0)


signal.signal(signal.SIGTERM, stop)
# A broken/abandoned SSH session must not leave a permanent subscriber.
if sys.platform == 'linux':
    import ctypes
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)
rclpy.init()
node = rclpy.create_node('x1_bimanual_readonly_' + uuid.uuid4().hex[:8])
threading.Thread(target=write_packets, daemon=True).start()
for key, spec in CONFIG['cameras'].items():
    msg_type = Image if spec['type'] == 'raw' else CompressedImage
    threading.Thread(target=image_worker, args=(key,), daemon=True).start()
    subs.append(node.create_subscription(msg_type, spec['topic'], lambda m, k=key: image_received(k, m), image_qos))
    info_topic = spec['topic'].split('/image_raw')[0] + '/camera_info'
    subs.append(node.create_subscription(CameraInfo, info_topic,
        lambda m, k=key: send('camera_info/' + k, m, data=message_to_ordereddict(m)), qos_profile_sensor_data))
for side in ('left', 'right'):
    for part in ('arm', 'gripper'):
        stream = part + '_state/' + side
        subs.append(node.create_subscription(JointState, '/' + side + '_' + part + '/joint_states',
            lambda m, s=stream: joints(s, m), qos_profile_sensor_data))
        stream = part + '_command/' + side
        subs.append(node.create_subscription(Float64MultiArray, '/' + side + '_' + part + '_controller/commands',
            lambda m, i, s=stream: command(s, m, i), 10))
    from geometry_msgs.msg import PoseStamped
    subs.append(node.create_subscription(PoseStamped, '/' + side + '_arm/end_pose',
        lambda m, s=side: send('end_pose/' + s, m, data=message_to_ordereddict(m)), qos_profile_sensor_data))
subs.append(node.create_subscription(RobotArmState, '/robot_state',
    lambda m: send('robot_state', m, data=message_to_ordereddict(m)), 10))
node.create_timer(0.5, lambda: send('heartbeat', None))
send('hello', None, node=node.get_name(), pid=os.getpid())
try:
    rclpy.spin(node)
except (BrokenPipeError, KeyboardInterrupt, SystemExit):
    pass
finally:
    node.destroy_node()
    # SIGTERM may already have shut down the ROS context.
    rclpy.try_shutdown()
