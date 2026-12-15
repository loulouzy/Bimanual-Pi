"""Read-only head RGB-D + TF cup localization worker (runs inside `piper_x1_teleop/.venv`).

Never acquires a motion lock, never activates control mode, never sends any arm/lift/gripper RPC.
Reads one depth frame from `robot.head_camera.get_depth_image()` and resolves live static+dynamic TF
(`lift_link <- camera_head_front_depth_optical_frame` and `camera_head_front_color_optical_frame <- lift_link`).
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import struct
import sys
import threading
import time
from typing import Any
import zlib

import numpy as np

from x1_probes.cup_detector_rgbd import (
    DEFAULT_HEAD_COLOR_INTRINSICS,
    DEFAULT_HEAD_DEPTH_INTRINSICS,
    backproject_depth_with_transform,
    detect_cup_3d_from_points,
    mask_robot_arms_from_points,
    project_lift_point_to_rgb,
)
from x1_probes.kinematics_bimanual import X1BimanualKinematics


def _normalize_frame(frame: str) -> str:
    return str(frame or '').lstrip('/')


def _stamp_to_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _decode_png_grayscale_pure(png_bytes: bytes) -> np.ndarray:
    """Zero-dependency pure-Python + NumPy decoder for 8/16-bit grayscale PNG (ROS compressedDepth)."""
    sig = b'\x89PNG\r\n\x1a\n'
    pos = png_bytes.find(sig)
    if pos < 0:
        raise RuntimeError('深度数据中未找到 PNG 文件头')
    buf = memoryview(png_bytes)[pos + 8:]
    offset = 0
    width = height = bit_depth = color_type = 0
    idat_parts: list[bytes] = []
    while offset + 8 <= len(buf):
        length, ctype = struct.unpack('>I4s', buf[offset:offset + 8])
        offset += 8
        chunk = bytes(buf[offset:offset + length])
        offset += length + 4  # skip CRC
        if ctype == b'IHDR':
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack('>IIBBBBB', chunk)
            if color_type != 0 or bit_depth not in (8, 16) or comp != 0 or filt != 0 or interlace != 0:
                raise RuntimeError(
                    f'不支持的深度 PNG 格式：color_type={color_type}, bit_depth={bit_depth}, interlace={interlace}'
                )
        elif ctype == b'IDAT':
            idat_parts.append(chunk)
        elif ctype == b'IEND':
            break
    if width <= 0 or height <= 0 or not idat_parts:
        raise RuntimeError('深度 PNG 缺少 IHDR 或 IDAT 数据')

    bpp = 2 if bit_depth == 16 else 1
    stride = width * bpp
    raw = zlib.decompress(b''.join(idat_parts))
    if len(raw) != height * (1 + stride):
        raise RuntimeError(f'深度 PNG 解压尺寸不匹配：{len(raw)} vs {height * (1 + stride)}')

    out = np.empty((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    raw_arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, 1 + stride)
    for y in range(height):
        ftype = int(raw_arr[y, 0])
        scan = raw_arr[y, 1:].astype(np.int32)
        if ftype == 0:
            row = scan
        elif ftype == 1:  # Sub
            row = scan.copy()
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            row = (scan + prev) & 0xFF
        elif ftype == 3:  # Average
            row = scan.copy()
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            row = scan.copy()
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = int(prev[i])
                c = int(prev[i - bpp]) if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        else:
            raise RuntimeError(f'未知 PNG 扫描行滤波器：{ftype}')
        out[y] = row.astype(np.uint8)
        prev = row

    if bit_depth == 16:
        return np.frombuffer(out.tobytes(), dtype='>u2').reshape(height, width).astype(np.uint16)
    return out.reshape(height, width)


def _decode_depth_image(data: bytes) -> np.ndarray:
    try:
        import cv2
        candidates = [data[12:], data] if len(data) > 12 else [data]
        for payload in candidates:
            img = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if img is not None:
                return img
    except ImportError:
        pass
    return _decode_png_grayscale_pure(data)


def _quat_to_rot(x: float, y: float, z: float, w: float) -> np.ndarray:
    norm = float(np.sqrt(x * x + y * y + z * z + w * w))
    if norm < 1e-12:
        raise ValueError('TF 四元数长度为零')
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _tf_to_matrix(tf_msg: Any) -> np.ndarray:
    tr = tf_msg.transform.translation
    rot = tf_msg.transform.rotation
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = _quat_to_rot(float(rot.x), float(rot.y), float(rot.z), float(rot.w))
    m[:3, 3] = [float(tr.x), float(tr.y), float(tr.z)]
    return m


def _invert_se3(m: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = m[:3, :3].T
    inv[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return inv


class _MiniTFStore:
    """Minimal read-only static+dynamic TF graph resolver for `lift_link` <-> head camera frames."""

    def __init__(self, max_history: int = 120):
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._static: dict[tuple[str, str], np.ndarray] = {}
        self._dynamic: dict[tuple[str, str], deque[tuple[int, np.ndarray]]] = {}
        self._max_history = max_history

    def start(self, tf_stub: Any) -> None:
        for label, fn in (('static', tf_stub.subscribe_tf_static), ('dynamic', tf_stub.subscribe_tf)):
            threading.Thread(target=self._consume, args=(label, fn), daemon=True, name=f'bkfs-tf-{label}').start()

    def stop(self) -> None:
        self._stop.set()

    def _consume(self, label: str, stream_fn: Any) -> None:
        try:
            for msg in stream_fn():
                if self._stop.is_set():
                    break
                for tf in msg.transforms:
                    parent = _normalize_frame(tf.header.frame_id)
                    child = _normalize_frame(tf.child_frame_id)
                    if not parent or not child:
                        continue
                    try:
                        mat = _tf_to_matrix(tf)
                        stamp_ns = _stamp_to_ns(tf.header.stamp)
                    except Exception:
                        continue
                    with self._lock:
                        if label == 'static':
                            self._static[(parent, child)] = mat
                        else:
                            hist = self._dynamic.setdefault((parent, child), deque(maxlen=self._max_history))
                            hist.append((stamp_ns, mat))
        except Exception:
            pass

    def lookup(self, source_frame: str, target_frame: str, stamp_ns: int = 0) -> tuple[np.ndarray, list[str]]:
        src = _normalize_frame(source_frame)
        tgt = _normalize_frame(target_frame)
        if src == tgt:
            return np.eye(4, dtype=np.float64), [src]
        with self._lock:
            adj: dict[str, list[tuple[str, np.ndarray]]] = {}
            edges: dict[tuple[str, str], np.ndarray] = dict(self._static)
            for key, hist in self._dynamic.items():
                if not hist:
                    continue
                if stamp_ns > 0:
                    _, mat = min(hist, key=lambda item: abs(item[0] - stamp_ns))
                else:
                    _, mat = hist[-1]
                edges[key] = mat
            for (parent, child), mat in edges.items():
                # mat maps point in child -> point in parent
                adj.setdefault(child, []).append((parent, mat))
                adj.setdefault(parent, []).append((child, _invert_se3(mat)))

        queue: deque[tuple[str, np.ndarray, list[str]]] = deque([(src, np.eye(4, dtype=np.float64), [src])])
        visited = {src}
        while queue:
            cur, cur_mat, path = queue.popleft()
            for nxt, edge_mat in adj.get(cur, ()):
                if nxt in visited:
                    continue
                nxt_mat = edge_mat @ cur_mat
                nxt_path = path + [nxt]
                if nxt == tgt:
                    return nxt_mat, nxt_path
                visited.add(nxt)
                queue.append((nxt, nxt_mat, nxt_path))
        raise LookupError(f'无法在 TF 树中解析 {src} -> {tgt}')


def detect_live_cup(
    robot_address: str,
    *,
    state_14: list[float] | None = None,
    tf_wait_s: float = 2.0,
) -> dict[str, Any]:
    """Read-only head depth + TF cup detection; deliberately avoids instantiating x2robot.Robot."""
    from x2robot.channel_manager import RobotChannelManager
    from x2robot.sdk import HeadCameraStub, TfBridgeStub

    kin = X1BimanualKinematics()
    addr = str(robot_address).removeprefix('x2://')
    channels = RobotChannelManager(addr)
    tf_store = _MiniTFStore()
    try:
        tf_stub = TfBridgeStub(channels.get_channel('sensor'))
        head_cam = HeadCameraStub(channels.get_channel('head_camera'))
        tf_store.start(tf_stub)

        depth_msg = head_cam.get_depth_image()
        depth_mm = _decode_depth_image(bytes(depth_msg.data))
        depth_frame = _normalize_frame(getattr(getattr(depth_msg, 'header', None), 'frame_id', '')) or (
            'camera_head_front_depth_optical_frame'
        )
        color_frame = 'camera_head_front_color_optical_frame'
        stamp_ns = 0
        try:
            stamp_ns = _stamp_to_ns(depth_msg.header.stamp)
        except Exception:
            pass

        t_lift_depth = None
        t_color_lift = None
        tf_path: list[str] = []
        deadline = time.monotonic() + max(0.3, float(tf_wait_s))
        while time.monotonic() < deadline:
            try:
                t_lift_depth, tf_path = tf_store.lookup(depth_frame, 'lift_link', stamp_ns)
                t_color_lift, _ = tf_store.lookup('lift_link', color_frame, stamp_ns)
                break
            except LookupError:
                time.sleep(0.05)

        if t_lift_depth is None:
            raise RuntimeError(f'未能在 {tf_wait_s:.1f}s 内获取实时 TF（{depth_frame} -> lift_link）')

        pts_lift = backproject_depth_with_transform(
            depth_mm,
            t_lift_depth,
            intrinsics=DEFAULT_HEAD_DEPTH_INTRINSICS,
            stride=2,
            min_depth_m=0.25,
            max_depth_m=1.40,
        )
        if state_14 is not None:
            pts_lift = mask_robot_arms_from_points(pts_lift, np.asarray(state_14, dtype=np.float64), kin)

        det = detect_cup_3d_from_points(
            pts_lift,
            camera_pos_lift=t_lift_depth[:3, 3],
            prior_xy_lift=(0.733, -0.243),
        )
        if det is None:
            raise RuntimeError('头部深度图未在桌面工作区内检测到杯子圆柱点云（请检查杯子是否被遮挡或在工作区内）')

        rgb_uv = project_lift_point_to_rgb(det.center_lift_m, t_color_lift, color_intrinsics=DEFAULT_HEAD_COLOR_INTRINSICS)
        rgb_uv_norm = (
            [round(rgb_uv[0] / DEFAULT_HEAD_COLOR_INTRINSICS.width, 5),
             round(rgb_uv[1] / DEFAULT_HEAD_COLOR_INTRINSICS.height, 5)]
            if rgb_uv is not None
            else None
        )
        return {
            'status': 'ok',
            'cup_xyz_m': [round(float(v), 4) for v in det.center_lift_m],
            'table_z_m': round(float(det.table_z_m), 4),
            'radius_cm': round(float(det.radius_est_m) * 100.0, 2),
            'height_cm': round(float(det.height_est_m) * 100.0, 2),
            'point_count': int(det.point_count),
            'rgb_uv': [round(float(rgb_uv[0]), 1), round(float(rgb_uv[1]), 1)] if rgb_uv is not None else None,
            'rgb_uv_norm': rgb_uv_norm,
            't_color_lift': np.round(t_color_lift, 6).tolist(),
            'tf_path': tf_path,
            'depth_shape': list(depth_mm.shape),
            'read_at_ns': time.time_ns(),
        }
    finally:
        tf_store.stop()
        for ch in channels.channels.values():
            try:
                ch.close()
            except Exception:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description='Read-only head RGB-D cup 3D localization for BKFS')
    parser.add_argument('robot_address', help='X1 SDK address, e.g. 192.0.2.10:50051')
    parser.add_argument('--state-json', default=None, help='Optional JSON 14-d joint state for arm self-masking')
    parser.add_argument('--tf-wait-s', type=float, default=2.0)
    args = parser.parse_args()
    state_14 = json.loads(args.state_json) if args.state_json else None
    result = detect_live_cup(args.robot_address, state_14=state_14, tf_wait_s=args.tf_wait_s)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
