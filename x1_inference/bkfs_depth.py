"""GUI-side read-only head RGB-D + live ROS2 TF cup localization & overlay projection for BKFS.

Fetches one synchronized snapshot (`/camera_head_front/depth/image_raw`, `depth/camera_info`,
`color/camera_info`, `/tf`, `/tf_static`) via the exact same read-only SSH + Docker ROS2 path used
by `x1_data_collection/sources.py`. Never opens an SDK control session, never sends heartbeats,
and never acquires a motion lock.
"""
from __future__ import annotations

import atexit
import base64
from collections import deque
import json
import os
from pathlib import Path
import shlex
import subprocess
import threading
import time
from typing import Any, Callable
import zlib

import numpy as np

from x1_data_collection.sources import ssh_args
from x1_probes.cup_detector_rgbd import (
    ColorIntrinsics,
    CupDetection3D,
    DEFAULT_HEAD_COLOR_INTRINSICS,
    DEFAULT_HEAD_DEPTH_INTRINSICS,
    DEFAULT_HEAD_PITCH_RAD,
    DepthIntrinsics,
    align_depth_to_color,
    backproject_depth_with_transform,
    detect_cup_3d_from_points,
    estimate_table_z_from_points,
    list_cup_candidates_from_points,
    list_cup_candidates_from_yolo_masks,
    mask_robot_arms_from_points,
    project_lift_point_to_rgb,
)
from x1_probes.kinematics_bimanual import X1BimanualKinematics

ROOT = Path(__file__).resolve().parents[1]
SAFE_CUP_X_RANGE_M = (0.40, 0.96)
SAFE_CUP_Y_RANGE_M = (-0.42, 0.30)
SAFE_CUP_Z_RANGE_M = (-0.05, 0.50)

# Calibrated against real X1 rollouts (bare table_z ~0.115 m -> offset +0.103 m) so BKFS grasps
# the sturdy cup body cleanly and place_soda_and_cup touches the tray gently before releasing.
REAL_CUP_GRASP_HEIGHT_OFFSET_M = 0.103
# Clear plastic cup outer radius is ~4.0-4.3 cm, while raw stereo depth typically sees only the central
# ~2.4 cm specular strip; flooring ray compensation at 3.8 cm centers raw-depth fallback estimates.
REAL_CUP_MIN_RAY_RADIUS_M = 0.038

# Calibrated for LingBot-Depth v0.5 dense completed depth (fills tray/table holes -> table_z ~0.125 m,
# recovers true 3.7-4.0 cm cup radius directly, and sees crisp outer front wall at 5th percentile).
# Offset +0.093 m (target Z ~0.218 m, physical RZ ~0.207 m after right-arm sag) grasps the sturdy
# upper-mid cup body cleanly below the flared top lip.
LINGBOT_CUP_GRASP_HEIGHT_OFFSET_M = 0.093
LINGBOT_CUP_MIN_RAY_RADIUS_M = 0.025
LINGBOT_CUP_FRONT_PERCENTILE = 5.0
# Dense LingBot-Depth cups have 450-620 pts; requiring >=120 rejects tiny arm/module edge slivers (e.g. 26 pts).
LINGBOT_MIN_CUP_POINTS = 120
# Semantically verified YOLO26s-seg cup masks already reject clutter/arm slivers, so >=80 pts handles far cups cleanly.
YOLO_MIN_CUP_POINTS = 80
YOLO_CONF_DEFAULT = 0.25
LINGBOT_DEFAULT_PYTHON = ROOT / '.venvs' / 'x1-openpi-inference' / 'bin' / 'python'
LINGBOT_DEFAULT_CKPT = Path(os.environ.get('X1_LINGBOT_DEPTH_CKPT', str(Path.home() / 'models/lingbot-depth-pretrain-vitl-14-v0.5/model.pt')))
YOLO_DEFAULT_CKPT = Path(os.environ.get('X1_YOLO_CUP_CKPT', str(Path.home() / 'models/yolo26/yolo26s-seg.pt')))
LINGBOT_WORKER_SCRIPT = ROOT / 'x1_probes' / 'lingbot_depth_worker.py'

_DEFAULT_T_COLOR_LIFT: np.ndarray | None = None
_LINGBOT_CLIENT: 'LingBotDepthClient | None' = None
_LINGBOT_CLIENT_LOCK = threading.Lock()


def _read_exact_bytes(stream, n: int) -> bytes:
    if n <= 0:
        return b''
    chunks = []
    rem = n
    while rem > 0:
        buf = stream.read(rem)
        if not buf:
            raise EOFError(f'LingBot-Depth worker EOF ({rem}/{n} bytes remaining)')
        chunks.append(buf)
        rem -= len(buf)
    return b''.join(chunks)


class LingBotDepthClient:
    """Thread-safe persistent client for `x1_probes/lingbot_depth_worker.py` (+ optional YOLO26s-seg) on GPU."""

    def __init__(
        self,
        *,
        python_bin: Path | None = None,
        ckpt_path: Path | None = None,
        yolo_ckpt: Path | str | None = None,
        worker_script: Path | None = None,
    ):
        self.python_bin = Path(python_bin or os.environ.get('X1_LINGBOT_DEPTH_PYTHON') or LINGBOT_DEFAULT_PYTHON)
        self.ckpt_path = Path(ckpt_path or os.environ.get('X1_LINGBOT_DEPTH_CKPT') or LINGBOT_DEFAULT_CKPT)
        if yolo_ckpt is None:
            env_yolo = os.environ.get('X1_YOLO_CUP_CKPT')
            self.yolo_ckpt: Path | None = Path(env_yolo) if env_yolo else YOLO_DEFAULT_CKPT
        else:
            s = str(yolo_ckpt).strip()
            self.yolo_ckpt = Path(s) if s else None
        self.worker_script = Path(worker_script or LINGBOT_WORKER_SCRIPT)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._ready_info: dict[str, Any] | None = None
        self._last_error: str = ''

    def available(self) -> bool:
        if os.environ.get('X1_LINGBOT_DEPTH_ENABLE', '1').strip() in ('0', 'false', 'False', 'off'):
            return False
        return self.python_bin.is_file() and self.ckpt_path.is_file() and self.worker_script.is_file()

    def yolo_enabled(self) -> bool:
        if os.environ.get('X1_YOLO_CUP_ENABLE', '1').strip() in ('0', 'false', 'False', 'off'):
            return False
        return self.yolo_ckpt is not None and self.yolo_ckpt.is_file()

    def _ensure_started_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._stop_locked()
        if not self.available():
            raise RuntimeError('LingBot-Depth 环境或权重文件不可用')
        yolo_arg = str(self.yolo_ckpt) if self.yolo_enabled() and self.yolo_ckpt is not None else ''
        proc = subprocess.Popen(
            [
                str(self.python_bin), '-u', str(self.worker_script),
                '--ckpt', str(self.ckpt_path),
                '--yolo-ckpt', yolo_arg,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        raw_line = proc.stdout.readline() if proc.stdout is not None else b''
        if not raw_line:
            rc = proc.poll()
            try:
                proc.kill()
            except Exception:
                pass
            raise RuntimeError(f'LingBot-Depth GPU worker 启动失败（退出码 {rc}）')
        info = json.loads(raw_line.decode('utf-8', errors='replace'))
        if not info.get('ready'):
            try:
                proc.kill()
            except Exception:
                pass
            raise RuntimeError(f"LingBot-Depth GPU worker 初始化失败：{info.get('error', 'unknown')}")
        self._proc = proc
        self._ready_info = info
        self._last_error = ''

    def warmup_async(self) -> None:
        if not self.available():
            return
        def _run():
            try:
                with self._lock:
                    self._ensure_started_locked()
            except Exception as exc:
                self._last_error = str(exc)
        threading.Thread(target=_run, daemon=True, name='x1-lingbot-warmup').start()

    def complete_jpeg_with_masks(
        self,
        rgb_jpeg: bytes,
        depth_aligned_m: np.ndarray,
        intrinsics: DepthIntrinsics,
        *,
        resolution_level: int = 9,
        use_yolo_seg: bool = True,
        yolo_conf: float = YOLO_CONF_DEFAULT,
    ) -> tuple[np.ndarray, float, np.ndarray | None, list[dict[str, Any]], float | None]:
        """Complete aligned depth `(H, W)` float32 m -> `(depth_mm, infer_ms, mask_id_map, yolo_cups, yolo_ms)`."""
        dep = np.ascontiguousarray(depth_aligned_m, dtype='<f4')
        h, w = int(dep.shape[0]), int(dep.shape[1])
        dep_bytes = dep.tobytes()
        want_yolo = bool(use_yolo_seg) and self.yolo_enabled()
        header = {
            'width': w,
            'height': h,
            'rgb_format': 'jpeg',
            'rgb_bytes': len(rgb_jpeg),
            'depth_bytes': len(dep_bytes),
            'fx': float(intrinsics.fx),
            'fy': float(intrinsics.fy),
            'cx': float(intrinsics.cx),
            'cy': float(intrinsics.cy),
            'resolution_level': int(resolution_level),
            'yolo_seg': want_yolo,
            'yolo_conf': float(yolo_conf),
        }
        with self._lock:
            self._ensure_started_locked()
            proc = self._proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write((json.dumps(header) + '\n').encode('utf-8'))
                proc.stdin.write(rgb_jpeg)
                proc.stdin.write(dep_bytes)
                proc.stdin.flush()
                resp_line = proc.stdout.readline()
                if not resp_line:
                    raise EOFError('LingBot-Depth worker closed stdout')
                resp = json.loads(resp_line.decode('utf-8', errors='replace'))
                if not resp.get('ok'):
                    raise RuntimeError(str(resp.get('error', 'unknown error')))
                n_out = int(resp['depth_bytes'])
                raw_out = _read_exact_bytes(proc.stdout, n_out)
                depth_mm = np.frombuffer(raw_out, dtype='<u2').reshape(h, w).copy()
                n_mask = int(resp.get('mask_bytes', 0))
                mask_id_map = None
                if n_mask > 0:
                    raw_mask = _read_exact_bytes(proc.stdout, n_mask)
                    if n_mask == h * w:
                        mask_id_map = np.frombuffer(raw_mask, dtype=np.uint8).reshape(h, w).copy()
                yolo_cups = list(resp.get('yolo_cups') or [])
                yolo_ms = resp.get('yolo_ms')
                yolo_ms_f = round(float(yolo_ms), 1) if yolo_ms is not None else None
                return depth_mm, float(resp.get('infer_ms', 0.0)), mask_id_map, yolo_cups, yolo_ms_f
            except Exception as exc:
                self._last_error = str(exc)
                self._stop_locked()
                raise

    def complete_jpeg(
        self,
        rgb_jpeg: bytes,
        depth_aligned_m: np.ndarray,
        intrinsics: DepthIntrinsics,
        *,
        resolution_level: int = 9,
    ) -> tuple[np.ndarray, float]:
        """Complete a sparse aligned depth map `(H, W)` float32 m -> dense `(H, W)` uint16 mm."""
        depth_mm, infer_ms, _, _, _ = self.complete_jpeg_with_masks(
            rgb_jpeg,
            depth_aligned_m,
            intrinsics,
            resolution_level=resolution_level,
            use_yolo_seg=False,
        )
        return depth_mm, infer_ms

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.write(b'{"cmd":"quit"}\n')
                proc.stdin.flush()
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            self._stop_locked()


def get_lingbot_depth_client() -> LingBotDepthClient:
    global _LINGBOT_CLIENT
    with _LINGBOT_CLIENT_LOCK:
        if _LINGBOT_CLIENT is None:
            _LINGBOT_CLIENT = LingBotDepthClient()
            atexit.register(_LINGBOT_CLIENT.close)
        return _LINGBOT_CLIENT


def shutdown_lingbot_depth_client() -> None:
    global _LINGBOT_CLIENT
    with _LINGBOT_CLIENT_LOCK:
        if _LINGBOT_CLIENT is not None:
            _LINGBOT_CLIENT.close()

_REMOTE_ROS2_SNAPSHOT_SCRIPT = r'''
import base64, json, time, zlib
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from tf2_msgs.msg import TFMessage

try:
    import cv2, numpy as np
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

rclpy.init()
node = Node("x1_bkfs_depth_once")
be_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=2)
rel_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=2)
tf_static_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST, depth=100)

state = {"depth": None, "color": None, "depth_info": None, "color_info": None, "tf_static": {}, "tf_dyn": {}}

def _enc_tf(t):
    tr = t.transform.translation
    r = t.transform.rotation
    return [float(tr.x), float(tr.y), float(tr.z), float(r.x), float(r.y), float(r.z), float(r.w)]

def _enc_color_jpeg(msg, out_w=640, out_h=360):
    if not _HAS_CV2:
        return None
    try:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(int(msg.height), int(msg.width), 3)
        enc = str(msg.encoding).lower()
        bgr = arr if "bgr" in enc else arr[:, :, ::-1]
        if bgr.shape[1] != out_w or bgr.shape[0] != out_h:
            bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        return {
            "width": int(out_w),
            "height": int(out_h),
            "format": "jpeg",
            "frame_id": str(msg.header.frame_id).lstrip("/"),
            "data_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        }
    except Exception:
        return None

def cb_depth(msg):
    if state["depth"] is None:
        state["depth"] = {
            "height": int(msg.height),
            "width": int(msg.width),
            "encoding": str(msg.encoding),
            "frame_id": str(msg.header.frame_id).lstrip("/"),
            "data_b64": base64.b64encode(zlib.compress(bytes(msg.data), level=1)).decode("ascii"),
        }

def cb_color(msg):
    if state["color"] is None:
        state["color"] = _enc_color_jpeg(msg)

def cb_dinfo(msg):
    if state["depth_info"] is None:
        state["depth_info"] = {
            "width": int(msg.width),
            "height": int(msg.height),
            "k": [float(x) for x in msg.k],
        }

def cb_cinfo(msg):
    if state["color_info"] is None:
        state["color_info"] = {
            "width": int(msg.width),
            "height": int(msg.height),
            "k": [float(x) for x in msg.k],
            "d": [float(x) for x in msg.d],
            "frame_id": str(msg.header.frame_id).lstrip("/"),
        }

def cb_tf(bucket):
    def _cb(msg):
        for t in msg.transforms:
            p = str(t.header.frame_id).lstrip("/")
            c = str(t.child_frame_id).lstrip("/")
            if p and c:
                state[bucket][p + "|" + c] = _enc_tf(t)
    return _cb

for q in (be_qos, rel_qos):
    node.create_subscription(Image, "/camera_head_front/depth/image_raw", cb_depth, q)
    node.create_subscription(Image, "/camera_head_front/color/image_raw", cb_color, q)
    node.create_subscription(CameraInfo, "/camera_head_front/depth/camera_info", cb_dinfo, q)
    node.create_subscription(CameraInfo, "/camera_head_front/color/camera_info", cb_cinfo, q)
    node.create_subscription(TFMessage, "/tf", cb_tf("tf_dyn"), q)
node.create_subscription(TFMessage, "/tf_static", cb_tf("tf_static"), tf_static_qos)

t0 = time.monotonic()
while time.monotonic() - t0 < 3.5:
    rclpy.spin_once(node, timeout_sec=0.05)
    elapsed = time.monotonic() - t0
    has_cam_tf = (
        any("camera_head_front_depth_optical_frame" in k for k in state["tf_static"])
        and any("camera_head_front_color_optical_frame" in k for k in state["tf_static"])
    )
    if (state["depth"] is not None
            and state["tf_static"]
            and state["tf_dyn"]
            and has_cam_tf
            and elapsed > 0.40
            and (state["color"] is not None or not _HAS_CV2 or elapsed > 1.8)):
        break

print("BKFS_SNAP " + json.dumps(state), flush=True)
node.destroy_node()
rclpy.shutdown()
'''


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


def _pose7_to_se3(vals: list[float]) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = _quat_to_rot(vals[3], vals[4], vals[5], vals[6])
    m[:3, 3] = [float(vals[0]), float(vals[1]), float(vals[2])]
    return m


def _invert_se3(m: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = m[:3, :3].T
    inv[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return inv


def resolve_tf_edges(
    tf_static: dict[str, list[float]],
    tf_dyn: dict[str, list[float]],
    source_frame: str,
    target_frame: str,
) -> tuple[np.ndarray, list[str]]:
    """Resolve `T_{target <- source}` across combined static + dynamic ROS2 TF edges."""
    src = source_frame.lstrip('/')
    tgt = target_frame.lstrip('/')
    if src == tgt:
        return np.eye(4, dtype=np.float64), [src]

    edges: dict[tuple[str, str], np.ndarray] = {}
    for bucket in (tf_static, tf_dyn):
        for key, vals in bucket.items():
            parent, child = key.split('|', 1)
            edges[(parent, child)] = _pose7_to_se3(vals)

    adj: dict[str, list[tuple[str, np.ndarray]]] = {}
    for (parent, child), mat in edges.items():
        # ROS TF parent->child maps a point expressed in child into parent.
        adj.setdefault(child, []).append((parent, mat))
        adj.setdefault(parent, []).append((child, _invert_se3(mat)))

    q: deque[tuple[str, np.ndarray, list[str]]] = deque([(src, np.eye(4, dtype=np.float64), [src])])
    visited = {src}
    while q:
        cur, cur_mat, path = q.popleft()
        for nxt, edge_mat in adj.get(cur, ()):
            if nxt in visited:
                continue
            nxt_mat = edge_mat @ cur_mat
            nxt_path = path + [nxt]
            if nxt == tgt:
                return nxt_mat, nxt_path
            visited.add(nxt)
            q.append((nxt, nxt_mat, nxt_path))
    raise RuntimeError(f'无法在实时 TF 树中解析 {src} -> {tgt}')


def default_color_from_lift() -> np.ndarray:
    """Fallback `T_{color_opt <- lift_link}` from URDF at typical bimanual head pitch."""
    global _DEFAULT_T_COLOR_LIFT
    if _DEFAULT_T_COLOR_LIFT is None:
        kin = X1BimanualKinematics()
        t_lift_color = kin.head_camera_pose_in_lift(head_yaw=0.0, head_pitch=DEFAULT_HEAD_PITCH_RAD, optical='color')
        _DEFAULT_T_COLOR_LIFT = _invert_se3(t_lift_color)
    return _DEFAULT_T_COLOR_LIFT


def project_cup_uv_norm(
    cup_xyz_m: list[float] | tuple[float, float, float] | np.ndarray,
    t_color_lift: np.ndarray | list[list[float]] | None = None,
    *,
    color_intrinsics: ColorIntrinsics = DEFAULT_HEAD_COLOR_INTRINSICS,
) -> tuple[float, float] | None:
    """Project a 3D `lift_link` cup coordinate to normalized `(u_norm, v_norm)` in `[0, 1]^2` for GUI overlay."""
    t_mat = default_color_from_lift() if t_color_lift is None else np.asarray(t_color_lift, dtype=np.float64)
    uv = project_lift_point_to_rgb(np.asarray(cup_xyz_m, dtype=np.float64), t_mat, color_intrinsics=color_intrinsics)
    if uv is None:
        return None
    u_n = uv[0] / float(color_intrinsics.width)
    v_n = uv[1] / float(color_intrinsics.height)
    if not (0.0 <= u_n <= 1.0 and 0.0 <= v_n <= 1.0):
        return None
    return (float(u_n), float(v_n))


def _decode_ros_depth(depth_blob: dict[str, Any]) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(depth_blob['data_b64']))
    h, w = int(depth_blob['height']), int(depth_blob['width'])
    enc = str(depth_blob.get('encoding', '16UC1'))
    if enc in ('16UC1', 'mono16'):
        return np.frombuffer(raw, dtype='<u2').reshape(h, w)
    if enc == '32FC1':
        arr_m = np.frombuffer(raw, dtype='<f4').reshape(h, w)
        return np.where(np.isfinite(arr_m) & (arr_m > 0), arr_m * 1000.0, 0.0)
    raise RuntimeError(f'不支持的头部深度图像编码：{enc}')


def _perceive_rgbd(
    depth_mm: np.ndarray,
    depth_intr: DepthIntrinsics,
    color_intr: ColorIntrinsics,
    t_lift_depth: np.ndarray,
    t_color_lift: np.ndarray,
    *,
    color_blob: dict[str, Any] | None = None,
    use_lingbot_depth: bool = True,
    use_yolo_seg: bool = True,
    resolution_level: int = 9,
) -> dict[str, Any]:
    """Backproject RGB-D into `lift_link` via LingBot-Depth v0.5 (+ optional YOLO26s-seg masks) with raw fallback."""
    if use_lingbot_depth and isinstance(color_blob, dict) and color_blob.get('data_b64'):
        client = get_lingbot_depth_client()
        if client.available():
            try:
                rgb_jpeg = base64.b64decode(color_blob['data_b64'])
                out_w = int(color_blob.get('width', 640))
                out_h = int(color_blob.get('height', 360))
                t_color_depth = t_color_lift @ t_lift_depth
                depth_aligned_m, scaled_intr = align_depth_to_color(
                    depth_mm,
                    depth_intr,
                    color_intr,
                    t_color_depth,
                    out_width=out_w,
                    out_height=out_h,
                )
                depth_mm_dense, infer_ms, mask_id_map, yolo_cups, yolo_ms = client.complete_jpeg_with_masks(
                    rgb_jpeg,
                    depth_aligned_m,
                    scaled_intr,
                    resolution_level=resolution_level,
                    use_yolo_seg=use_yolo_seg,
                )
                t_lift_color = _invert_se3(t_color_lift)
                pts_lift = backproject_depth_with_transform(
                    depth_mm_dense,
                    t_lift_color,
                    intrinsics=scaled_intr,
                    stride=2,
                    min_depth_m=0.25,
                    max_depth_m=1.40,
                )
                if len(pts_lift) >= 200:
                    return {
                        'pts_lift': pts_lift,
                        'cam_pos_lift': t_lift_color[:3, 3],
                        'depth_backend': 'lingbot_v0.5',
                        'lingbot_ms': round(float(infer_ms), 1),
                        'height_offset_m': LINGBOT_CUP_GRASP_HEIGHT_OFFSET_M,
                        'min_ray_r_m': LINGBOT_CUP_MIN_RAY_RADIUS_M,
                        'front_pct': LINGBOT_CUP_FRONT_PERCENTILE,
                        'depth_mm_dense': depth_mm_dense,
                        'scaled_intr': scaled_intr,
                        't_lift_color': t_lift_color,
                        'mask_id_map': mask_id_map,
                        'yolo_cups': yolo_cups,
                        'yolo_ms': yolo_ms,
                    }
            except Exception:
                pass

    pts_lift = backproject_depth_with_transform(
        depth_mm,
        t_lift_depth,
        intrinsics=depth_intr,
        stride=2,
        min_depth_m=0.25,
        max_depth_m=1.40,
    )
    return {
        'pts_lift': pts_lift,
        'cam_pos_lift': t_lift_depth[:3, 3],
        'depth_backend': 'raw_dabai',
        'lingbot_ms': None,
        'height_offset_m': REAL_CUP_GRASP_HEIGHT_OFFSET_M,
        'min_ray_r_m': REAL_CUP_MIN_RAY_RADIUS_M,
        'front_pct': 15.0,
        'depth_mm_dense': None,
        'scaled_intr': None,
        't_lift_color': None,
        'mask_id_map': None,
        'yolo_cups': [],
        'yolo_ms': None,
    }


def _points_from_rgbd(
    depth_mm: np.ndarray,
    depth_intr: DepthIntrinsics,
    color_intr: ColorIntrinsics,
    t_lift_depth: np.ndarray,
    t_color_lift: np.ndarray,
    *,
    color_blob: dict[str, Any] | None = None,
    use_lingbot_depth: bool = True,
    resolution_level: int = 9,
) -> tuple[np.ndarray, np.ndarray, str, float | None, float, float, float]:
    """Backproject RGB-D into `lift_link`, using LingBot-Depth v0.5 when available with raw-depth fallback.

    Returns `(pts_lift, cam_pos_lift, backend_name, lingbot_ms, height_offset_m, min_ray_r_m, front_pct)`.
    """
    p = _perceive_rgbd(
        depth_mm,
        depth_intr,
        color_intr,
        t_lift_depth,
        t_color_lift,
        color_blob=color_blob,
        use_lingbot_depth=use_lingbot_depth,
        use_yolo_seg=False,
        resolution_level=resolution_level,
    )
    return (
        p['pts_lift'],
        p['cam_pos_lift'],
        p['depth_backend'],
        p['lingbot_ms'],
        p['height_offset_m'],
        p['min_ray_r_m'],
        p['front_pct'],
    )


def _localize_cup_candidates(
    perc: dict[str, Any],
    *,
    state_14: np.ndarray | None,
    kin: X1BimanualKinematics,
    workspace_x: tuple[float, float] = (0.45, 0.95),
    prior_xy_lift: tuple[float, float] | None = (0.733, -0.243),
    arm_mask_kwargs: dict[str, Any] | None = None,
    left_tcp_xy: np.ndarray | None = None,
    left_tcp_exclude_m: float = 0.16,
) -> tuple[float | None, list[CupDetection3D], str, np.ndarray]:
    """Locate 3D cup candidates using zero-shot YOLO26s-seg + LingBot-Depth fusion, with geometric fallback.

    Returns `(table_z, candidates, loc_mode, masked_pts_lift)`.
    """
    arm_kw = dict(arm_mask_kwargs or {})
    pts_lift = perc['pts_lift']
    if state_14 is not None:
        pts_lift = mask_robot_arms_from_points(pts_lift, state_14, kin, **arm_kw)

    def _filter_left_module(cands: list[CupDetection3D]) -> list[CupDetection3D]:
        if left_tcp_xy is None:
            return cands
        return [
            c for c in cands
            if float(np.linalg.norm(c.center_lift_m[:2] - left_tcp_xy)) > float(left_tcp_exclude_m)
        ]

    # 1. Zero-shot YOLO26s-seg + LingBot-Depth semantic mask fusion (when available)
    mask_id_map = perc.get('mask_id_map')
    yolo_cups = perc.get('yolo_cups') or []
    depth_mm_dense = perc.get('depth_mm_dense')
    scaled_intr = perc.get('scaled_intr')
    t_lift_color = perc.get('t_lift_color')
    if (mask_id_map is not None and yolo_cups and depth_mm_dense is not None
            and scaled_intr is not None and t_lift_color is not None):
        table_z, _ = estimate_table_z_from_points(pts_lift, workspace_x=workspace_x)
        if table_z is not None:
            y_cands = list_cup_candidates_from_yolo_masks(
                depth_mm_dense,
                mask_id_map,
                yolo_cups,
                t_lift_color,
                scaled_intr,
                table_z,
                state_14=state_14,
                kin=kin,
                workspace_x=workspace_x,
                grasp_height_offset_m=perc['height_offset_m'],
                camera_pos_lift=perc['cam_pos_lift'],
                prior_xy_lift=prior_xy_lift,
                min_ray_radius_m=perc['min_ray_r_m'],
                front_percentile=perc['front_pct'],
                min_points=YOLO_MIN_CUP_POINTS,
                **arm_kw,
            )
            y_cands = _filter_left_module(y_cands)
            if y_cands:
                return table_z, y_cands, 'lingbot_yolo26', pts_lift

    # 2. Automatic fallback to pure-3D geometric cylinder clustering
    table_z, g_cands = list_cup_candidates_from_points(
        pts_lift,
        workspace_x=workspace_x,
        grasp_height_offset_m=perc['height_offset_m'],
        camera_pos_lift=perc['cam_pos_lift'],
        prior_xy_lift=prior_xy_lift,
        min_ray_radius_m=perc['min_ray_r_m'],
        front_percentile=perc['front_pct'],
        min_points=(LINGBOT_MIN_CUP_POINTS if perc['depth_backend'] == 'lingbot_v0.5' else 20),
    )
    g_cands = _filter_left_module(g_cands)
    if perc['depth_backend'] == 'lingbot_v0.5':
        loc_mode = 'lingbot_geom_fallback' if perc.get('yolo_ms') is not None else 'lingbot_geom'
    else:
        loc_mode = 'raw_dabai'
    return table_z, g_cands, loc_mode, pts_lift


def format_perception_tag(
    depth_backend: str,
    lingbot_ms: float | None,
    *,
    loc_mode: str = '',
    yolo_ms: float | None = None,
    yolo_conf: float | None = None,
) -> str:
    """Format a concise status tag for GUI and logs (e.g. `LingBot+YOLO26 75+4ms (cup 0.89)`)."""
    if depth_backend != 'lingbot_v0.5':
        return 'DaBai'
    lb = f'{lingbot_ms:.0f}' if lingbot_ms is not None else '?'
    if loc_mode == 'lingbot_yolo26':
        ym = f'+{yolo_ms:.0f}' if yolo_ms is not None else ''
        cf = f' (cup {yolo_conf:.2f})' if yolo_conf is not None else ''
        return f'LingBot+YOLO26 {lb}{ym}ms{cf}'
    if loc_mode == 'lingbot_geom_fallback':
        return f'LingBot {lb}ms (几何回退)'
    return f'LingBot {lb}ms'


def detect_cup_from_robot(
    collection_config: dict[str, Any],
    *,
    config_path: str | Path | None = None,
    state_14: np.ndarray | list[float] | None = None,
    timeout_s: float = 15.0,
    use_lingbot_depth: bool = True,
    use_yolo_seg: bool = True,
) -> dict[str, Any]:
    """Capture one live ROS2 head RGB-D frame + TF via SSH/Docker and localize the cup in `lift_link`."""
    del config_path  # ssh_host and container live directly in collection_config
    ssh_host = str(collection_config.get('ssh_host', '')).strip()
    container = str(collection_config.get('container', '')).strip()
    if not ssh_host or not container:
        raise RuntimeError('数采配置缺少 ssh_host 或 container，无法读取机器人头部深度流')

    shell = 'source /opt/ros/jazzy/setup.bash; exec python3 -u -c ' + shlex.quote(_REMOTE_ROS2_SNAPSHOT_SCRIPT)
    remote_cmd = f'docker exec -i {shlex.quote(container)} bash -c {shlex.quote(shell)}'
    try:
        proc = subprocess.run(
            ssh_args(ssh_host) + [remote_cmd],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'深度目标定位超时（{timeout_s:.0f}s），请确认机器人有线连接与头部深度相机正常') from exc
    except subprocess.CalledProcessError as exc:
        tail = (exc.stderr or exc.stdout or '').strip().splitlines()
        msg = tail[-1][:300] if tail else f'SSH/Docker 退出码 {exc.returncode}'
        raise RuntimeError(f'深度目标定位失败：{msg}') from exc

    snap = None
    for line in proc.stdout.splitlines():
        if line.startswith('BKFS_SNAP '):
            snap = json.loads(line[len('BKFS_SNAP '):])
            break
    if not isinstance(snap, dict) or not snap.get('depth'):
        raise RuntimeError('未收到头部深度图像（/camera_head_front/depth/image_raw）')

    depth_blob = snap['depth']
    depth_mm = _decode_ros_depth(depth_blob)
    depth_frame = str(depth_blob.get('frame_id') or 'camera_head_front_depth_optical_frame').lstrip('/')

    d_info = snap.get('depth_info') or {}
    if len(d_info.get('k', ())) == 9 and d_info['k'][0] > 0:
        dk = d_info['k']
        depth_intr = DepthIntrinsics(
            fx=float(dk[0]), fy=float(dk[4]), cx=float(dk[2]), cy=float(dk[5]),
            width=int(d_info.get('width', depth_mm.shape[1])),
            height=int(d_info.get('height', depth_mm.shape[0])),
        )
    else:
        depth_intr = DEFAULT_HEAD_DEPTH_INTRINSICS

    c_info = snap.get('color_info') or {}
    color_frame = str(c_info.get('frame_id') or 'camera_head_front_color_optical_frame').lstrip('/')
    if len(c_info.get('k', ())) == 9 and c_info['k'][0] > 0:
        ck = c_info['k']
        color_intr = ColorIntrinsics(
            fx=float(ck[0]), fy=float(ck[4]), cx=float(ck[2]), cy=float(ck[5]),
            width=int(c_info.get('width', 1280)),
            height=int(c_info.get('height', 720)),
            dist=tuple(float(v) for v in c_info.get('d', DEFAULT_HEAD_COLOR_INTRINSICS.dist)),
        )
    else:
        color_intr = DEFAULT_HEAD_COLOR_INTRINSICS

    t_lift_depth, tf_path = resolve_tf_edges(snap.get('tf_static') or {}, snap.get('tf_dyn') or {}, depth_frame, 'lift_link')
    t_color_lift, _ = resolve_tf_edges(snap.get('tf_static') or {}, snap.get('tf_dyn') or {}, 'lift_link', color_frame)

    kin = X1BimanualKinematics()
    perc = _perceive_rgbd(
        depth_mm,
        depth_intr,
        color_intr,
        t_lift_depth,
        t_color_lift,
        color_blob=snap.get('color'),
        use_lingbot_depth=use_lingbot_depth,
        use_yolo_seg=use_yolo_seg,
        resolution_level=9,
    )
    depth_backend = perc['depth_backend']
    lingbot_ms = perc['lingbot_ms']
    cam_pos_lift = perc['cam_pos_lift']
    yolo_ms = perc['yolo_ms']
    yolo_cups = perc['yolo_cups']
    s14_arr = np.asarray(state_14, dtype=np.float64) if state_14 is not None else None
    table_z, candidates, loc_mode, pts_lift = _localize_cup_candidates(
        perc,
        state_14=s14_arr,
        kin=kin,
        workspace_x=(0.45, 0.95),
        prior_xy_lift=(0.733, -0.243),
    )
    if not candidates:
        raise RuntimeError('头部深度图未在桌面工作区内检测到杯子圆柱点云（请检查杯子是否被遮挡或在工作区内）')

    det = candidates[0]
    cup = det.center_lift_m
    if not (SAFE_CUP_X_RANGE_M[0] <= cup[0] <= SAFE_CUP_X_RANGE_M[1]
            and SAFE_CUP_Y_RANGE_M[0] <= cup[1] <= SAFE_CUP_Y_RANGE_M[1]
            and SAFE_CUP_Z_RANGE_M[0] <= cup[2] <= SAFE_CUP_Z_RANGE_M[1]):
        raise RuntimeError(
            f'检测到的杯子坐标 ({cup[0]:.3f}, {cup[1]:.3f}, {cup[2]:.3f}) m 超出 X1 安全桌面工作区，已拒绝写入'
        )

    cand_list = []
    for c in candidates:
        uv_c = project_lift_point_to_rgb(c.center_lift_m, t_color_lift, color_intrinsics=color_intr)
        cand_list.append({
            'cup_xyz_m': [round(float(v), 4) for v in c.center_lift_m],
            'table_z_m': round(float(c.table_z_m), 4),
            'radius_cm': round(float(c.radius_est_m) * 100.0, 2),
            'height_cm': round(float(c.height_est_m) * 100.0, 2),
            'point_count': int(c.point_count),
            'yolo_conf': c.yolo_conf,
            'rgb_uv': [round(float(uv_c[0]), 1), round(float(uv_c[1]), 1)] if uv_c is not None else None,
            'rgb_uv_norm': (
                [round(uv_c[0] / color_intr.width, 5), round(uv_c[1] / color_intr.height, 5)]
                if uv_c is not None else None
            ),
        })

    # Keep lightweight above-table points so clicking directly on ANY cup in the head camera image
    # can snap to its exact calibrated 3D depth coordinate without re-querying the robot.
    ws_pts = pts_lift[
        (pts_lift[:, 0] >= SAFE_CUP_X_RANGE_M[0]) & (pts_lift[:, 0] <= SAFE_CUP_X_RANGE_M[1])
        & (pts_lift[:, 1] >= SAFE_CUP_Y_RANGE_M[0]) & (pts_lift[:, 1] <= SAFE_CUP_Y_RANGE_M[1])
        & (pts_lift[:, 2] >= (table_z or 0.0) + 0.025) & (pts_lift[:, 2] <= (table_z or 0.0) + 0.22)
    ]
    if len(ws_pts) > 2500:
        ws_pts = ws_pts[:: max(1, len(ws_pts) // 2500)]
    ws_uv_norm = []
    ws_xyz_valid = []
    for pt in ws_pts:
        uv_p = project_lift_point_to_rgb(pt, t_color_lift, color_intrinsics=color_intr)
        if uv_p is not None and 0.0 <= uv_p[0] < color_intr.width and 0.0 <= uv_p[1] < color_intr.height:
            ws_uv_norm.append([uv_p[0] / color_intr.width, uv_p[1] / color_intr.height])
            ws_xyz_valid.append([float(pt[0]), float(pt[1]), float(pt[2])])

    rgb_uv = cand_list[0]['rgb_uv']
    rgb_uv_norm = cand_list[0]['rgb_uv_norm']
    return {
        'status': 'ok',
        'depth_backend': depth_backend,
        'loc_mode': loc_mode,
        'lingbot_ms': lingbot_ms,
        'yolo_ms': yolo_ms,
        'yolo_conf': det.yolo_conf,
        'yolo_cup_count': len(yolo_cups),
        'cup_xyz_m': cand_list[0]['cup_xyz_m'],
        'table_z_m': cand_list[0]['table_z_m'],
        'radius_cm': cand_list[0]['radius_cm'],
        'height_cm': cand_list[0]['height_cm'],
        'point_count': cand_list[0]['point_count'],
        'rgb_uv': rgb_uv,
        'rgb_uv_norm': rgb_uv_norm,
        'candidates': cand_list,
        't_color_lift': np.round(t_color_lift, 6).tolist(),
        'cam_pos_lift': [round(float(v), 4) for v in cam_pos_lift],
        'above_pts_lift': ws_xyz_valid,
        'above_uv_norm': ws_uv_norm,
        'tf_path': tf_path,
        'depth_shape': list(depth_mm.shape),
        'read_at_ns': time.time_ns(),
    }


def select_cup_near_uv(
    detect_result: dict[str, Any],
    u_norm: float,
    v_norm: float,
) -> dict[str, Any] | None:
    """Snap a head-camera click `(u_norm, v_norm)` to the nearest detected cup candidate or depth cluster."""
    target_uv = np.array([float(u_norm), float(v_norm)], dtype=np.float64)
    # 1. Prefer snapping to a clean cylinder candidate within 7% of image width/height
    best_cand = None
    best_dist = 0.075
    for cand in detect_result.get('candidates') or ():
        uv = cand.get('rgb_uv_norm')
        if not uv:
            continue
        d = float(np.linalg.norm(np.asarray(uv, dtype=np.float64) - target_uv))
        if d < best_dist:
            best_dist = d
            best_cand = cand
    if best_cand is not None:
        return dict(best_cand, source='click_candidate')

    # 2. Fall back to direct depth-cloud neighborhood around clicked pixel (handles sparse clear cups!)
    pts = np.asarray(detect_result.get('above_pts_lift') or [], dtype=np.float64)
    uvs = np.asarray(detect_result.get('above_uv_norm') or [], dtype=np.float64)
    if len(pts) < 5 or len(uvs) != len(pts):
        return None
    dists = np.linalg.norm(uvs - target_uv[None, :], axis=-1)
    near = pts[dists <= 0.045]
    if len(near) < 5:
        return None
    table_z = float(detect_result.get('table_z_m', 0.12))
    cam_xy = np.asarray(detect_result.get('cam_pos_lift', [0.15, 0.0, 0.35]), dtype=np.float64)[:2]
    xy_med = np.median(near[:, :2], axis=0)
    ray = xy_med - cam_xy
    rn = float(np.linalg.norm(ray))
    is_lb = detect_result.get('depth_backend') == 'lingbot_v0.5'
    min_r = LINGBOT_CUP_MIN_RAY_RADIUS_M if is_lb else REAL_CUP_MIN_RAY_RADIUS_M
    front_p = LINGBOT_CUP_FRONT_PERCENTILE if is_lb else 15.0
    h_off = LINGBOT_CUP_GRASP_HEIGHT_OFFSET_M if is_lb else REAL_CUP_GRASP_HEIGHT_OFFSET_M
    if rn > 1e-4:
        u_ray = ray / rn
        u_perp = np.array([-u_ray[1], u_ray[0]], dtype=np.float64)
        rel = near[:, :2] - cam_xy[None, :]
        lat = rel @ u_perp
        along = rel @ u_ray
        rad_est = float(np.clip(0.5 * (np.percentile(lat, 95) - np.percentile(lat, 5)), min_r, 0.055))
        xy_ctr = cam_xy + (float(np.percentile(along, front_p)) + rad_est) * u_ray + 0.5 * float(np.percentile(lat, 95) + np.percentile(lat, 5)) * u_perp
    else:
        xy_ctr = xy_med
        rad_est = 0.040
    cup = np.array([xy_ctr[0], xy_ctr[1], table_z + h_off], dtype=np.float64)
    if not (SAFE_CUP_X_RANGE_M[0] <= cup[0] <= SAFE_CUP_X_RANGE_M[1]
            and SAFE_CUP_Y_RANGE_M[0] <= cup[1] <= SAFE_CUP_Y_RANGE_M[1]
            and SAFE_CUP_Z_RANGE_M[0] <= cup[2] <= SAFE_CUP_Z_RANGE_M[1]):
        return None
    return {
        'cup_xyz_m': [round(float(v), 4) for v in cup],
        'table_z_m': round(table_z, 4),
        'radius_cm': round(rad_est * 100.0, 2),
        'height_cm': round(float(np.percentile(near[:, 2], 95) - table_z) * 100.0, 2),
        'point_count': int(len(near)),
        'source': 'click_depth',
    }


_REMOTE_ROS2_STREAM_SCRIPT = r'''
import base64, json, sys, threading, time, zlib
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from tf2_msgs.msg import TFMessage

try:
    import cv2, numpy as np
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

interval_s = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
stop_ev = threading.Event()

def _watch_stdin():
    try:
        while True:
            line = sys.stdin.readline()
            if not line or line.strip() == "stop":
                break
    except Exception:
        pass
    stop_ev.set()

threading.Thread(target=_watch_stdin, daemon=True).start()

rclpy.init()
node = Node("x1_bkfs_live_tracker")
be_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=2)
rel_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=2)
tf_static_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST, depth=100)

latest = {"depth": None, "color": None, "depth_seq": 0, "depth_info": None, "color_info": None, "tf_static": {}, "tf_dyn": {}}
sent_static_n = 0
sent_info = False

def _enc_tf(t):
    tr = t.transform.translation
    r = t.transform.rotation
    return [float(tr.x), float(tr.y), float(tr.z), float(r.x), float(r.y), float(r.z), float(r.w)]

def _enc_color_jpeg(msg, out_w=640, out_h=360):
    if not _HAS_CV2 or msg is None:
        return None
    try:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(int(msg.height), int(msg.width), 3)
        enc = str(msg.encoding).lower()
        bgr = arr if "bgr" in enc else arr[:, :, ::-1]
        if bgr.shape[1] != out_w or bgr.shape[0] != out_h:
            bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        return {
            "width": int(out_w),
            "height": int(out_h),
            "format": "jpeg",
            "frame_id": str(msg.header.frame_id).lstrip("/"),
            "data_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        }
    except Exception:
        return None

def cb_depth(msg):
    latest["depth"] = msg
    latest["depth_seq"] += 1

def cb_color(msg):
    latest["color"] = msg

def cb_dinfo(msg):
    if latest["depth_info"] is None:
        latest["depth_info"] = {
            "width": int(msg.width), "height": int(msg.height), "k": [float(x) for x in msg.k],
        }

def cb_cinfo(msg):
    if latest["color_info"] is None:
        latest["color_info"] = {
            "width": int(msg.width), "height": int(msg.height),
            "k": [float(x) for x in msg.k], "d": [float(x) for x in msg.d],
            "frame_id": str(msg.header.frame_id).lstrip("/"),
        }

def cb_tf(bucket):
    def _cb(msg):
        for t in msg.transforms:
            p = str(t.header.frame_id).lstrip("/")
            c = str(t.child_frame_id).lstrip("/")
            if p and c:
                latest[bucket][p + "|" + c] = _enc_tf(t)
    return _cb

for q in (be_qos, rel_qos):
    node.create_subscription(Image, "/camera_head_front/depth/image_raw", cb_depth, q)
    node.create_subscription(Image, "/camera_head_front/color/image_raw", cb_color, q)
    node.create_subscription(CameraInfo, "/camera_head_front/depth/camera_info", cb_dinfo, q)
    node.create_subscription(CameraInfo, "/camera_head_front/color/camera_info", cb_cinfo, q)
    node.create_subscription(TFMessage, "/tf", cb_tf("tf_dyn"), q)
node.create_subscription(TFMessage, "/tf_static", cb_tf("tf_static"), tf_static_qos)

last_seq = 0
last_emit = 0.0
try:
    while not stop_ev.is_set() and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.04)
        now = time.monotonic()
        if (latest["depth"] is not None
                and latest["depth_seq"] != last_seq
                and latest["tf_static"]
                and latest["tf_dyn"]
                and (now - last_emit) >= interval_s):
            msg = latest["depth"]
            last_seq = latest["depth_seq"]
            last_emit = now
            pkt = {
                "depth": {
                    "height": int(msg.height),
                    "width": int(msg.width),
                    "encoding": str(msg.encoding),
                    "frame_id": str(msg.header.frame_id).lstrip("/"),
                    "data_b64": base64.b64encode(zlib.compress(bytes(msg.data), level=1)).decode("ascii"),
                },
                "tf_dyn": dict(latest["tf_dyn"]),
            }
            c_blob = _enc_color_jpeg(latest["color"])
            if c_blob is not None:
                pkt["color"] = c_blob
            if len(latest["tf_static"]) != sent_static_n:
                pkt["tf_static"] = dict(latest["tf_static"])
                sent_static_n = len(latest["tf_static"])
            if not sent_info and latest["depth_info"] and latest["color_info"]:
                pkt["depth_info"] = latest["depth_info"]
                pkt["color_info"] = latest["color_info"]
                sent_info = True
            print("BKFS_FRAME " + json.dumps(pkt), flush=True)
finally:
    try:
        node.destroy_node()
    except Exception:
        pass
    try:
        rclpy.shutdown()
    except Exception:
        pass
'''


class CupTrackFilter:
    """Temporal smoothing + 2-frame L4 jump confirmation + near-field/grasp latching for live cup tracking."""

    def __init__(
        self,
        initial_cup_xyz: list[float] | tuple[float, float, float] | np.ndarray,
        *,
        ema_alpha: float = 0.55,
        small_step_m: float = 0.035,
        confirm_tol_m: float = 0.035,
        max_jump_m: float = 0.30,
        near_pause_m: float = 0.24,
        ray_occlusion_m: float = 0.155,
        grasp_latch_grip: float = 0.55,
        require_fresh_acquire: bool = False,
    ):
        self.cup_xyz = np.asarray(initial_cup_xyz, dtype=np.float64).reshape(3).copy()
        self.ema_alpha = float(ema_alpha)
        self.small_step_m = float(small_step_m)
        self.confirm_tol_m = float(confirm_tol_m)
        self.max_jump_m = float(max_jump_m)
        self.near_pause_m = float(near_pause_m)
        self.ray_occlusion_m = float(ray_occlusion_m)
        self.grasp_latch_grip = float(grasp_latch_grip)
        self.acquired = not bool(require_fresh_acquire)
        self._pending_jump: np.ndarray | None = None
        self.latched = False
        self.latch_reason = ''
        self.updates = 0

    def check_guard(
        self,
        *,
        stage: str | None,
        right_tcp: np.ndarray | None,
        right_grip: float | None,
        right_opened: bool = False,
        left_tcp: np.ndarray | None = None,
        cam_pos: np.ndarray | None = None,
    ) -> tuple[bool, str]:
        """Return `(allow_update, status_reason)` based on stage, proximity, and grasp latch."""
        if stage is not None and stage != 'grasp_soda_and_cup':
            self.latched = True
            self.latch_reason = f'阶段 {stage} 已锁定杯子目标位'
            return False, self.latch_reason

        if self.latched:
            return False, self.latch_reason

        if stage == 'grasp_soda_and_cup' and left_tcp is not None:
            l_tcp = np.asarray(left_tcp, dtype=np.float64).reshape(3)
            if l_tcp[2] < 0.27 and l_tcp[0] >= 0.42 and abs(l_tcp[1]) <= 0.12:
                return False, '左臂处于桌面中前方低位（暂停更新防遮挡）'

        if stage == 'grasp_soda_and_cup' and right_tcp is not None and self.acquired:
            dist_3d = float(np.linalg.norm(right_tcp - self.cup_xyz))
            dist_xy = float(np.linalg.norm(right_tcp[:2] - self.cup_xyz[:2]))
            if right_grip is not None and right_grip <= self.grasp_latch_grip and (right_opened or dist_xy <= 0.12):
                self.latched = True
                self.latch_reason = '右爪闭合轻握杯子，已锁存目标位'
                return False, self.latch_reason
            if dist_3d <= self.near_pause_m:
                # Right wrist/fingers are approaching the cup in depth view: pause updates to avoid arm occlusion.
                return False, f'末端距杯 {dist_3d * 100:.1f} cm（近场暂停更新防右臂遮挡）'
            if cam_pos is not None:
                # Also pause if the approaching right hand crosses inside the head-camera -> cup viewing
                # corridor (e.g. reaching diagonally toward a shifted cup).
                cam = np.asarray(cam_pos, dtype=np.float64).reshape(3)
                ray = self.cup_xyz - cam
                ray_len2 = float(np.dot(ray, ray))
                if ray_len2 > 1e-6:
                    t_proj = float(np.dot(right_tcp - cam, ray) / ray_len2)
                    if 0.15 <= t_proj <= 1.05:
                        closest = cam + t_proj * ray
                        ray_dist = float(np.linalg.norm(right_tcp - closest))
                        if ray_dist <= self.ray_occlusion_m:
                            return False, f'右臂进入头部视线走廊（距视线 {ray_dist * 100:.1f} cm，暂停更新防遮挡）'

        return True, ('tracking' if self.acquired else 'acquiring')

    def update(self, candidate_xyz: np.ndarray) -> tuple[bool, np.ndarray, str]:
        """Filter a new 3D detection; returns `(changed, current_cup_xyz, event_tag)`."""
        cand = np.asarray(candidate_xyz, dtype=np.float64).reshape(3)
        if not np.isfinite(cand).all():
            return False, self.cup_xyz.copy(), 'invalid'
        if not (SAFE_CUP_X_RANGE_M[0] <= cand[0] <= SAFE_CUP_X_RANGE_M[1]
                and SAFE_CUP_Y_RANGE_M[0] <= cand[1] <= SAFE_CUP_Y_RANGE_M[1]
                and SAFE_CUP_Z_RANGE_M[0] <= cand[2] <= SAFE_CUP_Z_RANGE_M[1]):
            return False, self.cup_xyz.copy(), 'out_of_workspace'

        if not self.acquired:
            # First fresh lock of this run (after module clears): confirm 2 consecutive frames
            # without comparing against stale coordinates from any previous rollout.
            if self._pending_jump is not None and float(np.linalg.norm(cand - self._pending_jump)) <= self.confirm_tol_m:
                self.cup_xyz = 0.5 * (self._pending_jump + cand)
                self._pending_jump = None
                self.acquired = True
                self.updates += 1
                return True, self.cup_xyz.copy(), 'acquired'
            self._pending_jump = cand.copy()
            return False, self.cup_xyz.copy(), 'acquiring_confirm'

        delta = float(np.linalg.norm(cand - self.cup_xyz))
        if delta > self.max_jump_m:
            # Reject single-frame wild jumps; require 2 agreeing consecutive frames even for big relocations.
            if self._pending_jump is not None and float(np.linalg.norm(cand - self._pending_jump)) <= self.confirm_tol_m:
                self.cup_xyz = 0.5 * (self._pending_jump + cand)
                self._pending_jump = None
                self.updates += 1
                return True, self.cup_xyz.copy(), 'relocated'
            self._pending_jump = cand.copy()
            return False, self.cup_xyz.copy(), 'pending_confirm'

        if delta <= self.small_step_m:
            self._pending_jump = None
            self.cup_xyz = (1.0 - self.ema_alpha) * self.cup_xyz + self.ema_alpha * cand
            self.updates += 1
            return True, self.cup_xyz.copy(), 'ema'

        # Medium/large move (3.5-30 cm, e.g., L4 dynamic slide or module uncovering cup): confirm over 2 consecutive frames.
        if self._pending_jump is not None and float(np.linalg.norm(cand - self._pending_jump)) <= self.confirm_tol_m:
            self.cup_xyz = 0.5 * (self._pending_jump + cand)
            self._pending_jump = None
            self.updates += 1
            return True, self.cup_xyz.copy(), 'dynamic_shift'
        self._pending_jump = cand.copy()
        return False, self.cup_xyz.copy(), 'pending_confirm'


class LiveCupTracker:
    """Persistent read-only ~4 Hz ROS2 head RGB-D cup tracker for closed-loop BKFS during runs."""

    def __init__(
        self,
        collection_config: dict[str, Any],
        *,
        initial_cup_xyz: list[float] | tuple[float, float, float],
        state_provider: Callable[[], np.ndarray | None] | None = None,
        stage_provider: Callable[[], tuple[str | None, bool]] | None = None,
        on_update: Callable[[list[float], dict[str, Any]], None] | None = None,
        interval_s: float = 0.25,
        use_lingbot_depth: bool = True,
        use_yolo_seg: bool = True,
        require_fresh_acquire: bool = True,
    ):
        self.config = dict(collection_config)
        self.state_provider = state_provider
        self.stage_provider = stage_provider
        self.on_update = on_update
        self.interval_s = max(0.15, float(interval_s))
        self.use_lingbot_depth = bool(use_lingbot_depth)
        self.use_yolo_seg = bool(use_yolo_seg)
        self.kin = X1BimanualKinematics()
        self.filter = CupTrackFilter(initial_cup_xyz, require_fresh_acquire=require_fresh_acquire)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._hb_thread: threading.Thread | None = None
        self._status: dict[str, Any] = {
            'active': False,
            'connected': False,
            'acquired': self.filter.acquired,
            'latched': False,
            'status_text': '正在连接实时深度流…',
            'cup_xyz_m': [round(float(v), 4) for v in self.filter.cup_xyz],
            'updates': 0,
            'fps': 0.0,
            'error': '',
        }

    def start(self) -> None:
        ssh_host = str(self.config.get('ssh_host', '')).strip()
        container = str(self.config.get('container', '')).strip()
        if not ssh_host or not container:
            raise RuntimeError('数采配置缺少 ssh_host 或 container，无法启动实时目标追踪')
        shell = (
            f'source /opt/ros/jazzy/setup.bash; exec python3 -u -c '
            f'{shlex.quote(_REMOTE_ROS2_STREAM_SCRIPT)} {self.interval_s:.3f}'
        )
        remote_cmd = f'docker exec -i {shlex.quote(container)} bash -c {shlex.quote(shell)}'
        self._stop.clear()
        self._proc = subprocess.Popen(
            ssh_args(ssh_host) + [remote_cmd],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        with self._lock:
            self._status['active'] = True
        if self.use_lingbot_depth:
            get_lingbot_depth_client().warmup_async()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True, name='x1-bkfs-track-hb')
        self._hb_thread.start()
        self._thread = threading.Thread(target=self._read_loop, daemon=True, name='x1-bkfs-track')
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.write('stop\n')
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.5)
        with self._lock:
            self._status['active'] = False
            self._status['connected'] = False

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(0.5):
            proc = self._proc
            if proc is None or proc.poll() is not None:
                break
            try:
                proc.stdin.write('alive\n')
                proc.stdin.flush()
            except Exception:
                break

    def _read_loop(self) -> None:
        tf_static: dict[str, list[float]] = {}
        depth_intr = DEFAULT_HEAD_DEPTH_INTRINSICS
        color_intr = DEFAULT_HEAD_COLOR_INTRINSICS
        color_frame = 'camera_head_front_color_optical_frame'
        frame_times: deque[float] = deque(maxlen=12)

        try:
            proc = self._proc
            if proc is None or proc.stdout is None:
                return
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                if not line.startswith('BKFS_FRAME '):
                    continue
                pkt = json.loads(line[len('BKFS_FRAME '):])
                now_mono = time.monotonic()
                frame_times.append(now_mono)
                fps = (
                    (len(frame_times) - 1) / max(1e-3, frame_times[-1] - frame_times[0])
                    if len(frame_times) > 1 else 0.0
                )

                if pkt.get('tf_static'):
                    tf_static.update(pkt['tf_static'])
                d_info = pkt.get('depth_info') or {}
                if len(d_info.get('k', ())) == 9 and d_info['k'][0] > 0:
                    dk = d_info['k']
                    depth_intr = DepthIntrinsics(
                        fx=float(dk[0]), fy=float(dk[4]), cx=float(dk[2]), cy=float(dk[5]),
                        width=int(d_info.get('width', 640)), height=int(d_info.get('height', 400)),
                    )
                c_info = pkt.get('color_info') or {}
                if len(c_info.get('k', ())) == 9 and c_info['k'][0] > 0:
                    ck = c_info['k']
                    color_frame = str(c_info.get('frame_id') or color_frame).lstrip('/')
                    color_intr = ColorIntrinsics(
                        fx=float(ck[0]), fy=float(ck[4]), cx=float(ck[2]), cy=float(ck[5]),
                        width=int(c_info.get('width', 1280)), height=int(c_info.get('height', 720)),
                        dist=tuple(float(v) for v in c_info.get('d', DEFAULT_HEAD_COLOR_INTRINSICS.dist)),
                    )

                state_14 = self.state_provider() if self.state_provider is not None else None
                stage, right_opened = (
                    self.stage_provider() if self.stage_provider is not None else (None, False)
                )
                right_tcp = None
                right_grip = None
                left_tcp = None
                if state_14 is not None and len(state_14) >= 14 and np.isfinite(state_14[:14]).all():
                    t_r, _ = self.kin.fk_and_jacobian('right', state_14[7:13])
                    t_l, _ = self.kin.fk_and_jacobian('left', state_14[:6])
                    right_tcp = t_r[:3, 3]
                    left_tcp = t_l[:3, 3]
                    right_grip = float(state_14[13])

                tf_dyn = pkt.get('tf_dyn') or {}
                depth_blob = pkt['depth']
                depth_frame = str(depth_blob.get('frame_id') or 'camera_head_front_depth_optical_frame').lstrip('/')
                try:
                    t_lift_depth, _ = resolve_tf_edges(tf_static, tf_dyn, depth_frame, 'lift_link')
                    t_color_lift, _ = resolve_tf_edges(tf_static, tf_dyn, 'lift_link', color_frame)
                except Exception:
                    continue

                allow, guard_reason = self.filter.check_guard(
                    stage=stage,
                    right_tcp=right_tcp,
                    right_grip=right_grip,
                    right_opened=right_opened,
                    left_tcp=left_tcp,
                    cam_pos=t_lift_depth[:3, 3],
                )
                if not allow:
                    with self._lock:
                        self._status.update(
                            connected=True,
                            acquired=self.filter.acquired,
                            latched=self.filter.latched,
                            status_text=guard_reason,
                            fps=round(fps, 1),
                        )
                    if self.filter.latched and stage not in (None, 'grasp_soda_and_cup'):
                        break  # No longer needed after grasp_soda_and_cup completes
                    continue

                depth_mm = _decode_ros_depth(depth_blob)
                perc = _perceive_rgbd(
                    depth_mm,
                    depth_intr,
                    color_intr,
                    t_lift_depth,
                    t_color_lift,
                    color_blob=pkt.get('color'),
                    use_lingbot_depth=self.use_lingbot_depth,
                    use_yolo_seg=self.use_yolo_seg,
                    resolution_level=5,
                )
                depth_backend = perc['depth_backend']
                lingbot_ms = perc['lingbot_ms']
                yolo_ms = perc['yolo_ms']
                _, candidates, loc_mode, _ = _localize_cup_candidates(
                    perc,
                    state_14=state_14,
                    kin=self.kin,
                    workspace_x=(0.60, 0.95),
                    prior_xy_lift=(
                        (float(self.filter.cup_xyz[0]), float(self.filter.cup_xyz[1]))
                        if self.filter.acquired
                        else (0.78, -0.04)
                    ),
                    arm_mask_kwargs=dict(
                        clear_radius_m=0.11,
                        left_clear_radius_m=0.16,
                        mask_left_module_cylinder=True,
                        module_xy_radius_m=0.115,
                    ),
                    left_tcp_xy=(left_tcp[:2] if left_tcp is not None else None),
                    left_tcp_exclude_m=0.16,
                )

                if not candidates:
                    with self._lock:
                        self._status.update(connected=True, status_text='实时目标追踪中（本帧暂未见杯，保持上次坐标）', fps=round(fps, 1))
                    continue

                det = candidates[0]
                changed, cur_cup, ev_tag = self.filter.update(det.center_lift_m)
                uv = project_lift_point_to_rgb(cur_cup, t_color_lift, color_intrinsics=color_intr)
                uv_norm = (
                    [round(uv[0] / color_intr.width, 5), round(uv[1] / color_intr.height, 5)]
                    if uv is not None else None
                )
                backend_tag = format_perception_tag(
                    depth_backend,
                    lingbot_ms,
                    loc_mode=loc_mode,
                    yolo_ms=yolo_ms,
                    yolo_conf=det.yolo_conf,
                )
                info = {
                    'active': True,
                    'connected': True,
                    'acquired': self.filter.acquired,
                    'latched': self.filter.latched,
                    'depth_backend': depth_backend,
                    'loc_mode': loc_mode,
                    'lingbot_ms': lingbot_ms,
                    'yolo_ms': yolo_ms,
                    'yolo_conf': det.yolo_conf,
                    'event': ev_tag,
                    'status_text': (
                        f'视角已无遮挡，正在确认杯子 3D 位置 ({backend_tag}) {fps:.1f} Hz…'
                        if not self.filter.acquired
                        else (
                            f'实时杯子追踪 ({backend_tag}) {fps:.1f} Hz · 已更新 {self.filter.updates} 次'
                            + (' · 已锁定新杯位!' if ev_tag == 'acquired'
                               else (' · 检测到杯子移动!' if ev_tag in ('dynamic_shift', 'relocated') else ''))
                        )
                    ),
                    'cup_xyz_m': [round(float(v), 4) for v in cur_cup],
                    'table_z_m': round(float(det.table_z_m), 4),
                    'radius_cm': round(float(det.radius_est_m) * 100.0, 2),
                    'height_cm': round(float(det.height_est_m) * 100.0, 2),
                    'point_count': int(det.point_count),
                    'rgb_uv_norm': uv_norm,
                    't_color_lift': np.round(t_color_lift, 6).tolist(),
                    'updates': self.filter.updates,
                    'fps': round(fps, 1),
                    'error': '',
                }
                with self._lock:
                    self._status = dict(info)
                if changed and self.on_update is not None:
                    self.on_update(info['cup_xyz_m'], info)
        except Exception as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._status['error'] = str(exc)
                    self._status['status_text'] = f'实时目标追踪异常：{str(exc)[:80]}'
        finally:
            with self._lock:
                self._status['active'] = False
                self._status['connected'] = False

