"""Persistent GPU worker for LingBot-Depth v0.5 RGB-D metric depth completion (+ optional YOLO26s-seg).

Launched lazily by `x1_inference/bkfs_depth.py` under `.venvs/x1-openpi-inference/bin/python`
(PyTorch 2.7+CUDA), allowing the CPU-only PyQt GUI and 4 Hz LiveCupTracker to complete
transparent-object DaBai depth maps in ~65-95 ms on RTX 4090 and optionally extract zero-shot
YOLO26s-seg `cup` instance masks in ~3.8 ms within the same GPU round-trip.

Binary framing protocol on stdin/stdout:
  Request:  1 UTF-8 JSON line:
              {"width": W, "height": H, "rgb_format": "jpeg"|"rgb", "rgb_bytes": N1,
               "depth_bytes": N2, "fx": float, "fy": float, "cx": float, "cy": float,
               "resolution_level": 9, "yolo_seg": true, "yolo_conf": 0.25}
            followed immediately by N1 bytes (RGB JPEG or raw H*W*3 uint8) + N2 bytes
            (raw H*W float32 aligned depth in meters, 0 = missing hole).
  Response: 1 UTF-8 JSON line:
              {"ok": true, "width": W, "height": H, "infer_ms": float, "depth_bytes": M,
               "yolo_ms": float|null, "yolo_cups": [...], "mask_bytes": K}
            followed immediately by M = H*W*2 bytes (raw uint16 completed depth in mm)
            and optionally K = H*W bytes (raw uint8 instance-ID mask map, 0=bg, 1..N=cup).
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

DEFAULT_LINGBOT_CKPT = Path(os.environ.get('X1_LINGBOT_DEPTH_CKPT', str(Path.home() / 'models/lingbot-depth-pretrain-vitl-14-v0.5/model.pt')))
DEFAULT_YOLO_CKPT = Path(os.environ.get('X1_YOLO_CUP_CKPT', str(Path.home() / 'models/yolo26/yolo26s-seg.pt')))
COCO_CUP_CLASS_ID = 41
REPO_THIRD_PARTY = Path(__file__).resolve().parents[1] / 'third_party' / 'lingbot-depth'


def _read_exact(stream, n: int) -> bytes:
    if n <= 0:
        return b''
    chunks = []
    rem = n
    while rem > 0:
        buf = stream.read(rem)
        if not buf:
            raise EOFError(f'Unexpected EOF while reading {n} bytes (remaining {rem})')
        chunks.append(buf)
        rem -= len(buf)
    return b''.join(chunks)


def _write_json_and_payload(out, header: dict, payload: bytes = b'') -> None:
    line = (json.dumps(header, ensure_ascii=False) + '\n').encode('utf-8')
    out.write(line)
    if payload:
        out.write(payload)
    out.flush()


def _run_yolo_cup_seg(
    yolo_model,
    rgb_np: np.ndarray,
    *,
    device: torch.device,
    conf: float = 0.25,
    max_instances: int = 15,
) -> tuple[np.ndarray | None, list[dict], float]:
    """Run zero-shot YOLO26s-seg for COCO `cup` class (id=41) on an RGB `(H, W, 3)` uint8 image.

    Returns `(mask_id_map_or_None, yolo_cups_meta, yolo_ms)` where `mask_id_map` is `(H, W) uint8`
    with `0 = background` and `1..K = cup instance id` (higher-confidence cups paint last).
    """
    h, w = int(rgb_np.shape[0]), int(rgb_np.shape[1])
    # Ultralytics expects OpenCV BGR order when given a numpy ndarray.
    bgr_np = np.ascontiguousarray(rgb_np[:, :, ::-1])
    t0 = time.perf_counter()
    res = yolo_model.predict(
        bgr_np,
        conf=float(conf),
        classes=[COCO_CUP_CLASS_ID],
        imgsz=640,
        retina_masks=True,
        verbose=False,
        device=0 if device.type == 'cuda' else 'cpu',
    )[0]
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    yolo_ms = round((time.perf_counter() - t0) * 1e3, 1)

    if res.boxes is None or len(res.boxes) == 0 or res.masks is None or res.masks.data is None:
        return None, [], yolo_ms

    confs = res.boxes.conf.detach().float().cpu().numpy()
    boxes = res.boxes.xyxy.detach().float().cpu().numpy()
    masks = res.masks.data.detach().float().cpu().numpy()  # (N, Hm, Wm)

    order = np.argsort(-confs)[:max_instances]
    mask_id_map = np.zeros((h, w), dtype=np.uint8)
    cups_meta: list[dict] = []

    # Paint from lowest confidence to highest so higher-confidence cup owns any overlap.
    selected: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    for rank, idx in enumerate(order, start=1):
        m = masks[int(idx)]
        if m.shape != (h, w):
            m_im = Image.fromarray((m > 0.5).astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
            m_bool = np.asarray(m_im, dtype=np.uint8) > 127
        else:
            m_bool = m > 0.5
        area = int(m_bool.sum())
        if area < 16:
            continue
        selected.append((rank, float(confs[int(idx)]), boxes[int(idx)], m_bool))

    if not selected:
        return None, [], yolo_ms

    for inst_id, c_val, xyxy, m_bool in reversed(selected):
        mask_id_map[m_bool] = np.uint8(inst_id)

    for inst_id, c_val, xyxy, m_bool in selected:
        cups_meta.append({
            'id': int(inst_id),
            'conf': round(float(c_val), 3),
            'bbox_xyxy': [round(float(v), 1) for v in xyxy.tolist()],
            'area_px': int((mask_id_map == inst_id).sum()),
        })
    return mask_id_map, cups_meta, yolo_ms


def main() -> int:
    parser = argparse.ArgumentParser(description='Persistent LingBot-Depth v0.5 (+ YOLO26s-seg) GPU worker')
    parser.add_argument('--ckpt', type=str, default=str(DEFAULT_LINGBOT_CKPT))
    parser.add_argument('--yolo-ckpt', type=str, default=str(DEFAULT_YOLO_CKPT))
    parser.add_argument('--yolo-conf', type=float, default=0.25)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    os.environ.setdefault('YOLO_AUTOINSTALL', 'false')

    if REPO_THIRD_PARTY.is_dir() and str(REPO_THIRD_PARTY) not in sys.path:
        sys.path.insert(0, str(REPO_THIRD_PARTY))

    inp = sys.stdin.buffer
    out = sys.stdout.buffer

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        _write_json_and_payload(out, {'ready': False, 'error': f'权重文件不存在：{ckpt_path}'})
        return 1

    yolo_model = None
    yolo_error = ''
    try:
        from mdm.model.v2 import MDMModel

        t0 = time.perf_counter()
        device = torch.device(args.device)
        model = MDMModel.from_pretrained(str(ckpt_path))
        model.enable_pytorch_native_sdpa()
        model = model.to(device).eval()

        # One-shot warmup so CUDA kernels & SDPA workspaces are allocated up front.
        use_fp16 = device.type == 'cuda'
        with torch.inference_mode():
            w_img = torch.zeros((1, 3, 360, 640), dtype=torch.float32, device=device)
            w_dep = torch.full((1, 360, 640), 0.85, dtype=torch.float32, device=device)
            w_intr = torch.tensor(
                [[[0.56, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]],
                dtype=torch.float32,
                device=device,
            )
            _ = model.infer(w_img, depth_in=w_dep, intrinsics=w_intr, resolution_level=5, use_fp16=use_fp16)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)

        yolo_ckpt_str = str(args.yolo_ckpt or '').strip()
        if yolo_ckpt_str:
            yolo_path = Path(yolo_ckpt_str)
            if yolo_path.is_file():
                try:
                    from ultralytics import YOLO
                    yolo_model = YOLO(str(yolo_path))
                    yolo_model.to(device)
                    # Warmup YOLO26s-seg once so first live frame is ~3.8 ms
                    _ = _run_yolo_cup_seg(
                        yolo_model,
                        np.zeros((360, 640, 3), dtype=np.uint8),
                        device=device,
                        conf=float(args.yolo_conf),
                    )
                except Exception as y_exc:
                    yolo_model = None
                    yolo_error = f'{type(y_exc).__name__}: {y_exc}'
            else:
                yolo_error = f'YOLO权重不存在：{yolo_path}'

        load_ms = round((time.perf_counter() - t0) * 1e3, 1)
        vram_gb = round(torch.cuda.memory_allocated(device) / 1e9, 2) if device.type == 'cuda' else 0.0
        _write_json_and_payload(out, {
            'ready': True,
            'device': str(device),
            'load_ms': load_ms,
            'vram_gb': vram_gb,
            'yolo_ready': yolo_model is not None,
            'yolo_ckpt': yolo_ckpt_str if yolo_model is not None else '',
            'yolo_error': yolo_error,
        })
    except Exception as exc:
        _write_json_and_payload(out, {'ready': False, 'error': f'{type(exc).__name__}: {exc}'})
        return 1

    while True:
        raw_line = inp.readline()
        if not raw_line:
            break
        line = raw_line.decode('utf-8', errors='replace').strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            _write_json_and_payload(out, {'ok': False, 'error': f'JSON parse error: {exc}'})
            continue
        if req.get('cmd') == 'quit':
            _write_json_and_payload(out, {'ok': True, 'quit': True})
            break

        try:
            w = int(req['width'])
            h = int(req['height'])
            rgb_fmt = str(req.get('rgb_format', 'jpeg')).lower()
            rgb_n = int(req['rgb_bytes'])
            dep_n = int(req['depth_bytes'])
            fx = float(req['fx'])
            fy = float(req['fy'])
            cx = float(req['cx'])
            cy = float(req['cy'])
            res_lvl = max(0, min(9, int(req.get('resolution_level', 9))))

            rgb_raw = _read_exact(inp, rgb_n)
            dep_raw = _read_exact(inp, dep_n)

            if rgb_fmt == 'jpeg':
                im = Image.open(io.BytesIO(rgb_raw)).convert('RGB')
                if im.size != (w, h):
                    im = im.resize((w, h), Image.BILINEAR)
                rgb_np = np.asarray(im, dtype=np.uint8)
            else:
                rgb_np = np.frombuffer(rgb_raw, dtype=np.uint8).reshape(h, w, 3)

            dep_np = np.frombuffer(dep_raw, dtype=np.float32).reshape(h, w).copy()
            dep_np[~np.isfinite(dep_np) | (dep_np <= 0.05) | (dep_np > 5.0)] = 0.0

            t_inf = time.perf_counter()
            img_t = torch.from_numpy(rgb_np.astype(np.float32) * (1.0 / 255.0)).permute(2, 0, 1).unsqueeze(0).to(device)
            dep_t = torch.from_numpy(dep_np).unsqueeze(0).to(device)
            intr_t = torch.tensor(
                [[[fx / float(w), 0.0, cx / float(w)],
                  [0.0, fy / float(h), cy / float(h)],
                  [0.0, 0.0, 1.0]]],
                dtype=torch.float32,
                device=device,
            )
            with torch.inference_mode():
                result = model.infer(
                    img_t,
                    depth_in=dep_t,
                    intrinsics=intr_t,
                    resolution_level=res_lvl,
                    use_fp16=use_fp16,
                )
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
            depth_out_m = result['depth'][0].detach().float().cpu().numpy()
            infer_ms = round((time.perf_counter() - t_inf) * 1e3, 1)

            depth_out_m = np.where(np.isfinite(depth_out_m) & (depth_out_m > 0.05) & (depth_out_m < 10.0), depth_out_m, 0.0)
            depth_mm = np.clip(np.round(depth_out_m * 1000.0), 0.0, 65535.0).astype(np.uint16)
            payload = depth_mm.tobytes()

            want_yolo = bool(req.get('yolo_seg', False)) and yolo_model is not None
            yolo_ms = None
            yolo_cups: list[dict] = []
            mask_payload = b''
            if want_yolo:
                try:
                    y_conf = float(req.get('yolo_conf', args.yolo_conf))
                    mask_id_map, yolo_cups, yolo_ms = _run_yolo_cup_seg(
                        yolo_model,
                        rgb_np,
                        device=device,
                        conf=y_conf,
                    )
                    if mask_id_map is not None:
                        mask_payload = np.ascontiguousarray(mask_id_map, dtype=np.uint8).tobytes()
                except Exception:
                    yolo_cups = []
                    mask_payload = b''

            _write_json_and_payload(
                out,
                {
                    'ok': True,
                    'width': w,
                    'height': h,
                    'infer_ms': infer_ms,
                    'depth_bytes': len(payload),
                    'yolo_ms': yolo_ms,
                    'yolo_cups': yolo_cups,
                    'mask_bytes': len(mask_payload),
                },
                payload + mask_payload,
            )
        except EOFError:
            break
        except Exception as exc:
            _write_json_and_payload(out, {'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
