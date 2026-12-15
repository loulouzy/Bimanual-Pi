"""Convert completed X1 hybrid/live rollouts to 30 Hz stage-prompted LeRobot v2.1 datasets.

Reads full-rate 30 Hz cameras + 200 Hz arm/gripper states from ``samples.jsonl`` and
SDK-acknowledged targets (``joint_ack`` / ``gripper_ack``, from both policy and
``grasp_right_teleop`` leader teleop) from ``events.jsonl``, then exports an OpenPI-pinned
LeRobot v2.1 dataset matching ``x1_data_collection/export_edited.py``.

Usage (preview without LeRobot):
    x1_inference/.venv/bin/python -m x1_inference.rollout_to_lerobot --dry-run <rollout_dir>...

Usage (export LeRobot v2.1 using the OpenPI/LeRobot venv):
    .venvs/x1-openpi-inference/bin/python -m x1_inference.rollout_to_lerobot \
        --output /path/to/lerobot_dataset --repo-id local/x1_hybrid_cup_grasp <rollout_dir>...
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import gc
import json
from pathlib import Path
import sys
from types import MethodType

import numpy as np

from .rollout import contained, load_sample_payload, read_rollout, rollout_finalized, verify_archive

CAMERA_KEYS = {'head': 'front', 'left_wrist': 'left', 'right_wrist': 'right'}
DIMENSION_NAMES = [
    f'{side}_{name}'
    for side in ('left', 'right')
    for name in ('j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper')
]


def _prompt_timeline(meta, events):
    """Build sorted [(time_ns, prompt_str)] from recorded harness/policy prompt events."""
    changes = []
    for ev in events:
        kind = ev.get('kind')
        if kind in ('stage_transition', 'stage_override', 'rtc_prompt_change') and ev.get('prompt'):
            changes.append((int(ev['time_ns']), str(ev['prompt'])))
        elif kind == 'policy_observation' and ev.get('prompt') and not changes:
            changes.append((int(ev['time_ns']), str(ev['prompt'])))
    changes.sort(key=lambda item: item[0])
    if not changes:
        changes.append((int(meta['started_ns']), str(meta.get('prompt') or 'Pour the soda water into the cup using both arms.')))
    return changes


def _prompt_at(timeline, stamp_ns):
    stamps = [t for t, _ in timeline]
    idx = bisect_right(stamps, stamp_ns) - 1
    return timeline[max(0, idx)][1]


def _latest_before(stamps, values, stamp_ns):
    idx = bisect_right(stamps, stamp_ns) - 1
    return None if idx < 0 else (stamps[idx], values[idx])


def extract_rollout_frames(rollout_dir: Path, *, fps: int = 30, max_camera_age_s: float = 0.25,
                           max_state_age_s: float = 0.25, verify_checksums: bool = False):
    """Align one rollout onto a causal 30 Hz timeline with state, action, cameras, and stage prompt."""
    rollout_dir = Path(rollout_dir).resolve()
    meta = read_rollout(rollout_dir)
    if not rollout_finalized(meta):
        raise ValueError(f'Rollout 尚未结束录制：{rollout_dir.name}')
    if verify_checksums and meta.get('status') == 'complete':
        check = verify_archive(rollout_dir, payloads=False)
        if not check['valid']:
            raise ValueError(f'{rollout_dir.name} 索引校验失败：' + '；'.join(check['errors']))
    if meta.get('observation_sides') != ['left', 'right'] or meta.get('dimension') != 14:
        raise ValueError(f'仅支持 14 维双臂 Rollout：{rollout_dir.name}')

    full_open = float(meta.get('collection_config', {}).get('x1_gripper_full_open', 1.53))
    with contained(rollout_dir, 'events.jsonl').open('r', encoding='utf-8') as f:
        events = [json.loads(line) for line in f if line.strip()]

    # Collect SDK-confirmed targets (both policy and right-arm leader teleop emit joint_ack/gripper_ack).
    joint_acks = {'left': ([], []), 'right': ([], [])}
    grip_acks = {'left': ([], []), 'right': ([], [])}
    teleop_acks = 0
    for ev in events:
        if ev.get('kind') != 'sdk_event':
            continue
        side = ev.get('side')
        if side not in ('left', 'right'):
            continue
        stamp = ev.get('ack_ns')
        if type(stamp) is not int:
            continue
        if ev.get('event') == 'joint_ack' and isinstance(ev.get('target'), list) and len(ev['target']) == 6:
            joint_acks[side][0].append(stamp)
            joint_acks[side][1].append(np.asarray(ev['target'], dtype=np.float32))
            if ev.get('source') == 'leader_teleop':
                teleop_acks += 1
        elif ev.get('event') == 'gripper_ack' and ev.get('target_ratio') is not None:
            grip_acks[side][0].append(stamp)
            grip_acks[side][1].append(float(np.clip(ev['target_ratio'], 0.0, 1.0)))

    for side in ('left', 'right'):
        if not joint_acks[side][0]:
            raise ValueError(f'{rollout_dir.name} 缺少 {side} 臂 joint_ack，无法构造动作序列')
        order = np.argsort(joint_acks[side][0])
        joint_acks[side] = ([joint_acks[side][0][i] for i in order], [joint_acks[side][1][i] for i in order])
        if grip_acks[side][0]:
            gorder = np.argsort(grip_acks[side][0])
            grip_acks[side] = ([grip_acks[side][0][i] for i in gorder], [grip_acks[side][1][i] for i in gorder])

    # Load sensor streams from samples.jsonl.
    arm_states = {'left': ([], []), 'right': ([], [])}
    grip_states = {'left': ([], []), 'right': ([], [])}
    cameras = {k: ([], []) for k in CAMERA_KEYS}
    with contained(rollout_dir, 'samples.jsonl').open('r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            sample = row.get('sample') or {}
            stream = sample.get('stream', '')
            stamp = sample.get('aligned_timestamp_ns')
            if type(stamp) is not int:
                continue
            if stream == 'arm_state/left':
                arm_states['left'][0].append(stamp)
                arm_states['left'][1].append(np.asarray(sample['position'][:6], dtype=np.float32))
            elif stream == 'arm_state/right':
                arm_states['right'][0].append(stamp)
                arm_states['right'][1].append(np.asarray(sample['position'][:6], dtype=np.float32))
            elif stream == 'gripper_state/left':
                grip_states['left'][0].append(stamp)
                grip_states['left'][1].append(float(np.clip(sample['position'][0] / full_open, 0.0, 1.0)))
            elif stream == 'gripper_state/right':
                grip_states['right'][0].append(stamp)
                grip_states['right'][1].append(float(np.clip(sample['position'][0] / full_open, 0.0, 1.0)))
            elif stream.startswith('camera/'):
                key = stream.split('/', 1)[1]
                if key in cameras and 'path' in row:
                    cameras[key][0].append(stamp)
                    cameras[key][1].append(row)

    for name, (stamps, vals) in (*arm_states.items(), *grip_states.items(), *cameras.items()):
        if not stamps:
            raise ValueError(f'{rollout_dir.name} 缺少传感器流：{name}')

    # Start right after both arms have begun receiving commands and all sensors are live.
    start_ns = max(
        joint_acks['left'][0][0],
        joint_acks['right'][0][0],
        arm_states['left'][0][0],
        arm_states['right'][0][0],
        grip_states['left'][0][0],
        grip_states['right'][0][0],
        *(cameras[k][0][0] for k in CAMERA_KEYS),
    )
    end_ns = min(
        int(meta['ended_ns']),
        max(joint_acks['left'][0][-1], joint_acks['right'][0][-1]) + int(0.1 * 1e9),
        arm_states['left'][0][-1],
        arm_states['right'][0][-1],
        *(cameras[k][0][-1] for k in CAMERA_KEYS),
    )
    if end_ns <= start_ns:
        raise ValueError(f'{rollout_dir.name} 有效时间范围为空')

    prompts = _prompt_timeline(meta, events)
    step_ns = round(1e9 / fps)
    cam_max_ns = round(max_camera_age_s * 1e9)
    state_max_ns = round(max_state_age_s * 1e9)

    frames = []
    t_ns = start_ns
    while t_ns <= end_ns:
        state_vec = np.zeros(14, dtype=np.float32)
        action_vec = np.zeros(14, dtype=np.float32)
        ok = True
        for idx, side in enumerate(('left', 'right')):
            off = idx * 7
            a_st = _latest_before(arm_states[side][0], arm_states[side][1], t_ns)
            g_st = _latest_before(grip_states[side][0], grip_states[side][1], t_ns)
            j_ac = _latest_before(joint_acks[side][0], joint_acks[side][1], t_ns)
            g_ac = _latest_before(grip_acks[side][0], grip_acks[side][1], t_ns) if grip_acks[side][0] else None
            if (a_st is None or g_st is None or j_ac is None
                    or t_ns - a_st[0] > state_max_ns or t_ns - g_st[0] > state_max_ns):
                ok = False
                break
            state_vec[off:off + 6] = a_st[1]
            state_vec[off + 6] = g_st[1]
            action_vec[off:off + 6] = j_ac[1]
            action_vec[off + 6] = g_ac[1] if g_ac is not None else g_st[1]
        if not ok:
            t_ns += step_ns
            continue
        cam_rows = {}
        for key in CAMERA_KEYS:
            c_rec = _latest_before(cameras[key][0], cameras[key][1], t_ns)
            if c_rec is None or t_ns - c_rec[0] > cam_max_ns:
                ok = False
                break
            cam_rows[key] = c_rec[1]
        if ok:
            frames.append({
                'timestamp_ns': int(t_ns),
                'observation.state': state_vec,
                'action': action_vec,
                'cameras': cam_rows,
                'task': _prompt_at(prompts, t_ns),
            })
        t_ns += step_ns

    if len(frames) < 2:
        raise ValueError(f'{rollout_dir.name} 对齐后有效帧数不足（{len(frames)}）')

    prompt_counts = Counter(fr['task'] for fr in frames)
    summary = {
        'rollout_id': meta['rollout_id'],
        'rollout_dir': str(rollout_dir),
        'frames': len(frames),
        'duration_s': round((frames[-1]['timestamp_ns'] - frames[0]['timestamp_ns']) / 1e9, 2),
        'teleop_right_joint_acks': teleop_acks,
        'prompts': dict(prompt_counts),
    }
    return frames, summary


def _letterbox_rgb(jpeg_bytes: bytes, size: int):
    import cv2
    pixels = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError('无法解码 Rollout 相机图像')
    h, w = pixels.shape[:2]
    scale = min(size / w, size / h)
    resized = cv2.resize(pixels, (max(1, round(w * scale)), max(1, round(h * scale))))
    canvas = np.zeros((size, size, 3), np.uint8)
    rh, rw = resized.shape[:2]
    canvas[(size - rh) // 2:(size - rh) // 2 + rh, (size - rw) // 2:(size - rw) // 2 + rw] = resized
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def export_rollouts_to_lerobot(rollout_dirs: list[Path], destination: Path, *, repo_id: str,
                               fps: int = 30, size: int = 224, storage: str = 'video'):
    import cv2
    import datasets
    from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset

    if CODEBASE_VERSION != 'v2.1':
        raise ValueError(f'需要 OpenPI 固定的 LeRobot v2.1，当前版本：{CODEBASE_VERSION}')
    if int(datasets.__version__.split('.')[0]) >= 4:
        raise ValueError('此 OpenPI 固定版本需要 datasets 3.x')
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'拒绝覆盖已有数据集目录：{destination}')
    cv2.setNumThreads(1)

    features = {
        key: dict(dtype='float32', shape=(len(DIMENSION_NAMES),), names=[DIMENSION_NAMES])
        for key in ('observation.state', 'action')
    }
    features['source_timestamp_ns'] = dict(dtype='int64', shape=(1,), names=['source_timestamp_ns'])
    for name in CAMERA_KEYS.values():
        features['observation.images.' + name] = dict(
            dtype=storage, shape=(3, size, size), names=['channels', 'height', 'width']
        )

    dataset = LeRobotDataset.create(
        repo_id=repo_id, root=destination, fps=fps, robot_type='quanta_x1',
        features=features, use_videos=(storage == 'video'),
        image_writer_processes=0, image_writer_threads=4,
    )
    if storage == 'video':
        from x1_data_collection.video_storage import encode_episode_videos
        dataset.encode_episode_videos = MethodType(encode_episode_videos, dataset)

    summaries = []
    try:
        for ep_idx, rdir in enumerate(rollout_dirs):
            frames, summary = extract_rollout_frames(rdir, fps=fps)
            for fr in frames:
                sample = {
                    'observation.state': fr['observation.state'],
                    'action': fr['action'],
                    'task': fr['task'],
                    'source_timestamp_ns': np.asarray([fr['timestamp_ns']], dtype=np.int64),
                }
                for key, cam_name in CAMERA_KEYS.items():
                    raw = load_sample_payload(rdir, fr['cameras'][key])
                    sample['observation.images.' + cam_name] = _letterbox_rgb(raw, size)
                dataset.add_frame(sample)
            dataset.save_episode()
            dataset.hf_dataset = dataset.create_hf_dataset()
            gc.collect()
            summary['episode_index'] = ep_idx
            summaries.append(summary)
            print(f"[{ep_idx + 1}/{len(rollout_dirs)}] 已写入 {summary['rollout_id']} · "
                  f"{summary['frames']} 帧 ({summary['duration_s']} s, teleop_acks={summary['teleop_right_joint_acks']})",
                  flush=True)
    finally:
        dataset.stop_image_writer()

    manifest = {
        'repo_id': repo_id,
        'fps': fps,
        'size': size,
        'storage': storage,
        'episodes': summaries,
        'total_frames': sum(s['frames'] for s in summaries),
    }
    (destination / 'x1_rollout_conversion.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description='Export X1 hybrid/live rollouts to 30 Hz LeRobot v2.1')
    parser.add_argument('rollouts', nargs='+', type=Path, help='One or more rollout_* directories')
    parser.add_argument('--output', type=Path, help='Destination LeRobot v2.1 directory')
    parser.add_argument('--repo-id', default='local/x1_hybrid_cup_grasp', help='LeRobot repo_id')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--storage', choices=('video', 'image'), default='video')
    parser.add_argument('--dry-run', action='store_true', help='Verify alignment and print stats without writing')
    args = parser.parse_args(argv)

    if args.dry_run:
        results = []
        for rdir in args.rollouts:
            _, summary = extract_rollout_frames(rdir, fps=args.fps)
            results.append(summary)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0
    if not args.output:
        parser.error('非 --dry-run 模式必须指定 --output')
    manifest = export_rollouts_to_lerobot(
        args.rollouts, args.output, repo_id=args.repo_id,
        fps=args.fps, size=args.size, storage=args.storage,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
