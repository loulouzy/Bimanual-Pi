"""Stage 0 (local): Export reviewed X1 rollouts + editor annotations + teleop masks to LeRobot v2.1.

Reads all completed rollouts in ``--rollout-root`` that have ``reviewed=True`` in
``--editor-root`` (``~/x1_rollout_editor/replays``), respects editor ``deleted`` intervals by
splitting around deleted blocks into contiguous clips, writes an OpenPI-pinned LeRobot v2.1
H.264 dataset matching Stage B's exact feature schema, and writes ``recap_sidecar.parquet``
recording per-frame ``(episode_index, frame_index, global_index, source_rollout_id, source_type,
stage, quality, is_intervention, segment_id)``.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
from types import MethodType
from uuid import uuid4

import numpy as np

from x1_inference.rollout import contained, load_sample_payload, read_rollout, rollout_finalized
from x1_inference.rollout_to_lerobot import CAMERA_KEYS, DIMENSION_NAMES, _letterbox_rgb, extract_rollout_frames
from .returns import stage_from_prompt, strip_advantage_prefix

MIN_CLIP_FRAMES = 30  # 1.0 s at 30 Hz


def load_editor_annotations(editor_root: Path) -> dict[str, dict]:
    """Map source_rollout_id -> annotations dict for all reviewed rollout editor bundles."""
    result: dict[str, dict] = {}
    editor_root = Path(editor_root).expanduser().resolve()
    if not editor_root.exists():
        return result
    for bundle_json in sorted(editor_root.glob('*/bundle.json')):
        try:
            bundle = json.loads(bundle_json.read_text(encoding='utf-8'))
            rid = bundle.get('source_rollout_id')
            ann_path = bundle_json.parent / 'annotations.json'
            if rid and ann_path.is_file():
                ann = json.loads(ann_path.read_text(encoding='utf-8'))
                if ann.get('reviewed') is True:
                    result[rid] = ann
        except Exception:
            continue
    return result


def teleop_intervals_ns(rollout_dir: Path, ended_ns: int) -> list[tuple[int, int]]:
    """Extract [start_ns, end_ns] intervals where right-arm leader teleop was actively engaged."""
    intervals: list[tuple[int, int]] = []
    open_start: int | None = None
    with contained(rollout_dir, 'events.jsonl').open('r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get('kind') != 'sdk_event':
                continue
            if ev.get('event') == 'teleop_handoff' and ev.get('side') == 'right':
                t_ns = int(ev['time_ns'])
                if ev.get('active'):
                    if open_start is None:
                        open_start = t_ns
                else:
                    if open_start is not None:
                        intervals.append((open_start, t_ns))
                        open_start = None
    if open_start is not None:
        intervals.append((open_start, int(ended_ns)))
    return intervals


def _in_any_interval(stamp_ns: int, intervals: list[tuple[int, int]]) -> bool:
    for lo, hi in intervals:
        if lo <= stamp_ns < hi:
            return True
    return False


def _segment_for_timestamp(stamp_ns: int, segments: list[dict], fallback_prompt: str) -> tuple[str, str]:
    """Return (stage, quality) for timestamp from reviewed editor segments."""
    if not segments:
        return stage_from_prompt(fallback_prompt), 'success'
    for seg in segments:
        if int(seg['start_ns']) <= stamp_ns < int(seg['end_ns']):
            st = str(seg.get('stage') or '').strip() or stage_from_prompt(fallback_prompt)
            q = str(seg.get('quality') or 'success')
            return st, q
    # Boundary frame right at start/end of timeline -> snap to nearest segment
    if stamp_ns < int(segments[0]['start_ns']):
        seg = segments[0]
    else:
        seg = segments[-1]
    st = str(seg.get('stage') or '').strip() or stage_from_prompt(fallback_prompt)
    q = str(seg.get('quality') or 'success')
    return st, q


def split_kept_clips(frames: list[dict], deleted_intervals: list[tuple[int, int]], *,
                     min_frames: int = MIN_CLIP_FRAMES) -> list[list[dict]]:
    """Drop frames inside deleted intervals and split into contiguous clips."""
    if not deleted_intervals:
        return [frames] if len(frames) >= min_frames else []
    clips: list[list[dict]] = []
    cur: list[dict] = []
    for fr in frames:
        if _in_any_interval(fr['timestamp_ns'], deleted_intervals):
            if len(cur) >= min_frames:
                clips.append(cur)
            cur = []
        else:
            cur.append(fr)
    if len(cur) >= min_frames:
        clips.append(cur)
    return clips


def classify_source_type(meta: dict, has_teleop: bool) -> str:
    settings = meta.get('settings') or {}
    if settings.get('grasp_right_teleop') and has_teleop:
        return 'hybrid_teleop'
    if settings.get('expo_live'):
        return 'expo_live'
    return 'base_policy'


def discover_reviewed_rollouts(rollout_root: Path, editor_root: Path) -> list[tuple[Path, dict]]:
    rollout_root = Path(rollout_root).expanduser().resolve()
    annotations = load_editor_annotations(editor_root)
    items: list[tuple[Path, dict]] = []
    for rdir in sorted(rollout_root.glob('rollout_*')):
        if not (rdir / 'rollout.json').is_file():
            continue
        meta = read_rollout(rdir)
        if not rollout_finalized(meta) or meta.get('status') != 'complete':
            continue
        if meta.get('observation_sides') != ['left', 'right'] or meta.get('dimension') != 14:
            continue
        rid = meta['rollout_id']
        if rid not in annotations:
            continue
        items.append((rdir, annotations[rid]))
    return items


def _export_shard(args):
    shard_items, shard_dir, repo_id, fps, size, storage = args
    import cv2
    import datasets
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset

    if CODEBASE_VERSION != 'v2.1':
        raise ValueError(f'需要 OpenPI 固定的 LeRobot v2.1，当前版本：{CODEBASE_VERSION}')
    if int(datasets.__version__.split('.')[0]) >= 4:
        raise ValueError('OpenPI 固定 LeRobot v2.1 需要 datasets 3.x')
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
        repo_id=repo_id, root=shard_dir, fps=fps, robot_type='quanta_x1',
        features=features, use_videos=(storage == 'video'),
        image_writer_processes=0, image_writer_threads=4,
    )
    if storage == 'video':
        from x1_data_collection.video_storage import encode_episode_videos
        dataset.encode_episode_videos = MethodType(encode_episode_videos, dataset)

    sidecar_rows = []
    episode_meta = []
    ep_idx = 0
    global_idx = 0
    seg_counter = 0

    try:
        for rdir, ann in shard_items:
            rdir = Path(rdir)
            meta = read_rollout(rdir)
            rid = meta['rollout_id']
            frames, summary = extract_rollout_frames(rdir, fps=fps)
            t_intervals = teleop_intervals_ns(rdir, int(meta['ended_ns']))
            source_type = classify_source_type(meta, summary['teleop_right_joint_acks'] > 0 or bool(t_intervals))
            deleted = [(int(a), int(b)) for a, b in (ann.get('edit') or {}).get('deleted', [])]
            segments = sorted(ann.get('segments', []), key=lambda s: int(s['start_ns']))
            clips = split_kept_clips(frames, deleted)
            for clip_i, clip_frames in enumerate(clips):
                prev_key = None
                for f_i, fr in enumerate(clip_frames):
                    t_ns = fr['timestamp_ns']
                    stage, quality = _segment_for_timestamp(t_ns, segments, fr['task'])
                    if quality not in ('success', 'suboptimal', 'failure'):
                        quality = 'success'
                    is_interv = _in_any_interval(t_ns, t_intervals) and stage == 'grasp_soda_and_cup'
                    seg_key = (stage, quality)
                    if seg_key != prev_key:
                        seg_counter += 1
                        prev_key = seg_key

                    sample = {
                        'observation.state': fr['observation.state'],
                        'action': fr['action'],
                        'task': strip_advantage_prefix(fr['task']),
                        'source_timestamp_ns': np.asarray([t_ns], dtype=np.int64),
                    }
                    for cam_key, cam_name in CAMERA_KEYS.items():
                        raw = load_sample_payload(rdir, fr['cameras'][cam_key])
                        sample['observation.images.' + cam_name] = _letterbox_rgb(raw, size)
                    dataset.add_frame(sample)

                    sidecar_rows.append({
                        'episode_index': ep_idx,
                        'frame_index': f_i,
                        'global_index': global_idx,
                        'source_timestamp_ns': int(t_ns),
                        'source_rollout_id': rid,
                        'clip_index': clip_i,
                        'source_type': source_type,
                        'stage': stage,
                        'quality': quality,
                        'is_intervention': bool(is_interv),
                        'segment_id': seg_counter,
                    })
                    global_idx += 1

                dataset.save_episode()
                dataset.hf_dataset = dataset.create_hf_dataset()
                gc.collect()
                episode_meta.append({
                    'episode_index': ep_idx,
                    'source_rollout_id': rid,
                    'clip_index': clip_i,
                    'source_type': source_type,
                    'frames': len(clip_frames),
                    'teleop_intervals': len(t_intervals),
                })
                ep_idx += 1
                print(f'  [shard {shard_dir.name}] ep={ep_idx} {rid} clip={clip_i} '
                      f'({len(clip_frames)} frames, {source_type})', flush=True)
    finally:
        dataset.stop_image_writer()

    table = pa.Table.from_pylist(sidecar_rows)
    pq.write_table(table, shard_dir / 'recap_sidecar.parquet', compression='zstd')
    return str(shard_dir), episode_meta


def _merge_rollout_shards(shard_results: list[tuple[str, list[dict]]], destination: Path):
    """Merge LeRobot v2.1 shards + renumber sidecar tables cleanly."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from x1_data_collection.export_edited import merge_shards

    # Adapt shard_results to export_edited.merge_shards expected signature: [(path, [entry with episode_index, frames])]
    adapted = [(Path(p), meta) for p, meta in shard_results if meta]
    if not adapted:
        raise ValueError('没有可合并的有效 Rollout 片段')
    if len(adapted) == 1:
        shutil.move(str(adapted[0][0]), str(destination))
        return adapted[0][1]

    merge_shards(adapted, destination)

    # Concatenate and renumber recap_sidecar.parquet across shards
    combined_rows = []
    ep_offset = 0
    global_offset = 0
    seg_offset = 0
    merged_meta = []
    for shard_path, ep_meta in adapted:
        tbl = pq.read_table(shard_path / 'recap_sidecar.parquet').to_pylist()
        max_seg = 0
        for row in tbl:
            max_seg = max(max_seg, int(row['segment_id']))
            row['episode_index'] = int(row['episode_index']) + ep_offset
            row['global_index'] = int(row['global_index']) + global_offset
            row['segment_id'] = int(row['segment_id']) + seg_offset
            combined_rows.append(row)
        for item in ep_meta:
            merged_meta.append(dict(item, episode_index=int(item['episode_index']) + ep_offset))
        ep_offset += len(ep_meta)
        global_offset += len(tbl)
        seg_offset += max_seg

    pq.write_table(pa.Table.from_pylist(combined_rows), destination / 'recap_sidecar.parquet', compression='zstd')
    return merged_meta


def export_reviewed_rollouts(
    rollout_root: Path,
    editor_root: Path,
    destination: Path,
    *,
    repo_id: str = 'local/x1_recap_rollouts',
    fps: int = 30,
    size: int = 224,
    storage: str = 'video',
    workers: int = 4,
) -> dict:
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'拒绝覆盖已有目录：{destination}')
    items = discover_reviewed_rollouts(rollout_root, editor_root)
    if not items:
        raise ValueError('未找到已完成且在 Rollout 剪辑台审阅通过的双臂 Rollout')

    workers = max(1, min(int(workers), len(items)))
    stage_root = destination.with_name(f'.{destination.name}.build-{uuid4().hex[:8]}')
    stage_root.mkdir(parents=True)
    try:
        # Round-robin split for balanced runtime across workers
        buckets = [[] for _ in range(workers)]
        for i, item in enumerate(items):
            buckets[i % workers].append((str(item[0]), item[1]))
        jobs = [
            (bucket, stage_root / f'shard_{i:02d}', repo_id, fps, size, storage)
            for i, bucket in enumerate(buckets) if bucket
        ]
        if len(jobs) == 1:
            shard_results = [_export_shard(jobs[0])]
        else:
            ctx = multiprocessing.get_context('spawn')
            with ProcessPoolExecutor(max_workers=len(jobs), mp_context=ctx) as pool:
                shard_results = list(pool.map(_export_shard, jobs))

        merged_dir = stage_root / 'merged'
        episode_meta = _merge_rollout_shards(shard_results, merged_dir)
        manifest = {
            'schema': 'x1_recap_rollouts_v1',
            'repo_id': repo_id,
            'rollout_root': str(Path(rollout_root).resolve()),
            'editor_root': str(Path(editor_root).resolve()),
            'fps': fps,
            'size': size,
            'storage': storage,
            'source_rollouts': len(items),
            'output_episodes': len(episode_meta),
            'total_frames': sum(e['frames'] for e in episode_meta),
            'episodes': episode_meta,
        }
        (merged_dir / 'recap_rollouts_manifest.json').write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        merged_dir.rename(destination)
        return manifest
    finally:
        if stage_root.exists():
            shutil.rmtree(stage_root, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Export all reviewed X1 rollouts + RECAP sidecar to LeRobot v2.1')
    parser.add_argument('--rollout-root', type=Path, default=Path('~/x1_data/rollouts'))
    parser.add_argument('--editor-root', type=Path, default=Path.home() / 'x1_rollout_editor/replays')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repo-id', default='local/x1_recap_rollouts')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--storage', choices=('video', 'image'), default='video')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    manifest = export_reviewed_rollouts(
        args.rollout_root, args.editor_root, args.output,
        repo_id=args.repo_id, fps=args.fps, size=args.size,
        storage=args.storage, workers=args.workers,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != 'episodes'}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
