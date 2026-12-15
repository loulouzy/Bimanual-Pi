"""Stage 1 (remote): Merge Stage B offline demos + reviewed rollouts into one canonical LeRobot v2.1 dataset.

Uses hardlinks for H.264 videos (zero re-encoding, finishes in seconds), builds unified LeRobot v2.1
metadata (``info.json``, ``tasks.jsonl``, ``episodes.jsonl``, ``episodes_stats.jsonl``), and computes
per-stage normalized return targets ``R_t in [-1, 0]`` written to ``recap_frames.parquet``.

Also provides ``build_oversampled_train_view(...)`` to create a zero-copy (hardlinked) training dataset
with ``2x`` oversampling of Option B ``hybrid_teleop`` episodes and aligned ``recap_advantage_lookup.npy``
after Stage 3 advantage labeling.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .returns import (
    SUBOPTIMAL_TERMINAL_PENALTY,
    compute_segment_returns,
    compute_stage_scales,
    stage_from_prompt,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def _link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _scalar_stats(arr: np.ndarray) -> dict:
    a = np.asarray(arr)
    return {
        'min': [a.min().item()],
        'max': [a.max().item()],
        'mean': [float(a.mean())],
        'std': [float(a.std())],
        'count': [int(len(a))],
    }


def _rewrite_episode_parquet(src_pq: Path, dst_pq: Path, *, new_ep: int, global_offset: int,
                             task_remap: dict[int, int]) -> tuple[int, list[int]]:
    table = pq.read_table(src_pq)
    n = table.num_rows
    old_tasks = table['task_index'].to_numpy(zero_copy_only=False)
    new_tasks = np.array([task_remap[int(t)] for t in old_tasks], dtype=np.int64)
    new_ep_arr = np.full(n, new_ep, dtype=np.int64)
    new_idx_arr = np.arange(global_offset, global_offset + n, dtype=np.int64)

    cols = {}
    for name in table.column_names:
        if name == 'episode_index':
            cols[name] = pa.array(new_ep_arr, type=table.schema.field(name).type)
        elif name == 'index':
            cols[name] = pa.array(new_idx_arr, type=table.schema.field(name).type)
        elif name == 'task_index':
            cols[name] = pa.array(new_tasks, type=table.schema.field(name).type)
        else:
            cols[name] = table[name]
    out_table = pa.table(cols, schema=table.schema)
    dst_pq.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_table, dst_pq, compression='zstd')
    return n, new_tasks.tolist()


def merge_canonical_dataset(
    demo_dataset: Path,
    rollout_dataset: Path,
    destination: Path,
    *,
    suboptimal_penalty: float = SUBOPTIMAL_TERMINAL_PENALTY,
) -> dict:
    """Merge 1x Stage B offline demos + 1x reviewed rollouts and compute stage returns."""
    demo_dataset = Path(demo_dataset).resolve()
    rollout_dataset = Path(rollout_dataset).resolve()
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'拒绝覆盖已有目标数据集：{destination}')

    demo_info = json.loads((demo_dataset / 'meta/info.json').read_text(encoding='utf-8'))
    roll_info = json.loads((rollout_dataset / 'meta/info.json').read_text(encoding='utf-8'))
    if demo_info['fps'] != roll_info['fps']:
        raise ValueError(f"FPS 不一致：{demo_info['fps']} vs {roll_info['fps']}")
    if set(demo_info['features']) != set(roll_info['features']):
        raise ValueError(f"特征列不一致：{set(demo_info['features']) ^ set(roll_info['features'])}")

    video_keys = [k for k, v in demo_info['features'].items() if v['dtype'] == 'video']
    chunks_size = int(demo_info.get('chunks_size', 1000))

    # Preload rollout sidecar indexed by episode_index
    sidecar_by_ep: dict[int, list[dict]] = defaultdict(list)
    for row in pq.read_table(rollout_dataset / 'recap_sidecar.parquet').to_pylist():
        sidecar_by_ep[int(row['episode_index'])].append(row)
    for ep_rows in sidecar_by_ep.values():
        ep_rows.sort(key=lambda r: int(r['frame_index']))

    destination.mkdir(parents=True)
    (destination / 'meta').mkdir()

    task_to_idx: dict[str, int] = {}
    episodes_out: list[dict] = []
    stats_out: list[dict] = []
    frame_records: list[dict] = []

    ep_counter = 0
    global_offset = 0
    seg_counter = 0

    sources = [
        ('demo', demo_dataset, demo_info),
        ('rollout', rollout_dataset, roll_info),
    ]

    for kind, src_root, src_info in sources:
        src_tasks = {int(r['task_index']): r['task'] for r in _read_jsonl(src_root / 'meta/tasks.jsonl')}
        task_remap = {old_i: task_to_idx.setdefault(txt, len(task_to_idx)) for old_i, txt in src_tasks.items()}
        src_eps = {int(r['episode_index']): r for r in _read_jsonl(src_root / 'meta/episodes.jsonl')}
        src_stats = {int(r['episode_index']): r['stats'] for r in _read_jsonl(src_root / 'meta/episodes_stats.jsonl')}
        src_chunk_size = int(src_info.get('chunks_size', 1000))

        for old_ep in sorted(src_eps):
            src_pq = src_root / src_info['data_path'].format(
                episode_chunk=old_ep // src_chunk_size, episode_index=old_ep
            )
            dst_pq = destination / demo_info['data_path'].format(
                episode_chunk=ep_counter // chunks_size, episode_index=ep_counter
            )
            n_frames, new_task_indices = _rewrite_episode_parquet(
                src_pq, dst_pq, new_ep=ep_counter, global_offset=global_offset, task_remap=task_remap
            )
            for vkey in video_keys:
                src_v = src_root / src_info['video_path'].format(
                    episode_chunk=old_ep // src_chunk_size, video_key=vkey, episode_index=old_ep
                )
                dst_v = destination / demo_info['video_path'].format(
                    episode_chunk=ep_counter // chunks_size, video_key=vkey, episode_index=ep_counter
                )
                _link_or_copy(src_v, dst_v)

            ep_entry = dict(src_eps[old_ep], episode_index=ep_counter, length=n_frames)
            episodes_out.append(ep_entry)

            st = dict(src_stats[old_ep])
            st['episode_index'] = _scalar_stats(np.full(n_frames, ep_counter, dtype=np.int64))
            st['index'] = _scalar_stats(np.arange(global_offset, global_offset + n_frames, dtype=np.int64))
            st['task_index'] = _scalar_stats(np.asarray(new_task_indices, dtype=np.int64))
            stats_out.append({'episode_index': ep_counter, 'stats': st})

            # Build per-frame RECAP metadata rows
            inv_tasks = {idx: txt for txt, idx in task_to_idx.items()}
            if kind == 'demo':
                prev_stage = None
                for fi in range(n_frames):
                    prompt = inv_tasks[new_task_indices[fi]]
                    stage = stage_from_prompt(prompt)
                    if stage != prev_stage:
                        seg_counter += 1
                        prev_stage = stage
                    frame_records.append({
                        'global_index': global_offset + fi,
                        'episode_index': ep_counter,
                        'frame_index': fi,
                        'segment_id': seg_counter,
                        'source_type': 'demo',
                        'source_id': f'demo_ep_{old_ep:06d}',
                        'stage': stage,
                        'quality': 'success',
                        'is_intervention': False,
                        'prompt': prompt,
                    })
            else:
                sc_rows = sidecar_by_ep[old_ep]
                if len(sc_rows) != n_frames:
                    raise ValueError(f'Rollout ep {old_ep} 帧数与 sidecar 不一致：{n_frames} vs {len(sc_rows)}')
                prev_key = None
                for fi, sr in enumerate(sc_rows):
                    stage = str(sr['stage'])
                    quality = str(sr['quality'])
                    seg_key = (stage, quality)
                    if seg_key != prev_key:
                        seg_counter += 1
                        prev_key = seg_key
                    frame_records.append({
                        'global_index': global_offset + fi,
                        'episode_index': ep_counter,
                        'frame_index': fi,
                        'segment_id': seg_counter,
                        'source_type': str(sr['source_type']),
                        'source_id': str(sr['source_rollout_id']),
                        'stage': stage,
                        'quality': quality,
                        'is_intervention': bool(sr['is_intervention']),
                        'prompt': inv_tasks[new_task_indices[fi]],
                    })

            global_offset += n_frames
            ep_counter += 1

    # Compute per-stage T_max from all successful segments and attach return_target R_t in [-1, 0]
    segs_by_id: dict[int, list[int]] = defaultdict(list)
    for idx, rec in enumerate(frame_records):
        segs_by_id[int(rec['segment_id'])].append(idx)

    success_lengths_by_stage: dict[str, list[int]] = defaultdict(list)
    for seg_id, idxs in segs_by_id.items():
        r0 = frame_records[idxs[0]]
        if r0['quality'] == 'success':
            success_lengths_by_stage[r0['stage']].append(len(idxs))

    stage_scales = compute_stage_scales(success_lengths_by_stage)
    for seg_id, idxs in segs_by_id.items():
        r0 = frame_records[idxs[0]]
        t_max = stage_scales.get(r0['stage'], 360.0)
        rets = compute_segment_returns(len(idxs), r0['quality'], t_max, suboptimal_penalty=suboptimal_penalty)
        for pos, frame_i in enumerate(idxs):
            frame_records[frame_i]['return_target'] = float(rets[pos])

    # Write LeRobot v2.1 meta files
    tasks_rows = [{'task_index': idx, 'task': txt} for txt, idx in sorted(task_to_idx.items(), key=lambda kv: kv[1])]
    _write_jsonl(destination / 'meta/tasks.jsonl', tasks_rows)
    _write_jsonl(destination / 'meta/episodes.jsonl', episodes_out)
    _write_jsonl(destination / 'meta/episodes_stats.jsonl', stats_out)

    merged_info = dict(demo_info)
    merged_info['total_episodes'] = ep_counter
    merged_info['total_frames'] = global_offset
    merged_info['total_tasks'] = len(tasks_rows)
    merged_info['total_videos'] = ep_counter * len(video_keys)
    merged_info['total_chunks'] = max(1, math.ceil(ep_counter / chunks_size))
    merged_info['splits'] = {'train': f'0:{ep_counter}'}
    (destination / 'meta/info.json').write_text(
        json.dumps(merged_info, ensure_ascii=False, indent=4), encoding='utf-8'
    )

    pq.write_table(pa.Table.from_pylist(frame_records), destination / 'recap_frames.parquet', compression='zstd')
    summary = {
        'total_episodes': ep_counter,
        'total_frames': global_offset,
        'total_segments': len(segs_by_id),
        'stage_scales_frames': {k: round(v, 1) for k, v in stage_scales.items()},
        'stage_scales_seconds': {k: round(v / merged_info['fps'], 2) for k, v in stage_scales.items()},
        'by_source_frames': {
            src: sum(1 for r in frame_records if r['source_type'] == src)
            for src in sorted({r['source_type'] for r in frame_records})
        },
        'by_quality_frames': {
            q: sum(1 for r in frame_records if r['quality'] == q)
            for q in sorted({r['quality'] for r in frame_records})
        },
        'intervention_frames': sum(1 for r in frame_records if r['is_intervention']),
    }
    (destination / 'recap_stage_scales.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    return summary


def build_oversampled_train_view(
    canonical_dataset: Path,
    advantages_parquet: Path,
    destination: Path,
    *,
    hybrid_repeat: int = 2,
) -> dict:
    """Create a hardlinked LeRobot v2.1 training view with hybrid_teleop episodes oversampled."""
    canonical_dataset = Path(canonical_dataset).resolve()
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'拒绝覆盖已有训练视图：{destination}')

    info = json.loads((canonical_dataset / 'meta/info.json').read_text(encoding='utf-8'))
    video_keys = [k for k, v in info['features'].items() if v['dtype'] == 'video']
    chunks_size = int(info.get('chunks_size', 1000))

    episodes = {int(r['episode_index']): r for r in _read_jsonl(canonical_dataset / 'meta/episodes.jsonl')}
    stats = {int(r['episode_index']): r['stats'] for r in _read_jsonl(canonical_dataset / 'meta/episodes_stats.jsonl')}
    adv_rows = pq.read_table(advantages_parquet).to_pylist()
    adv_by_ep: dict[int, list[dict]] = defaultdict(list)
    for row in adv_rows:
        adv_by_ep[int(row['episode_index'])].append(row)
    for rows in adv_by_ep.values():
        rows.sort(key=lambda r: int(r['frame_index']))

    destination.mkdir(parents=True)
    shutil.copytree(canonical_dataset / 'meta', destination / 'meta')

    ep_list_plan: list[int] = []
    for ep_i in sorted(episodes):
        ep_rows = adv_by_ep[ep_i]
        src_type = ep_rows[0]['source_type'] if ep_rows else 'demo'
        repeats = max(1, int(hybrid_repeat)) if src_type == 'hybrid_teleop' else 1
        ep_list_plan.extend([ep_i] * repeats)

    episodes_out = []
    stats_out = []
    adv_lookup = []
    global_offset = 0

    for new_ep, old_ep in enumerate(ep_list_plan):
        src_pq = canonical_dataset / info['data_path'].format(
            episode_chunk=old_ep // chunks_size, episode_index=old_ep
        )
        dst_pq = destination / info['data_path'].format(
            episode_chunk=new_ep // chunks_size, episode_index=new_ep
        )
        table = pq.read_table(src_pq)
        n = table.num_rows
        new_ep_arr = np.full(n, new_ep, dtype=np.int64)
        new_idx_arr = np.arange(global_offset, global_offset + n, dtype=np.int64)
        cols = {}
        for name in table.column_names:
            if name == 'episode_index':
                cols[name] = pa.array(new_ep_arr, type=table.schema.field(name).type)
            elif name == 'index':
                cols[name] = pa.array(new_idx_arr, type=table.schema.field(name).type)
            else:
                cols[name] = table[name]
        dst_pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols, schema=table.schema), dst_pq, compression='zstd')

        for vkey in video_keys:
            src_v = canonical_dataset / info['video_path'].format(
                episode_chunk=old_ep // chunks_size, video_key=vkey, episode_index=old_ep
            )
            dst_v = destination / info['video_path'].format(
                episode_chunk=new_ep // chunks_size, video_key=vkey, episode_index=new_ep
            )
            _link_or_copy(src_v, dst_v)

        episodes_out.append(dict(episodes[old_ep], episode_index=new_ep, length=n))
        st = dict(stats[old_ep])
        st['episode_index'] = _scalar_stats(new_ep_arr)
        st['index'] = _scalar_stats(new_idx_arr)
        stats_out.append({'episode_index': new_ep, 'stats': st})
        adv_lookup.extend(int(r['recap_advantage']) for r in adv_by_ep[old_ep])
        global_offset += n

    _write_jsonl(destination / 'meta/episodes.jsonl', episodes_out)
    _write_jsonl(destination / 'meta/episodes_stats.jsonl', stats_out)

    out_info = dict(info)
    out_info['total_episodes'] = len(ep_list_plan)
    out_info['total_frames'] = global_offset
    out_info['total_videos'] = len(ep_list_plan) * len(video_keys)
    out_info['total_chunks'] = max(1, math.ceil(len(ep_list_plan) / chunks_size))
    out_info['splits'] = {'train': f'0:{len(ep_list_plan)}'}
    (destination / 'meta/info.json').write_text(
        json.dumps(out_info, ensure_ascii=False, indent=4), encoding='utf-8'
    )

    lookup_arr = np.asarray(adv_lookup, dtype=np.int8)
    np.save(destination / 'recap_advantage_lookup.npy', lookup_arr)
    summary = {
        'canonical_dataset': str(canonical_dataset),
        'hybrid_repeat': int(hybrid_repeat),
        'total_episodes': len(ep_list_plan),
        'total_frames': int(global_offset),
        'positive_frames': int(np.sum(lookup_arr > 0)),
        'negative_frames': int(np.sum(lookup_arr < 0)),
        'positive_ratio': round(float(np.mean(lookup_arr > 0)), 4),
    }
    (destination / 'recap_train_view.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description='Merge Stage B demos + reviewed rollouts for RECAP')
    parser.add_argument('--demo-dataset', type=Path, required=True)
    parser.add_argument('--rollout-dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suboptimal-penalty', type=float, default=SUBOPTIMAL_TERMINAL_PENALTY)
    args = parser.parse_args(argv)
    summary = merge_canonical_dataset(
        args.demo_dataset, args.rollout_dataset, args.output,
        suboptimal_penalty=args.suboptimal_penalty,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
