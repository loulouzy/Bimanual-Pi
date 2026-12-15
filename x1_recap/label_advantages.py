"""Stage 3 (remote 8-GPU distributed): Run value inference, compute N-step advantages & binarize, and build 2x train view.

Launch via torchrun:
    torchrun --standalone --nnodes=1 --nproc_per_node=8 -m x1_recap.label_advantages \
        --dataset $PI05_TRAIN_ROOT/data/lerobot_x1_recap_round1 \
        --repo-id local/x1_recap_round1 \
        --value-checkpoint $PI05_TRAIN_ROOT/checkpoints/x1_recap_value/x1_recap_round1/value_model.pt \
        --train-view-output $PI05_TRAIN_ROOT/data/lerobot_x1_recap_round1_train \
        --train-repo-id local/x1_recap_round1_train \
        --hybrid-repeat 2
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from .merge_recap_dataset import build_oversampled_train_view
from .returns import (
    ADVANTAGE_HORIZON,
    SUBOPTIMAL_TERMINAL_PENALTY,
    binarize_advantages,
    compute_segment_advantages,
)
from .value_dataset import RecapValueDataset
from .value_model import load_value_checkpoint


def _setup_ddp() -> tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    use_ddp = world_size > 1
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device('cpu')
    if use_ddp and not dist.is_initialized():
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        dist.init_process_group(backend=backend, init_method='env://')
    return use_ddp, rank, local_rank, world_size, device


def shard_indices_by_episode(frame_rows: list[dict], world_size: int, rank: int) -> list[int]:
    """Assign whole episodes greedily by frame count so ranks are balanced & decode videos sequentially."""
    ep_frames: dict[int, list[int]] = defaultdict(list)
    for row in frame_rows:
        ep_frames[int(row['episode_index'])].append(int(row['global_index']))

    # Greedy LPT bin-packing across ranks by episode length
    bins: list[tuple[int, list[int]]] = [(0, []) for _ in range(world_size)]
    for ep in sorted(ep_frames, key=lambda e: len(ep_frames[e]), reverse=True):
        min_r = min(range(world_size), key=lambda r: bins[r][0])
        total_f, eps = bins[min_r]
        eps.append(ep)
        bins[min_r] = (total_f + len(ep_frames[ep]), eps)

    my_eps = sorted(bins[rank][1])
    return [idx for ep in my_eps for idx in sorted(ep_frames[ep])]


def compute_all_advantages_from_values(
    frame_rows: list[dict],
    pred_values: np.ndarray,
    stage_scales: dict[str, float],
    *,
    horizon: int = ADVANTAGE_HORIZON,
    suboptimal_penalty: float = SUBOPTIMAL_TERMINAL_PENALTY,
    pos_fraction: float = 0.40,
    demo_mode: str = 'always_positive',
    suboptimal_mode: str = 'threshold',
) -> tuple[list[dict], dict]:
    """Pure-CPU stage: group by segment_id, compute N-step advantages & binarize into +1/-1."""
    n = len(frame_rows)
    if len(pred_values) != n:
        raise ValueError(f'Value length mismatch: {len(pred_values)} vs {n}')
    if not np.isfinite(pred_values).all():
        raise ValueError('Predicted values contain NaN or Inf')

    segs_by_id: dict[int, list[int]] = defaultdict(list)
    for i, row in enumerate(frame_rows):
        segs_by_id[int(row['segment_id'])].append(i)

    adv_arr = np.zeros(n, dtype=np.float32)
    for seg_id, idxs in segs_by_id.items():
        idxs.sort(key=lambda i: int(frame_rows[i]['frame_index']))
        r0 = frame_rows[idxs[0]]
        t_max = float(stage_scales.get(str(r0['stage']), 360.0))
        seg_vals = pred_values[idxs]
        seg_adv = compute_segment_advantages(
            seg_vals, str(r0['quality']), t_max,
            horizon=horizon, suboptimal_penalty=suboptimal_penalty,
        )
        for pos, i in enumerate(idxs):
            adv_arr[i] = seg_adv[pos]

    stages = [str(r['stage']) for r in frame_rows]
    qualities = [str(r['quality']) for r in frame_rows]
    sources = [str(r['source_type']) for r in frame_rows]
    intervs = np.array([bool(r['is_intervention']) for r in frame_rows], dtype=bool)

    indicators, thresholds, stats = binarize_advantages(
        adv_arr, stages, qualities, sources, intervs,
        pos_fraction=pos_fraction, demo_mode=demo_mode, suboptimal_mode=suboptimal_mode,
    )

    # Also record predicted value diagnostics by quality & stage
    val_by_q: dict[str, list[float]] = defaultdict(list)
    val_by_s: dict[str, list[float]] = defaultdict(list)
    out_rows: list[dict] = []
    for i, row in enumerate(frame_rows):
        v_i = float(pred_values[i])
        val_by_q[str(row['quality'])].append(v_i)
        val_by_s[str(row['stage'])].append(v_i)
        out_rows.append(dict(
            row,
            pred_value=v_i,
            advantage=float(adv_arr[i]),
            recap_advantage=int(indicators[i]),
        ))

    stats['horizon'] = int(horizon)
    stats['pred_value_by_quality'] = {
        k: {'mean': round(float(np.mean(v)), 4), 'std': round(float(np.std(v)), 4), 'count': len(v)}
        for k, v in sorted(val_by_q.items())
    }
    stats['pred_value_by_stage'] = {
        k: {'mean': round(float(np.mean(v)), 4), 'std': round(float(np.std(v)), 4), 'count': len(v)}
        for k, v in sorted(val_by_s.items())
    }
    return out_rows, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description='Stage 3: Label RECAP N-step advantages + build 2x train view')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--repo-id', default='local/x1_recap_round1')
    parser.add_argument('--value-checkpoint', type=Path, default=None,
                        help='Value checkpoint .pt (required unless --reuse-pred-values is provided)')
    parser.add_argument('--reuse-pred-values', type=Path, default=None,
                        help='Existing recap_advantages.parquet containing pred_value; skips GPU value inference')
    parser.add_argument('--batch-size', type=int, default=32, help='Per-GPU inference batch size')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--horizon', type=int, default=ADVANTAGE_HORIZON)
    parser.add_argument('--pos-fraction', type=float, default=0.40)
    parser.add_argument('--demo-mode', choices=('always_positive', 'threshold'), default='always_positive')
    parser.add_argument('--suboptimal-mode', choices=('threshold', 'always_negative'), default='always_negative')
    parser.add_argument('--suboptimal-penalty', type=float, default=SUBOPTIMAL_TERMINAL_PENALTY)
    parser.add_argument('--train-view-output', type=Path, default=None,
                        help='If set, builds hardlinked oversampled LeRobot v2.1 train view here')
    parser.add_argument('--train-repo-id', default=None,
                        help='Optional HF_LEROBOT_HOME symlink target (e.g. local/x1_recap_round1_train)')
    parser.add_argument('--hybrid-repeat', type=int, default=2)
    parser.add_argument('--overwrite-train-view', action='store_true')
    args = parser.parse_args(argv)

    if args.reuse_pred_values is None and args.value_checkpoint is None:
        parser.error('必须指定 --value-checkpoint 或 --reuse-pred-values 之一')

    use_ddp, rank, local_rank, world_size, device = _setup_ddp()
    is_main = rank == 0
    dataset_root = args.dataset.resolve()
    t0 = time.time()

    try:
        frame_rows = pq.read_table(dataset_root / 'recap_frames.parquet').to_pylist()
        frame_rows.sort(key=lambda r: int(r['global_index']))
        total_frames = len(frame_rows)

        pred_values: np.ndarray | None = None
        if args.reuse_pred_values is not None:
            if is_main:
                prev_rows = pq.read_table(args.reuse_pred_values.resolve(), columns=['global_index', 'pred_value']).to_pylist()
                pred_values = np.full(total_frames, np.nan, dtype=np.float32)
                for r in prev_rows:
                    pred_values[int(r['global_index'])] = float(r['pred_value'])
                if np.isnan(pred_values).any():
                    missing_n = int(np.isnan(pred_values).sum())
                    raise RuntimeError(f'复用 pred_value 缺失 {missing_n} 帧：{args.reuse_pred_values}')
        else:
            model, ckpt_meta = load_value_checkpoint(args.value_checkpoint, device=device)
            q01 = np.asarray(ckpt_meta['q01'], dtype=np.float32)
            q99 = np.asarray(ckpt_meta['q99'], dtype=np.float32)

            my_indices = shard_indices_by_episode(frame_rows, world_size, rank)
            ds = RecapValueDataset(dataset_root, args.repo_id, my_indices, q01=q01, q99=q99)
            if is_main:
                ds._ensure_init()
            if use_ddp:
                dist.barrier()
            ds._ensure_init()

            loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=False,
            )

            local_idx: list[int] = []
            local_val: list[float] = []
            done = 0
            with torch.no_grad():
                for batch in loader:
                    images = {k: v.to(device, non_blocking=True) for k, v in batch['images'].items()}
                    image_masks = {k: v.to(device, non_blocking=True) for k, v in batch['image_masks'].items()}
                    lang_tokens = batch['lang_tokens'].to(device, non_blocking=True)
                    lang_masks = batch['lang_masks'].to(device, non_blocking=True)
                    preds = model.predict_value(images, image_masks, lang_tokens, lang_masks)
                    gidxs = batch['global_index'].tolist() if isinstance(batch['global_index'], torch.Tensor) else list(batch['global_index'])
                    local_idx.extend(int(x) for x in gidxs)
                    local_val.extend(float(x) for x in preds.detach().cpu().numpy().tolist())
                    done += len(gidxs)
                    if is_main and (done % (args.batch_size * 25) < args.batch_size or done == len(my_indices)):
                        print(f'[RECAP Label] rank0 {done}/{len(my_indices)} frames ({time.time() - t0:.1f}s)', flush=True)

            # Exchange via temporary shard files (fast, avoids large NCCL object buffers)
            shard_dir = dataset_root / '.recap_value_shards'
            if is_main:
                shard_dir.mkdir(parents=True, exist_ok=True)
            if use_ddp:
                dist.barrier()
            np.savez(
                shard_dir / f'rank_{rank:02d}.npz',
                global_index=np.asarray(local_idx, dtype=np.int64),
                pred_value=np.asarray(local_val, dtype=np.float32),
            )
            if use_ddp:
                dist.barrier()

            if is_main:
                pred_values = np.full(total_frames, np.nan, dtype=np.float32)
                for r in range(world_size):
                    arr = np.load(shard_dir / f'rank_{r:02d}.npz')
                    pred_values[arr['global_index']] = arr['pred_value']
                shutil.rmtree(shard_dir, ignore_errors=True)

                if np.isnan(pred_values).any():
                    missing_n = int(np.isnan(pred_values).sum())
                    raise RuntimeError(f'价值推理结果缺失 {missing_n} 帧！')

        if is_main:
            assert pred_values is not None
            scales_json = json.loads((dataset_root / 'recap_stage_scales.json').read_text(encoding='utf-8'))
            stage_scales = {k: float(v) for k, v in scales_json['stage_scales_frames'].items()}

            out_rows, stats = compute_all_advantages_from_values(
                frame_rows, pred_values, stage_scales,
                horizon=args.horizon,
                suboptimal_penalty=args.suboptimal_penalty,
                pos_fraction=args.pos_fraction,
                demo_mode=args.demo_mode,
                suboptimal_mode=args.suboptimal_mode,
            )

            adv_pq = dataset_root / 'recap_advantages.parquet'
            pq.write_table(pa.Table.from_pylist(out_rows), adv_pq, compression='zstd')
            # Also save canonical 1x lookup array alongside canonical dataset
            canonical_lookup = np.asarray([r['recap_advantage'] for r in out_rows], dtype=np.int8)
            np.save(dataset_root / 'recap_advantage_lookup.npy', canonical_lookup)

            report = {
                'value_checkpoint': str(args.value_checkpoint.resolve()) if args.value_checkpoint is not None else None,
                'reused_pred_values': str(args.reuse_pred_values.resolve()) if args.reuse_pred_values is not None else None,
                'dataset': str(dataset_root),
                'elapsed_s': round(time.time() - t0, 1),
                'advantage_stats': stats,
            }

            if args.train_view_output is not None:
                out_dir = args.train_view_output.resolve()
                if out_dir.exists() and args.overwrite_train_view:
                    shutil.rmtree(out_dir)
                tv_summary = build_oversampled_train_view(
                    dataset_root, adv_pq, out_dir, hybrid_repeat=args.hybrid_repeat
                )
                report['train_view'] = tv_summary
                (out_dir / 'advantage_report.json').write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'
                )
                if args.train_repo_id:
                    lerobot_home = Path(os.environ.get('HF_LEROBOT_HOME', str(out_dir.parent)))
                    link_path = lerobot_home / args.train_repo_id
                    link_path.parent.mkdir(parents=True, exist_ok=True)
                    if link_path.is_symlink() or link_path.exists():
                        link_path.unlink()
                    link_path.symlink_to(out_dir)
                    report['train_repo_symlink'] = str(link_path)

            (dataset_root / 'advantage_report.json').write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'
            )
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

        if use_ddp:
            dist.barrier()
    finally:
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == '__main__':
    sys.exit(main())
