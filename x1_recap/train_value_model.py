"""Stage 2 (remote 8-GPU DDP): Train PaliGemma 201-bin HL-Gauss distributional value model V_phi(o_t, l).

Launch via torchrun:
    torchrun --standalone --nnodes=1 --nproc_per_node=8 -m x1_recap.train_value_model \
        --dataset $PI05_TRAIN_ROOT/data/lerobot_x1_recap_round1 \
        --repo-id local/x1_recap_round1 \
        --init-checkpoint $PI05_TRAIN_ROOT/checkpoints/pi05_x1_stage_soda_water/x1_stage_soda_water/30000 \
        --output-dir $PI05_TRAIN_ROOT/checkpoints/x1_recap_value/x1_recap_round1
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .value_dataset import RecapValueDataset, load_or_compute_state_quantiles, stratified_episode_split
from .value_model import PaliGemmaValueModel, save_value_checkpoint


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


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 1e-12 else 0.0


def _move_batch(batch: dict, device: torch.device):
    images = {k: v.to(device, non_blocking=True) for k, v in batch['images'].items()}
    image_masks = {k: v.to(device, non_blocking=True) for k, v in batch['image_masks'].items()}
    lang_tokens = batch['lang_tokens'].to(device, non_blocking=True)
    lang_masks = batch['lang_masks'].to(device, non_blocking=True)
    targets = batch['return_target'].to(device, non_blocking=True)
    return images, image_masks, lang_tokens, lang_masks, targets


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_ddp: bool,
    rank: int,
    max_batches: int | None = None,
) -> dict:
    model.eval()
    raw_model = model.module if hasattr(model, 'module') else model
    local_records: list[tuple[float, float, float, str, str]] = []  # (loss, pred_v, target, quality, stage)

    for b_idx, batch in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        images, image_masks, lang_tokens, lang_masks, targets = _move_batch(batch, device)
        loss, pred_v, _ = raw_model.compute_loss(
            images, image_masks, lang_tokens, lang_masks, targets, augment=False
        )
        loss_val = float(loss.item())
        preds_np = pred_v.detach().cpu().numpy().tolist()
        targs_np = targets.detach().cpu().numpy().tolist()
        quals = batch['quality']
        stages = batch['stage']
        for p, t, q, s in zip(preds_np, targs_np, quals, stages, strict=True):
            local_records.append((loss_val, float(p), float(t), str(q), str(s)))

    if use_ddp:
        gathered: list[list[tuple[float, float, float, str, str]]] = [None] * dist.get_world_size()  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_records)
        all_records = [item for part in gathered for item in part] if rank == 0 else []
    else:
        all_records = local_records

    model.train()
    if rank != 0 or not all_records:
        return {}

    losses = np.array([r[0] for r in all_records], dtype=np.float64)
    preds = np.array([r[1] for r in all_records], dtype=np.float64)
    targs = np.array([r[2] for r in all_records], dtype=np.float64)
    quals = [r[3] for r in all_records]
    stages = [r[4] for r in all_records]

    metrics: dict = {
        'val_samples': int(len(all_records)),
        'val_ce_loss': round(float(losses.mean()), 5),
        'val_mae': round(float(np.abs(preds - targs).mean()), 5),
        'val_rmse': round(float(np.sqrt(np.mean((preds - targs) ** 2))), 5),
        'val_spearman': round(_spearman_corr(preds, targs), 4),
        'by_quality': {},
        'by_stage': {},
    }
    by_q: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_s: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for p, t, q, s in zip(preds, targs, quals, stages, strict=True):
        by_q[q].append((float(p), float(t)))
        by_s[s].append((float(p), float(t)))
    for q, pairs in sorted(by_q.items()):
        pv = np.array([x[0] for x in pairs])
        tv = np.array([x[1] for x in pairs])
        metrics['by_quality'][q] = {
            'count': len(pairs),
            'pred_mean': round(float(pv.mean()), 4),
            'target_mean': round(float(tv.mean()), 4),
            'mae': round(float(np.abs(pv - tv).mean()), 4),
        }
    for s, pairs in sorted(by_s.items()):
        pv = np.array([x[0] for x in pairs])
        tv = np.array([x[1] for x in pairs])
        metrics['by_stage'][s] = {
            'count': len(pairs),
            'pred_mean': round(float(pv.mean()), 4),
            'mae': round(float(np.abs(pv - tv).mean()), 4),
        }
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train RECAP 201-bin HL-Gauss PaliGemma value model')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--repo-id', default='local/x1_recap_round1')
    parser.add_argument('--init-checkpoint', type=Path, required=True,
                        help='OpenPI pi0.5 checkpoint dir or model.safetensors (e.g. Stage B 30k)')
    parser.add_argument('--norm-stats', type=Path, default=None,
                        help='Optional OpenPI norm_stats.json; if omitted, computed from dataset parquet')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=128, help='Global batch size across all GPUs')
    parser.add_argument('--lr', type=float, default=2.0e-5)
    parser.add_argument('--min-lr', type=float, default=2.0e-6)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--warmup-ratio', type=float, default=0.05)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--val-ratio', type=float, default=0.10)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log-interval', type=int, default=25)
    parser.add_argument('--freeze-vision', action='store_true')
    parser.add_argument('--no-grad-ckpt', action='store_true')
    parser.add_argument('--max-steps', type=int, default=None, help='Optional cap for smoke testing')
    parser.add_argument('--max-val-batches', type=int, default=None)
    args = parser.parse_args(argv)

    use_ddp, rank, local_rank, world_size, device = _setup_ddp()
    is_main = rank == 0
    _set_seed(args.seed + rank)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.batch_size % world_size != 0:
        raise ValueError(f'Global batch size {args.batch_size} must be divisible by world_size {world_size}')
    local_batch_size = args.batch_size // world_size

    dataset_root = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)

    # Load recap_frames.parquet and perform deterministic episode-stratified split
    frame_rows = pq.read_table(
        dataset_root / 'recap_frames.parquet',
        columns=['global_index', 'episode_index', 'source_type', 'quality'],
    ).to_pylist()
    train_idx, val_idx, train_eps, val_eps = stratified_episode_split(
        frame_rows, val_ratio=args.val_ratio, seed=args.seed
    )

    q01, q99 = load_or_compute_state_quantiles(dataset_root, args.norm_stats)
    if is_main:
        (output_dir / 'value_norm_stats.json').write_text(
            json.dumps({'q01': q01.tolist(), 'q99': q99.tolist()}, indent=2), encoding='utf-8'
        )
        print(
            f'[RECAP Value] world_size={world_size} local_bs={local_batch_size} global_bs={args.batch_size} | '
            f'train={len(train_idx)} frames ({len(train_eps)} eps) | val={len(val_idx)} frames ({len(val_eps)} eps)',
            flush=True,
        )

    # Pre-warm HF datasets cache on rank 0 first so ranks 1..N open arrow cache cleanly
    train_ds = RecapValueDataset(dataset_root, args.repo_id, train_idx, q01=q01, q99=q99)
    val_ds = RecapValueDataset(dataset_root, args.repo_id, val_idx, q01=q01, q99=q99)
    if is_main:
        train_ds._ensure_init()
    if use_ddp:
        dist.barrier()
    train_ds._ensure_init()
    val_ds._ensure_init()

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True, seed=args.seed)
        if use_ddp else None
    )
    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
        if use_ddp else None
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=local_batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=local_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )

    # Build and warm-start PaliGemmaValueModel from Stage B pi0.5 checkpoint
    model = PaliGemmaValueModel(precision='bfloat16', freeze_vision=args.freeze_vision)
    load_info = model.load_from_pi05(args.init_checkpoint)
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable()
    model.to(device)
    if is_main:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'[RECAP Value] Warm-started from {args.init_checkpoint} ({load_info}), '
              f'trainable_params={trainable / 1e6:.1f}M', flush=True)

    if use_ddp:
        model = DDP(
            model,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            find_unused_parameters=False,
            static_graph=world_size >= 8,
        )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = len(train_loader)
    total_steps = args.max_steps if args.max_steps is not None else max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def _lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.min_lr + (args.lr - args.min_lr) * cos

    writer = None
    if is_main:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb_root = Path(os.environ.get('OPENPI_TENSORBOARD_DIR', str(output_dir / 'tb')))
            writer = SummaryWriter(str(tb_root / 'x1_recap_value' / output_dir.name), flush_secs=10)
        except Exception:
            writer = None

    best_val_loss = float('inf')
    history: list[dict] = []
    global_step = 0
    t_start = time.time()

    try:
        for epoch in range(args.epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            model.train()
            running_loss = 0.0
            running_mae = 0.0
            running_n = 0
            t_log = time.time()

            for batch in train_loader:
                if args.max_steps is not None and global_step >= args.max_steps:
                    break

                lr = _lr_at(global_step)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr

                images, image_masks, lang_tokens, lang_masks, targets = _move_batch(batch, device)
                raw = model.module if hasattr(model, 'module') else model
                # Forward through DDP wrapper so gradients synchronize cleanly across all ranks
                logits = model(images, image_masks, lang_tokens, lang_masks, augment=True)
                from .value_model import hl_gauss_ce_loss
                loss = hl_gauss_ce_loss(
                    logits, targets,
                    num_bins=raw.num_bins, vmin=raw.vmin, vmax=raw.vmax, sigma_ratio=raw.sigma_ratio,
                )

                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                with torch.no_grad():
                    probs = torch.softmax(logits.float(), dim=-1)
                    pred_v = (probs * raw.bin_centers.to(logits.device)).sum(dim=-1)
                    mae = torch.abs(pred_v - targets).mean()

                running_loss += float(loss.item())
                running_mae += float(mae.item())
                running_n += 1
                global_step += 1

                if is_main and (global_step % args.log_interval == 0 or global_step == 1 or global_step == total_steps):
                    avg_loss = running_loss / max(1, running_n)
                    avg_mae = running_mae / max(1, running_n)
                    dt = time.time() - t_log
                    steps_s = running_n / max(dt, 1e-6)
                    print(
                        f'[RECAP Value] epoch={epoch + 1}/{args.epochs} step={global_step}/{total_steps} '
                        f'loss={avg_loss:.4f} mae={avg_mae:.4f} grad={float(grad_norm):.2f} '
                        f'lr={lr:.2e} ({steps_s:.2f} step/s)',
                        flush=True,
                    )
                    if writer is not None:
                        writer.add_scalar('value/train_ce_loss', avg_loss, global_step)
                        writer.add_scalar('value/train_mae', avg_mae, global_step)
                        writer.add_scalar('value/lr', lr, global_step)
                        writer.add_scalar('value/grad_norm', float(grad_norm), global_step)
                    running_loss = running_mae = 0.0
                    running_n = 0
                    t_log = time.time()

            # End-of-epoch evaluation
            val_metrics = evaluate(
                model, val_loader, device, use_ddp, rank, max_batches=args.max_val_batches
            )
            if is_main and val_metrics:
                val_metrics['epoch'] = epoch + 1
                val_metrics['step'] = global_step
                val_metrics['elapsed_s'] = round(time.time() - t_start, 1)
                history.append(val_metrics)
                q_str = ' | '.join(
                    f"{k}:{v['pred_mean']:.3f}(tgt={v['target_mean']:.3f})"
                    for k, v in val_metrics['by_quality'].items()
                )
                print(
                    f'[RECAP Value VAL] epoch={epoch + 1} loss={val_metrics["val_ce_loss"]:.4f} '
                    f'mae={val_metrics["val_mae"]:.4f} spearman={val_metrics["val_spearman"]:.3f} | {q_str}',
                    flush=True,
                )
                if writer is not None:
                    writer.add_scalar('value/val_ce_loss', val_metrics['val_ce_loss'], global_step)
                    writer.add_scalar('value/val_mae', val_metrics['val_mae'], global_step)
                    writer.add_scalar('value/val_spearman', val_metrics['val_spearman'], global_step)
                    for qk, qv in val_metrics['by_quality'].items():
                        writer.add_scalar(f'value/val_pred_{qk}', qv['pred_mean'], global_step)

                if val_metrics['val_ce_loss'] < best_val_loss:
                    best_val_loss = val_metrics['val_ce_loss']
                    save_value_checkpoint(
                        output_dir / 'value_model.pt',
                        model,
                        metadata={
                            'dataset': str(dataset_root),
                            'repo_id': args.repo_id,
                            'init_checkpoint': str(args.init_checkpoint),
                            'q01': q01.tolist(),
                            'q99': q99.tolist(),
                            'best_epoch': epoch + 1,
                            'best_step': global_step,
                            'best_val': val_metrics,
                            'train_episodes': train_eps,
                            'val_episodes': val_eps,
                        },
                    )
                    print(f'[RECAP Value] Saved new best checkpoint -> {output_dir / "value_model.pt"} '
                          f'(val_ce_loss={best_val_loss:.4f})', flush=True)

                (output_dir / 'value_eval.json').write_text(
                    json.dumps({'best_val_ce_loss': best_val_loss, 'history': history}, indent=2, ensure_ascii=False),
                    encoding='utf-8',
                )
            elif is_main and not (output_dir / 'value_model.pt').exists():
                # Fallback save if val_loader was empty
                save_value_checkpoint(
                    output_dir / 'value_model.pt',
                    model,
                    metadata={
                        'dataset': str(dataset_root),
                        'repo_id': args.repo_id,
                        'init_checkpoint': str(args.init_checkpoint),
                        'q01': q01.tolist(),
                        'q99': q99.tolist(),
                        'best_epoch': epoch + 1,
                        'best_step': global_step,
                    },
                )

            if use_ddp:
                dist.barrier()
            if args.max_steps is not None and global_step >= args.max_steps:
                break
    finally:
        if writer is not None:
            writer.close()
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == '__main__':
    sys.exit(main())
