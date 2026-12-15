"""Unit and multi-rank DDP equivalence tests for ShardedFP32MasterAdamW and suboptimal relabeling."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from x1_recap.fp32_master_optim import ShardedFP32MasterAdamW, partition_parameters_lpt
from x1_recap.label_advantages import main as label_main
from x1_recap.merge_recap_dataset import merge_canonical_dataset
from x1_recap.returns import binarize_advantages


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


class _MixedToyModel(torch.nn.Module):
    """Toy model mirroring PI0Pytorch: bf16 linear weights, fp32 norm, and one unused head."""

    def __init__(self):
        super().__init__()
        self.vlm_proj = torch.nn.Linear(32, 32, bias=False).to(torch.bfloat16)
        self.gemma_expert_layer = torch.nn.Linear(32, 16, bias=False).to(torch.bfloat16)
        self.action_out_proj = torch.nn.Linear(16, 8, bias=True).to(torch.bfloat16)
        self.fp32_norm = torch.nn.Parameter(torch.ones(16, dtype=torch.float32))
        self.unused_lm_head = torch.nn.Parameter(torch.full((64, 32), 0.05, dtype=torch.bfloat16))
        with torch.no_grad():
            self.vlm_proj.weight.fill_(0.05)
            self.gemma_expert_layer.weight.fill_(0.05)
            self.action_out_proj.weight.fill_(0.05)
            self.action_out_proj.bias.fill_(0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.vlm_proj(x.to(torch.bfloat16))
        h = self.gemma_expert_layer(h)
        h = (h.float() * self.fp32_norm).to(torch.bfloat16)
        return self.action_out_proj(h).float()


def test_partition_parameters_lpt_balanced_and_deterministic():
    shapes = [(100, 100), (80, 50), (40, 40), (30, 30), (10, 10), (5, 5)]
    params = [torch.nn.Parameter(torch.zeros(s)) for s in shapes]
    owners_a, buckets_a = partition_parameters_lpt(params, world_size=3)
    owners_b, buckets_b = partition_parameters_lpt(params, world_size=3)
    assert owners_a == owners_b
    assert buckets_a == buckets_b
    flat = sorted(i for b in buckets_a for i in b)
    assert flat == list(range(len(params)))
    for r, idxs in enumerate(buckets_a):
        assert all(owners_a[i] == r for i in idxs)


def test_bf16_freeze_vs_fp32_master_accumulation():
    """Reproduce the bf16 ULP freeze at lr=1.5e-5 and verify ShardedFP32MasterAdamW fixes it exactly."""
    torch.manual_seed(42)
    m_bf16 = _MixedToyModel()
    m_ref = _MixedToyModel()
    m_shard = _MixedToyModel()
    m_ref.load_state_dict(m_bf16.state_dict())
    m_shard.load_state_dict(m_bf16.state_dict())

    init_vlm = m_bf16.vlm_proj.weight.detach().clone()

    lr = 1.5e-5
    hyper = dict(lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    opt_bf16 = torch.optim.AdamW(m_bf16.parameters(), **hyper)
    ref_named = [(n, p) for n, p in m_ref.named_parameters() if p.requires_grad]
    ref_masters = [p.detach().float().clone() for _, p in ref_named]
    opt_ref = torch.optim.AdamW(ref_masters, **hyper, foreach=False)
    opt_shard = ShardedFP32MasterAdamW(m_shard.named_parameters(), **hyper, foreach=False)

    # Constant-sign synthetic batches over 30 steps
    xs = [torch.randn(8, 32) + 0.5 for _ in range(30)]
    ys = [torch.ones(8, 8) for _ in range(30)]

    for x, y in zip(xs, ys):
        # 1) Pure bf16 AdamW
        opt_bf16.zero_grad(set_to_none=True)
        ((m_bf16(x) - y) ** 2).mean().backward()
        torch.nn.utils.clip_grad_norm_(m_bf16.parameters(), 1.0)
        opt_bf16.step()

        # 2) Reference FP32 master AdamW with exact FP32 global grad clip
        for _, p in ref_named:
            p.grad = None
        ((m_ref(x) - y) ** 2).mean().backward()
        sq = sum(float(torch.linalg.vector_norm(p.grad.detach(), dtype=torch.float32).to(torch.float64) ** 2)
                 for _, p in ref_named if p.grad is not None)
        clip = min(1.0, 1.0 / (sq ** 0.5 + 1e-6))
        for (_, p), mp_t in zip(ref_named, ref_masters):
            mp_t.grad = None if p.grad is None else p.grad.detach().float() * clip
        opt_ref.step()
        opt_ref.zero_grad(set_to_none=True)
        with torch.no_grad():
            for (_, p), mp_t in zip(ref_named, ref_masters):
                if p.grad is not None:
                    p.data.copy_(mp_t.to(p.dtype))

        # 3) ShardedFP32MasterAdamW
        opt_shard.zero_grad(set_to_none=True)
        ((m_shard(x) - y) ** 2).mean().backward()
        gn, stepped = opt_shard.step(max_grad_norm=1.0)
        assert stepped and np.isfinite(gn)

    bf16_changed = float((m_bf16.vlm_proj.weight != init_vlm).float().mean())
    shard_changed = float((m_shard.vlm_proj.weight != init_vlm).float().mean())
    assert bf16_changed == 0.0, f'Expected pure-bf16 weights at 0.05 to stay frozen, got {bf16_changed}'
    assert shard_changed > 0.85, f'Expected FP32 master weights to update >85% of bf16 weights, got {shard_changed}'

    # Exact bit-for-bit equality between ShardedFP32MasterAdamW and reference FP32 master
    for (n, p_ref), (_, p_sh) in zip(m_ref.named_parameters(), m_shard.named_parameters()):
        assert torch.equal(p_ref, p_sh), f'Mismatch on {n}'

    # Unused head must remain completely untouched
    assert torch.equal(m_shard.unused_lm_head, torch.full_like(m_shard.unused_lm_head, 0.05))
    wstats = opt_shard.weight_change_stats()
    assert wstats['expert_changed_pct'] > 90.0
    assert wstats['total_changed_pct'] > 30.0  # unused head is >50% of toy params


def test_sharded_fp32_master_skips_nonfinite_grad():
    m = _MixedToyModel()
    opt = ShardedFP32MasterAdamW(m.named_parameters(), lr=1e-4)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    x = torch.randn(4, 32)
    (m(x) ** 2).mean().backward()
    m.vlm_proj.weight.grad[0, 0] = float('nan')

    gn, stepped = opt.step(max_grad_norm=1.0)
    assert not stepped
    assert not np.isfinite(gn)
    assert opt.skipped_steps == 1
    for n, p in m.named_parameters():
        assert torch.equal(p, before[n])


def _ddp_worker(rank: int, world_size: int, port: int, ckpt_dir: str, ref_state_path: str, err_queue):
    try:
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = str(port)
        os.environ['RANK'] = str(rank)
        os.environ['WORLD_SIZE'] = str(world_size)
        dist.init_process_group(backend='gloo', rank=rank, world_size=world_size)

        torch.manual_seed(123)
        raw = _MixedToyModel()
        ddp = torch.nn.parallel.DistributedDataParallel(raw, find_unused_parameters=True)
        opt = ShardedFP32MasterAdamW(raw.named_parameters(), lr=5e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)

        # Deterministic per-step global batch split evenly across ranks
        gen = torch.Generator().manual_seed(777)
        batches = [(torch.randn(world_size * 2, 32, generator=gen), torch.ones(world_size * 2, 8)) for _ in range(12)]

        for step_i, (gx, gy) in enumerate(batches):
            lx = gx[rank * 2:(rank + 1) * 2]
            ly = gy[rank * 2:(rank + 1) * 2]
            opt.zero_grad(set_to_none=True)
            loss = ((ddp(lx) - ly) ** 2).mean()
            loss.backward()
            gn, stepped = opt.step(max_grad_norm=0.5)
            assert stepped and np.isfinite(gn)

            # Save & reload at step 6 to verify exact sharded resume!
            if step_i == 5:
                torch.save(opt.state_dict(), Path(ckpt_dir) / f'opt_rank{rank}.pt')
                if rank == 0:
                    torch.save(raw.state_dict(), Path(ckpt_dir) / 'model.pt')
                dist.barrier()
                raw.load_state_dict(torch.load(Path(ckpt_dir) / 'model.pt', weights_only=False))
                opt.load_state_dict(torch.load(Path(ckpt_dir) / f'opt_rank{rank}.pt', weights_only=False))
                dist.barrier()

        wstats = opt.weight_change_stats()
        assert wstats['expert_changed_pct'] > 50.0

        # Verify all ranks agree bit-for-bit on every parameter AND match single-process reference
        ref_sd = torch.load(ref_state_path, weights_only=False)
        for n, p in raw.named_parameters():
            # Compare against rank 0
            r0 = p.detach().clone()
            dist.broadcast(r0, src=0)
            assert torch.equal(p.detach(), r0), f'Rank {rank} diverged from rank 0 on {n}'
            # Close to single-process reference (gloo allreduce float accumulation order may differ by <=1 bf16 ULP)
            diff = (p.detach().float() - ref_sd[n].float()).abs().max().item()
            assert diff <= 2e-3, f'Rank {rank} param {n} differed from single-rank ref by {diff}'
    except Exception as exc:
        err_queue.put((rank, repr(exc)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_sharded_fp32_master_multi_rank_ddp_and_resume(tmp_path: Path):
    world_size = 4
    port = _free_port()

    # Single-process reference over the exact same 12 global batches
    torch.manual_seed(123)
    ref_model = _MixedToyModel()
    ref_opt = ShardedFP32MasterAdamW(ref_model.named_parameters(), lr=5e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    gen = torch.Generator().manual_seed(777)
    batches = [(torch.randn(world_size * 2, 32, generator=gen), torch.ones(world_size * 2, 8)) for _ in range(12)]
    for gx, gy in batches:
        ref_opt.zero_grad(set_to_none=True)
        ((ref_model(gx) - gy) ** 2).mean().backward()
        ref_opt.step(max_grad_norm=0.5)
    ref_path = tmp_path / 'ref_model.pt'
    torch.save(ref_model.state_dict(), ref_path)

    ckpt_dir = tmp_path / 'ckpt'
    ckpt_dir.mkdir()
    ctx = mp.get_context('spawn')
    err_q = ctx.Queue()
    mp.spawn(_ddp_worker, args=(world_size, port, str(ckpt_dir), str(ref_path), err_q), nprocs=world_size, join=True)

    errors = []
    while not err_q.empty():
        errors.append(err_q.get())
    assert not errors, f'DDP worker errors: {errors}'


def test_suboptimal_always_negative_and_reuse_pred_values(tmp_path: Path):
    # 1) Direct binarize_advantages test: even high-advantage suboptimal frames must be -1
    adv = np.array([0.5, 0.4, 0.3, -0.2, 0.9, 0.8, -0.5, 0.7], dtype=np.float64)
    stages = ['pour'] * 8
    qualities = ['success', 'success', 'success', 'success', 'suboptimal', 'suboptimal', 'failure', 'suboptimal']
    sources = ['base_policy'] * 7 + ['hybrid_teleop']
    intervs = np.array([False, False, False, False, False, False, False, True], dtype=bool)

    ind, _, stats = binarize_advantages(
        adv, stages, qualities, sources, intervs,
        pos_fraction=0.40, demo_mode='always_positive', suboptimal_mode='always_negative',
    )
    assert ind[4] == -1 and ind[5] == -1  # non-intervention suboptimal -> -1 even with adv=0.9, 0.8
    assert ind[6] == -1                   # failure -> -1
    assert ind[7] == 1                    # intervention still overrides to +1
    assert stats['suboptimal_mode'] == 'always_negative'

    # 2) End-to-end --reuse-pred-values CLI relabeling on a mini canonical dataset
    import importlib.util
    spec = importlib.util.spec_from_file_location('_trp', Path(__file__).with_name('test_recap_pipeline.py'))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    _make_mini_lerobot = mod._make_mini_lerobot

    demo_dir = tmp_path / 'demos'
    roll_dir = tmp_path / 'rollouts'
    canon_dir = tmp_path / 'canonical'
    train_dir = tmp_path / 'train_subneg'

    _make_mini_lerobot(demo_dir, [{'length': 40}], with_sidecar=False)
    _make_mini_lerobot(roll_dir, [
        {'length': 40, 'source_type': 'base_policy', 'quality': 'suboptimal', 'intervention': False},
        {'length': 40, 'source_type': 'hybrid_teleop', 'quality': 'success', 'intervention': True},
    ], with_sidecar=True)
    merge_canonical_dataset(demo_dir, roll_dir, canon_dir)

    frame_rows = pq.read_table(canon_dir / 'recap_frames.parquet').to_pylist()
    prev_adv = [dict(r, pred_value=float(r['return_target']), advantage=0.1, recap_advantage=1) for r in frame_rows]
    prev_pq = canon_dir / 'prev_advantages.parquet'
    pq.write_table(pa.Table.from_pylist(prev_adv), prev_pq)

    rc = label_main([
        '--dataset', str(canon_dir),
        '--reuse-pred-values', str(prev_pq),
        '--suboptimal-mode', 'always_negative',
        '--train-view-output', str(train_dir),
        '--overwrite-train-view',
    ])
    assert rc == 0
    rep = json.loads((train_dir / 'advantage_report.json').read_text(encoding='utf-8'))
    assert rep['advantage_stats']['suboptimal_mode'] == 'always_negative'
    assert rep['advantage_stats']['by_quality']['suboptimal']['pos_ratio'] == 0.0
    lookup = np.load(train_dir / 'recap_advantage_lookup.npy')
    assert len(lookup) == rep['train_view']['total_frames']
