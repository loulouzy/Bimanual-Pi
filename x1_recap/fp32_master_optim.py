"""ZeRO-1 Sharded FP32 Master Weights AdamW for memory-efficient bf16/mixed-precision DDP training.

Why this exists:
  Stock OpenPI `train_pytorch.py` runs pure-bf16 AdamW on 3.62B-parameter pi0.5 models. At fine-tuning
  learning rates (`peak_lr=1.5e-5`), single-step AdamW updates (`~1.5e-5`) are smaller than half a
  bfloat16 ULP (`~1.2e-4` for `|w| ~ 0.05`), so >90% of weights round back to their initial value and
  never move. Naive unsharded FP32 master weights + FP32 AdamW needs ~43 GB of optimizer memory per GPU,
  which OOMs 64 GB GPUs alongside activations.

  Sharding FP32 master weights + FP32 AdamW (`exp_avg`, `exp_avg_sq`) across the 8 DDP ranks via
  deterministic LPT bin-packing cuts optimizer VRAM to ~5.3–6.3 GB/GPU (less than unsharded bf16 AdamW!)
  while remaining mathematically identical to full single-device FP32 master-weight AdamW.
"""
from __future__ import annotations

from collections.abc import Iterable
import math
from typing import Any

import torch
import torch.distributed as dist


def partition_parameters_lpt(
    params: list[torch.nn.Parameter],
    world_size: int,
) -> tuple[list[int], list[list[int]]]:
    """Deterministic greedy LPT partitioning of whole tensors across `world_size` ranks."""
    world_size = max(1, int(world_size))
    loads = [0] * world_size
    owners = [0] * len(params)
    rank_indices: list[list[int]] = [[] for _ in range(world_size)]

    order = sorted(range(len(params)), key=lambda i: (-params[i].numel(), i))
    for idx in order:
        owner = min(range(world_size), key=lambda r: (loads[r], r))
        owners[idx] = owner
        loads[owner] += params[idx].numel()
        rank_indices[owner].append(idx)

    for idxs in rank_indices:
        idxs.sort()
    return owners, rank_indices


def _is_action_expert_param(name: str) -> bool:
    return (
        'gemma_expert' in name
        or 'action_in_proj' in name
        or 'action_out_proj' in name
        or 'time_mlp' in name
        or 'state_proj' in name
    )


class ShardedFP32MasterAdamW:
    """ZeRO-1 sharded FP32 master-weight AdamW wrapper around standard DDP bf16/mixed-dtype models.

    Workflow per training step:
      1. Forward + backward run on the standard DDP model (`bfloat16` / mixed dtypes).
      2. `step(max_grad_norm=...)`:
         a. Computes exact global FP32 gradient L2 norm across owned parameter shards (`all_reduce`).
         b. If the norm is non-finite (NaN/Inf), safely skips the step without corrupting FP32 masters.
         c. Copies owned gradients to FP32, applies exact FP32 clipping, runs `torch.optim.AdamW` on
            each rank's owned FP32 master weights, clears master grads, and copies updated weights back
            into each rank's owned model parameters.
         d. Synchronizes updated model parameters across all ranks via coalesced `dist.broadcast`.
      3. `zero_grad(set_to_none=True)` clears model & master gradients.
    """

    def __init__(
        self,
        named_params: Iterable[tuple[str, torch.nn.Parameter]],
        *,
        lr: float = 1.5e-5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 1e-10,
        foreach: bool = False,
        process_group=None,
        track_weight_changes: bool = True,
    ):
        self._pg = process_group
        if dist.is_available() and dist.is_initialized():
            self.world_size = dist.get_world_size(group=process_group)
            self.rank = dist.get_rank(group=process_group)
        else:
            self.world_size = 1
            self.rank = 0

        names: list[str] = []
        params: list[torch.nn.Parameter] = []
        seen: set[int] = set()
        for name, p in named_params:
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            names.append(name)
            params.append(p)

        if not params:
            raise ValueError('ShardedFP32MasterAdamW received no trainable parameters')

        self._names = names
        self._params = params
        self._device = params[0].device
        self._dtypes = sorted({p.dtype for p in params}, key=lambda dt: str(dt))

        self._owners, self._rank_indices = partition_parameters_lpt(params, self.world_size)
        self._owned_indices: list[int] = list(self._rank_indices[self.rank])

        self._master_params: list[torch.Tensor] = [
            self._params[idx].detach().to(dtype=torch.float32).clone()
            for idx in self._owned_indices
        ]
        if self._master_params:
            self._inner_optim: torch.optim.AdamW | None = torch.optim.AdamW(
                self._master_params,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                foreach=foreach,
            )
            self._fallback_groups: list[dict[str, Any]] = []
        else:
            self._inner_optim = None
            self._fallback_groups = [{'lr': lr, 'betas': betas, 'eps': eps, 'weight_decay': weight_decay}]

        self._init_cpu: dict[int, torch.Tensor] | None = None
        if track_weight_changes:
            self._init_cpu = {
                idx: self._params[idx].detach().cpu().clone()
                for idx in self._owned_indices
            }

        self.skipped_steps = 0
        self.completed_steps = 0

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        if self._inner_optim is not None:
            return self._inner_optim.param_groups
        return self._fallback_groups

    def set_lr(self, lr: float) -> None:
        for pg in self.param_groups:
            pg['lr'] = float(lr)

    def shard_summary(self) -> dict[str, Any]:
        owned_numel = sum(self._params[i].numel() for i in self._owned_indices)
        total_numel = sum(p.numel() for p in self._params)
        return {
            'rank': self.rank,
            'world_size': self.world_size,
            'total_tensors': len(self._params),
            'owned_tensors': len(self._owned_indices),
            'total_numel': total_numel,
            'owned_numel': owned_numel,
            'est_fp32_master_and_adam_gb': round(owned_numel * 12 / 1e9, 2),
        }

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self._inner_optim is not None:
            self._inner_optim.zero_grad(set_to_none=set_to_none)
        for p in self._params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.detach_()
                    p.grad.zero_()

    def step(self, *, max_grad_norm: float | None = None) -> tuple[float, bool]:
        """Run one clipped FP32 master AdamW step and synchronize model parameters.

        Returns `(grad_norm, stepped)` where `stepped=False` if the gradient norm was non-finite.
        """
        device = self._device
        local_sq = torch.zeros((), dtype=torch.float64, device=device)
        local_active = torch.zeros(len(self._params), dtype=torch.uint8, device=device)

        for idx in self._owned_indices:
            g = self._params[idx].grad
            if g is not None:
                local_active[idx] = 1
                norm_i = torch.linalg.vector_norm(g.detach(), dtype=torch.float32).to(torch.float64)
                local_sq.add_(norm_i * norm_i)

        if self.world_size > 1:
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM, group=self._pg)
            dist.all_reduce(local_active, op=dist.ReduceOp.MAX, group=self._pg)

        total_norm = float(torch.sqrt(local_sq).item())
        if not math.isfinite(total_norm):
            self.skipped_steps += 1
            return total_norm, False

        clip_scale = 1.0
        if max_grad_norm is not None and max_grad_norm > 0.0:
            clip_scale = min(1.0, float(max_grad_norm) / (total_norm + 1e-6))

        if self._inner_optim is not None:
            for idx, master_p in zip(self._owned_indices, self._master_params):
                g = self._params[idx].grad
                if g is None:
                    master_p.grad = None
                else:
                    g_fp32 = g.detach().to(dtype=torch.float32)
                    if clip_scale < 1.0:
                        g_fp32 = g_fp32 * clip_scale
                    master_p.grad = g_fp32

            self._inner_optim.step()
            self._inner_optim.zero_grad(set_to_none=True)

            with torch.no_grad():
                for idx, master_p in zip(self._owned_indices, self._master_params):
                    if self._params[idx].grad is not None:
                        p = self._params[idx]
                        p.data.copy_(master_p.to(dtype=p.dtype))

        if self.world_size > 1:
            active_cpu = local_active.cpu().tolist()
            self._sync_model_params(active_cpu)

        self.completed_steps += 1
        return total_norm, True

    def _sync_model_params(self, active_mask: list[int] | None = None) -> None:
        """Broadcast owned model parameters to all ranks via coalesced buffers per (owner, dtype)."""
        if self.world_size <= 1:
            return
        with torch.no_grad():
            for owner in range(self.world_size):
                for dtype in self._dtypes:
                    group = [
                        self._params[idx]
                        for idx in self._rank_indices[owner]
                        if self._params[idx].dtype == dtype
                        and (active_mask is None or active_mask[idx])
                    ]
                    if not group:
                        continue
                    total_n = sum(p.numel() for p in group)
                    buf = torch.empty(total_n, dtype=dtype, device=self._device)
                    if self.rank == owner:
                        offset = 0
                        for p in group:
                            n = p.numel()
                            buf[offset:offset + n].copy_(p.data.reshape(-1))
                            offset += n
                    dist.broadcast(buf, src=owner, group=self._pg)
                    if self.rank != owner:
                        offset = 0
                        for p in group:
                            n = p.numel()
                            p.data.copy_(buf[offset:offset + n].view_as(p.data))
                            offset += n
                    del buf

    def weight_change_stats(self) -> dict[str, float]:
        """Exact fraction of quantized model elements changed vs initialization (collective across ranks)."""
        if self._init_cpu is None:
            return {}
        counts = torch.zeros(6, dtype=torch.int64, device=self._device)
        tot_chg = tot_n = exp_chg = exp_n = vlm_chg = vlm_n = 0
        for idx in self._owned_indices:
            cur_cpu = self._params[idx].detach().cpu()
            init_cpu = self._init_cpu[idx]
            n = cur_cpu.numel()
            chg = int((cur_cpu != init_cpu).sum().item())
            tot_chg += chg
            tot_n += n
            if _is_action_expert_param(self._names[idx]):
                exp_chg += chg
                exp_n += n
            else:
                vlm_chg += chg
                vlm_n += n

        counts[0] = tot_chg
        counts[1] = tot_n
        counts[2] = exp_chg
        counts[3] = exp_n
        counts[4] = vlm_chg
        counts[5] = vlm_n
        if self.world_size > 1:
            dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=self._pg)

        tc, tn, ec, en, vc, vn = [int(x) for x in counts.cpu().tolist()]
        return {
            'total_changed_pct': round(100.0 * tc / max(1, tn), 3),
            'expert_changed_pct': round(100.0 * ec / max(1, en), 3),
            'vlm_changed_pct': round(100.0 * vc / max(1, vn), 3),
            'total_changed_numel': tc,
            'total_numel': tn,
        }

    def state_dict(self) -> dict[str, Any]:
        """Return this rank's FP32 master weights + AdamW state (moved to CPU for saving)."""
        inner_sd = None
        if self._inner_optim is not None:
            raw = self._inner_optim.state_dict()
            cpu_state = {}
            for k, v in raw['state'].items():
                cpu_state[k] = {
                    sk: (sv.detach().cpu() if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in v.items()
                }
            inner_sd = {'state': cpu_state, 'param_groups': raw['param_groups']}
        return {
            'format': 'sharded_fp32_master_adamw_v1',
            'rank': self.rank,
            'world_size': self.world_size,
            'owned_names': [self._names[i] for i in self._owned_indices],
            'master_params': [m.detach().cpu() for m in self._master_params],
            'inner_optim': inner_sd,
            'completed_steps': self.completed_steps,
            'skipped_steps': self.skipped_steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get('format') != 'sharded_fp32_master_adamw_v1':
            raise ValueError(f"Unsupported optimizer state format: {state.get('format')}")
        if int(state['world_size']) != self.world_size or int(state['rank']) != self.rank:
            raise ValueError(
                f"Shard mismatch: checkpoint (rank={state['rank']}, world={state['world_size']}) "
                f"vs current (rank={self.rank}, world={self.world_size})"
            )
        expected_names = [self._names[i] for i in self._owned_indices]
        if list(state['owned_names']) != expected_names:
            raise ValueError('Owned parameter names do not match checkpoint shard')

        saved_masters = state['master_params']
        if len(saved_masters) != len(self._master_params):
            raise ValueError('Master parameter count mismatch')
        with torch.no_grad():
            for dst, src in zip(self._master_params, saved_masters):
                dst.copy_(src.to(device=dst.device, dtype=torch.float32))
            for idx, master_p in zip(self._owned_indices, self._master_params):
                p = self._params[idx]
                p.data.copy_(master_p.to(dtype=p.dtype))

        if self._inner_optim is not None and state.get('inner_optim') is not None:
            self._inner_optim.load_state_dict(state['inner_optim'])
        self.completed_steps = int(state.get('completed_steps', 0))
        self.skipped_steps = int(state.get('skipped_steps', 0))

        if self.world_size > 1:
            self._sync_model_params(active_mask=None)
