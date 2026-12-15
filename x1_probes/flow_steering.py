"""Probe 2: Inference-Time Stage-Conditioned Kinematic Bimanual SE(3) Flow Steering.

Transcends Cairn (arXiv:2611.34914) in four directions tailored to Quanta X1 bimanual pouring:
  1. Pre-grasp approach (`grasp_right_pregrasp`) with smooth Near-Field Handoff to wrist-camera VLA,
     leaving the contralateral left arm (`dims 0:7`) strictly invariant while grasping the soda water.
  2. Bimanual dynamic relative SE(3) coordination (`bimanual_pour_relative`), steering the left
     soda-water spout relative to the right plastic cup rim while keeping pouring tilt free for the VLA.
  3. Pure-GPU zero-sync 14-D absolute joint-space steering via exact analytical URDF FK + closed-form
     3x3 SPD Damped Gauss-Newton directly inside pi0.5's 10-step Euler flow-matching loop (no VLA
     backprop, no mid-loop CPU/GPU transfers!).
  4. Full compatibility with X1's Real-Time Chunking (RTC) frozen prefix + soft mask + optional
     K-candidate bidirectional selection.

Non-invasive: wraps `X1RtcPolicy` / stock `Policy` without touching `x1_inference/rtc_policy.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Literal

import numpy as np
import torch

from .kinematics_bimanual import DEFAULT_TCP_OFFSET, TorchBimanualKinematics, X1BimanualKinematics
from .triton_dgn import TritonBimanualDGN

SteeringMode = Literal['none', 'grasp_right_pregrasp', 'bimanual_pour_relative']

# Empirically calibrated from 40 bimanual pouring soda water demos in lift_link (median L_tcp - R_tcp).
DEFAULT_POUR_REL_OFFSET_M = np.array([0.021, 0.076, 0.135], dtype=np.float64)


@dataclass(frozen=True)
class SteeringTarget:
    """Per-request geometric steering target in `lift_link` metric frame."""

    mode: SteeringMode = 'none'
    # For `grasp_right_pregrasp`: target 3D grasp point of the cup in lift_link (meters)
    cup_xyz_m: tuple[float, float, float] | None = None
    # Optional target orientation matrix (3x3 flattened or None for position-only steering)
    cup_rot_3x3: np.ndarray | None = None
    # For `bimanual_pour_relative`: desired (p_left_tcp - p_right_tcp) in lift_link (meters)
    pour_rel_xyz_m: tuple[float, float, float] = (
        float(DEFAULT_POUR_REL_OFFSET_M[0]),
        float(DEFAULT_POUR_REL_OFFSET_M[1]),
        float(DEFAULT_POUR_REL_OFFSET_M[2]),
    )
    # Near-field smooth handoff (meters): when right TCP is closer than handoff_dist_m, steering smoothly fades out
    handoff_enabled: bool = True
    handoff_dist_m: float = 0.040
    handoff_width_m: float = 0.015
    # Approach corridor speed (m/s) used to build smooth waypoints across the H=50 (1.67s) chunk
    corridor_speed_mps: float = 0.28
    # Steering step gain, inner projection iterations, & DGN damping
    step_gain: float = 1.0
    n_inner_dgn: int = 4
    damping: float = 1.5e-2
    max_dq_per_flow_step: float = 0.25
    rot_weight: float = 0.0
    # Bimanual mobility weights (pour mode: left soda-water arm moves primarily, right cup assists gently or stays fixed)
    left_mobility: float = 1.0
    right_mobility: float = 0.05
    # Optional one-sided right-arm pour ceilings (None = disabled):
    # caps unusually high right TCP Z and downward wrist-camera pitch (> pitch_cap) so the
    # cup stays level and the soda-water bottle remains squarely inside the right-wrist camera FOV.
    right_max_z_m: float | None = None
    right_max_pitch_rad: float | None = None
    # Temporal ramp after RTC frozen prefix (steps at 30 Hz)
    ramp_steps: int = 12
    joint_inset: float = 0.055
    fps: float = 30.0
    # Bimanual relative corridor acceleration limit (m/s^2). The bimanual corridor is a C1
    # velocity/acceleration-limited profile (cruise = corridor_speed_mps) that inherits the
    # relative velocity of the RTC frozen prefix, instead of restarting a smoothstep from rest.
    corridor_accel_mps2: float = 0.6


class QuantileNormBridge:
    """Bit-exact OpenPI pi0.5 quantile normalization / unnormalization for the 14 active action dims."""

    def __init__(self, q01: np.ndarray, q99: np.ndarray):
        self.q01 = np.asarray(q01, dtype=np.float64)[:14]
        self.q99 = np.asarray(q99, dtype=np.float64)[:14]
        self.span = (self.q99 - self.q01) + 1e-6
        self._gpu_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_checkpoint(cls, ckpt_dir: Path) -> 'QuantileNormBridge':
        ckpt_dir = Path(ckpt_dir).resolve()
        matches = list((ckpt_dir / 'assets').rglob('norm_stats.json'))
        if not matches:
            raise FileNotFoundError(f'No norm_stats.json found under {ckpt_dir / "assets"}')
        raw = json.loads(matches[0].read_text(encoding='utf-8'))
        act = raw['norm_stats']['actions']
        return cls(np.asarray(act['q01'], dtype=np.float64), np.asarray(act['q99'], dtype=np.float64))

    def _tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = str(device)
        cached = self._gpu_cache.get(key)
        if cached is None:
            q01_t = torch.tensor(self.q01, dtype=torch.float32, device=device)
            half_span_t = torch.tensor(0.5 * self.span, dtype=torch.float32, device=device)
            two_inv_span_t = torch.tensor(2.0 / self.span, dtype=torch.float32, device=device)
            cached = (q01_t, half_span_t, two_inv_span_t)
            self._gpu_cache[key] = cached
        return cached

    def unnormalize(self, x_model: np.ndarray) -> np.ndarray:
        """Convert model-space [..., 14] in [-1, 1] -> physical radians [..., 14]."""
        return (x_model[..., :14] + 1.0) * 0.5 * self.span + self.q01

    def normalize(self, q_rad: np.ndarray) -> np.ndarray:
        """Convert physical radians [..., 14] -> model-space [..., 14]."""
        return (q_rad[..., :14] - self.q01) / self.span * 2.0 - 1.0

    def unnormalize_torch(self, x_model: torch.Tensor) -> torch.Tensor:
        q01_t, half_span_t, _ = self._tensors(x_model.device)
        return (x_model[..., :14].float() + 1.0) * half_span_t + q01_t

    def normalize_torch(self, q_rad: torch.Tensor) -> torch.Tensor:
        q01_t, _, two_inv_span_t = self._tensors(q_rad.device)
        return (q_rad[..., :14].float() - q01_t) * two_inv_span_t - 1.0


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def bimanual_rel_corridor(
    rel_start: np.ndarray,
    rel_des: np.ndarray,
    n_free: int,
    target: SteeringTarget,
    rel_velocity0: np.ndarray | None = None,
) -> np.ndarray:
    """Velocity/acceleration-limited 3D corridor for `p_left - p_right` (one row per control step).

    Starts at `rel_start` with `rel_velocity0` (m per step, e.g. from the RTC frozen prefix), cruises
    at `corridor_speed_mps`, accelerates at most `corridor_accel_mps2` and brakes into `rel_des`.
    Consecutive RTC chunks therefore continue the same motion (C1) instead of each restarting a
    zero-velocity smoothstep, which braked the arm mid-air and then lunged at the cup again.
    """
    dt = 1.0 / max(1.0, float(target.fps))
    vm = max(1e-6, float(target.corridor_speed_mps)) * dt
    am = max(1e-6, float(target.corridor_accel_mps2)) * dt * dt
    goal = np.asarray(rel_des, dtype=np.float64).reshape(3)
    p = np.asarray(rel_start, dtype=np.float64).reshape(3).copy()
    v = np.zeros(3, dtype=np.float64) if rel_velocity0 is None else np.asarray(rel_velocity0, dtype=np.float64).reshape(3).copy()
    speed0 = float(np.linalg.norm(v))
    if speed0 > 2.0 * vm:
        v *= 2.0 * vm / speed0
    out = np.empty((max(0, int(n_free)), 3), dtype=np.float64)
    for k in range(len(out)):
        err = goal - p
        dist = float(np.linalg.norm(err))
        v_des = err * (min(vm, np.sqrt(2.0 * am * dist), dist) / dist) if dist > 1e-9 else np.zeros(3)
        dv = v_des - v
        dmag = float(np.linalg.norm(dv))
        if dmag > am:
            dv *= am / dmag
        v = v + dv
        p = p + v
        out[k] = p
    return out


def _flow_step_schedule(t: float, base_gain: float) -> float:
    """Flow-time annealing eta(t) across t in (0, 1].

    Gentle at coarse high-noise steps (t~1.0) so the VLA forms its natural multi-DoF skill prior,
    ramping smoothly to full projection (eta -> base_gain) as t -> 0.1 so the endpoint lands accurately
    on the 3D manifold while preserving VLA-co-adapted wrist orientation and temporal smoothness.
    """
    t_clamped = max(0.0, min(1.0, t))
    ramp = min(1.0, 0.45 + 0.62 * (1.0 - t_clamped))
    return float(base_gain * ramp)


def apply_kinematic_dgn_chunk(
    q_chunk: np.ndarray,
    state_now: np.ndarray,
    target: SteeringTarget,
    kin: X1BimanualKinematics,
    *,
    frozen_steps: int = 0,
    gain: float = 1.0,
    n_inner: int | None = None,
    tcp_offset: np.ndarray = DEFAULT_TCP_OFFSET,
) -> tuple[np.ndarray, dict[str, float]]:
    """Vectorized NumPy multi-inner-step DGN projection of a [H, 14] physical action chunk (CPU ref)."""
    if target.mode == 'none' or gain <= 0.0:
        return q_chunk, {'mean_err_m': 0.0, 'end_err_m': 0.0, 'handoff_alpha': 0.0}

    q_out = q_chunk.copy()
    horizon = len(q_out)
    start_k = max(0, min(horizon, int(frozen_steps)))
    n_free = horizon - start_k
    if n_free <= 0:
        return q_out, {'mean_err_m': 0.0, 'end_err_m': 0.0, 'handoff_alpha': 0.0}

    dt = 1.0 / max(1.0, float(target.fps))
    iters = max(1, int(target.n_inner_dgn if n_inner is None else n_inner))
    rel_steps = np.arange(1, n_free + 1, dtype=np.float64)
    if int(target.ramp_steps) <= 0:
        w_ramp = np.ones(n_free, dtype=np.float64)
    else:
        ramp = max(1.0, float(target.ramp_steps))
        u_ramp = np.minimum(1.0, rel_steps / ramp)
        w_ramp = 0.5 * (1.0 - np.cos(np.pi * u_ramp))

    if target.mode == 'grasp_right_pregrasp':
        if target.cup_xyz_m is None:
            return q_out, {'mean_err_m': 0.0, 'end_err_m': 0.0, 'handoff_alpha': 0.0}
        p_cup = np.asarray(target.cup_xyz_m, dtype=np.float64)

        q_anchor = q_out[start_k - 1, 7:13] if start_k > 0 else np.asarray(state_now[7:13], dtype=np.float64)
        t_anchor, _ = kin.fk_and_jacobian('right', q_anchor, tcp_offset=tcp_offset)
        p_anchor = t_anchor[:3, 3]
        dist_now = float(np.linalg.norm(p_cup - p_anchor))

        if target.handoff_enabled:
            alpha = _sigmoid((dist_now - target.handoff_dist_m) / max(1e-4, target.handoff_width_m))
        else:
            alpha = 1.0

        if alpha < 1e-3:
            return q_out, {'mean_err_m': dist_now, 'end_err_m': dist_now, 'handoff_alpha': alpha, 'anchor_dist_m': dist_now}

        travel = rel_steps * dt * float(target.corridor_speed_mps)
        s_raw = np.minimum(1.0, travel / max(dist_now, 1e-4))
        s_k = s_raw * s_raw * (3.0 - 2.0 * s_raw)
        p_ref = (1.0 - s_k[:, None]) * p_anchor[None, :] + s_k[:, None] * p_cup[None, :]

        q_orig = q_out[start_k:, 7:13].copy()
        q_proj = q_orig.copy()
        errs = np.zeros(n_free, dtype=np.float64)
        for _ in range(iters):
            dq, errs = kin.single_arm_dgn_batch(
                'right',
                q_proj,
                p_ref,
                tcp_offset=tcp_offset,
                damping=target.damping,
                max_dq=target.max_dq_per_flow_step,
                joint_inset=target.joint_inset,
            )
            q_proj = q_proj + dq

        blend = (float(gain) * alpha * w_ramp)[:, None]
        lo, hi = kin.limits('right', inset=target.joint_inset)
        q_out[start_k:, 7:13] = np.clip(q_orig + blend * (q_proj - q_orig), lo[None, :], hi[None, :])

        t_end, _ = kin.fk_and_jacobian('right', q_out[-1, 7:13], tcp_offset=tcp_offset)
        end_err = float(np.linalg.norm(p_cup - t_end[:3, 3]))
        return q_out, {
            'mean_err_m': float(np.mean(errs)),
            'end_err_m': end_err,
            'handoff_alpha': float(alpha),
            'anchor_dist_m': dist_now,
        }

    if target.mode == 'bimanual_pour_relative':
        rel_des = np.asarray(target.pour_rel_xyz_m, dtype=np.float64)
        q_l0 = q_out[start_k - 1, :6] if start_k > 0 else np.asarray(state_now[:6], dtype=np.float64)
        q_r0 = q_out[start_k - 1, 7:13] if start_k > 0 else np.asarray(state_now[7:13], dtype=np.float64)
        t_l0, _ = kin.fk_and_jacobian('left', q_l0, tcp_offset=tcp_offset)
        t_r0, _ = kin.fk_and_jacobian('right', q_r0, tcp_offset=tcp_offset)
        rel_start = t_l0[:3, 3] - t_r0[:3, 3]
        rel_gap = float(np.linalg.norm(rel_des - rel_start))
        rel_v0 = None
        if start_k >= 2:
            t_lp, _ = kin.fk_and_jacobian('left', q_out[start_k - 2, :6], tcp_offset=tcp_offset)
            t_rp, _ = kin.fk_and_jacobian('right', q_out[start_k - 2, 7:13], tcp_offset=tcp_offset)
            rel_v0 = rel_start - (t_lp[:3, 3] - t_rp[:3, 3])
        rel_ref = bimanual_rel_corridor(rel_start, rel_des, n_free, target, rel_v0)

        ql_orig = q_out[start_k:, :6].copy()
        qr_orig = q_out[start_k:, 7:13].copy()
        blend = (float(gain) * w_ramp)[:, None]
        lo_l, hi_l = kin.limits('left', inset=target.joint_inset)
        lo_r, hi_r = kin.limits('right', inset=target.joint_inset)

        if target.right_max_z_m is not None or target.right_max_pitch_rad is not None:
            z_cap_arr = None
            if target.right_max_z_m is not None:
                z_lim = float(target.right_max_z_m)
                az = float(t_r0[2, 3])
                if az > z_lim:
                    sz = np.minimum(1.0, (rel_steps * dt * float(target.corridor_speed_mps)) / max(az - z_lim, 1e-4))
                    sz = sz * sz * (3.0 - 2.0 * sz)
                    z_cap_arr = (1.0 - sz) * az + sz * z_lim
                else:
                    z_cap_arr = np.full(n_free, z_lim, dtype=np.float64)
            p_cap_arr = None
            if target.right_max_pitch_rad is not None:
                p_lim = float(target.right_max_pitch_rad)
                ap = float(np.arcsin(np.clip(-t_r0[2, 0], -0.999, 0.999)))
                if ap > p_lim:
                    sp = np.minimum(1.0, (rel_steps * dt * 0.40) / max(ap - p_lim, 1e-4))
                    sp = sp * sp * (3.0 - 2.0 * sp)
                    p_cap_arr = (1.0 - sp) * ap + sp * p_lim
                else:
                    p_cap_arr = np.full(n_free, p_lim, dtype=np.float64)
            qr_lvl = kin.right_arm_level_dgn_batch(
                qr_orig,
                z_cap=z_cap_arr,
                pitch_cap=p_cap_arr,
                tcp_offset=tcp_offset,
                n_inner=max(6, iters),
                damping=min(float(target.damping), 5.0e-3),
                max_dq=target.max_dq_per_flow_step,
                joint_inset=target.joint_inset,
            )
            qr_orig = np.clip(qr_orig + blend * (qr_lvl - qr_orig), lo_r[None, :], hi_r[None, :])

        ql_proj = ql_orig.copy()
        qr_proj = qr_orig.copy()
        errs = np.zeros(n_free, dtype=np.float64)
        for _ in range(iters):
            dq_l, dq_r, errs = kin.bimanual_relative_dgn_batch(
                ql_proj,
                qr_proj,
                rel_ref,
                left_tcp=tcp_offset,
                right_tcp=tcp_offset,
                left_mobility=target.left_mobility,
                right_mobility=target.right_mobility,
                damping=target.damping,
                max_dq=target.max_dq_per_flow_step,
                joint_inset=target.joint_inset,
            )
            ql_proj = ql_proj + dq_l
            qr_proj = qr_proj + dq_r

        q_out[start_k:, :6] = np.clip(ql_orig + blend * (ql_proj - ql_orig), lo_l[None, :], hi_l[None, :])
        q_out[start_k:, 7:13] = np.clip(qr_orig + blend * (qr_proj - qr_orig), lo_r[None, :], hi_r[None, :])

        t_le, _ = kin.fk_and_jacobian('left', q_out[-1, :6], tcp_offset=tcp_offset)
        t_re, _ = kin.fk_and_jacobian('right', q_out[-1, 7:13], tcp_offset=tcp_offset)
        end_err = float(np.linalg.norm((t_re[:3, 3] + rel_des) - t_le[:3, 3]))
        return q_out, {
            'mean_err_m': float(np.mean(errs)),
            'end_err_m': end_err,
            'handoff_alpha': 1.0,
            'anchor_dist_m': rel_gap,
        }

    raise ValueError(f'Unknown steering mode: {target.mode}')


@dataclass
class _PrecomputedCorridorGPU:
    """Invariant corridor geometry precomputed ONCE on GPU before the 10-step flow loop."""

    active: bool
    mode: SteeringMode
    start_k: int
    alpha: float
    anchor_dist_m: float
    w_ramp: torch.Tensor          # [1, n_free, 1]
    ref_3d: torch.Tensor          # [1, n_free, 3] (p_ref for grasp, rel_ref for pour)
    final_target_3d: torch.Tensor # [3] (p_cup or rel_des)
    right_z_cap: torch.Tensor | None = None      # [1, n_free] optional one-sided right TCP Z ceiling
    right_pitch_cap: torch.Tensor | None = None  # [1, n_free] optional one-sided right pitch ceiling (rad)


def _prepare_corridor_gpu(
    horizon: int,
    state_now: np.ndarray,
    rtc_reference_rad: np.ndarray | None,
    rtc_frozen: int,
    target: SteeringTarget,
    kin: X1BimanualKinematics,
    device: torch.device,
) -> _PrecomputedCorridorGPU:
    start_k = max(0, min(horizon, int(rtc_frozen)))
    n_free = horizon - start_k
    empty = torch.empty(0, device=device, dtype=torch.float32)

    if target.mode == 'none' or n_free <= 0:
        return _PrecomputedCorridorGPU(False, target.mode, start_k, 0.0, 0.0, empty, empty, empty)

    dt = 1.0 / max(1.0, float(target.fps))
    rel_steps = np.arange(1, n_free + 1, dtype=np.float64)
    if int(target.ramp_steps) <= 0:
        w_ramp_np = np.ones(n_free, dtype=np.float64)
    else:
        ramp = max(1.0, float(target.ramp_steps))
        u_ramp = np.minimum(1.0, rel_steps / ramp)
        w_ramp_np = 0.5 * (1.0 - np.cos(np.pi * u_ramp))
    w_ramp = torch.tensor(w_ramp_np, dtype=torch.float32, device=device)[None, :, None]

    anchor_row = rtc_reference_rad[start_k - 1] if (rtc_reference_rad is not None and start_k > 0) else state_now

    if target.mode == 'grasp_right_pregrasp':
        if target.cup_xyz_m is None:
            return _PrecomputedCorridorGPU(False, target.mode, start_k, 0.0, 0.0, empty, empty, empty)
        p_cup = np.asarray(target.cup_xyz_m, dtype=np.float64)
        t_anchor, _ = kin.fk_and_jacobian('right', anchor_row[7:13], tcp_offset=DEFAULT_TCP_OFFSET)
        p_anchor = t_anchor[:3, 3]
        dist_now = float(np.linalg.norm(p_cup - p_anchor))
        alpha = _sigmoid((dist_now - target.handoff_dist_m) / max(1e-4, target.handoff_width_m)) if target.handoff_enabled else 1.0
        if alpha < 1e-3:
            return _PrecomputedCorridorGPU(False, target.mode, start_k, alpha, dist_now, empty, empty,
                                           torch.tensor(p_cup, dtype=torch.float32, device=device))

        travel = rel_steps * dt * float(target.corridor_speed_mps)
        s_raw = np.minimum(1.0, travel / max(dist_now, 1e-4))
        s_k = s_raw * s_raw * (3.0 - 2.0 * s_raw)
        p_ref = (1.0 - s_k[:, None]) * p_anchor[None, :] + s_k[:, None] * p_cup[None, :]
        return _PrecomputedCorridorGPU(
            active=True,
            mode=target.mode,
            start_k=start_k,
            alpha=float(alpha),
            anchor_dist_m=dist_now,
            w_ramp=w_ramp,
            ref_3d=torch.tensor(p_ref, dtype=torch.float32, device=device)[None, :, :],
            final_target_3d=torch.tensor(p_cup, dtype=torch.float32, device=device),
        )

    if target.mode == 'bimanual_pour_relative':
        rel_des = np.asarray(target.pour_rel_xyz_m, dtype=np.float64)
        t_l0, _ = kin.fk_and_jacobian('left', anchor_row[:6], tcp_offset=DEFAULT_TCP_OFFSET)
        t_r0, _ = kin.fk_and_jacobian('right', anchor_row[7:13], tcp_offset=DEFAULT_TCP_OFFSET)
        rel_start = t_l0[:3, 3] - t_r0[:3, 3]
        rel_gap = float(np.linalg.norm(rel_des - rel_start))
        rel_v0 = None
        if rtc_reference_rad is not None and start_k >= 2:
            prev_row = rtc_reference_rad[start_k - 2]
            t_lp, _ = kin.fk_and_jacobian('left', prev_row[:6], tcp_offset=DEFAULT_TCP_OFFSET)
            t_rp, _ = kin.fk_and_jacobian('right', prev_row[7:13], tcp_offset=DEFAULT_TCP_OFFSET)
            rel_v0 = rel_start - (t_lp[:3, 3] - t_rp[:3, 3])
        rel_ref = bimanual_rel_corridor(rel_start, rel_des, n_free, target, rel_v0)

        z_cap_t = None
        if target.right_max_z_m is not None:
            z_lim = float(target.right_max_z_m)
            az = float(t_r0[2, 3])
            if az > z_lim:
                sz = np.minimum(1.0, (rel_steps * dt * float(target.corridor_speed_mps)) / max(az - z_lim, 1e-4))
                sz = sz * sz * (3.0 - 2.0 * sz)
                z_cap_np = (1.0 - sz) * az + sz * z_lim
            else:
                z_cap_np = np.full(n_free, z_lim, dtype=np.float64)
            z_cap_t = torch.tensor(z_cap_np, dtype=torch.float32, device=device)[None, :]

        p_cap_t = None
        if target.right_max_pitch_rad is not None:
            p_lim = float(target.right_max_pitch_rad)
            ap = float(np.arcsin(np.clip(-t_r0[2, 0], -0.999, 0.999)))
            if ap > p_lim:
                sp = np.minimum(1.0, (rel_steps * dt * 0.40) / max(ap - p_lim, 1e-4))
                sp = sp * sp * (3.0 - 2.0 * sp)
                p_cap_np = (1.0 - sp) * ap + sp * p_lim
            else:
                p_cap_np = np.full(n_free, p_lim, dtype=np.float64)
            p_cap_t = torch.tensor(p_cap_np, dtype=torch.float32, device=device)[None, :]

        return _PrecomputedCorridorGPU(
            active=True,
            mode=target.mode,
            start_k=start_k,
            alpha=1.0,
            anchor_dist_m=rel_gap,
            w_ramp=w_ramp,
            ref_3d=torch.tensor(rel_ref, dtype=torch.float32, device=device)[None, :, :],
            final_target_3d=torch.tensor(rel_des, dtype=torch.float32, device=device),
            right_z_cap=z_cap_t,
            right_pitch_cap=p_cap_t,
        )

    raise ValueError(f'Unknown steering mode: {target.mode}')


def apply_kinematic_dgn_gpu(
    q0_batch: torch.Tensor,
    corridor: _PrecomputedCorridorGPU,
    target: SteeringTarget,
    torch_kin: TorchBimanualKinematics,
    *,
    gain: float,
    triton_dgn: TritonBimanualDGN | None = None,
) -> torch.Tensor:
    """Pure-GPU, zero-sync multi-inner-step DGN projection across `[B, H, 14]` simultaneously.

    Uses the single-kernel register-resident Triton solver when available on CUDA (< 0.5 ms per
    10 flow steps), falling back transparently to vectorized PyTorch on CPU/non-Triton devices.
    """
    if not corridor.active or gain <= 0.0:
        return q0_batch

    q_out = q0_batch.clone()
    sk = corridor.start_k
    iters = max(1, int(target.n_inner_dgn))
    use_triton = triton_dgn is not None and triton_dgn.supported and q_out.device == triton_dgn.device

    if corridor.mode == 'grasp_right_pregrasp':
        q_orig = q_out[:, sk:, 7:13]  # [B, n_free, 6]
        if use_triton:
            if iters <= 4:
                q_out[:, sk:, 7:13] = triton_dgn.project_single_arm(
                    'right',
                    q_orig,
                    corridor.ref_3d,
                    corridor.w_ramp,
                    gain_alpha=float(gain) * corridor.alpha,
                    damping=target.damping,
                    max_dq=target.max_dq_per_flow_step,
                    inset=target.joint_inset,
                    n_inner=iters,
                )
            else:
                # Reuse the pre-compiled N_INNER=4 kernel in chunks to avoid Triton unroll JIT stalls.
                ones_ramp = torch.ones_like(corridor.w_ramp)
                q_proj = q_orig
                rem = iters
                while rem > 0:
                    step_n = 4 if rem >= 4 else rem
                    q_proj = triton_dgn.project_single_arm(
                        'right',
                        q_proj,
                        corridor.ref_3d,
                        ones_ramp,
                        gain_alpha=1.0,
                        damping=target.damping,
                        max_dq=target.max_dq_per_flow_step,
                        inset=target.joint_inset,
                        n_inner=step_n,
                    )
                    rem -= step_n
                blend = (float(gain) * corridor.alpha) * corridor.w_ramp
                lo, hi = torch_kin.limits('right', inset=target.joint_inset)
                q_out[:, sk:, 7:13] = torch.clamp(q_orig + blend * (q_proj - q_orig), min=lo, max=hi)
            return q_out

        q_proj = q_orig
        for _ in range(iters):
            dq, _ = torch_kin.single_arm_dgn_step(
                'right',
                q_proj,
                corridor.ref_3d,
                damping=target.damping,
                max_dq=target.max_dq_per_flow_step,
                joint_inset=target.joint_inset,
            )
            q_proj = q_proj + dq
        blend = (float(gain) * corridor.alpha) * corridor.w_ramp  # [1, n_free, 1]
        lo, hi = torch_kin.limits('right', inset=target.joint_inset)
        q_out[:, sk:, 7:13] = torch.clamp(q_orig + blend * (q_proj - q_orig), min=lo, max=hi)
        return q_out

    if corridor.mode == 'bimanual_pour_relative':
        ql_orig = q_out[:, sk:, :6]
        qr_orig = q_out[:, sk:, 7:13]
        if corridor.right_z_cap is not None or corridor.right_pitch_cap is not None:
            if use_triton:
                qr_orig = triton_dgn.project_right_level(
                    qr_orig,
                    corridor.right_z_cap,
                    corridor.right_pitch_cap,
                    corridor.w_ramp,
                    gain=float(gain),
                    damping=min(float(target.damping), 5.0e-3),
                    max_dq=target.max_dq_per_flow_step,
                    inset=target.joint_inset,
                    n_inner=6,
                )
            else:
                qr_lvl = torch_kin.right_arm_level_dgn(
                    qr_orig,
                    z_cap=corridor.right_z_cap,
                    pitch_cap=corridor.right_pitch_cap,
                    n_inner=max(6, iters),
                    damping=min(float(target.damping), 5.0e-3),
                    max_dq=target.max_dq_per_flow_step,
                    joint_inset=target.joint_inset,
                )
                blend_r = float(gain) * corridor.w_ramp
                lo_r, hi_r = torch_kin.limits('right', inset=target.joint_inset)
                qr_orig = torch.clamp(qr_orig + blend_r * (qr_lvl - qr_orig), min=lo_r, max=hi_r)
        if use_triton:
            if iters <= 4:
                ql_new, qr_new = triton_dgn.project_bimanual_pour(
                    ql_orig,
                    qr_orig,
                    corridor.ref_3d,
                    corridor.w_ramp,
                    gain=float(gain),
                    left_mobility=target.left_mobility,
                    right_mobility=target.right_mobility,
                    damping=target.damping,
                    max_dq=target.max_dq_per_flow_step,
                    inset=target.joint_inset,
                    n_inner=iters,
                )
            else:
                ones_ramp = torch.ones_like(corridor.w_ramp)
                ql_proj, qr_proj = ql_orig, qr_orig
                rem = iters
                while rem > 0:
                    step_n = 4 if rem >= 4 else rem
                    ql_proj, qr_proj = triton_dgn.project_bimanual_pour(
                        ql_proj,
                        qr_proj,
                        corridor.ref_3d,
                        ones_ramp,
                        gain=1.0,
                        left_mobility=target.left_mobility,
                        right_mobility=target.right_mobility,
                        damping=target.damping,
                        max_dq=target.max_dq_per_flow_step,
                        inset=target.joint_inset,
                        n_inner=step_n,
                    )
                    rem -= step_n
                blend = float(gain) * corridor.w_ramp
                lo_l, hi_l = torch_kin.limits('left', inset=target.joint_inset)
                lo_r, hi_r = torch_kin.limits('right', inset=target.joint_inset)
                ql_new = torch.clamp(ql_orig + blend * (ql_proj - ql_orig), min=lo_l, max=hi_l)
                qr_new = torch.clamp(qr_orig + blend * (qr_proj - qr_orig), min=lo_r, max=hi_r)
            q_out[:, sk:, :6] = ql_new
            q_out[:, sk:, 7:13] = qr_new
            return q_out

        ql_proj = ql_orig
        qr_proj = qr_orig
        for _ in range(iters):
            dq_l, dq_r, _ = torch_kin.bimanual_relative_dgn_step(
                ql_proj,
                qr_proj,
                corridor.ref_3d,
                left_mobility=target.left_mobility,
                right_mobility=target.right_mobility,
                damping=target.damping,
                max_dq=target.max_dq_per_flow_step,
                joint_inset=target.joint_inset,
            )
            ql_proj = ql_proj + dq_l
            qr_proj = qr_proj + dq_r
        blend = float(gain) * corridor.w_ramp
        lo_l, hi_l = torch_kin.limits('left', inset=target.joint_inset)
        lo_r, hi_r = torch_kin.limits('right', inset=target.joint_inset)
        q_out[:, sk:, :6] = torch.clamp(ql_orig + blend * (ql_proj - ql_orig), min=lo_l, max=hi_l)
        q_out[:, sk:, 7:13] = torch.clamp(qr_orig + blend * (qr_proj - qr_orig), min=lo_r, max=hi_r)
        return q_out

    return q_out


def chunk_smoothness_score(q_chunk: np.ndarray, *, active_slice: slice) -> float:
    """Second-difference acceleration energy on the steered arm joints (lower = smoother)."""
    sub = q_chunk[:, active_slice]
    if len(sub) < 3:
        return 0.0
    acc = np.diff(sub, n=2, axis=0)
    return float(np.mean(np.sum(acc * acc, axis=-1)))


def steered_denoise_loop(
    denoise,
    noise: torch.Tensor,
    state_now: np.ndarray,
    norm_bridge: QuantileNormBridge,
    kin: X1BimanualKinematics,
    target: SteeringTarget,
    *,
    torch_kin: TorchBimanualKinematics | None = None,
    triton_dgn: TritonBimanualDGN | None = None,
    num_steps: int = 10,
    rtc_reference: torch.Tensor | None = None,
    rtc_reference_rad: np.ndarray | None = None,
    rtc_mask: torch.Tensor | None = None,
    rtc_frozen: int = 0,
    rtc_soft_blend: bool = False,
    rtc_active_dims: int | None = None,
    corridor_start_k: int | None = None,
    rtc_guided: bool = False,
    rtc_beta: float = 5.0,
    posthoc_iters: int = 0,
    action_dims: int = 14,
    record_cuda_timing: bool = True,
    min_steer_step: int = 0,
) -> tuple[torch.Tensor, dict]:
    """Zero-sync pure-GPU Euler flow-matching integration with in-loop analytical URDF DGN steering.

    Compatible with batch > 1 for Cairn-style bidirectional multi-candidate selection, partial-dim
    RTC (e.g. `rtc_active_dims=7` left-only grasp RTC with `corridor_start_k=0`), soft-inpaint
    and guided RTC, and post-hoc full-convergence DGN (`posthoc_iters > 0`, `min_steer_step >= num_steps`).
    """
    device = noise.device
    is_cuda = device.type == 'cuda'
    if torch_kin is None or torch_kin.device != device:
        torch_kin = TorchBimanualKinematics(kin, device)
    if triton_dgn is None or triton_dgn.device != device:
        triton_dgn = TritonBimanualDGN(kin, device)

    bsz, horizon, _ = noise.shape
    eff_rtc_dims = action_dims if rtc_active_dims is None else min(action_dims, int(rtc_active_dims))
    eff_start_k = rtc_frozen if corridor_start_k is None else int(corridor_start_k)
    corridor = _prepare_corridor_gpu(
        horizon, state_now, rtc_reference_rad if eff_start_k > 0 else None, eff_start_k, target, kin, device
    )

    dt = -1.0 / float(num_steps)
    dt_tensor = torch.tensor(dt, dtype=torch.float32, device=device)
    time_tensor = torch.tensor(1.0, dtype=torch.float32, device=device)
    x = noise

    use_events = is_cuda and record_cuda_timing
    if use_events:
        ev_loop_start = torch.cuda.Event(enable_timing=True)
        ev_loop_end = torch.cuda.Event(enable_timing=True)
        dgn_event_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        ev_loop_start.record()
    t0_wall = time.perf_counter()

    from x1_inference.rtc_math import guidance_coefficient as _rtc_guidance_coeff

    for step_idx in range(num_steps):
        t_val = 1.0 + step_idx * dt  # pure Python float — zero GPU->CPU .item() sync!
        t_vec = time_tensor.expand(bsz)
        if rtc_guided and rtc_reference is not None and rtc_mask is not None:
            with torch.enable_grad():
                leaf = x.detach().requires_grad_(True)
                v = denoise(leaf, t_vec)
                clean = leaf - t_val * v
                gradient, = torch.autograd.grad(clean, leaf, grad_outputs=rtc_mask * (rtc_reference - clean.detach()))
            v = (v.detach() - _rtc_guidance_coeff(t_val, rtc_beta) * gradient).detach()
        else:
            with torch.no_grad():
                v = denoise(x, t_vec)

        with torch.no_grad():
            if corridor.active and step_idx >= min_steer_step:
                if use_events:
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()

                x0_hat = x - t_val * v  # [B, H, 32] on GPU
                q0_rad = norm_bridge.unnormalize_torch(x0_hat)  # [B, H, 14] float32 on GPU
                eta = _flow_step_schedule(t_val, target.step_gain)
                q0_steered = apply_kinematic_dgn_gpu(
                    q0_rad, corridor, target, torch_kin, gain=eta, triton_dgn=triton_dgn
                )

                # Replace active 14 dims with steered normalized endpoint; keep padding dims untouched
                x0_steered = x0_hat.clone()
                x0_steered[:, :, :action_dims] = norm_bridge.normalize_torch(q0_steered).to(x0_hat.dtype)
                v = (x - x0_steered) / max(t_val, 1e-3)

                if use_events:
                    ev_e.record()
                    dgn_event_pairs.append((ev_s, ev_e))

            x = x + dt * v

            # Re-impose RTC frozen / soft-mask prefix completely on GPU
            if rtc_reference is not None:
                t_next = max(0.0, t_val + dt)
                if rtc_soft_blend and rtc_mask is not None and not rtc_guided:
                    tgt_ref = t_next * noise + (1.0 - t_next) * rtc_reference
                    x = torch.lerp(x, tgt_ref.to(x.dtype), rtc_mask.to(x.dtype))
                elif rtc_frozen > 0 and (not rtc_guided or rtc_soft_blend):
                    x = x.clone()
                    x[:, :rtc_frozen, :eff_rtc_dims] = (
                        t_next * noise[:, :rtc_frozen, :eff_rtc_dims]
                        + (1.0 - t_next) * rtc_reference[:, :rtc_frozen, :eff_rtc_dims]
                    )

            time_tensor = time_tensor + dt_tensor

    with torch.no_grad():
        if corridor.active and posthoc_iters > 0:
            if use_events:
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
            from dataclasses import replace as _dc_replace
            post_target = _dc_replace(target, n_inner_dgn=int(posthoc_iters))
            q_post_in = norm_bridge.unnormalize_torch(x)
            q_post_out = apply_kinematic_dgn_gpu(
                q_post_in, corridor, post_target, torch_kin, gain=float(target.step_gain), triton_dgn=triton_dgn
            )
            x_post = x.clone()
            x_post[:, :, :action_dims] = norm_bridge.normalize_torch(q_post_out).to(x.dtype)
            # Re-impose exact RTC frozen prefix (and soft mask if enabled) at t=0
            if rtc_reference is not None:
                if rtc_soft_blend and rtc_mask is not None and not rtc_guided:
                    x_post = torch.lerp(x_post, rtc_reference.to(x_post.dtype), rtc_mask.to(x_post.dtype))
                elif rtc_frozen > 0 and (not rtc_guided or rtc_soft_blend):
                    x_post[:, :rtc_frozen, :eff_rtc_dims] = rtc_reference[:, :rtc_frozen, :eff_rtc_dims].to(x_post.dtype)
            x = x_post
            if use_events:
                ev_e.record()
                dgn_event_pairs.append((ev_s, ev_e))

        # Pure-GPU bidirectional candidate scoring & final end-error computation
        q_final = norm_bridge.unnormalize_torch(x)  # [B, H, 14]
        end_errs_t = torch.zeros(bsz, dtype=torch.float32, device=device)
        if corridor.mode == 'grasp_right_pregrasp' and corridor.final_target_3d.numel() == 3:
            p_end, _ = torch_kin.fk_and_pos_jacobian('right', q_final[:, -1, 7:13])
            end_errs_t = torch.linalg.vector_norm(corridor.final_target_3d[None, :] - p_end, dim=-1)
        elif corridor.mode == 'bimanual_pour_relative' and corridor.final_target_3d.numel() == 3:
            pl_end, _ = torch_kin.fk_and_pos_jacobian('left', q_final[:, -1, :6])
            pr_end, _ = torch_kin.fk_and_pos_jacobian('right', q_final[:, -1, 7:13])
            end_errs_t = torch.linalg.vector_norm((pr_end + corridor.final_target_3d[None, :]) - pl_end, dim=-1)

        selected_idx = 0
        cand_scores: list[float] = []
        if bsz > 1:
            sl = slice(7, 13) if target.mode == 'grasp_right_pregrasp' else slice(0, 6)
            sub = q_final[:, :, sl]  # [B, H, 6]
            acc = sub[:, 2:, :] - 2.0 * sub[:, 1:-1, :] + sub[:, :-2, :]
            smooth_t = (acc * acc).sum(dim=-1).mean(dim=-1)
            state_sl_t = torch.tensor(state_now[sl], dtype=torch.float32, device=device)[None, :]
            seam_t = torch.linalg.vector_norm(sub[:, 0, :] - state_sl_t, dim=-1)
            scores_t = 10.0 * end_errs_t + 5.0 * smooth_t + 0.5 * seam_t
            selected_idx = int(torch.argmin(scores_t).item())
            cand_scores = [round(float(v), 5) for v in scores_t.detach().cpu().tolist()]

        selected_end_err = float(end_errs_t[selected_idx].item())

    if use_events:
        ev_loop_end.record()
        torch.cuda.synchronize(device)
        total_ms = float(ev_loop_start.elapsed_time(ev_loop_end))
        dgn_ms_total = float(sum(s.elapsed_time(e) for s, e in dgn_event_pairs))
    else:
        total_ms = (time.perf_counter() - t0_wall) * 1e3
        dgn_ms_total = 0.0

    report = {
        'mode': target.mode,
        'batch': bsz,
        'selected_idx': selected_idx,
        'candidate_scores': cand_scores,
        'total_denoise_ms': round(total_ms, 2),
        'dgn_overhead_ms': round(dgn_ms_total, 2),
        'final_diag': {
            'end_err_m': selected_end_err,
            'handoff_alpha': float(corridor.alpha),
            'anchor_dist_m': float(corridor.anchor_dist_m),
        },
    }
    return x[selected_idx : selected_idx + 1], report


class X1SteeredPolicy:
    """Non-invasive wrapper around a loaded OpenPI `Policy` enabling pure-GPU Probe 2 flow steering."""

    def __init__(
        self,
        policy,
        ckpt_dir: Path,
        *,
        kinematics: X1BimanualKinematics | None = None,
        num_steps: int = 10,
    ):
        self.policy = policy
        self.model = policy._model  # noqa: SLF001
        self.model.requires_grad_(False)
        self.norm_bridge = QuantileNormBridge.from_checkpoint(ckpt_dir)
        self.kin = kinematics or X1BimanualKinematics()
        self.device = next(self.model.parameters()).device
        self.torch_kin = TorchBimanualKinematics(self.kin, self.device)
        self.triton_dgn = TritonBimanualDGN(self.kin, self.device)
        self.num_steps = int(num_steps)
        self._horizon = int(self.model.config.action_horizon)
        self._total_dims = int(self.model.config.action_dim)

    def infer_steered(
        self,
        observation: dict,
        target: SteeringTarget,
        *,
        num_candidates: int = 1,
        seed: int | None = None,
        rtc_reference_rad: np.ndarray | None = None,
        rtc_frozen: int = 0,
        rtc_soft_blend: bool = False,
        rtc_blend_steps: int | None = None,
        min_steer_step: int = 0,
    ) -> tuple[np.ndarray, dict]:
        """Run steered 10-step flow matching on raw observation dict `{state, images, prompt}`."""
        from openpi.models import model as _openpi_model
        from x1_inference.rtc_policy import model_denoiser

        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        inputs = self.policy._input_transform(dict(observation))  # noqa: SLF001
        device = self.device

        def _to_batch_tensor(arr):
            return torch.as_tensor(np.asarray(arr), device=device).unsqueeze(0)

        import jax
        inputs_t = jax.tree.map(_to_batch_tensor, inputs)
        obs_obj = _openpi_model.Observation.from_dict(inputs_t)

        batch = max(1, int(num_candidates))
        denoise = model_denoiser(self.model, obs_obj, batch=batch)
        noise = self.model.sample_noise((batch, self._horizon, self._total_dims), device)

        rtc_ref_t = None
        rtc_mask_t = None
        if rtc_reference_rad is not None and rtc_frozen > 0:
            ref_model = np.zeros((self._horizon, self._total_dims), dtype=np.float32)
            ref_model[:, :14] = self.norm_bridge.normalize(np.asarray(rtc_reference_rad, dtype=np.float64)).astype(np.float32)
            rtc_ref_t = torch.from_numpy(ref_model).to(device)[None].expand(batch, -1, -1)
            if rtc_soft_blend and rtc_blend_steps is not None:
                m = np.zeros((self._horizon, self._total_dims), dtype=np.float32)
                m[:rtc_frozen, :14] = 1.0
                for k in range(rtc_frozen, min(self._horizon, rtc_blend_steps)):
                    frac = (k - rtc_frozen + 1) / float(max(1, rtc_blend_steps - rtc_frozen + 1))
                    m[k, :14] = 0.5 * (1.0 + np.cos(np.pi * frac))
                rtc_mask_t = torch.from_numpy(m).to(device)[None].expand(batch, -1, -1)

        state_now = np.asarray(observation['state'], dtype=np.float64)
        x_out, report = steered_denoise_loop(
            denoise,
            noise,
            state_now,
            self.norm_bridge,
            self.kin,
            target,
            torch_kin=self.torch_kin,
            triton_dgn=self.triton_dgn,
            num_steps=self.num_steps,
            rtc_reference=rtc_ref_t,
            rtc_reference_rad=rtc_reference_rad,
            rtc_mask=rtc_mask_t,
            rtc_frozen=rtc_frozen,
            rtc_soft_blend=rtc_soft_blend,
            min_steer_step=min_steer_step,
        )
        actions_rad = self.norm_bridge.unnormalize_torch(x_out[0]).detach().cpu().numpy().astype(np.float64)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        report['total_infer_ms'] = round((time.perf_counter() - t0) * 1e3, 2)
        return actions_rad, report
