"""Unit tests for BKFS kinematics & steering:
unified lift_link URDF FK/Jacobian, DGN steering, bimanual relative pouring,
RGB-D localizer, Triton kernel parity, MuJoCo sim, and RoboTwin ALOHA DGN.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / 'third_party/openpi/src'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from x1_probes.cup_detector_rgbd import (
    DEFAULT_HEAD_DEPTH_INTRINSICS,
    backproject_depth_to_lift,
    detect_cup_3d_from_points,
)
from x1_probes.flow_steering import (
    DEFAULT_POUR_REL_OFFSET_M,
    QuantileNormBridge,
    SteeringTarget,
    apply_kinematic_dgn_chunk,
)
from x1_probes.kinematics_bimanual import DEFAULT_TCP_OFFSET, TorchBimanualKinematics, X1BimanualKinematics


def test_bimanual_analytical_jacobian_matches_finite_difference():
    kin = X1BimanualKinematics()
    for side in ('left', 'right'):
        q = np.array([0.25, 1.35, -0.95, -0.35, 0.15, -0.10], dtype=np.float64)
        t0, jac = kin.fk_and_jacobian(side, q, tcp_offset=DEFAULT_TCP_OFFSET)
        eps = 1e-6
        j_num = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            qp = q.copy(); qp[i] += eps
            qm = q.copy(); qm[i] -= eps
            tp, _ = kin.fk_and_jacobian(side, qp, tcp_offset=DEFAULT_TCP_OFFSET)
            tm, _ = kin.fk_and_jacobian(side, qm, tcp_offset=DEFAULT_TCP_OFFSET)
            j_num[:3, i] = (tp[:3, 3] - tm[:3, 3]) / (2.0 * eps)
            dr = (tp[:3, :3] - tm[:3, :3]) / (2.0 * eps) @ t0[:3, :3].T
            j_num[3:, i] = [dr[2, 1], dr[0, 2], dr[1, 0]]
        assert np.max(np.abs(jac - j_num)) < 1e-7


def test_single_arm_dgn_converges_to_displaced_cup_and_preserves_left_arm():
    kin = X1BimanualKinematics()
    q_init = np.zeros(14, dtype=np.float64)
    q_init[:6] = [-0.20, 0.85, -0.95, 0.30, 0.05, -0.10]
    q_init[7:13] = [0.45, 1.55, -0.95, -0.60, 0.0, 0.10]
    q_chunk = np.tile(q_init[None, :], (50, 1))

    t0, _ = kin.fk_and_jacobian('right', q_init[7:13], tcp_offset=DEFAULT_TCP_OFFSET)
    p_target = t0[:3, 3] + np.array([0.08, -0.15, 0.0], dtype=np.float64)  # 17 cm OOD shift

    tgt = SteeringTarget(
        mode='grasp_right_pregrasp',
        cup_xyz_m=tuple(float(v) for v in p_target),
        handoff_enabled=False,
        corridor_speed_mps=0.40,
    )
    q_cur = q_chunk.copy()
    for _ in range(10):
        q_cur, diag = apply_kinematic_dgn_chunk(q_cur, q_init, tgt, kin, frozen_steps=6, gain=0.75)

    # Left arm & both grippers must be strictly bit-identical
    assert np.array_equal(q_cur[:, :7], q_chunk[:, :7])
    assert np.array_equal(q_cur[:, 13], q_chunk[:, 13])
    # Frozen RTC prefix must be untouched
    assert np.array_equal(q_cur[:6, :], q_chunk[:6, :])
    # End TCP error < 0.5 cm on 17 cm shift
    t_end, _ = kin.fk_and_jacobian('right', q_cur[-1, 7:13], tcp_offset=DEFAULT_TCP_OFFSET)
    assert np.linalg.norm(t_end[:3, 3] - p_target) < 0.005
    assert diag['end_err_m'] < 0.005


def test_bimanual_pour_relative_dgn_converges():
    kin = X1BimanualKinematics()
    q_init = np.zeros(14, dtype=np.float64)
    q_init[:6] = [-0.20, 0.85, -0.95, 0.30, 0.05, -0.80]
    q_init[7:13] = [0.35, 1.45, -0.95, -0.55, 0.0, 0.10]
    q_chunk = np.tile(q_init[None, :], (50, 1))

    tgt = SteeringTarget(
        mode='bimanual_pour_relative',
        pour_rel_xyz_m=tuple(float(v) for v in DEFAULT_POUR_REL_OFFSET_M),
        left_mobility=1.0,
        right_mobility=0.05,
        corridor_speed_mps=0.40,
    )
    q_cur = q_chunk.copy()
    for _ in range(10):
        q_cur, diag = apply_kinematic_dgn_chunk(q_cur, q_init, tgt, kin, frozen_steps=4, gain=0.75)

    t_l, _ = kin.fk_and_jacobian('left', q_cur[-1, :6], tcp_offset=DEFAULT_TCP_OFFSET)
    t_r, _ = kin.fk_and_jacobian('right', q_cur[-1, 7:13], tcp_offset=DEFAULT_TCP_OFFSET)
    rel_err = np.linalg.norm((t_r[:3, 3] + DEFAULT_POUR_REL_OFFSET_M) - t_l[:3, 3])
    assert rel_err < 0.005
    assert diag['end_err_m'] < 0.005


def test_quantile_norm_bridge_roundtrip():
    q01 = np.linspace(-2.0, -0.1, 14)
    q99 = np.linspace(0.5, 2.5, 14)
    bridge = QuantileNormBridge(q01, q99)
    q = np.linspace(-1.0, 1.0, 14)[None, :].repeat(50, axis=0)
    x = bridge.normalize(q)
    q_rec = bridge.unnormalize(x)
    assert np.allclose(q, q_rec, atol=1e-10)


def test_color_agnostic_rgbd_cup_detector_recovers_synthetic_cup():
    kin = X1BimanualKinematics()
    # Synthesize a tabletop plane at z=0.14 m plus a cylindrical cup centered at (0.74, -0.12) m, h=0.12 m, r=0.045 m
    rng = np.random.default_rng(7)
    gx, gy = np.meshgrid(np.linspace(0.50, 0.90, 45), np.linspace(-0.30, 0.20, 55))
    table_pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.14)], axis=-1)

    theta = rng.uniform(0, 2 * np.pi, size=400)
    zc = rng.uniform(0.145, 0.265, size=400)
    cup_x = 0.74 + 0.044 * np.cos(theta)
    cup_y = -0.12 + 0.044 * np.sin(theta)
    cup_pts = np.stack([cup_x, cup_y, zc], axis=-1)

    det = detect_cup_3d_from_points(np.concatenate([table_pts, cup_pts], axis=0))
    assert det is not None
    assert abs(det.table_z_m - 0.14) < 0.015
    assert np.linalg.norm(det.center_lift_m[:2] - np.array([0.74, -0.12])) < 0.015

    # Verify depth backprojection shapes & finite coordinates
    depth_mm = np.full((400, 640), 800.0, dtype=np.float32)
    pts = backproject_depth_to_lift(depth_mm, kin, intrinsics=DEFAULT_HEAD_DEPTH_INTRINSICS, stride=8)
    assert pts.ndim == 2 and pts.shape[1] == 3 and np.isfinite(pts).all()


def test_torch_gpu_kinematics_and_dgn_match_numpy_reference():
    kin = X1BimanualKinematics()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tkin = TorchBimanualKinematics(kin, device)

    rng = np.random.default_rng(123)
    ql_np = rng.uniform(-0.4, 0.4, size=(4, 44, 6))
    qr_np = rng.uniform(-0.4, 0.4, size=(4, 44, 6))
    ql_np[..., 1] = rng.uniform(0.4, 2.0, size=(4, 44))
    ql_np[..., 2] = rng.uniform(-1.8, -0.4, size=(4, 44))
    qr_np[..., 1] = rng.uniform(0.4, 2.0, size=(4, 44))
    qr_np[..., 2] = rng.uniform(-1.8, -0.4, size=(4, 44))

    # 1. FK & 3x6 Jacobian parity across both arms
    for side, q_arr in (('left', ql_np), ('right', qr_np)):
        p_np, _, j_np = kin.fk_and_jacobian_batch(side, q_arr.reshape(-1, 6), tcp_offset=DEFAULT_TCP_OFFSET)
        p_t, j_t = tkin.fk_and_pos_jacobian(side, torch.tensor(q_arr, dtype=torch.float32, device=device))
        assert np.max(np.abs(p_t.cpu().numpy().reshape(-1, 3) - p_np)) < 1e-5
        assert np.max(np.abs(j_t.cpu().numpy().reshape(-1, 3, 6) - j_np[:, :3, :])) < 1e-5

    # 2. Single-arm DGN parity
    p_des_np = np.broadcast_to(np.array([0.76, -0.10, 0.22]), (4, 44, 3)).copy()
    dq_np, err_np = kin.single_arm_dgn_batch('right', qr_np.reshape(-1, 6), p_des_np.reshape(-1, 3))
    dq_t, err_t = tkin.single_arm_dgn_step(
        'right',
        torch.tensor(qr_np, dtype=torch.float32, device=device),
        torch.tensor(p_des_np, dtype=torch.float32, device=device),
    )
    assert np.max(np.abs(dq_t.cpu().numpy().reshape(-1, 6) - dq_np)) < 1e-4
    assert np.max(np.abs(err_t.cpu().numpy().reshape(-1) - err_np)) < 1e-5

    # 3. Bimanual relative DGN parity
    rel_np = np.broadcast_to(DEFAULT_POUR_REL_OFFSET_M, (4, 44, 3)).copy()
    dql_np, dqr_np, rerr_np = kin.bimanual_relative_dgn_batch(
        ql_np.reshape(-1, 6), qr_np.reshape(-1, 6), rel_np.reshape(-1, 3)
    )
    dql_t, dqr_t, rerr_t = tkin.bimanual_relative_dgn_step(
        torch.tensor(ql_np, dtype=torch.float32, device=device),
        torch.tensor(qr_np, dtype=torch.float32, device=device),
        torch.tensor(rel_np, dtype=torch.float32, device=device),
    )
    assert np.max(np.abs(dql_t.cpu().numpy().reshape(-1, 6) - dql_np)) < 1e-4
    assert np.max(np.abs(dqr_t.cpu().numpy().reshape(-1, 6) - dqr_np)) < 1e-4
    assert np.max(np.abs(rerr_t.cpu().numpy().reshape(-1) - rerr_np)) < 1e-5


def test_triton_single_kernel_dgn_matches_numpy_reference():
    from x1_probes.flow_steering import _prepare_corridor_gpu, apply_kinematic_dgn_gpu
    from x1_probes.triton_dgn import TritonBimanualDGN

    if not torch.cuda.is_available():
        pytest.skip('CUDA required for Triton kernel test')

    kin = X1BimanualKinematics()
    dev = torch.device('cuda')
    tkin = TorchBimanualKinematics(kin, dev)
    tdgn = TritonBimanualDGN(kin, dev)
    assert tdgn.supported

    q_state = np.zeros(14, dtype=np.float64)
    q_state[:6] = [-0.20, 0.85, -0.95, 0.30, 0.05, -0.75]
    q_state[7:13] = [0.45, 1.55, -0.95, -0.60, 0.0, 0.10]
    rng = np.random.default_rng(99)
    q_chunk = np.tile(q_state[None, :], (50, 1)) + rng.uniform(-0.04, 0.04, size=(50, 14))
    q_batch = torch.tensor(np.stack([q_chunk, q_chunk * 0.98], axis=0), dtype=torch.float32, device=dev)

    # 1. Grasp right-arm single-kernel Triton vs NumPy reference (same anchor row q_chunk[5])
    tgt_gr = SteeringTarget(mode='grasp_right_pregrasp', cup_xyz_m=(0.80, -0.14, 0.22), handoff_enabled=False)
    corr_gr = _prepare_corridor_gpu(50, q_state, q_chunk, 6, tgt_gr, kin, dev)
    out_triton_gr = apply_kinematic_dgn_gpu(q_batch, corr_gr, tgt_gr, tkin, gain=0.85, triton_dgn=tdgn)
    out_np_gr, _ = apply_kinematic_dgn_chunk(q_chunk, q_state, tgt_gr, kin, frozen_steps=6, gain=0.85)
    assert np.max(np.abs(out_triton_gr[0].cpu().numpy() - out_np_gr)) < 1e-4

    # 2. Bimanual pour single-kernel Triton vs NumPy reference (same anchor row q_chunk[3])
    tgt_pr = SteeringTarget(mode='bimanual_pour_relative', pour_rel_xyz_m=tuple(float(v) for v in DEFAULT_POUR_REL_OFFSET_M))
    corr_pr = _prepare_corridor_gpu(50, q_state, q_chunk, 4, tgt_pr, kin, dev)
    out_triton_pr = apply_kinematic_dgn_gpu(q_batch, corr_pr, tgt_pr, tkin, gain=0.85, triton_dgn=tdgn)
    out_np_pr, _ = apply_kinematic_dgn_chunk(q_chunk, q_state, tgt_pr, kin, frozen_steps=4, gain=0.85)
    assert np.max(np.abs(out_triton_pr[0].cpu().numpy() - out_np_pr)) < 1e-4


def test_mujoco_bimanual_sim_fk_depth_and_expert():
    from x1_probes.sim_bimanual_env import (
        NOMINAL_CUP_XY_LIFT,
        SimEpisodeConfig,
        X1BimanualSimEnv,
        run_scripted_expert_episode,
    )

    env = X1BimanualSimEnv(render_images=True, render_size=112)
    try:
        obs0 = env.reset(SimEpisodeConfig(cup_xy_lift=(NOMINAL_CUP_XY_LIFT[0] + 0.08, NOMINAL_CUP_XY_LIFT[1] - 0.08), cup_color='red'))
        s0 = obs0['state']
        tl, _ = env.kin.fk_and_jacobian('left', s0[:6])
        tr, _ = env.kin.fk_and_jacobian('right', s0[7:13])
        assert np.linalg.norm(tl[:3, 3] - obs0['left_tcp_lift']) < 1e-4
        assert np.linalg.norm(tr[:3, 3] - obs0['right_tcp_lift']) < 1e-4

        imgs = env.render_cameras(include_depth=True)
        est = env.localize_cup_from_depth(imgs['front_depth_m'])
        assert est is not None
        assert np.linalg.norm(est - obs0['cup_pos_lift']) < 0.015

        _, metrics = run_scripted_expert_episode(
            env,
            SimEpisodeConfig(task='bimanual_grasp_align', cup_xy_lift=NOMINAL_CUP_XY_LIFT, cup_color='clear_plastic'),
            rng=np.random.default_rng(7),
        )
        assert metrics['grasp_success'] is True
        assert metrics['pour_success'] is True
    finally:
        env.close()

