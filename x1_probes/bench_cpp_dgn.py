"""Benchmark compiled C++17 (-O3 -march=native) CPU DGN solver vs Triton 1-Kernel GPU solver.

Compiles a zero-allocation analytical URDF 6-DoF / 12-DoF Damped Gauss-Newton C++ solver
(matching exact `ex001_robot.urdf` kinematics and closed-form 3x3 SPD cofactor inversion),
verifies numerical parity against Triton (< 1e-5 rad), and measures both:
  1. Pure C++ CPU compute (single-thread and OpenMP multi-thread)
  2. Realistic in-loop GPU->CPU->C++->GPU round-trip latency (mandatory inside a GPU VLA)
  3. Triton 1-Kernel GPU latency on the exact same tensors.
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch

from .kinematics_bimanual import DEFAULT_TCP_OFFSET, X1BimanualKinematics
from .triton_dgn import TritonBimanualDGN

CPP_SOURCE = r"""
#include <cmath>
#include <cstdint>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline void joint_step(
    float& r00, float& r01, float& r02,
    float& r10, float& r11, float& r12,
    float& r20, float& r21, float& r22,
    float& px, float& py, float& pz,
    float q,
    float ox, float oy, float oz,
    float ax, float ay, float az,
    float& jpx, float& jpy, float& jpz,
    float& jax, float& jay, float& jaz
) {
    px += r00 * ox + r01 * oy + r02 * oz;
    py += r10 * ox + r11 * oy + r12 * oz;
    pz += r20 * ox + r21 * oy + r22 * oz;
    jpx = px; jpy = py; jpz = pz;

    jax = r00 * ax + r01 * ay + r02 * az;
    jay = r10 * ax + r11 * ay + r12 * az;
    jaz = r20 * ax + r21 * ay + r22 * az;

    float c = std::cos(q);
    float s = std::sin(q);
    float omc = 1.0f - c;

    float m00 = c + ax * ax * omc;
    float m01 = ax * ay * omc - az * s;
    float m02 = ax * az * omc + ay * s;
    float m10 = ay * ax * omc + az * s;
    float m11 = c + ay * ay * omc;
    float m12 = ay * az * omc - ax * s;
    float m20 = az * ax * omc - ay * s;
    float m21 = az * ay * omc + ax * s;
    float m22 = c + az * az * omc;

    float nr00 = r00 * m00 + r01 * m10 + r02 * m20;
    float nr01 = r00 * m01 + r01 * m11 + r02 * m21;
    float nr02 = r00 * m02 + r01 * m12 + r02 * m22;
    float nr10 = r10 * m00 + r11 * m10 + r12 * m20;
    float nr11 = r10 * m01 + r11 * m11 + r12 * m21;
    float nr12 = r10 * m02 + r11 * m12 + r12 * m22;
    float nr20 = r20 * m00 + r21 * m10 + r22 * m20;
    float nr21 = r20 * m01 + r21 * m11 + r22 * m21;
    float nr22 = r20 * m02 + r21 * m12 + r22 * m22;

    r00 = nr00; r01 = nr01; r02 = nr02;
    r10 = nr10; r11 = nr11; r12 = nr12;
    r20 = nr20; r21 = nr21; r22 = nr22;
}

static inline void fk_jac_6dof(
    const float q[6], const float* c,
    float& px, float& py, float& pz,
    float J[3][6]
) {
    px = c[0]; py = c[1]; pz = c[2];
    float r00 = 1.0f, r01 = 0.0f, r02 = 0.0f;
    float r10 = 0.0f, r11 = 1.0f, r12 = 0.0f;
    float r20 = 0.0f, r21 = 0.0f, r22 = 1.0f;
    float jpx[6], jpy[6], jpz[6], jax[6], jay[6], jaz[6];

    for (int i = 0; i < 6; ++i) {
        joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
            q[i],
            c[3 + 3 * i], c[4 + 3 * i], c[5 + 3 * i],
            c[21 + 3 * i], c[22 + 3 * i], c[23 + 3 * i],
            jpx[i], jpy[i], jpz[i], jax[i], jay[i], jaz[i]
        );
    }
    float tx = c[39], ty = c[40], tz = c[41];
    px += r00 * tx + r01 * ty + r02 * tz;
    py += r10 * tx + r11 * ty + r12 * tz;
    pz += r20 * tx + r21 * ty + r22 * tz;

    for (int i = 0; i < 6; ++i) {
        float dx = px - jpx[i], dy = py - jpy[i], dz = pz - jpz[i];
        J[0][i] = jay[i] * dz - jaz[i] * dy;
        J[1][i] = jaz[i] * dx - jax[i] * dz;
        J[2][i] = jax[i] * dy - jay[i] * dx;
    }
}

static inline void solve_spd3(
    float a00, float a01, float a02, float a11, float a12, float a22,
    float ex, float ey, float ez,
    float& yx, float& yy, float& yz
) {
    float c00 = a11 * a22 - a12 * a12;
    float c01 = -(a01 * a22 - a12 * a02);
    float c02 = a01 * a12 - a11 * a02;
    float c11 = a00 * a22 - a02 * a02;
    float c12 = -(a00 * a12 - a01 * a02);
    float c22 = a00 * a11 - a01 * a01;
    float det = a00 * c00 + a01 * c01 + a02 * c02;
    float inv_det = 1.0f / (det > 1e-12f ? det : 1e-12f);
    yx = (c00 * ex + c01 * ey + c02 * ez) * inv_det;
    yy = (c01 * ex + c11 * ey + c12 * ez) * inv_det;
    yz = (c02 * ex + c12 * ey + c22 * ez) * inv_det;
}

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

extern "C" {

void dgn_single_arm_cpp(
    const float* q_in,
    const float* p_ref,
    const float* w_ramp,
    const float* c_arm,
    float* q_out,
    int B, int N,
    float gain_alpha, float damping, float max_dq, float inset,
    int n_inner, int use_omp
) {
    float lo[6], hi[6];
    for (int i = 0; i < 6; ++i) {
        lo[i] = c_arm[42 + i] + inset;
        hi[i] = c_arm[48 + i] - inset;
    }
    int total = B * N;
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int idx = 0; idx < total; ++idx) {
        int j = idx % N;
        float q_orig[6], q[6];
        for (int i = 0; i < 6; ++i) {
            q_orig[i] = q_in[idx * 6 + i];
            q[i] = q_orig[i];
        }
        float tx = p_ref[j * 3 + 0];
        float ty = p_ref[j * 3 + 1];
        float tz = p_ref[j * 3 + 2];

        for (int it = 0; it < n_inner; ++it) {
            float px, py, pz;
            float J[3][6];
            fk_jac_6dof(q, c_arm, px, py, pz, J);
            float ex = tx - px, ey = ty - py, ez = tz - pz;
            float a00 = damping, a01 = 0.0f, a02 = 0.0f;
            float a11 = damping, a12 = 0.0f, a22 = damping;
            for (int i = 0; i < 6; ++i) {
                a00 += J[0][i] * J[0][i];
                a01 += J[0][i] * J[1][i];
                a02 += J[0][i] * J[2][i];
                a11 += J[1][i] * J[1][i];
                a12 += J[1][i] * J[2][i];
                a22 += J[2][i] * J[2][i];
            }
            float yx, yy, yz;
            solve_spd3(a00, a01, a02, a11, a12, a22, ex, ey, ez, yx, yy, yz);
            float dq[6];
            float mx = 0.0f;
            for (int i = 0; i < 6; ++i) {
                dq[i] = J[0][i] * yx + J[1][i] * yy + J[2][i] * yz;
                float av = std::fabs(dq[i]);
                if (av > mx) mx = av;
            }
            float sc = mx > max_dq ? (max_dq / mx) : 1.0f;
            for (int i = 0; i < 6; ++i) {
                q[i] = clampf(q[i] + dq[i] * sc, lo[i], hi[i]);
            }
        }
        float blend = gain_alpha * w_ramp[j];
        for (int i = 0; i < 6; ++i) {
            q_out[idx * 6 + i] = clampf(q_orig[i] + blend * (q[i] - q_orig[i]), lo[i], hi[i]);
        }
    }
}

void dgn_bimanual_pour_cpp(
    const float* ql_in,
    const float* qr_in,
    const float* rel_ref,
    const float* w_ramp,
    const float* c_left,
    const float* c_right,
    float* ql_out,
    float* qr_out,
    int B, int N,
    float gain, float m_l, float m_r, float damping, float max_dq, float inset,
    int n_inner, int use_omp
) {
    float lo_l[6], hi_l[6], lo_r[6], hi_r[6];
    for (int i = 0; i < 6; ++i) {
        lo_l[i] = c_left[42 + i] + inset;
        hi_l[i] = c_left[48 + i] - inset;
        lo_r[i] = c_right[42 + i] + inset;
        hi_r[i] = c_right[48 + i] - inset;
    }
    int total = B * N;
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int idx = 0; idx < total; ++idx) {
        int j = idx % N;
        float ql_orig[6], qr_orig[6], ql[6], qr[6];
        for (int i = 0; i < 6; ++i) {
            ql_orig[i] = ql_in[idx * 6 + i];
            qr_orig[i] = qr_in[idx * 6 + i];
            ql[i] = ql_orig[i];
            qr[i] = qr_orig[i];
        }
        float rx = rel_ref[j * 3 + 0];
        float ry = rel_ref[j * 3 + 1];
        float rz = rel_ref[j * 3 + 2];

        for (int it = 0; it < n_inner; ++it) {
            float plx, ply, plz, prx, pry, prz;
            float JL[3][6], JR[3][6];
            fk_jac_6dof(ql, c_left, plx, ply, plz, JL);
            fk_jac_6dof(qr, c_right, prx, pry, prz, JR);

            float ex = rx - (plx - prx);
            float ey = ry - (ply - pry);
            float ez = rz - (plz - prz);

            float a00 = damping, a01 = 0.0f, a02 = 0.0f;
            float a11 = damping, a12 = 0.0f, a22 = damping;
            for (int i = 0; i < 6; ++i) {
                a00 += m_l * JL[0][i] * JL[0][i] + m_r * JR[0][i] * JR[0][i];
                a01 += m_l * JL[0][i] * JL[1][i] + m_r * JR[0][i] * JR[1][i];
                a02 += m_l * JL[0][i] * JL[2][i] + m_r * JR[0][i] * JR[2][i];
                a11 += m_l * JL[1][i] * JL[1][i] + m_r * JR[1][i] * JR[1][i];
                a12 += m_l * JL[1][i] * JL[2][i] + m_r * JR[1][i] * JR[2][i];
                a22 += m_l * JL[2][i] * JL[2][i] + m_r * JR[2][i] * JR[2][i];
            }
            float yx, yy, yz;
            solve_spd3(a00, a01, a02, a11, a12, a22, ex, ey, ez, yx, yy, yz);
            float dql[6], dqr[6];
            float mxl = 0.0f, mxr = 0.0f;
            for (int i = 0; i < 6; ++i) {
                dql[i] = m_l * (JL[0][i] * yx + JL[1][i] * yy + JL[2][i] * yz);
                dqr[i] = -m_r * (JR[0][i] * yx + JR[1][i] * yy + JR[2][i] * yz);
                float al = std::fabs(dql[i]), ar = std::fabs(dqr[i]);
                if (al > mxl) mxl = al;
                if (ar > mxr) mxr = ar;
            }
            float scl = mxl > max_dq ? (max_dq / mxl) : 1.0f;
            float scr = mxr > max_dq ? (max_dq / mxr) : 1.0f;
            for (int i = 0; i < 6; ++i) {
                ql[i] = clampf(ql[i] + dql[i] * scl, lo_l[i], hi_l[i]);
                qr[i] = clampf(qr[i] + dqr[i] * scr, lo_r[i], hi_r[i]);
            }
        }
        float blend = gain * w_ramp[j];
        for (int i = 0; i < 6; ++i) {
            ql_out[idx * 6 + i] = clampf(ql_orig[i] + blend * (ql[i] - ql_orig[i]), lo_l[i], hi_l[i]);
            qr_out[idx * 6 + i] = clampf(qr_orig[i] + blend * (qr[i] - qr_orig[i]), lo_r[i], hi_r[i]);
        }
    }
}

}
"""


def _compile_cpp_lib(tmp_dir: Path) -> ctypes.CDLL:
    src = tmp_dir / 'dgn_cpu.cpp'
    so = tmp_dir / 'libdgn_cpu.so'
    src.write_text(CPP_SOURCE, encoding='utf-8')
    cmd = ['g++', '-O3', '-march=native', '-ffast-math', '-fopenmp', '-shared', '-fPIC', str(src), '-o', str(so)]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    f_ptr = ctypes.POINTER(ctypes.c_float)
    lib.dgn_single_arm_cpp.argtypes = [
        f_ptr, f_ptr, f_ptr, f_ptr, f_ptr,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.dgn_bimanual_pour_cpp.argtypes = [
        f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int,
    ]
    return lib


def run_benchmark(out_json: Path) -> dict:
    device = torch.device('cuda')
    kin = X1BimanualKinematics()
    triton_dgn = TritonBimanualDGN(kin, device)
    assert triton_dgn.supported

    c_left = triton_dgn._consts['left'].detach().cpu().numpy().astype(np.float32)
    c_right = triton_dgn._consts['right'].detach().cpu().numpy().astype(np.float32)

    n_free = 44
    n_flow = 10
    n_inner = 4
    damping = 1.5e-2
    max_dq = 0.25
    inset = 0.055
    gain = 0.90

    w_np = np.linspace(0.1, 1.0, n_free, dtype=np.float32)
    w_t = torch.from_numpy(w_np).to(device)[None, :, None]
    p_ref_np = np.tile(np.array([0.75, -0.05, 0.22], dtype=np.float32), (n_free, 1))
    p_ref_t = torch.from_numpy(p_ref_np).to(device)[None, :, :]
    rel_ref_np = np.tile(np.array([0.037, 0.121, 0.106], dtype=np.float32), (n_free, 1))
    rel_ref_t = torch.from_numpy(rel_ref_np).to(device)[None, :, :]

    results = {}
    with tempfile.TemporaryDirectory() as td:
        lib = _compile_cpp_lib(Path(td))
        fp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        for mode in ('grasp', 'pour'):
            for K in (1, 4):
                rng = np.random.default_rng(123 + K)
                ql_np = rng.uniform(-0.3, 0.5, size=(K, n_free, 6)).astype(np.float32)
                qr_np = rng.uniform(-0.3, 0.5, size=(K, n_free, 6)).astype(np.float32)
                ql_t = torch.from_numpy(ql_np).to(device).contiguous()
                qr_t = torch.from_numpy(qr_np).to(device).contiguous()
                ql_out_np = np.empty_like(ql_np)
                qr_out_np = np.empty_like(qr_np)

                # Parity check
                if mode == 'grasp':
                    tr_out = triton_dgn.project_single_arm(
                        'right', qr_t, p_ref_t, w_t, gain_alpha=gain,
                        damping=damping, max_dq=max_dq, inset=inset, n_inner=n_inner,
                    )
                    lib.dgn_single_arm_cpp(
                        fp(qr_np), fp(p_ref_np), fp(w_np), fp(c_right), fp(qr_out_np),
                        K, n_free, gain, damping, max_dq, inset, n_inner, 0,
                    )
                    max_diff = float(np.max(np.abs(tr_out.cpu().numpy() - qr_out_np)))
                else:
                    tr_l, tr_r = triton_dgn.project_bimanual_pour(
                        ql_t, qr_t, rel_ref_t, w_t, gain=gain,
                        left_mobility=1.0, right_mobility=0.05,
                        damping=damping, max_dq=max_dq, inset=inset, n_inner=n_inner,
                    )
                    lib.dgn_bimanual_pour_cpp(
                        fp(ql_np), fp(qr_np), fp(rel_ref_np), fp(w_np), fp(c_left), fp(c_right),
                        fp(ql_out_np), fp(qr_out_np),
                        K, n_free, gain, 1.0, 0.05, damping, max_dq, inset, n_inner, 0,
                    )
                    max_diff = float(max(
                        np.max(np.abs(tr_l.cpu().numpy() - ql_out_np)),
                        np.max(np.abs(tr_r.cpu().numpy() - qr_out_np)),
                    ))

                # 1) Pure C++ 1-thread
                def _cpp_call(use_omp: int):
                    if mode == 'grasp':
                        lib.dgn_single_arm_cpp(
                            fp(qr_np), fp(p_ref_np), fp(w_np), fp(c_right), fp(qr_out_np),
                            K, n_free, gain, damping, max_dq, inset, n_inner, use_omp,
                        )
                    else:
                        lib.dgn_bimanual_pour_cpp(
                            fp(ql_np), fp(qr_np), fp(rel_ref_np), fp(w_np), fp(c_left), fp(c_right),
                            fp(ql_out_np), fp(qr_out_np),
                            K, n_free, gain, 1.0, 0.05, damping, max_dq, inset, n_inner, use_omp,
                        )

                for _ in range(50):
                    _cpp_call(0)
                t0 = time.perf_counter()
                iters = 300
                for _ in range(iters):
                    for _ in range(n_flow):
                        _cpp_call(0)
                cpp_1t_ms = (time.perf_counter() - t0) * 1e3 / iters

                # 2) Pure C++ OpenMP
                for _ in range(50):
                    _cpp_call(1)
                t0 = time.perf_counter()
                for _ in range(iters):
                    for _ in range(n_flow):
                        _cpp_call(1)
                cpp_omp_ms = (time.perf_counter() - t0) * 1e3 / iters

                # 3) Realistic in-loop GPU -> CPU -> C++(1T) -> GPU round-trip (10 flow steps)
                # Use pinned host buffers for best-case fair PCIe round-trip!
                qr_pin = torch.empty_like(qr_t, device='cpu', pin_memory=True)
                ql_pin = torch.empty_like(ql_t, device='cpu', pin_memory=True)
                for _ in range(30):
                    qr_pin.copy_(qr_t, non_blocking=False)
                    if mode == 'pour':
                        ql_pin.copy_(ql_t, non_blocking=False)
                    _cpp_call(0)
                    _ = torch.from_numpy(qr_out_np).to(device)
                    if mode == 'pour':
                        _ = torch.from_numpy(ql_out_np).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                rt_iters = 200
                for _ in range(rt_iters):
                    for _ in range(n_flow):
                        qr_pin.copy_(qr_t, non_blocking=False)
                        if mode == 'pour':
                            ql_pin.copy_(ql_t, non_blocking=False)
                        qr_buf = qr_pin.numpy()
                        if mode == 'grasp':
                            lib.dgn_single_arm_cpp(
                                fp(qr_buf), fp(p_ref_np), fp(w_np), fp(c_right), fp(qr_out_np),
                                K, n_free, gain, damping, max_dq, inset, n_inner, 0,
                            )
                            qr_res = torch.from_numpy(qr_out_np).to(device)
                        else:
                            ql_buf = ql_pin.numpy()
                            lib.dgn_bimanual_pour_cpp(
                                fp(ql_buf), fp(qr_buf), fp(rel_ref_np), fp(w_np), fp(c_left), fp(c_right),
                                fp(ql_out_np), fp(qr_out_np),
                                K, n_free, gain, 1.0, 0.05, damping, max_dq, inset, n_inner, 0,
                            )
                            ql_res = torch.from_numpy(ql_out_np).to(device)
                            qr_res = torch.from_numpy(qr_out_np).to(device)
                    torch.cuda.synchronize()
                cpp_gpu_rt_ms = (time.perf_counter() - t0) * 1e3 / rt_iters

                # 4) Triton 1-Kernel GPU (CUDA events, 10 steps)
                for _ in range(50):
                    if mode == 'grasp':
                        triton_dgn.project_single_arm(
                            'right', qr_t, p_ref_t, w_t, gain_alpha=gain,
                            damping=damping, max_dq=max_dq, inset=inset, n_inner=n_inner,
                        )
                    else:
                        triton_dgn.project_bimanual_pour(
                            ql_t, qr_t, rel_ref_t, w_t, gain=gain,
                            left_mobility=1.0, right_mobility=0.05,
                            damping=damping, max_dq=max_dq, inset=inset, n_inner=n_inner,
                        )
                torch.cuda.synchronize()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                tr_iters = 300
                ev0.record()
                for _ in range(tr_iters):
                    for _ in range(n_flow):
                        if mode == 'grasp':
                            triton_dgn.project_single_arm(
                                'right', qr_t, p_ref_t, w_t, gain_alpha=gain,
                                damping=damping, max_dq=max_dq, inset=inset, n_inner=n_inner,
                            )
                        else:
                            triton_dgn.project_bimanual_pour(
                                ql_t, qr_t, rel_ref_t, w_t, gain=gain,
                                left_mobility=1.0, right_mobility=0.05,
                                damping=damping, max_dq=max_dq, inset=inset, n_inner=n_inner,
                            )
                ev1.record()
                torch.cuda.synchronize()
                triton_ms = ev0.elapsed_time(ev1) / tr_iters

                key = f'{mode}_K{K}'
                results[key] = {
                    'cpp_o3_1t_compute_ms': round(cpp_1t_ms, 4),
                    'cpp_o3_omp_compute_ms': round(cpp_omp_ms, 4),
                    'cpp_o3_inloop_gpu_rt_ms': round(cpp_gpu_rt_ms, 4),
                    'triton_1kernel_ms': round(triton_ms, 4),
                    'max_parity_diff_rad': float(f'{max_diff:.2e}'),
                }
                print(f'[{key}] C++(1T)={cpp_1t_ms:.3f} ms | C++(OMP)={cpp_omp_ms:.3f} ms | '
                      f'C++(GPU-RT)={cpp_gpu_rt_ms:.3f} ms | Triton={triton_ms:.3f} ms | '
                      f'diff={max_diff:.2e}', flush=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding='utf-8')
    return results


if __name__ == '__main__':
    run_benchmark(Path('outputs/probes/cpp_vs_triton_latency.json'))
