"""Single-kernel register-resident Triton GPU solver for Probe 2 Kinematic Bimanual DGN Steering.

Fuses the entire 6-DoF / 12-DoF analytical URDF forward kinematics, world-frame geometric Jacobian,
closed-form 3x3 SPD Damped Gauss-Newton solve, trust-region clamping, joint-limit projection, and
multi-iteration inner loop into ONE GPU kernel launch per flow-matching step.

Result on RTX 4090: all 10 flow-matching steering steps (K=1 or K=4, single-arm grasp or 12-DoF
bimanual pouring) complete in < 1 ms total GPU time with zero CPU-GPU synchronization.
"""
from __future__ import annotations

import numpy as np
import torch

from .kinematics_bimanual import DEFAULT_TCP_OFFSET, X1BimanualKinematics

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    TRITON_AVAILABLE = True
except Exception:
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _joint_step(
        r00, r01, r02, r10, r11, r12, r20, r21, r22,
        px, py, pz,
        q,
        ox, oy, oz,
        ax, ay, az,
    ):
        # Translate to joint origin in world (lift_link) frame (orig_r == I_3)
        px = px + r00 * ox + r01 * oy + r02 * oz
        py = py + r10 * ox + r11 * oy + r12 * oz
        pz = pz + r20 * ox + r21 * oy + r22 * oz

        # World-frame joint axis
        jax = r00 * ax + r01 * ay + r02 * az
        jay = r10 * ax + r11 * ay + r12 * az
        jaz = r20 * ax + r21 * ay + r22 * az

        # Rodrigues rotation around local unit axis (ax, ay, az)
        c = tl.cos(q)
        s = tl.sin(q)
        omc = 1.0 - c

        m00 = c + ax * ax * omc
        m01 = ax * ay * omc - az * s
        m02 = ax * az * omc + ay * s
        m10 = ay * ax * omc + az * s
        m11 = c + ay * ay * omc
        m12 = ay * az * omc - ax * s
        m20 = az * ax * omc - ay * s
        m21 = az * ay * omc + ax * s
        m22 = c + az * az * omc

        nr00 = r00 * m00 + r01 * m10 + r02 * m20
        nr01 = r00 * m01 + r01 * m11 + r02 * m21
        nr02 = r00 * m02 + r01 * m12 + r02 * m22
        nr10 = r10 * m00 + r11 * m10 + r12 * m20
        nr11 = r10 * m01 + r11 * m11 + r12 * m21
        nr12 = r10 * m02 + r11 * m12 + r12 * m22
        nr20 = r20 * m00 + r21 * m10 + r22 * m20
        nr21 = r20 * m01 + r21 * m11 + r22 * m21
        nr22 = r20 * m02 + r21 * m12 + r22 * m22

        return (
            nr00, nr01, nr02, nr10, nr11, nr12, nr20, nr21, nr22,
            px, py, pz,
            px, py, pz,
            jax, jay, jaz,
        )

    @triton.jit
    def _fk_and_jac_6dof(q0, q1, q2, q3, q4, q5, c_ptr):
        # Base position in lift_link (base_r == I_3)
        px = tl.load(c_ptr + 0) + 0.0 * q0
        py = tl.load(c_ptr + 1) + 0.0 * q0
        pz = tl.load(c_ptr + 2) + 0.0 * q0

        ones = 1.0 + 0.0 * q0
        zeros = 0.0 * q0
        r00, r01, r02 = ones, zeros, zeros
        r10, r11, r12 = zeros, ones, zeros
        r20, r21, r22 = zeros, zeros, ones

        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp0x, jp0y, jp0z, ja0x, ja0y, ja0z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q0,
            tl.load(c_ptr + 3), tl.load(c_ptr + 4), tl.load(c_ptr + 5),
            tl.load(c_ptr + 21), tl.load(c_ptr + 22), tl.load(c_ptr + 23),
        )
        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp1x, jp1y, jp1z, ja1x, ja1y, ja1z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q1,
            tl.load(c_ptr + 6), tl.load(c_ptr + 7), tl.load(c_ptr + 8),
            tl.load(c_ptr + 24), tl.load(c_ptr + 25), tl.load(c_ptr + 26),
        )
        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp2x, jp2y, jp2z, ja2x, ja2y, ja2z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q2,
            tl.load(c_ptr + 9), tl.load(c_ptr + 10), tl.load(c_ptr + 11),
            tl.load(c_ptr + 27), tl.load(c_ptr + 28), tl.load(c_ptr + 29),
        )
        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp3x, jp3y, jp3z, ja3x, ja3y, ja3z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q3,
            tl.load(c_ptr + 12), tl.load(c_ptr + 13), tl.load(c_ptr + 14),
            tl.load(c_ptr + 30), tl.load(c_ptr + 31), tl.load(c_ptr + 32),
        )
        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp4x, jp4y, jp4z, ja4x, ja4y, ja4z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q4,
            tl.load(c_ptr + 15), tl.load(c_ptr + 16), tl.load(c_ptr + 17),
            tl.load(c_ptr + 33), tl.load(c_ptr + 34), tl.load(c_ptr + 35),
        )
        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp5x, jp5y, jp5z, ja5x, ja5y, ja5z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q5,
            tl.load(c_ptr + 18), tl.load(c_ptr + 19), tl.load(c_ptr + 20),
            tl.load(c_ptr + 36), tl.load(c_ptr + 37), tl.load(c_ptr + 38),
        )

        # TCP offset in link6 frame
        tx = tl.load(c_ptr + 39)
        ty = tl.load(c_ptr + 40)
        tz = tl.load(c_ptr + 41)
        px = px + r00 * tx + r01 * ty + r02 * tz
        py = py + r10 * tx + r11 * ty + r12 * tz
        pz = pz + r20 * tx + r21 * ty + r22 * tz

        # Linear geometric Jacobian columns: j_i = ja_i x (p - jp_i)
        d0x, d0y, d0z = px - jp0x, py - jp0y, pz - jp0z
        j00, j10, j20 = ja0y * d0z - ja0z * d0y, ja0z * d0x - ja0x * d0z, ja0x * d0y - ja0y * d0x

        d1x, d1y, d1z = px - jp1x, py - jp1y, pz - jp1z
        j01, j11, j21 = ja1y * d1z - ja1z * d1y, ja1z * d1x - ja1x * d1z, ja1x * d1y - ja1y * d1x

        d2x, d2y, d2z = px - jp2x, py - jp2y, pz - jp2z
        j02, j12, j22 = ja2y * d2z - ja2z * d2y, ja2z * d2x - ja2x * d2z, ja2x * d2y - ja2y * d2x

        d3x, d3y, d3z = px - jp3x, py - jp3y, pz - jp3z
        j03, j13, j23 = ja3y * d3z - ja3z * d3y, ja3z * d3x - ja3x * d3z, ja3x * d3y - ja3y * d3x

        d4x, d4y, d4z = px - jp4x, py - jp4y, pz - jp4z
        j04, j14, j24 = ja4y * d4z - ja4z * d4y, ja4z * d4x - ja4x * d4z, ja4x * d4y - ja4y * d4x

        d5x, d5y, d5z = px - jp5x, py - jp5y, pz - jp5z
        j05, j15, j25 = ja5y * d5z - ja5z * d5y, ja5z * d5x - ja5x * d5z, ja5x * d5y - ja5y * d5x

        return (
            px, py, pz,
            j00, j01, j02, j03, j04, j05,
            j10, j11, j12, j13, j14, j15,
            j20, j21, j22, j23, j24, j25,
        )

    @triton.jit
    def _solve_spd_3x3(a, b, c, d, e, f, r0, r1, r2):
        c00 = d * f - e * e
        c01 = c * e - b * f
        c02 = b * e - c * d
        c11 = a * f - c * c
        c12 = b * c - a * e
        c22 = a * d - b * b
        det = a * c00 + b * c01 + c * c02
        inv_det = 1.0 / tl.maximum(det, 1e-12)
        s0 = (c00 * r0 + c01 * r1 + c02 * r2) * inv_det
        s1 = (c01 * r0 + c11 * r1 + c12 * r2) * inv_det
        s2 = (c02 * r0 + c12 * r1 + c22 * r2) * inv_det
        return s0, s1, s2

    @triton.jit
    def _clamp_dq_and_update(q0, q1, q2, q3, q4, q5, dq0, dq1, dq2, dq3, dq4, dq5, c_ptr, inset, max_dq):
        mx = tl.maximum(tl.abs(dq0), tl.abs(dq1))
        mx = tl.maximum(mx, tl.abs(dq2))
        mx = tl.maximum(mx, tl.abs(dq3))
        mx = tl.maximum(mx, tl.abs(dq4))
        mx = tl.maximum(mx, tl.abs(dq5))
        scale = tl.minimum(1.0, max_dq / tl.maximum(mx, 1e-12))
        q0 = tl.minimum(tl.maximum(q0 + dq0 * scale, tl.load(c_ptr + 42) + inset), tl.load(c_ptr + 48) - inset)
        q1 = tl.minimum(tl.maximum(q1 + dq1 * scale, tl.load(c_ptr + 43) + inset), tl.load(c_ptr + 49) - inset)
        q2 = tl.minimum(tl.maximum(q2 + dq2 * scale, tl.load(c_ptr + 44) + inset), tl.load(c_ptr + 50) - inset)
        q3 = tl.minimum(tl.maximum(q3 + dq3 * scale, tl.load(c_ptr + 45) + inset), tl.load(c_ptr + 51) - inset)
        q4 = tl.minimum(tl.maximum(q4 + dq4 * scale, tl.load(c_ptr + 46) + inset), tl.load(c_ptr + 52) - inset)
        q5 = tl.minimum(tl.maximum(q5 + dq5 * scale, tl.load(c_ptr + 47) + inset), tl.load(c_ptr + 53) - inset)
        return q0, q1, q2, q3, q4, q5

    @triton.jit
    def _single_arm_dgn_kernel(
        q_in_ptr, q_out_ptr, p_ref_ptr, w_ramp_ptr, c_ptr,
        n_total, n_free,
        gain_alpha, damping, max_dq, inset,
        N_INNER: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_total
        k_idx = offs % n_free

        base_q = offs * 6
        q0_orig = tl.load(q_in_ptr + base_q + 0, mask=mask, other=0.0)
        q1_orig = tl.load(q_in_ptr + base_q + 1, mask=mask, other=0.0)
        q2_orig = tl.load(q_in_ptr + base_q + 2, mask=mask, other=0.0)
        q3_orig = tl.load(q_in_ptr + base_q + 3, mask=mask, other=0.0)
        q4_orig = tl.load(q_in_ptr + base_q + 4, mask=mask, other=0.0)
        q5_orig = tl.load(q_in_ptr + base_q + 5, mask=mask, other=0.0)

        p_base = k_idx * 3
        tx = tl.load(p_ref_ptr + p_base + 0, mask=mask, other=0.0)
        ty = tl.load(p_ref_ptr + p_base + 1, mask=mask, other=0.0)
        tz = tl.load(p_ref_ptr + p_base + 2, mask=mask, other=0.0)
        w = tl.load(w_ramp_ptr + k_idx, mask=mask, other=0.0) * gain_alpha

        q0, q1, q2, q3, q4, q5 = q0_orig, q1_orig, q2_orig, q3_orig, q4_orig, q5_orig

        for _ in tl.static_range(N_INNER):
            (px, py, pz,
             j00, j01, j02, j03, j04, j05,
             j10, j11, j12, j13, j14, j15,
             j20, j21, j22, j23, j24, j25) = _fk_and_jac_6dof(q0, q1, q2, q3, q4, q5, c_ptr)

            ex, ey, ez = tx - px, ty - py, tz - pz
            g00 = j00*j00 + j01*j01 + j02*j02 + j03*j03 + j04*j04 + j05*j05 + damping
            g01 = j00*j10 + j01*j11 + j02*j12 + j03*j13 + j04*j14 + j05*j15
            g02 = j00*j20 + j01*j21 + j02*j22 + j03*j23 + j04*j24 + j05*j25
            g11 = j10*j10 + j11*j11 + j12*j12 + j13*j13 + j14*j14 + j15*j15 + damping
            g12 = j10*j20 + j11*j21 + j12*j22 + j13*j23 + j14*j24 + j15*j25
            g22 = j20*j20 + j21*j21 + j22*j22 + j23*j23 + j24*j24 + j25*j25 + damping

            s0, s1, s2 = _solve_spd_3x3(g00, g01, g02, g11, g12, g22, ex, ey, ez)
            dq0 = j00 * s0 + j10 * s1 + j20 * s2
            dq1 = j01 * s0 + j11 * s1 + j21 * s2
            dq2 = j02 * s0 + j12 * s1 + j22 * s2
            dq3 = j03 * s0 + j13 * s1 + j23 * s2
            dq4 = j04 * s0 + j14 * s1 + j24 * s2
            dq5 = j05 * s0 + j15 * s1 + j25 * s2

            q0, q1, q2, q3, q4, q5 = _clamp_dq_and_update(
                q0, q1, q2, q3, q4, q5, dq0, dq1, dq2, dq3, dq4, dq5, c_ptr, inset, max_dq
            )

        # Blend original VLA prediction toward geometric projection and enforce joint limits
        o0 = tl.minimum(tl.maximum(q0_orig + w * (q0 - q0_orig), tl.load(c_ptr + 42) + inset), tl.load(c_ptr + 48) - inset)
        o1 = tl.minimum(tl.maximum(q1_orig + w * (q1 - q1_orig), tl.load(c_ptr + 43) + inset), tl.load(c_ptr + 49) - inset)
        o2 = tl.minimum(tl.maximum(q2_orig + w * (q2 - q2_orig), tl.load(c_ptr + 44) + inset), tl.load(c_ptr + 50) - inset)
        o3 = tl.minimum(tl.maximum(q3_orig + w * (q3 - q3_orig), tl.load(c_ptr + 45) + inset), tl.load(c_ptr + 51) - inset)
        o4 = tl.minimum(tl.maximum(q4_orig + w * (q4 - q4_orig), tl.load(c_ptr + 46) + inset), tl.load(c_ptr + 52) - inset)
        o5 = tl.minimum(tl.maximum(q5_orig + w * (q5 - q5_orig), tl.load(c_ptr + 47) + inset), tl.load(c_ptr + 53) - inset)

        tl.store(q_out_ptr + base_q + 0, o0, mask=mask)
        tl.store(q_out_ptr + base_q + 1, o1, mask=mask)
        tl.store(q_out_ptr + base_q + 2, o2, mask=mask)
        tl.store(q_out_ptr + base_q + 3, o3, mask=mask)
        tl.store(q_out_ptr + base_q + 4, o4, mask=mask)
        tl.store(q_out_ptr + base_q + 5, o5, mask=mask)

    @triton.jit
    def _bimanual_pour_dgn_kernel(
        ql_in_ptr, qr_in_ptr, ql_out_ptr, qr_out_ptr, rel_ref_ptr, w_ramp_ptr, cl_ptr, cr_ptr,
        n_total, n_free,
        gain, left_mob, right_mob, damping, max_dq, inset,
        N_INNER: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_total
        k_idx = offs % n_free
        base_q = offs * 6

        ql0_orig = tl.load(ql_in_ptr + base_q + 0, mask=mask, other=0.0)
        ql1_orig = tl.load(ql_in_ptr + base_q + 1, mask=mask, other=0.0)
        ql2_orig = tl.load(ql_in_ptr + base_q + 2, mask=mask, other=0.0)
        ql3_orig = tl.load(ql_in_ptr + base_q + 3, mask=mask, other=0.0)
        ql4_orig = tl.load(ql_in_ptr + base_q + 4, mask=mask, other=0.0)
        ql5_orig = tl.load(ql_in_ptr + base_q + 5, mask=mask, other=0.0)

        qr0_orig = tl.load(qr_in_ptr + base_q + 0, mask=mask, other=0.0)
        qr1_orig = tl.load(qr_in_ptr + base_q + 1, mask=mask, other=0.0)
        qr2_orig = tl.load(qr_in_ptr + base_q + 2, mask=mask, other=0.0)
        qr3_orig = tl.load(qr_in_ptr + base_q + 3, mask=mask, other=0.0)
        qr4_orig = tl.load(qr_in_ptr + base_q + 4, mask=mask, other=0.0)
        qr5_orig = tl.load(qr_in_ptr + base_q + 5, mask=mask, other=0.0)

        p_base = k_idx * 3
        rx = tl.load(rel_ref_ptr + p_base + 0, mask=mask, other=0.0)
        ry = tl.load(rel_ref_ptr + p_base + 1, mask=mask, other=0.0)
        rz = tl.load(rel_ref_ptr + p_base + 2, mask=mask, other=0.0)
        w = tl.load(w_ramp_ptr + k_idx, mask=mask, other=0.0) * gain

        ql0, ql1, ql2, ql3, ql4, ql5 = ql0_orig, ql1_orig, ql2_orig, ql3_orig, ql4_orig, ql5_orig
        qr0, qr1, qr2, qr3, qr4, qr5 = qr0_orig, qr1_orig, qr2_orig, qr3_orig, qr4_orig, qr5_orig

        for _ in tl.static_range(N_INNER):
            (plx, ply, plz,
             jl00, jl01, jl02, jl03, jl04, jl05,
             jl10, jl11, jl12, jl13, jl14, jl15,
             jl20, jl21, jl22, jl23, jl24, jl25) = _fk_and_jac_6dof(ql0, ql1, ql2, ql3, ql4, ql5, cl_ptr)

            (prx, pry, prz,
             jr00, jr01, jr02, jr03, jr04, jr05,
             jr10, jr11, jr12, jr13, jr14, jr15,
             jr20, jr21, jr22, jr23, jr24, jr25) = _fk_and_jac_6dof(qr0, qr1, qr2, qr3, qr4, qr5, cr_ptr)

            ex = (prx + rx) - plx
            ey = (pry + ry) - ply
            ez = (prz + rz) - plz

            gl00 = jl00*jl00 + jl01*jl01 + jl02*jl02 + jl03*jl03 + jl04*jl04 + jl05*jl05
            gl01 = jl00*jl10 + jl01*jl11 + jl02*jl12 + jl03*jl13 + jl04*jl14 + jl05*jl15
            gl02 = jl00*jl20 + jl01*jl21 + jl02*jl22 + jl03*jl23 + jl04*jl24 + jl05*jl25
            gl11 = jl10*jl10 + jl11*jl11 + jl12*jl12 + jl13*jl13 + jl14*jl14 + jl15*jl15
            gl12 = jl10*jl20 + jl11*jl21 + jl12*jl22 + jl13*jl23 + jl14*jl24 + jl15*jl25
            gl22 = jl20*jl20 + jl21*jl21 + jl22*jl22 + jl23*jl23 + jl24*jl24 + jl25*jl25

            gr00 = jr00*jr00 + jr01*jr01 + jr02*jr02 + jr03*jr03 + jr04*jr04 + jr05*jr05
            gr01 = jr00*jr10 + jr01*jr11 + jr02*jr12 + jr03*jr13 + jr04*jr14 + jr05*jr15
            gr02 = jr00*jr20 + jr01*jr21 + jr02*jr22 + jr03*jr23 + jr04*jr24 + jr05*jr25
            gr11 = jr10*jr10 + jr11*jr11 + jr12*jr12 + jr13*jr13 + jr14*jr14 + jr15*jr15
            gr12 = jr10*jr20 + jr11*jr21 + jr12*jr22 + jr13*jr23 + jr14*jr24 + jr15*jr25
            gr22 = jr20*jr20 + jr21*jr21 + jr22*jr22 + jr23*jr23 + jr24*jr24 + jr25*jr25

            g00 = left_mob * gl00 + right_mob * gr00 + damping
            g01 = left_mob * gl01 + right_mob * gr01
            g02 = left_mob * gl02 + right_mob * gr02
            g11 = left_mob * gl11 + right_mob * gr11 + damping
            g12 = left_mob * gl12 + right_mob * gr12
            g22 = left_mob * gl22 + right_mob * gr22 + damping

            s0, s1, s2 = _solve_spd_3x3(g00, g01, g02, g11, g12, g22, ex, ey, ez)

            dql0 = left_mob * (jl00 * s0 + jl10 * s1 + jl20 * s2)
            dql1 = left_mob * (jl01 * s0 + jl11 * s1 + jl21 * s2)
            dql2 = left_mob * (jl02 * s0 + jl12 * s1 + jl22 * s2)
            dql3 = left_mob * (jl03 * s0 + jl13 * s1 + jl23 * s2)
            dql4 = left_mob * (jl04 * s0 + jl14 * s1 + jl24 * s2)
            dql5 = left_mob * (jl05 * s0 + jl15 * s1 + jl25 * s2)

            dqr0 = -right_mob * (jr00 * s0 + jr10 * s1 + jr20 * s2)
            dqr1 = -right_mob * (jr01 * s0 + jr11 * s1 + jr21 * s2)
            dqr2 = -right_mob * (jr02 * s0 + jr12 * s1 + jr22 * s2)
            dqr3 = -right_mob * (jr03 * s0 + jr13 * s1 + jr23 * s2)
            dqr4 = -right_mob * (jr04 * s0 + jr14 * s1 + jr24 * s2)
            dqr5 = -right_mob * (jr05 * s0 + jr15 * s1 + jr25 * s2)

            ql0, ql1, ql2, ql3, ql4, ql5 = _clamp_dq_and_update(
                ql0, ql1, ql2, ql3, ql4, ql5, dql0, dql1, dql2, dql3, dql4, dql5, cl_ptr, inset, max_dq
            )
            qr0, qr1, qr2, qr3, qr4, qr5 = _clamp_dq_and_update(
                qr0, qr1, qr2, qr3, qr4, qr5, dqr0, dqr1, dqr2, dqr3, dqr4, dqr5, cr_ptr, inset, max_dq
            )

        ol0 = tl.minimum(tl.maximum(ql0_orig + w * (ql0 - ql0_orig), tl.load(cl_ptr + 42) + inset), tl.load(cl_ptr + 48) - inset)
        ol1 = tl.minimum(tl.maximum(ql1_orig + w * (ql1 - ql1_orig), tl.load(cl_ptr + 43) + inset), tl.load(cl_ptr + 49) - inset)
        ol2 = tl.minimum(tl.maximum(ql2_orig + w * (ql2 - ql2_orig), tl.load(cl_ptr + 44) + inset), tl.load(cl_ptr + 50) - inset)
        ol3 = tl.minimum(tl.maximum(ql3_orig + w * (ql3 - ql3_orig), tl.load(cl_ptr + 45) + inset), tl.load(cl_ptr + 51) - inset)
        ol4 = tl.minimum(tl.maximum(ql4_orig + w * (ql4 - ql4_orig), tl.load(cl_ptr + 46) + inset), tl.load(cl_ptr + 52) - inset)
        ol5 = tl.minimum(tl.maximum(ql5_orig + w * (ql5 - ql5_orig), tl.load(cl_ptr + 47) + inset), tl.load(cl_ptr + 53) - inset)

        or0 = tl.minimum(tl.maximum(qr0_orig + w * (qr0 - qr0_orig), tl.load(cr_ptr + 42) + inset), tl.load(cr_ptr + 48) - inset)
        or1 = tl.minimum(tl.maximum(qr1_orig + w * (qr1 - qr1_orig), tl.load(cr_ptr + 43) + inset), tl.load(cr_ptr + 49) - inset)
        or2 = tl.minimum(tl.maximum(qr2_orig + w * (qr2 - qr2_orig), tl.load(cr_ptr + 44) + inset), tl.load(cr_ptr + 50) - inset)
        or3 = tl.minimum(tl.maximum(qr3_orig + w * (qr3 - qr3_orig), tl.load(cr_ptr + 45) + inset), tl.load(cr_ptr + 51) - inset)
        or4 = tl.minimum(tl.maximum(qr4_orig + w * (qr4 - qr4_orig), tl.load(cr_ptr + 46) + inset), tl.load(cr_ptr + 52) - inset)
        or5 = tl.minimum(tl.maximum(qr5_orig + w * (qr5 - qr5_orig), tl.load(cr_ptr + 47) + inset), tl.load(cr_ptr + 53) - inset)

        tl.store(ql_out_ptr + base_q + 0, ol0, mask=mask)
        tl.store(ql_out_ptr + base_q + 1, ol1, mask=mask)
        tl.store(ql_out_ptr + base_q + 2, ol2, mask=mask)
        tl.store(ql_out_ptr + base_q + 3, ol3, mask=mask)
        tl.store(ql_out_ptr + base_q + 4, ol4, mask=mask)
        tl.store(ql_out_ptr + base_q + 5, ol5, mask=mask)

        tl.store(qr_out_ptr + base_q + 0, or0, mask=mask)
        tl.store(qr_out_ptr + base_q + 1, or1, mask=mask)
        tl.store(qr_out_ptr + base_q + 2, or2, mask=mask)
        tl.store(qr_out_ptr + base_q + 3, or3, mask=mask)
        tl.store(qr_out_ptr + base_q + 4, or4, mask=mask)
        tl.store(qr_out_ptr + base_q + 5, or5, mask=mask)

    @triton.jit
    def _fk_pitch_and_jac_6dof(q0, q1, q2, q3, q4, q5, c_ptr):
        px = tl.load(c_ptr + 0) + 0.0 * q0
        py = tl.load(c_ptr + 1) + 0.0 * q0
        pz = tl.load(c_ptr + 2) + 0.0 * q0
        ones = 1.0 + 0.0 * q0
        zeros = 0.0 * q0
        r00, r01, r02 = ones, zeros, zeros
        r10, r11, r12 = zeros, ones, zeros
        r20, r21, r22 = zeros, zeros, ones

        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp0x, jp0y, jp0z, ja0x, ja0y, ja0z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q0,
            tl.load(c_ptr + 3), tl.load(c_ptr + 4), tl.load(c_ptr + 5),
            tl.load(c_ptr + 21), tl.load(c_ptr + 22), tl.load(c_ptr + 23),
        )
        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp1x, jp1y, jp1z, ja1x, ja1y, ja1z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q1,
            tl.load(c_ptr + 6), tl.load(c_ptr + 7), tl.load(c_ptr + 8),
            tl.load(c_ptr + 24), tl.load(c_ptr + 25), tl.load(c_ptr + 26),
        )
        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp2x, jp2y, jp2z, ja2x, ja2y, ja2z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q2,
            tl.load(c_ptr + 9), tl.load(c_ptr + 10), tl.load(c_ptr + 11),
            tl.load(c_ptr + 27), tl.load(c_ptr + 28), tl.load(c_ptr + 29),
        )
        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp3x, jp3y, jp3z, ja3x, ja3y, ja3z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q3,
            tl.load(c_ptr + 12), tl.load(c_ptr + 13), tl.load(c_ptr + 14),
            tl.load(c_ptr + 30), tl.load(c_ptr + 31), tl.load(c_ptr + 32),
        )
        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp4x, jp4y, jp4z, ja4x, ja4y, ja4z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q4,
            tl.load(c_ptr + 15), tl.load(c_ptr + 16), tl.load(c_ptr + 17),
            tl.load(c_ptr + 33), tl.load(c_ptr + 34), tl.load(c_ptr + 35),
        )
        (r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz,
         jp5x, jp5y, jp5z, ja5x, ja5y, ja5z) = _joint_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q5,
            tl.load(c_ptr + 18), tl.load(c_ptr + 19), tl.load(c_ptr + 20),
            tl.load(c_ptr + 36), tl.load(c_ptr + 37), tl.load(c_ptr + 38),
        )

        tx = tl.load(c_ptr + 39)
        ty = tl.load(c_ptr + 40)
        tz = tl.load(c_ptr + 41)
        px = px + r00 * tx + r01 * ty + r02 * tz
        py = py + r10 * tx + r11 * ty + r12 * tz
        pz = pz + r20 * tx + r21 * ty + r22 * tz

        d0x, d0y, d0z = px - jp0x, py - jp0y, pz - jp0z
        j00, j10, j20 = ja0y * d0z - ja0z * d0y, ja0z * d0x - ja0x * d0z, ja0x * d0y - ja0y * d0x
        d1x, d1y, d1z = px - jp1x, py - jp1y, pz - jp1z
        j01, j11, j21 = ja1y * d1z - ja1z * d1y, ja1z * d1x - ja1x * d1z, ja1x * d1y - ja1y * d1x
        d2x, d2y, d2z = px - jp2x, py - jp2y, pz - jp2z
        j02, j12, j22 = ja2y * d2z - ja2z * d2y, ja2z * d2x - ja2x * d2z, ja2x * d2y - ja2y * d2x
        d3x, d3y, d3z = px - jp3x, py - jp3y, pz - jp3z
        j03, j13, j23 = ja3y * d3z - ja3z * d3y, ja3z * d3x - ja3x * d3z, ja3x * d3y - ja3y * d3x
        d4x, d4y, d4z = px - jp4x, py - jp4y, pz - jp4z
        j04, j14, j24 = ja4y * d4z - ja4z * d4y, ja4z * d4x - ja4x * d4z, ja4x * d4y - ja4y * d4x
        d5x, d5y, d5z = px - jp5x, py - jp5y, pz - jp5z
        j05, j15, j25 = ja5y * d5z - ja5z * d5y, ja5z * d5x - ja5x * d5z, ja5x * d5y - ja5y * d5x

        sin_p = tl.minimum(tl.maximum(-r20, -0.999), 0.999)
        pitch = libdevice.asin(sin_p)
        inv_cp = 1.0 / tl.maximum(tl.sqrt(tl.maximum(1.0 - sin_p * sin_p, 1e-6)), 0.1)
        j30 = -(ja0x * r10 - ja0y * r00) * inv_cp
        j31 = -(ja1x * r10 - ja1y * r00) * inv_cp
        j32 = -(ja2x * r10 - ja2y * r00) * inv_cp
        j33 = -(ja3x * r10 - ja3y * r00) * inv_cp
        j34 = -(ja4x * r10 - ja4y * r00) * inv_cp
        j35 = -(ja5x * r10 - ja5y * r00) * inv_cp

        return (
            px, py, pz, pitch,
            j00, j01, j02, j03, j04, j05,
            j10, j11, j12, j13, j14, j15,
            j20, j21, j22, j23, j24, j25,
            j30, j31, j32, j33, j34, j35,
        )

    @triton.jit
    def _solve_spd_4x4(g00, g01, g02, g03, g11, g12, g13, g22, g23, g33, r0, r1, r2, r3):
        l00 = tl.sqrt(tl.maximum(g00, 1e-12))
        l10 = g01 / l00
        l20 = g02 / l00
        l30 = g03 / l00

        l11 = tl.sqrt(tl.maximum(g11 - l10 * l10, 1e-12))
        l21 = (g12 - l20 * l10) / l11
        l31 = (g13 - l30 * l10) / l11

        l22 = tl.sqrt(tl.maximum(g22 - l20 * l20 - l21 * l21, 1e-12))
        l32 = (g23 - l30 * l20 - l31 * l21) / l22

        l33 = tl.sqrt(tl.maximum(g33 - l30 * l30 - l31 * l31 - l32 * l32, 1e-12))

        y0 = r0 / l00
        y1 = (r1 - l10 * y0) / l11
        y2 = (r2 - l20 * y0 - l21 * y1) / l22
        y3 = (r3 - l30 * y0 - l31 * y1 - l32 * y2) / l33

        s3 = y3 / l33
        s2 = (y2 - l32 * s3) / l22
        s1 = (y1 - l21 * s2 - l31 * s3) / l11
        s0 = (y0 - l10 * s1 - l20 * s2 - l30 * s3) / l00
        return s0, s1, s2, s3

    @triton.jit
    def _right_arm_level_dgn_kernel(
        q_in_ptr, q_out_ptr, z_cap_ptr, p_cap_ptr, w_ramp_ptr, c_ptr,
        n_total, n_free,
        gain, damping, max_dq, inset, pitch_weight,
        N_INNER: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_total
        k_idx = offs % n_free
        base_q = offs * 6

        q0_orig = tl.load(q_in_ptr + base_q + 0, mask=mask, other=0.0)
        q1_orig = tl.load(q_in_ptr + base_q + 1, mask=mask, other=0.0)
        q2_orig = tl.load(q_in_ptr + base_q + 2, mask=mask, other=0.0)
        q3_orig = tl.load(q_in_ptr + base_q + 3, mask=mask, other=0.0)
        q4_orig = tl.load(q_in_ptr + base_q + 4, mask=mask, other=0.0)
        q5_orig = tl.load(q_in_ptr + base_q + 5, mask=mask, other=0.0)

        z_cap = tl.load(z_cap_ptr + k_idx, mask=mask, other=1e6)
        p_cap = tl.load(p_cap_ptr + k_idx, mask=mask, other=1e6)
        w = tl.load(w_ramp_ptr + k_idx, mask=mask, other=0.0) * gain

        (px0, py0, pz0, pitch0,
         _j00, _j01, _j02, _j03, _j04, _j05,
         _j10, _j11, _j12, _j13, _j14, _j15,
         _j20, _j21, _j22, _j23, _j24, _j25,
         _j30, _j31, _j32, _j33, _j34, _j35) = _fk_pitch_and_jac_6dof(
            q0_orig, q1_orig, q2_orig, q3_orig, q4_orig, q5_orig, c_ptr
        )

        active = tl.where((pz0 > z_cap) | (pitch0 > p_cap), 1.0, 0.0)
        tx = px0
        ty = py0
        tz = tl.minimum(pz0, z_cap)
        tp = tl.minimum(pitch0, p_cap)

        q0, q1, q2, q3, q4, q5 = q0_orig, q1_orig, q2_orig, q3_orig, q4_orig, q5_orig

        for _ in tl.static_range(N_INNER):
            (px, py, pz, pitch,
             j00, j01, j02, j03, j04, j05,
             j10, j11, j12, j13, j14, j15,
             j20, j21, j22, j23, j24, j25,
             j30, j31, j32, j33, j34, j35) = _fk_pitch_and_jac_6dof(q0, q1, q2, q3, q4, q5, c_ptr)

            j30 = j30 * pitch_weight
            j31 = j31 * pitch_weight
            j32 = j32 * pitch_weight
            j33 = j33 * pitch_weight
            j34 = j34 * pitch_weight
            j35 = j35 * pitch_weight

            ex = tx - px
            ey = ty - py
            ez = tz - pz
            ep = (tp - pitch) * pitch_weight

            g00 = j00*j00 + j01*j01 + j02*j02 + j03*j03 + j04*j04 + j05*j05 + damping
            g01 = j00*j10 + j01*j11 + j02*j12 + j03*j13 + j04*j14 + j05*j15
            g02 = j00*j20 + j01*j21 + j02*j22 + j03*j23 + j04*j24 + j05*j25
            g03 = j00*j30 + j01*j31 + j02*j32 + j03*j33 + j04*j34 + j05*j35
            g11 = j10*j10 + j11*j11 + j12*j12 + j13*j13 + j14*j14 + j15*j15 + damping
            g12 = j10*j20 + j11*j21 + j12*j22 + j13*j23 + j14*j24 + j15*j25
            g13 = j10*j30 + j11*j31 + j12*j32 + j13*j33 + j14*j34 + j15*j35
            g22 = j20*j20 + j21*j21 + j22*j22 + j23*j23 + j24*j24 + j25*j25 + damping
            g23 = j20*j30 + j21*j31 + j22*j32 + j23*j33 + j24*j34 + j25*j35
            g33 = j30*j30 + j31*j31 + j32*j32 + j33*j33 + j34*j34 + j35*j35 + damping

            s0, s1, s2, s3 = _solve_spd_4x4(g00, g01, g02, g03, g11, g12, g13, g22, g23, g33, ex, ey, ez, ep)

            dq0 = (j00 * s0 + j10 * s1 + j20 * s2 + j30 * s3) * active
            dq1 = (j01 * s0 + j11 * s1 + j21 * s2 + j31 * s3) * active
            dq2 = (j02 * s0 + j12 * s1 + j22 * s2 + j32 * s3) * active
            dq3 = (j03 * s0 + j13 * s1 + j23 * s2 + j33 * s3) * active
            dq4 = (j04 * s0 + j14 * s1 + j24 * s2 + j34 * s3) * active
            dq5 = (j05 * s0 + j15 * s1 + j25 * s2 + j35 * s3) * active

            q0, q1, q2, q3, q4, q5 = _clamp_dq_and_update(
                q0, q1, q2, q3, q4, q5, dq0, dq1, dq2, dq3, dq4, dq5, c_ptr, inset, max_dq
            )

        o0 = tl.minimum(tl.maximum(q0_orig + w * (q0 - q0_orig), tl.load(c_ptr + 42) + inset), tl.load(c_ptr + 48) - inset)
        o1 = tl.minimum(tl.maximum(q1_orig + w * (q1 - q1_orig), tl.load(c_ptr + 43) + inset), tl.load(c_ptr + 49) - inset)
        o2 = tl.minimum(tl.maximum(q2_orig + w * (q2 - q2_orig), tl.load(c_ptr + 44) + inset), tl.load(c_ptr + 50) - inset)
        o3 = tl.minimum(tl.maximum(q3_orig + w * (q3 - q3_orig), tl.load(c_ptr + 45) + inset), tl.load(c_ptr + 51) - inset)
        o4 = tl.minimum(tl.maximum(q4_orig + w * (q4 - q4_orig), tl.load(c_ptr + 46) + inset), tl.load(c_ptr + 52) - inset)
        o5 = tl.minimum(tl.maximum(q5_orig + w * (q5 - q5_orig), tl.load(c_ptr + 47) + inset), tl.load(c_ptr + 53) - inset)

        tl.store(q_out_ptr + base_q + 0, o0, mask=mask)
        tl.store(q_out_ptr + base_q + 1, o1, mask=mask)
        tl.store(q_out_ptr + base_q + 2, o2, mask=mask)
        tl.store(q_out_ptr + base_q + 3, o3, mask=mask)
        tl.store(q_out_ptr + base_q + 4, o4, mask=mask)
        tl.store(q_out_ptr + base_q + 5, o5, mask=mask)


class TritonBimanualDGN:
    """Register-resident Triton DGN engine for X1 URDF (1 kernel launch per flow step)."""

    def __init__(
        self,
        kin: X1BimanualKinematics,
        device: torch.device,
        *,
        tcp_offset: np.ndarray = DEFAULT_TCP_OFFSET,
    ):
        dev = torch.device(device)
        if dev.type == 'cuda' and dev.index is None:
            dev = torch.device(f'cuda:{torch.cuda.current_device()}')
        self.device = dev
        self.supported = False
        self._consts: dict[str, torch.Tensor] = {}

        if not (TRITON_AVAILABLE and self.device.type == 'cuda'):
            return

        eye3 = np.eye(3, dtype=np.float64)
        for side in ('left', 'right'):
            ch = kin.chains[side]
            if not np.allclose(ch.base_in_lift[:3, :3], eye3, atol=1e-6):
                return
            for orig in ch.origins:
                if not np.allclose(orig[:3, :3], eye3, atol=1e-6):
                    return
            buf = np.concatenate([
                ch.base_in_lift[:3, 3],                    # [0..2]
                np.concatenate([o[:3, 3] for o in ch.origins]),  # [3..20]
                np.concatenate(ch.axes),                   # [21..38]
                np.asarray(tcp_offset, dtype=np.float64),  # [39..41]
                ch.limits[:, 0],                           # [42..47]
                ch.limits[:, 1],                           # [48..53]
            ]).astype(np.float32)
            self._consts[side] = torch.tensor(buf, dtype=torch.float32, device=self.device)
        self.supported = True

    def project_single_arm(
        self,
        side: str,
        q_orig: torch.Tensor,
        p_ref: torch.Tensor,
        w_ramp: torch.Tensor,
        *,
        gain_alpha: float,
        damping: float,
        max_dq: float,
        inset: float,
        n_inner: int = 4,
    ) -> torch.Tensor:
        """Project `[B, n_free, 6]` in ONE Triton kernel launch."""
        bsz, n_free, _ = q_orig.shape
        q_in = q_orig.contiguous().view(-1, 6)
        q_out = torch.empty_like(q_in)
        p_flat = p_ref.contiguous().view(n_free, 3)
        w_flat = w_ramp.contiguous().view(n_free)
        n_total = bsz * n_free
        block = 64 if n_total <= 64 else 128
        grid = (triton.cdiv(n_total, block),)
        _single_arm_dgn_kernel[grid](
            q_in, q_out, p_flat, w_flat, self._consts[side],
            n_total, n_free,
            float(gain_alpha), float(damping), float(max_dq), float(inset),
            N_INNER=int(n_inner),
            BLOCK_SIZE=block,
        )
        return q_out.view(bsz, n_free, 6)

    def project_bimanual_pour(
        self,
        ql_orig: torch.Tensor,
        qr_orig: torch.Tensor,
        rel_ref: torch.Tensor,
        w_ramp: torch.Tensor,
        *,
        gain: float,
        left_mobility: float,
        right_mobility: float,
        damping: float,
        max_dq: float,
        inset: float,
        n_inner: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project `[B, n_free, 6]` left + right pairs in ONE Triton kernel launch."""
        bsz, n_free, _ = ql_orig.shape
        ql_in = ql_orig.contiguous().view(-1, 6)
        qr_in = qr_orig.contiguous().view(-1, 6)
        ql_out = torch.empty_like(ql_in)
        qr_out = torch.empty_like(qr_in)
        rel_flat = rel_ref.contiguous().view(n_free, 3)
        w_flat = w_ramp.contiguous().view(n_free)
        n_total = bsz * n_free
        block = 64 if n_total <= 64 else 128
        grid = (triton.cdiv(n_total, block),)
        _bimanual_pour_dgn_kernel[grid](
            ql_in, qr_in, ql_out, qr_out, rel_flat, w_flat, self._consts['left'], self._consts['right'],
            n_total, n_free,
            float(gain), float(left_mobility), float(right_mobility),
            float(damping), float(max_dq), float(inset),
            N_INNER=int(n_inner),
            BLOCK_SIZE=block,
        )
        return ql_out.view(bsz, n_free, 6), qr_out.view(bsz, n_free, 6)

    def project_right_level(
        self,
        qr_orig: torch.Tensor,
        z_cap: torch.Tensor | None,
        pitch_cap: torch.Tensor | None,
        w_ramp: torch.Tensor,
        *,
        gain: float,
        damping: float = 5.0e-3,
        max_dq: float = 0.25,
        inset: float = 0.055,
        pitch_weight: float = 0.70,
        n_inner: int = 6,
    ) -> torch.Tensor:
        """One-sided right-arm height + wrist-camera pitch leveling in ONE Triton kernel launch."""
        bsz, n_free, _ = qr_orig.shape
        q_in = qr_orig.contiguous().view(-1, 6)
        q_out = torch.empty_like(q_in)
        zc = (
            z_cap.contiguous().view(n_free)
            if z_cap is not None
            else torch.full((n_free,), 1e6, dtype=torch.float32, device=self.device)
        )
        pc = (
            pitch_cap.contiguous().view(n_free)
            if pitch_cap is not None
            else torch.full((n_free,), 1e6, dtype=torch.float32, device=self.device)
        )
        w_flat = w_ramp.contiguous().view(n_free)
        n_total = bsz * n_free
        block = 64 if n_total <= 64 else 128
        grid = (triton.cdiv(n_total, block),)
        _right_arm_level_dgn_kernel[grid](
            q_in, q_out, zc, pc, w_flat, self._consts['right'],
            n_total, n_free,
            float(gain), float(damping), float(max_dq), float(inset), float(pitch_weight),
            N_INNER=int(n_inner),
            BLOCK_SIZE=block,
        )
        return q_out.view(bsz, n_free, 6)
