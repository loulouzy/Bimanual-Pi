"""Unified lift_link-frame dual-arm analytical kinematics, Jacobians, and Damped Gauss-Newton steps.

Parses `ex001_robot.urdf` directly so left arm, right arm, gripper TCPs, and the head RGB-D optical
frame all live in one exact shared metric coordinate frame (`lift_link`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_URDF = Path(__file__).resolve().parents[1] / 'piper_x1_teleop/models/ex001_robot.urdf'
# Approximate gripper pad midpoint along +X of `*_arm_link6` (fingers mount at x=0.080m and extend ~0.055m).
DEFAULT_TCP_OFFSET = np.array([0.135, 0.0, 0.0], dtype=np.float64)


def _origin_matrix(origin_elem) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    if origin_elem is None:
        return mat
    xyz = np.fromstring(origin_elem.get('xyz', '0 0 0'), sep=' ', dtype=np.float64)
    rpy = np.fromstring(origin_elem.get('rpy', '0 0 0'), sep=' ', dtype=np.float64)
    mat[:3, 3] = xyz
    mat[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    return mat


def _rotvec_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Fast Rodrigues formula for a unit rotation axis and scalar angle (rad)."""
    c = np.cos(angle)
    s = np.sin(angle)
    omc = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array([
        [c + x * x * omc, x * y * omc - z * s, x * z * omc + y * s],
        [y * x * omc + z * s, c + y * y * omc, y * z * omc - x * s],
        [z * x * omc - y * s, z * y * omc + x * s, c + z * z * omc],
    ], dtype=np.float64)


def _rotvec_matrix_batch(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues formula for a fixed unit axis and [N] angles -> [N, 3, 3]."""
    c = np.cos(angles)
    s = np.sin(angles)
    omc = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    out = np.empty((len(angles), 3, 3), dtype=np.float64)
    out[:, 0, 0] = c + x * x * omc
    out[:, 0, 1] = x * y * omc - z * s
    out[:, 0, 2] = x * z * omc + y * s
    out[:, 1, 0] = y * x * omc + z * s
    out[:, 1, 1] = c + y * y * omc
    out[:, 1, 2] = y * z * omc - x * s
    out[:, 2, 0] = z * x * omc - y * s
    out[:, 2, 1] = z * y * omc + x * s
    out[:, 2, 2] = c + z * z * omc
    return out


def _rot_error_world(r_des: np.ndarray, r_cur: np.ndarray) -> np.ndarray:
    """Orientation error rotation vector in world (lift_link) frame: r_des = exp([e]_x) r_cur."""
    return Rotation.from_matrix(r_des @ r_cur.T).as_rotvec()


@dataclass(frozen=True)
class ArmChain:
    side: str
    base_in_lift: np.ndarray     # 4x4 transform lift_link -> {side}_arm_base_link
    origins: tuple[np.ndarray, ...]  # 6 x (4x4) joint origin transforms
    axes: tuple[np.ndarray, ...]     # 6 x (3,) unit joint axes
    limits: np.ndarray               # (6, 2) [lower, upper] intersected with ros2_control limits


class X1BimanualKinematics:
    """Exact unified `lift_link`-frame dual-arm & head-camera kinematics for Quanta X1."""

    def __init__(self, urdf_path: Path | str = DEFAULT_URDF):
        self.urdf_path = Path(urdf_path)
        root = ET.parse(self.urdf_path).getroot()
        joints = {j.get('name'): j for j in root.findall('joint')}

        self.chains: dict[str, ArmChain] = {}
        for side in ('left', 'right'):
            base_in_lift = (
                _origin_matrix(joints[f'{side}_arm_frame_joint'].find('origin'))
                @ _origin_matrix(joints[f'{side}_arm_connector'].find('origin'))
            )
            origins = []
            axes = []
            limits = []
            for i in range(1, 7):
                j = joints[f'{side}_arm_joint{i}']
                origins.append(_origin_matrix(j.find('origin')))
                ax = np.fromstring(j.find('axis').get('xyz'), sep=' ', dtype=np.float64)
                ax = ax / np.linalg.norm(ax)
                axes.append(ax)
                lim = j.find('limit')
                limits.append([float(lim.get('lower')), float(lim.get('upper'))])
            lim_arr = np.asarray(limits, dtype=np.float64)
            # Intersect with ros2_control hardware limits (same convention as x1_inference/core.py)
            for ctrl in root.findall('ros2_control'):
                for cj in ctrl.findall('joint'):
                    name = cj.get('name', '')
                    if name.startswith(f'{side}_arm_joint') and name[-1].isdigit():
                        idx = int(name[-1]) - 1
                        params = {p.get('name'): p.text for p in cj.findall('param')}
                        if 'lower_limit' in params:
                            lim_arr[idx, 0] = max(lim_arr[idx, 0], float(params['lower_limit']))
                        if 'upper_limit' in params:
                            lim_arr[idx, 1] = min(lim_arr[idx, 1], float(params['upper_limit']))
            self.chains[side] = ArmChain(
                side=side,
                base_in_lift=base_in_lift,
                origins=tuple(origins),
                axes=tuple(axes),
                limits=lim_arr,
            )

        # Head camera chain from lift_link
        self._t_lift_head_yaw = _origin_matrix(joints['head_yaw_joint'].find('origin'))
        self._ax_head_yaw = np.fromstring(joints['head_yaw_joint'].find('axis').get('xyz'), sep=' ', dtype=np.float64)
        self._t_head_yaw_pitch = _origin_matrix(joints['head_pitch_joint'].find('origin'))
        self._ax_head_pitch = np.fromstring(joints['head_pitch_joint'].find('axis').get('xyz'), sep=' ', dtype=np.float64)
        self._t_head_pitch_cam_base = (
            _origin_matrix(joints['head_camera_connector'].find('origin'))
            @ _origin_matrix(joints['head_front_camera_connector'].find('origin'))
            @ _origin_matrix(joints['camera_head_front_joint'].find('origin'))
        )
        self._t_cam_base_color_opt = (
            _origin_matrix(joints['camera_head_front_RGB_IR_ROS_frame_joint'].find('origin'))
            @ _origin_matrix(joints['camera_head_front_color_optical_frame_joint'].find('origin'))
        )
        self._t_cam_base_depth_opt = (
            _origin_matrix(joints['camera_head_front_depth_frame_joint'].find('origin'))
            @ _origin_matrix(joints['camera_head_front_depth_optical_frame_joint'].find('origin'))
        )

    def limits(self, side: str, inset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        lim = self.chains[side].limits
        return lim[:, 0] + float(inset), lim[:, 1] - float(inset)

    def head_camera_pose_in_lift(
        self,
        *,
        head_yaw: float = 0.0,
        head_pitch: float = 0.0,
        optical: str = 'color',
    ) -> np.ndarray:
        """Return 4x4 transform T_{lift <- cam_optical}."""
        r_yaw = np.eye(4, dtype=np.float64)
        r_yaw[:3, :3] = _rotvec_matrix(self._ax_head_yaw, head_yaw)
        r_pitch = np.eye(4, dtype=np.float64)
        r_pitch[:3, :3] = _rotvec_matrix(self._ax_head_pitch, head_pitch)
        t_opt = self._t_cam_base_color_opt if optical == 'color' else self._t_cam_base_depth_opt
        return self._t_lift_head_yaw @ r_yaw @ self._t_head_yaw_pitch @ r_pitch @ self._t_head_pitch_cam_base @ t_opt

    def fk_and_jacobian(
        self,
        side: str,
        q: np.ndarray,
        *,
        tcp_offset: np.ndarray | None = DEFAULT_TCP_OFFSET,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact 4x4 TCP pose T_{lift <- tcp} and 6x6 world-frame geometric Jacobian [J_v; J_w]."""
        chain = self.chains[side]
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (6,):
            raise ValueError(f'Expected 6 joint angles for {side}, got {q.shape}')

        t = chain.base_in_lift.copy()
        j_pos = np.empty((6, 3), dtype=np.float64)
        j_ax = np.empty((6, 3), dtype=np.float64)
        for i, (orig, ax, ang) in enumerate(zip(chain.origins, chain.axes, q)):
            t = t @ orig
            j_pos[i] = t[:3, 3]
            j_ax[i] = t[:3, :3] @ ax
            rot = _rotvec_matrix(ax, float(ang))
            t[:3, :3] = t[:3, :3] @ rot

        if tcp_offset is not None:
            off = np.asarray(tcp_offset, dtype=np.float64)
            t[:3, 3] = t[:3, 3] + t[:3, :3] @ off

        p_tcp = t[:3, 3]
        jac = np.empty((6, 6), dtype=np.float64)
        jac[:3, :] = np.cross(j_ax, p_tcp[None, :] - j_pos).T
        jac[3:, :] = j_ax.T
        return t, jac

    def fk_and_jacobian_batch(
        self,
        side: str,
        q_batch: np.ndarray,
        *,
        tcp_offset: np.ndarray | None = DEFAULT_TCP_OFFSET,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized FK + 6x6 world-frame Jacobian for [N, 6] joint angles (~0.1 ms for N=50).

        Returns `(p_tcp [N, 3], r_tcp [N, 3, 3], jac [N, 6, 6])`.
        """
        chain = self.chains[side]
        q_batch = np.asarray(q_batch, dtype=np.float64)
        n = len(q_batch)

        r = np.broadcast_to(chain.base_in_lift[:3, :3], (n, 3, 3)).copy()
        p = np.broadcast_to(chain.base_in_lift[:3, 3], (n, 3)).copy()

        j_pos = np.empty((n, 6, 3), dtype=np.float64)
        j_ax = np.empty((n, 6, 3), dtype=np.float64)
        for i, (orig, ax) in enumerate(zip(chain.origins, chain.axes)):
            p = p + np.einsum('nij,j->ni', r, orig[:3, 3])
            r = r @ orig[:3, :3]
            j_pos[:, i, :] = p
            j_ax[:, i, :] = np.einsum('nij,j->ni', r, ax)
            rot = _rotvec_matrix_batch(ax, q_batch[:, i])
            r = np.einsum('nij,njk->nik', r, rot)

        if tcp_offset is not None:
            off = np.asarray(tcp_offset, dtype=np.float64)
            p = p + np.einsum('nij,j->ni', r, off)

        # jac[:, :3, i] = j_ax[:, i] x (p - j_pos[:, i])
        dp = p[:, None, :] - j_pos  # [N, 6, 3]
        jv = np.cross(j_ax, dp)     # [N, 6, 3]
        jac = np.empty((n, 6, 6), dtype=np.float64)
        jac[:, :3, :] = np.swapaxes(jv, 1, 2)
        jac[:, 3:, :] = np.swapaxes(j_ax, 1, 2)
        return p, r, jac

    def fk_batch(
        self,
        side: str,
        q_batch: np.ndarray,
        *,
        tcp_offset: np.ndarray | None = DEFAULT_TCP_OFFSET,
    ) -> np.ndarray:
        """Return [N, 4, 4] TCP poses in lift_link for a batch of joint states [N, 6]."""
        p, r, _ = self.fk_and_jacobian_batch(side, q_batch, tcp_offset=tcp_offset)
        out = np.zeros((len(p), 4, 4), dtype=np.float64)
        out[:, :3, :3] = r
        out[:, :3, 3] = p
        out[:, 3, 3] = 1.0
        return out

    def single_arm_dgn_batch(
        self,
        side: str,
        q_batch: np.ndarray,
        p_des_batch: np.ndarray,
        *,
        tcp_offset: np.ndarray | None = DEFAULT_TCP_OFFSET,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        joint_inset: float = 0.055,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized 3D position DGN step for [N, 6] joints -> `(dq [N, 6], err_m [N])`."""
        q_batch = np.asarray(q_batch, dtype=np.float64)
        p_cur, _, jac = self.fk_and_jacobian_batch(side, q_batch, tcp_offset=tcp_offset)
        ep = np.asarray(p_des_batch, dtype=np.float64) - p_cur  # [N, 3]
        errs = np.linalg.norm(ep, axis=-1)

        jv = jac[:, :3, :]  # [N, 3, 6]
        gram = np.einsum('nij,nkj->nik', jv, jv) + float(damping) * np.eye(3, dtype=np.float64)[None, :, :]
        sol = np.linalg.solve(gram, ep[:, :, None])[:, :, 0]  # [N, 3]
        dq = np.einsum('nji,nj->ni', jv, sol)  # [N, 6]

        if max_dq > 0.0:
            mx = np.max(np.abs(dq), axis=-1, keepdims=True)
            scale = np.minimum(1.0, float(max_dq) / np.maximum(mx, 1e-12))
            dq = dq * scale

        lo, hi = self.limits(side, inset=joint_inset)
        q_new = np.clip(q_batch + dq, lo[None, :], hi[None, :])
        return q_new - q_batch, errs

    def bimanual_relative_dgn_batch(
        self,
        q_left_batch: np.ndarray,
        q_right_batch: np.ndarray,
        rel_des_batch: np.ndarray,
        *,
        left_tcp: np.ndarray | None = DEFAULT_TCP_OFFSET,
        right_tcp: np.ndarray | None = DEFAULT_TCP_OFFSET,
        left_mobility: float = 1.0,
        right_mobility: float = 0.05,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        joint_inset: float = 0.055,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized coupled 12-DoF bimanual relative DGN step for [N, 6] pairs."""
        ql = np.asarray(q_left_batch, dtype=np.float64)
        qr = np.asarray(q_right_batch, dtype=np.float64)
        pl, _, jl = self.fk_and_jacobian_batch('left', ql, tcp_offset=left_tcp)
        pr, _, jr = self.fk_and_jacobian_batch('right', qr, tcp_offset=right_tcp)

        ep = (pr + np.asarray(rel_des_batch, dtype=np.float64)) - pl  # [N, 3]
        errs = np.linalg.norm(ep, axis=-1)

        jlv = jl[:, :3, :]  # [N, 3, 6]
        jrv = jr[:, :3, :]  # [N, 3, 6]
        wl = float(left_mobility)
        wr = float(right_mobility)
        gram = (
            wl * np.einsum('nij,nkj->nik', jlv, jlv)
            + wr * np.einsum('nij,nkj->nik', jrv, jrv)
            + float(damping) * np.eye(3, dtype=np.float64)[None, :, :]
        )
        sol = np.linalg.solve(gram, ep[:, :, None])[:, :, 0]  # [N, 3]
        dq_l = wl * np.einsum('nji,nj->ni', jlv, sol)
        dq_r = -wr * np.einsum('nji,nj->ni', jrv, sol)

        if max_dq > 0.0:
            for arr in (dq_l, dq_r):
                mx = np.max(np.abs(arr), axis=-1, keepdims=True)
                arr *= np.minimum(1.0, float(max_dq) / np.maximum(mx, 1e-12))

        lo_l, hi_l = self.limits('left', inset=joint_inset)
        lo_r, hi_r = self.limits('right', inset=joint_inset)
        dq_l = np.clip(ql + dq_l, lo_l[None, :], hi_l[None, :]) - ql
        dq_r = np.clip(qr + dq_r, lo_r[None, :], hi_r[None, :]) - qr
        return dq_l, dq_r, errs

    def right_arm_level_dgn_batch(
        self,
        q_right_batch: np.ndarray,
        *,
        z_cap: np.ndarray | None = None,
        pitch_cap: np.ndarray | None = None,
        tcp_offset: np.ndarray | None = DEFAULT_TCP_OFFSET,
        n_inner: int = 6,
        damping: float = 5.0e-3,
        max_dq: float = 0.25,
        joint_inset: float = 0.055,
        pitch_weight: float = 0.70,
    ) -> np.ndarray:
        """One-sided right-arm height ceiling + wrist-camera pitch leveling DGN for `[N, 6]`."""
        qr_orig = np.asarray(q_right_batch, dtype=np.float64)
        p_orig, r_orig, _ = self.fk_and_jacobian_batch('right', qr_orig, tcp_offset=tcp_offset)
        pitch_orig = np.arcsin(np.clip(-r_orig[:, 2, 0], -0.999, 0.999))

        n = len(qr_orig)
        if z_cap is not None:
            zc = np.broadcast_to(np.asarray(z_cap, dtype=np.float64), (n,))
            p_des_z = np.minimum(p_orig[:, 2], zc)
            need_z = p_orig[:, 2] > zc
        else:
            p_des_z = p_orig[:, 2]
            need_z = np.zeros(n, dtype=bool)

        if pitch_cap is not None:
            pc = np.broadcast_to(np.asarray(pitch_cap, dtype=np.float64), (n,))
            pitch_des = np.minimum(pitch_orig, pc)
            need_p = pitch_orig > pc
        else:
            pitch_des = pitch_orig
            need_p = np.zeros(n, dtype=bool)

        active = (need_z | need_p).astype(np.float64)[:, None]
        if not np.any(active):
            return qr_orig.copy()

        p_des = np.column_stack([p_orig[:, 0], p_orig[:, 1], p_des_z])
        lo_r, hi_r = self.limits('right', inset=joint_inset)
        q = qr_orig.copy()
        wp = float(pitch_weight)
        eye4 = np.eye(4, dtype=np.float64)[None, :, :]
        for _ in range(max(1, int(n_inner))):
            p, r, j = self.fk_and_jacobian_batch('right', q, tcp_offset=tcp_offset)
            pitch = np.arcsin(np.clip(-r[:, 2, 0], -0.999, 0.999))
            c_p = np.maximum(np.cos(pitch), 0.1)
            j_pitch = -(j[:, 3, :] * r[:, 1, 0:1] - j[:, 4, :] * r[:, 0, 0:1]) / c_p[:, None]
            ep = p_des - p
            e_pitch = (pitch_des - pitch) * wp
            e4 = np.concatenate([ep, e_pitch[:, None]], axis=-1)
            j4 = np.concatenate([j[:, :3, :], (j_pitch * wp)[:, None, :]], axis=1)
            gram = np.einsum('nij,nkj->nik', j4, j4) + float(damping) * eye4
            sol = np.linalg.solve(gram, e4[:, :, None])[:, :, 0]
            dq = np.einsum('nji,nj->ni', j4, sol) * active
            if max_dq > 0.0:
                mx = np.max(np.abs(dq), axis=-1, keepdims=True)
                dq = dq * np.minimum(1.0, float(max_dq) / np.maximum(mx, 1e-12))
            q = np.clip(q + dq, lo_r[None, :], hi_r[None, :])
        return q

    def single_arm_dgn_step(
        self,
        side: str,
        q: np.ndarray,
        p_des: np.ndarray,
        *,
        r_des: np.ndarray | None = None,
        tcp_offset: np.ndarray | None = DEFAULT_TCP_OFFSET,
        pos_weight: float = 1.0,
        rot_weight: float = 0.0,
        damping: float = 1.5e-2,
        max_dq: float = 0.12,
        joint_inset: float = 0.055,
        joint_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """One Damped Gauss-Newton joint correction step toward target TCP position (and optional rotation)."""
        q = np.asarray(q, dtype=np.float64)
        t, jac = self.fk_and_jacobian(side, q, tcp_offset=tcp_offset)
        ep = np.asarray(p_des, dtype=np.float64) - t[:3, 3]
        pos_err = float(np.linalg.norm(ep))

        if r_des is not None and rot_weight > 0.0:
            er = _rot_error_world(np.asarray(r_des, dtype=np.float64), t[:3, :3])
            rot_err = float(np.linalg.norm(er))
            w = np.array([pos_weight] * 3 + [rot_weight] * 3, dtype=np.float64)
            e = np.concatenate([ep, er]) * w
            jw = jac * w[:, None]
        else:
            rot_err = 0.0
            e = ep * pos_weight
            jw = jac[:3, :] * pos_weight

        m_inv = np.ones(6, dtype=np.float64) if joint_weights is None else (1.0 / np.asarray(joint_weights, dtype=np.float64))
        jm = jw * m_inv[None, :]
        gram = jm @ jw.T + float(damping) * np.eye(len(e), dtype=np.float64)
        dq = jm.T @ np.linalg.solve(gram, e)

        norm = float(np.max(np.abs(dq)))
        if norm > max_dq > 0.0:
            dq = dq * (max_dq / norm)

        lo, hi = self.limits(side, inset=joint_inset)
        q_new = np.clip(q + dq, lo, hi)
        return q_new - q, pos_err, rot_err

    def bimanual_relative_dgn_step(
        self,
        q_left: np.ndarray,
        q_right: np.ndarray,
        rel_pos_des: np.ndarray,
        *,
        left_tcp: np.ndarray | None = DEFAULT_TCP_OFFSET,
        right_tcp: np.ndarray | None = DEFAULT_TCP_OFFSET,
        left_mobility: float = 1.0,
        right_mobility: float = 0.10,
        damping: float = 1.5e-2,
        max_dq: float = 0.12,
        joint_inset: float = 0.055,
        align_in_right_yaw: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """One coupled 12-DoF Damped Gauss-Newton step enforcing gravity-aligned relative pouring geometry."""
        q_left = np.asarray(q_left, dtype=np.float64)
        q_right = np.asarray(q_right, dtype=np.float64)
        t_l, j_l = self.fk_and_jacobian('left', q_left, tcp_offset=left_tcp)
        t_r, j_r = self.fk_and_jacobian('right', q_right, tcp_offset=right_tcp)

        rel_des = np.asarray(rel_pos_des, dtype=np.float64)
        if align_in_right_yaw:
            fwd = t_r[:2, 0]
            yaw = float(np.arctan2(fwd[1], fwd[0])) if np.linalg.norm(fwd) > 1e-6 else 0.0
            cy, sy = np.cos(yaw), np.sin(yaw)
            rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            rel_des = rz @ rel_des

        ep = (t_r[:3, 3] + rel_des) - t_l[:3, 3]
        err = float(np.linalg.norm(ep))

        j_rel = np.concatenate([j_l[:3, :], -j_r[:3, :]], axis=1)
        m_inv = np.concatenate([
            np.full(6, float(left_mobility), dtype=np.float64),
            np.full(6, float(right_mobility), dtype=np.float64),
        ])
        jm = j_rel * m_inv[None, :]
        gram = jm @ j_rel.T + float(damping) * np.eye(3, dtype=np.float64)
        dq_12 = jm.T @ np.linalg.solve(gram, ep)

        dq_l = dq_12[:6]
        dq_r = dq_12[6:]
        for arr in (dq_l, dq_r):
            mx = float(np.max(np.abs(arr)))
            if mx > max_dq > 0.0:
                arr *= (max_dq / mx)

        lo_l, hi_l = self.limits('left', inset=joint_inset)
        lo_r, hi_r = self.limits('right', inset=joint_inset)
        dq_l = np.clip(q_left + dq_l, lo_l, hi_l) - q_left
        dq_r = np.clip(q_right + dq_r, lo_r, hi_r) - q_right
        return dq_l, dq_r, err


def _solve_spd_3x3_torch(gram, rhs):
    """Exact analytic 3x3 SPD linear solve G x = rhs via symmetric cofactors (zero cuSOLVER/sync).

    Args:
        gram: [..., 3, 3] symmetric positive-definite matrix (J J^T + lam I)
        rhs:  [..., 3] right-hand side vector
    Returns:
        [..., 3] solution vector
    """
    a = gram[..., 0, 0]
    b = gram[..., 0, 1]
    c = gram[..., 0, 2]
    d = gram[..., 1, 1]
    e = gram[..., 1, 2]
    f = gram[..., 2, 2]

    c00 = d * f - e * e
    c01 = c * e - b * f
    c02 = b * e - c * d
    c11 = a * f - c * c
    c12 = b * c - a * e
    c22 = a * d - b * b

    det = a * c00 + b * c01 + c * c02
    inv_det = 1.0 / det.clamp_min(1e-12)

    r0 = rhs[..., 0]
    r1 = rhs[..., 1]
    r2 = rhs[..., 2]

    x0 = (c00 * r0 + c01 * r1 + c02 * r2) * inv_det
    x1 = (c01 * r0 + c11 * r1 + c12 * r2) * inv_det
    x2 = (c02 * r0 + c12 * r1 + c22 * r2) * inv_det
    import torch
    return torch.stack((x0, x1, x2), dim=-1)


class TorchBimanualKinematics:
    """Zero-sync, pure-GPU vectorized PyTorch FK, analytical Jacobian, and DGN solver.

    Operates over arbitrary leading batch dimensions `[..., 6]` (e.g., `[B, H_free, 6]`) with
    closed-form 3x3 SPD solves so all 10 flow-matching steering steps stay 100% resident on GPU.
    """

    def __init__(
        self,
        kin: X1BimanualKinematics,
        device,
        *,
        tcp_offset: np.ndarray = DEFAULT_TCP_OFFSET,
    ):
        import torch

        dev = torch.device(device)
        if dev.type == 'cuda' and dev.index is None:
            dev = torch.device(f'cuda:{torch.cuda.current_device()}')
        self.device = dev
        self.dtype = torch.float32
        self._tcp_offset = torch.tensor(tcp_offset, dtype=self.dtype, device=self.device)
        self._eye3 = torch.eye(3, dtype=self.dtype, device=self.device)
        self._eye4 = torch.eye(4, dtype=self.dtype, device=self.device)
        self._chains: dict[str, dict[str, torch.Tensor]] = {}

        for side in ('left', 'right'):
            ch = kin.chains[side]
            self._chains[side] = {
                'base_r': torch.tensor(ch.base_in_lift[:3, :3], dtype=self.dtype, device=self.device),
                'base_p': torch.tensor(ch.base_in_lift[:3, 3], dtype=self.dtype, device=self.device),
                'orig_r': torch.tensor(np.stack([o[:3, :3] for o in ch.origins]), dtype=self.dtype, device=self.device),
                'orig_p': torch.tensor(np.stack([o[:3, 3] for o in ch.origins]), dtype=self.dtype, device=self.device),
                'axes': torch.tensor(np.stack(ch.axes), dtype=self.dtype, device=self.device),
                'lo': torch.tensor(ch.limits[:, 0], dtype=self.dtype, device=self.device),
                'hi': torch.tensor(ch.limits[:, 1], dtype=self.dtype, device=self.device),
                # Precomputed scalar axis components per joint to avoid GPU->CPU .item() syncs
                'axes_py': tuple((float(ax[0]), float(ax[1]), float(ax[2])) for ax in ch.axes),
            }

    def limits(self, side: str, inset: float = 0.0):
        ch = self._chains[side]
        return ch['lo'] + float(inset), ch['hi'] - float(inset)

    def fk_pose_and_jacobian(self, side: str, q, *, tcp_offset=None):
        """Pure-GPU FK TCP position `[..., 3]`, rotation `[..., 3, 3]`, linear & angular Jacobians `[..., 3, 6]`."""
        import torch

        ch = self._chains[side]
        lead_shape = q.shape[:-1]
        q_flat = q.reshape(-1, 6).to(dtype=self.dtype)
        n = q_flat.shape[0]

        r = ch['base_r'].unsqueeze(0).expand(n, 3, 3)
        p = ch['base_p'].unsqueeze(0).expand(n, 3)

        orig_r = ch['orig_r']
        orig_p = ch['orig_p']
        axes = ch['axes']
        axes_py = ch['axes_py']

        j_pos_list = []
        j_ax_list = []

        for i in range(6):
            # Translate by joint origin in current frame
            p = p + torch.matmul(r, orig_p[i])
            r = torch.matmul(r, orig_r[i])
            j_pos_list.append(p)
            j_ax_list.append(torch.matmul(r, axes[i]))

            # Rodrigues rotation around constant joint axis i (zero host sync!)
            ang = q_flat[:, i]
            c = torch.cos(ang)
            s = torch.sin(ang)
            omc = 1.0 - c
            ax_x, ax_y, ax_z = axes_py[i]

            r00 = c + (ax_x * ax_x) * omc
            r01 = (ax_x * ax_y) * omc - ax_z * s
            r02 = (ax_x * ax_z) * omc + ax_y * s
            r10 = (ax_y * ax_x) * omc + ax_z * s
            r11 = c + (ax_y * ax_y) * omc
            r12 = (ax_y * ax_z) * omc - ax_x * s
            r20 = (ax_z * ax_x) * omc - ax_y * s
            r21 = (ax_z * ax_y) * omc + ax_x * s
            r22 = c + (ax_z * ax_z) * omc

            row0 = torch.stack((r00, r01, r02), dim=-1)
            row1 = torch.stack((r10, r11, r12), dim=-1)
            row2 = torch.stack((r20, r21, r22), dim=-1)
            rot = torch.stack((row0, row1, row2), dim=-2)  # [N, 3, 3]
            r = torch.bmm(r, rot)

        off = self._tcp_offset if tcp_offset is None else tcp_offset
        p = p + torch.matmul(r, off)

        j_pos = torch.stack(j_pos_list, dim=1)  # [N, 6, 3]
        j_ax = torch.stack(j_ax_list, dim=1)    # [N, 6, 3]
        dp = p.unsqueeze(1) - j_pos             # [N, 6, 3]
        jv = torch.linalg.cross(j_ax, dp, dim=-1).transpose(1, 2)  # [N, 3, 6]
        jw = j_ax.transpose(1, 2)                                   # [N, 3, 6]

        return (
            p.reshape(*lead_shape, 3),
            r.reshape(*lead_shape, 3, 3),
            jv.reshape(*lead_shape, 3, 6),
            jw.reshape(*lead_shape, 3, 6),
        )

    def fk_and_pos_jacobian(self, side: str, q, *, tcp_offset=None):
        """Pure-GPU FK TCP position `[..., 3]` and 3x6 linear Jacobian `[..., 3, 6]` for `q [..., 6]`."""
        p, _, jv, _ = self.fk_pose_and_jacobian(side, q, tcp_offset=tcp_offset)
        return p, jv

    def right_arm_level_dgn(
        self,
        qr_orig,
        *,
        z_cap=None,
        pitch_cap=None,
        n_inner: int = 6,
        damping: float = 5.0e-3,
        max_dq: float = 0.25,
        joint_inset: float = 0.055,
        pitch_weight: float = 0.70,
    ):
        """Pure-GPU one-sided right-arm height ceiling + wrist-camera pitch leveling DGN."""
        import torch

        if z_cap is None and pitch_cap is None:
            return qr_orig

        p_orig, r_orig, _, _ = self.fk_pose_and_jacobian('right', qr_orig)
        pitch_orig = torch.asin(torch.clamp(-r_orig[..., 2, 0], -0.999, 0.999))

        if z_cap is not None:
            p_des_z = torch.minimum(p_orig[..., 2], z_cap)
            need_z = p_orig[..., 2] > z_cap
        else:
            p_des_z = p_orig[..., 2]
            need_z = torch.zeros_like(pitch_orig, dtype=torch.bool)

        if pitch_cap is not None:
            pitch_des = torch.minimum(pitch_orig, pitch_cap)
            need_p = pitch_orig > pitch_cap
        else:
            pitch_des = pitch_orig
            need_p = torch.zeros_like(pitch_orig, dtype=torch.bool)

        active = (need_z | need_p).to(dtype=self.dtype).unsqueeze(-1)
        p_des = torch.stack((p_orig[..., 0], p_orig[..., 1], p_des_z), dim=-1)
        lo_r, hi_r = self.limits('right', inset=joint_inset)
        wp = float(pitch_weight)
        q = qr_orig.to(dtype=self.dtype)

        for _ in range(max(1, int(n_inner))):
            p, r, jv, jw = self.fk_pose_and_jacobian('right', q)
            pitch = torch.asin(torch.clamp(-r[..., 2, 0], -0.999, 0.999))
            c_p = torch.cos(pitch).clamp_min(0.1)
            j_pitch = -(jw[..., 0, :] * r[..., 1, 0:1] - jw[..., 1, :] * r[..., 0, 0:1]) / c_p.unsqueeze(-1)
            ep = p_des - p
            e_pitch = (pitch_des - pitch) * wp
            e4 = torch.cat((ep, e_pitch.unsqueeze(-1)), dim=-1)
            j4 = torch.cat((jv, (j_pitch * wp).unsqueeze(-2)), dim=-2)
            gram = torch.matmul(j4, j4.transpose(-1, -2)) + float(damping) * self._eye4
            sol = torch.linalg.solve(gram, e4.unsqueeze(-1))
            dq = torch.matmul(j4.transpose(-1, -2), sol).squeeze(-1) * active
            if max_dq > 0.0:
                mx = dq.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
                dq = dq * (float(max_dq) / mx).clamp_max(1.0)
            q = torch.clamp(q + dq, min=lo_r, max=hi_r)

        return q.to(dtype=qr_orig.dtype)

    def single_arm_dgn_step(
        self,
        side: str,
        q,
        p_des,
        *,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        joint_inset: float = 0.055,
    ):
        """Pure-GPU batched single-arm 3D DGN step over `[..., 6]` -> `(dq [..., 6], err_m [...])`."""
        import torch

        p_cur, jv = self.fk_and_pos_jacobian(side, q)
        ep = p_des - p_cur  # [..., 3]
        errs = torch.linalg.vector_norm(ep, dim=-1)

        gram = torch.matmul(jv, jv.transpose(-1, -2))  # [..., 3, 3]
        gram = gram + float(damping) * self._eye3
        sol = _solve_spd_3x3_torch(gram, ep)  # [..., 3]
        dq = torch.matmul(jv.transpose(-1, -2), sol.unsqueeze(-1)).squeeze(-1)  # [..., 6]

        if max_dq > 0.0:
            mx = dq.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
            scale = (float(max_dq) / mx).clamp_max(1.0)
            dq = dq * scale

        lo, hi = self.limits(side, inset=joint_inset)
        q_new = torch.clamp(q + dq, min=lo, max=hi)
        return q_new - q, errs

    def bimanual_relative_dgn_step(
        self,
        q_left,
        q_right,
        rel_des,
        *,
        left_mobility: float = 1.0,
        right_mobility: float = 0.05,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        joint_inset: float = 0.055,
    ):
        """Pure-GPU batched coupled 12-DoF bimanual relative DGN step over `[..., 6]` pairs."""
        import torch

        pl, jlv = self.fk_and_pos_jacobian('left', q_left)
        pr, jrv = self.fk_and_pos_jacobian('right', q_right)

        ep = (pr + rel_des) - pl  # [..., 3]
        errs = torch.linalg.vector_norm(ep, dim=-1)

        wl = float(left_mobility)
        wr = float(right_mobility)
        gram = (
            wl * torch.matmul(jlv, jlv.transpose(-1, -2))
            + wr * torch.matmul(jrv, jrv.transpose(-1, -2))
            + float(damping) * self._eye3
        )
        sol = _solve_spd_3x3_torch(gram, ep)  # [..., 3]
        dq_l = wl * torch.matmul(jlv.transpose(-1, -2), sol.unsqueeze(-1)).squeeze(-1)
        dq_r = -wr * torch.matmul(jrv.transpose(-1, -2), sol.unsqueeze(-1)).squeeze(-1)

        if max_dq > 0.0:
            mx_l = dq_l.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
            dq_l = dq_l * (float(max_dq) / mx_l).clamp_max(1.0)
            mx_r = dq_r.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
            dq_r = dq_r * (float(max_dq) / mx_r).clamp_max(1.0)

        lo_l, hi_l = self.limits('left', inset=joint_inset)
        lo_r, hi_r = self.limits('right', inset=joint_inset)
        dq_l = torch.clamp(q_left + dq_l, min=lo_l, max=hi_l) - q_left
        dq_r = torch.clamp(q_right + dq_r, min=lo_r, max=hi_r) - q_right
        return dq_l, dq_r, errs
