"""Live RTC-compatible BKFS runtime for OpenPI policy serving.

Bridges `x1_inference/rtc_policy.py` and `x1_probes/{kinematics_bimanual,triton_dgn,flow_steering}`
with:
  - Stage-conditioned routing (`grasp_soda_and_cup` right-arm pre-grasp/standoff/lift;
    `pour_soda_water` coupled 12-DoF bimanual relative alignment; zero interference on
    `place_soda_and_cup`).
  - Exact RTC compatibility across full 14-D RTC (`dims=None`), left-only grasp RTC (`dims=7`),
    soft-inpaint, hard-inpaint, and guided RTC.
  - Steering modes:
      * `off`              - disabled (stock/RTC path untouched)
      * `bkfs_t05`         - Mid-Late BKFS (t <= 0.5, recommended default)
      * `bkfs_full10`      - Full-Horizon BKFS (all 10 steps)
      * `posthoc_fullconv` - Unsteered/RTC flow + N=20 full-convergence post-hoc DGN (comparison baseline)
  - Workspace safety bounds & joint-limit inset enforcement for real-robot operation.
"""
from __future__ import annotations

from dataclasses import replace as _dc_replace
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .flow_steering import (
    DEFAULT_POUR_REL_OFFSET_M,
    QuantileNormBridge,
    SteeringTarget,
    steered_denoise_loop,
)
from .kinematics_bimanual import DEFAULT_TCP_OFFSET, X1BimanualKinematics, TorchBimanualKinematics
from .triton_dgn import TritonBimanualDGN

BKFS_MODES = ('off', 'bkfs_t05', 'bkfs_full10', 'posthoc_fullconv')
BKFS_ACTIVE_MODES = ('bkfs_t05', 'bkfs_full10', 'posthoc_fullconv')

# Nominal right-hand plastic cup grasp center in lift_link (meters), calibrated from 40 pouring soda water demos.
DEFAULT_NOMINAL_CUP_XYZ_M = (0.733, -0.243, 0.194)

# Real-robot bimanual pouring relative offset `p_left_tcp - p_right_tcp` (meters), calibrated from 40 demos.
REAL_POUR_REL_OFFSET_M = (0.021, 0.076, 0.135)

# One-sided right-arm pouring leveling ceilings (meters / radians): prevents unusually high cup lifts
# and downward wrist-camera tilts from cropping the soda water bottle out of `image_right`.
REAL_POUR_RIGHT_MAX_Z_POUR_M = 0.288
REAL_POUR_RIGHT_MAX_PITCH_POUR_RAD = -0.095  # -5.4 deg ceiling during pouring

# Bimanual relative-alignment corridor (lift_link metric, at the executed row rate):
# 0.12 m/s cruise, 0.6 m/s^2 acceleration profile.
REAL_POUR_CORRIDOR_SPEED_MPS = 0.12
REAL_BIMANUAL_CORRIDOR_ACCEL_MPS2 = 0.6

# Subtle 1.2 cm approach-ray clearance so the cup still seats firmly inside the jaw center while leaving
# ~1.5 cm breathing room in front of the right-wrist camera lens (never shoving the cup before closing).
REAL_FINRAY_GRASP_PULLBACK_M = 0.012

# Conservative physical workspace envelope in lift_link (meters) to reject corrupted sensor inputs.
SAFE_CUP_X_RANGE_M = (0.40, 0.96)
SAFE_CUP_Y_RANGE_M = (-0.42, 0.30)
SAFE_CUP_Z_RANGE_M = (0.00, 0.50)

_ADVANTAGE_PREFIXES = ('Advantage: positive. ', 'Advantage: negative. ')


def strip_advantage_prefix(prompt: str) -> str:
    text = str(prompt or '')
    for prefix in _ADVANTAGE_PREFIXES:
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


def validate_cup_xyz_m(cup_xyz: Any) -> tuple[float, float, float]:
    """Validate and return a finite 3D cup coordinate inside the X1 safe tabletop reach envelope."""
    arr = np.asarray(cup_xyz, dtype=np.float64).reshape(-1)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f'BKFS 杯子坐标无效（需 3 个有限数值）：{cup_xyz}')
    x, y, z = float(arr[0]), float(arr[1]), float(arr[2])
    if not (SAFE_CUP_X_RANGE_M[0] <= x <= SAFE_CUP_X_RANGE_M[1]
            and SAFE_CUP_Y_RANGE_M[0] <= y <= SAFE_CUP_Y_RANGE_M[1]
            and SAFE_CUP_Z_RANGE_M[0] <= z <= SAFE_CUP_Z_RANGE_M[1]):
        raise ValueError(
            f'BKFS 杯子坐标超出 X1 安全工作空间 lift_link '
            f'X∈{SAFE_CUP_X_RANGE_M}, Y∈{SAFE_CUP_Y_RANGE_M}, Z∈{SAFE_CUP_Z_RANGE_M}：'
            f'({x:.3f}, {y:.3f}, {z:.3f}) m'
        )
    return (x, y, z)


def infer_stage_name(bkfs_cfg: dict[str, Any], prompt: str) -> str:
    """Resolve pouring soda water task stage from explicit harness stage or per-stage prompt text."""
    explicit_stage = bkfs_cfg.get('stage')
    if explicit_stage:
        return str(explicit_stage)

    explicit_mode = bkfs_cfg.get('stage_mode')
    if explicit_mode == 'grasp_right_pregrasp':
        return 'grasp_soda_and_cup'
    if explicit_mode == 'bimanual_pour_relative':
        return 'pour_soda_water'

    clean = strip_advantage_prefix(prompt).strip().lower()
    if 'grasp the soda water' in clean:
        return 'grasp_soda_and_cup'
    if 'lift both and pour' in clean or ('pour the soda water' in clean and 'using both arms' not in clean):
        return 'pour_soda_water'
    if 'place the cup on the tray' in clean or 'put the soda water back' in clean:
        return 'place_soda_and_cup'
    return 'other'


def compute_approach_waypoint(
    cup_xyz_m: tuple[float, float, float],
    state_now: np.ndarray,
    kin: X1BimanualKinematics,
    *,
    standoff_enabled: bool = True,
    handoff_enabled: bool = False,
    right_opened: bool | None = None,
    lift_offset_z_m: float = 0.060,
    grasp_pullback_m: float = REAL_FINRAY_GRASP_PULLBACK_M,
) -> tuple[np.ndarray, bool, str]:
    """Compute geometric 3D right-arm waypoint during `grasp_soda_and_cup` from live proprioception + cup xyz.

    Returns `(waypoint_xyz_lift, effective_handoff_enabled, phase_label)`:
      - `lift`:     gripper closed (`<= 0.52`) AND near cup (or opened-then-closed) -> straight vertical lift
                    from `p_grasp` so displaced cups lift cleanly off the tabletop without sideways drag.
      - `standoff`: gripper open (or still approaching from initial pose) and far/off-axis -> pre-grasp
                    standoff 8 cm behind `p_grasp` along the arm approach ray (+7.0 cm clearance Z if
                    currently alongside the cup) so fingers slide around the cylinder without tipping it.
      - `approach`: smooth C1 transition from `p_standoff` to `p_grasp`.
      - `grasp`:    aligned within 3 cm laterally behind cup -> `p_grasp` (cup center pulled back along
                    approach ray by `grasp_pullback_m` so Fin-Ray finger pads center cleanly on the cup).
    """
    cup_pos = np.asarray(cup_xyz_m, dtype=np.float64)
    state_arr = np.asarray(state_now, dtype=np.float64).reshape(-1)
    right_q = state_arr[7:13]
    right_grip = float(state_arr[13]) if len(state_arr) > 13 else 1.0

    base_xy = kin.chains['right'].base_in_lift[:2, 3]
    u_xy = cup_pos[:2] - base_xy
    n_u = float(np.linalg.norm(u_xy))
    u_xy = u_xy / n_u if n_u > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)

    pullback = max(0.0, float(grasp_pullback_m))
    p_grasp = np.array([
        cup_pos[0] - pullback * u_xy[0],
        cup_pos[1] - pullback * u_xy[1],
        cup_pos[2],
    ], dtype=np.float64)

    t_right, _ = kin.fk_and_jacobian('right', right_q, tcp_offset=DEFAULT_TCP_OFFSET)
    right_tcp = t_right[:3, 3]
    dist_xy = float(np.linalg.norm(right_tcp[:2] - p_grasp[:2]))
    dist_3d = float(np.linalg.norm(right_tcp - p_grasp))

    # Only treat a closed gripper as "grasped -> lift" if the hand is actually at the cup
    # (or the stage tracker observed the right gripper open and then close on the cup).
    # At the start of grasp_soda_and_cup from training initial pose, the right gripper starts closed far away.
    grasped = (
        right_grip <= 0.52
        and dist_3d <= 0.14
        and (bool(right_opened) or dist_xy <= 0.075)
    )
    if grasped:
        p_lift = p_grasp + np.array([0.0, 0.0, float(lift_offset_z_m)], dtype=np.float64)
        return p_lift, False, 'lift'

    if not standoff_enabled:
        return p_grasp.copy(), bool(handoff_enabled), 'grasp'

    p_standoff = np.array([
        p_grasp[0] - 0.080 * u_xy[0],
        p_grasp[1] - 0.080 * u_xy[1],
        p_grasp[2] + 0.008,
    ], dtype=np.float64)

    rel_xy = right_tcp[:2] - p_grasp[:2]
    along = float(np.dot(rel_xy, u_xy))      # negative means behind cup along approach ray
    lateral = float(np.linalg.norm(rel_xy - along * u_xy))

    if dist_3d <= 0.055:
        return p_grasp.copy(), bool(handoff_enabled), 'grasp'

    # If currently alongside/in front of the cup while misaligned laterally (e.g., after L4 slide),
    # raise clearance Z above cup rim so fingers never side-swipe and tip the cup.
    if along > -0.050 and lateral > 0.035:
        p_standoff[2] = p_grasp[2] + 0.070
        return p_standoff, False, 'standoff'

    # Smooth C1 transition from standoff -> p_grasp (eliminates the sudden 8 cm waypoint snap!).
    # s_along: 0 when along <= -0.115 m, smoothly rises to 1 when along >= -0.070 m
    # s_lat:   0 when lateral >= 0.045 m, smoothly rises to 1 when lateral <= 0.018 m
    def _smooth01(val: float, lo: float, hi: float) -> float:
        u = float(np.clip((val - lo) / max(1e-6, hi - lo), 0.0, 1.0))
        return u * u * (3.0 - 2.0 * u)

    s_along = _smooth01(along, -0.115, -0.070)
    s_lat = 1.0 - _smooth01(lateral, 0.018, 0.045)
    blend_to_cup = s_along * s_lat
    if blend_to_cup <= 0.02:
        return p_standoff, False, 'standoff'
    if blend_to_cup >= 0.98:
        return p_grasp.copy(), bool(handoff_enabled), 'grasp'
    wp = (1.0 - blend_to_cup) * p_standoff + blend_to_cup * p_grasp
    return wp, False, 'approach'


def _shape_c2_trajectory(
    q_target: np.ndarray,
    q_prev: np.ndarray,
    v_prev: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    v_max: np.ndarray | float,
    a_max: np.ndarray | float,
    coordinated: bool = False,
) -> np.ndarray:
    """Braking-aware C2 velocity- & acceleration-limited trajectory filter (mini-Ruckig shaper).

    Produces smooth S-curve ease-in/ease-out trajectories matching X1's natural VLA/Ruckig
    dynamics, inheriting boundary velocity `v_prev` across RTC prefixes and eliminating
    sharp velocity corners that cause TrackingReference/Ruckig snaps.

    `coordinated=True` scales all joints of the group by one common factor per step (velocity,
    braking and acceleration), so a saturated joint makes the whole arm lag along its path instead
    of the unsaturated joints racing ahead. Independent per-joint limiting of a fast BKFS approach
    let the elbow finish before the shoulder and lifted the module ~9 cm above the straight path.
    """
    vm = np.broadcast_to(np.asarray(v_max, dtype=np.float64), q_prev.shape)
    am = np.broadcast_to(np.asarray(a_max, dtype=np.float64), q_prev.shape)
    out = np.empty_like(q_target, dtype=np.float64)
    qp = np.asarray(q_prev, dtype=np.float64).copy()
    vp = np.clip(np.asarray(v_prev, dtype=np.float64), -vm, vm)
    for k in range(len(q_target)):
        err = q_target[k] - qp
        if coordinated:
            # Feed forward the target's own velocity and close the remaining lag on a braking curve
            # (a static-goal braking curve chasing a moving trajectory settles ~v^2/2a behind it).
            if k > 0:
                ref_v = q_target[k] - q_target[k - 1]
            else:
                ref_v = (q_target[1] - q_target[0]) if len(q_target) > 1 else np.zeros_like(qp)
            lag = err - ref_v
            mag = np.abs(lag)
            big = mag > 1e-12
            close = min(1.0, float(np.min(np.sqrt(am[big] * mag[big]) / mag[big]))) if np.any(big) else 1.0
            v_des = ref_v + lag * close
            vmag = np.abs(v_des)
            fast = vmag > 1e-12
            if np.any(fast):
                v_des = v_des * min(1.0, float(np.min(vm[fast] / vmag[fast])))
            dv = v_des - vp
            dmag = np.abs(dv)
            busy = dmag > 1e-12
            s_acc = min(1.0, float(np.min(am[busy] / dmag[busy]))) if np.any(busy) else 1.0
            vn = np.clip(vp + dv * s_acc, -vm, vm)
        else:
            # Exact discrete braking curve: slows cleanly into target without overshoot or ringing.
            v_brake = np.sign(err) * np.sqrt(2.0 * am * np.abs(err))
            v_des = np.clip(np.where(np.abs(v_brake) < np.abs(err), v_brake, err), -vm, vm)
            vn = np.clip(vp + np.clip(v_des - vp, -am, am), -vm, vm)
        q_next = np.clip(qp + vn, lo, hi)
        vp = q_next - qp
        qp = q_next
        out[k] = qp
    return out


class BkfsRuntime:
    """Server-side BKFS flow-steering engine attached to `X1RtcPolicy`."""

    def __init__(
        self,
        ckpt_dir: Path | str,
        device: str | torch.device,
        *,
        kinematics: X1BimanualKinematics | None = None,
    ):
        self.ckpt_dir = Path(ckpt_dir).resolve()
        dev = torch.device(device)
        if dev.type == 'cuda' and dev.index is None:
            dev = torch.device(f'cuda:{torch.cuda.current_device()}')
        self.device = dev
        self.norm_bridge = QuantileNormBridge.from_checkpoint(self.ckpt_dir)
        self.kin = kinematics or X1BimanualKinematics()
        self.torch_kin = TorchBimanualKinematics(self.kin, self.device)
        self.triton_dgn = TritonBimanualDGN(self.kin, self.device)

    def metadata(self) -> dict[str, Any]:
        return {
            'supported': True,
            'modes': list(BKFS_MODES),
            'default_mode': 'bkfs_t05',
            'triton': bool(self.triton_dgn.supported),
            'nominal_cup_xyz_m': list(DEFAULT_NOMINAL_CUP_XYZ_M),
            'pour_rel_xyz_m': [float(v) for v in REAL_POUR_REL_OFFSET_M],
        }

    def resolve_request(
        self,
        bkfs_cfg: dict[str, Any] | None,
        prompt: str,
        state_now: np.ndarray,
    ) -> tuple[str, SteeringTarget, dict[str, Any]]:
        """Parse `obs['bkfs']` into `(bkfs_mode, SteeringTarget, meta_info)`."""
        if not isinstance(bkfs_cfg, dict):
            return 'off', SteeringTarget(mode='none'), {'active': False, 'mode': 'off', 'reason': 'disabled'}

        mode = str(bkfs_cfg.get('mode', 'off')).strip()
        if mode == 'off' or not mode:
            return 'off', SteeringTarget(mode='none'), {'active': False, 'mode': 'off', 'reason': 'disabled'}
        if mode not in BKFS_ACTIVE_MODES:
            raise ValueError(f'不支持的 BKFS 模式：{mode}（可选：{", ".join(BKFS_MODES)}）')

        stage = infer_stage_name(bkfs_cfg, prompt)
        joint_inset = max(0.015, float(bkfs_cfg.get('joint_inset', 0.055)))
        step_gain = float(bkfs_cfg.get('step_gain', 1.0))
        ramp_steps = int(bkfs_cfg.get('ramp_steps', 20))
        corridor_speed = float(bkfs_cfg.get('corridor_speed_mps', 0.18))

        if stage == 'grasp_soda_and_cup':
            if bkfs_cfg.get('cup_acquired', True) is False:
                return mode, SteeringTarget(mode='none'), {
                    'active': False,
                    'mode': mode,
                    'stage': stage,
                    'stage_mode': 'none',
                    'reason': 'waiting_cup_lock',
                }
            raw_cup = bkfs_cfg.get('cup_xyz_m')
            if raw_cup is None:
                raise ValueError('BKFS 在 grasp_soda_and_cup 阶段缺少杯子 3D 坐标 cup_xyz_m')
            cup_xyz = validate_cup_xyz_m(raw_cup)
            standoff_enabled = bool(bkfs_cfg.get('standoff', True))
            handoff_enabled = bool(bkfs_cfg.get('handoff', False))
            right_opened = bkfs_cfg.get('right_opened')
            grasp_pullback_m = float(bkfs_cfg.get('grasp_pullback_m', REAL_FINRAY_GRASP_PULLBACK_M))
            wp, eff_handoff, phase = compute_approach_waypoint(
                cup_xyz,
                state_now,
                self.kin,
                standoff_enabled=standoff_enabled,
                handoff_enabled=handoff_enabled,
                right_opened=right_opened,
                grasp_pullback_m=grasp_pullback_m,
            )
            target = SteeringTarget(
                mode='grasp_right_pregrasp',
                cup_xyz_m=(float(wp[0]), float(wp[1]), float(wp[2])),
                handoff_enabled=eff_handoff,
                step_gain=step_gain,
                ramp_steps=ramp_steps,
                corridor_speed_mps=corridor_speed,
                joint_inset=joint_inset,
            )
            return mode, target, {
                'active': True,
                'mode': mode,
                'stage': stage,
                'stage_mode': target.mode,
                'phase': phase,
                'cup_xyz_m': [round(v, 4) for v in cup_xyz],
                'target_xyz_m': [round(float(v), 4) for v in wp],
                'handoff_enabled': eff_handoff,
            }

        if stage == 'pour_soda_water':
            if not bool(bkfs_cfg.get('bimanual_pour', True)):
                return mode, SteeringTarget(mode='none'), {
                    'active': False,
                    'mode': mode,
                    'stage': stage,
                    'stage_mode': 'none',
                    'reason': 'bimanual_pour_disabled',
                }
            raw_rel = bkfs_cfg.get('pour_rel_xyz_m', REAL_POUR_REL_OFFSET_M)
            rel_arr = np.asarray(raw_rel, dtype=np.float64).reshape(-1)
            if rel_arr.shape != (3,) or not np.isfinite(rel_arr).all():
                raise ValueError(f'BKFS 倒苏打水相对偏置无效：{raw_rel}')
            # Level high right hands (R_z > 0.288 m) and downward wrist-camera pitch
            # (R_pitch > -5.4 deg) via one-sided 4-DoF DGN before relative alignment, then hold
            # right_mobility at 0.0 so Step B relative alignment NEVER re-tilts R_pitch downward.
            exec_fps = float(np.clip(float(bkfs_cfg.get('fps', 30.0)), 10.0, 120.0))
            bimanual_speed = float(bkfs_cfg.get('corridor_speed_mps', REAL_POUR_CORRIDOR_SPEED_MPS))
            bimanual_accel = float(bkfs_cfg.get('corridor_accel_mps2', REAL_BIMANUAL_CORRIDOR_ACCEL_MPS2))
            target = SteeringTarget(
                mode='bimanual_pour_relative',
                pour_rel_xyz_m=(float(rel_arr[0]), float(rel_arr[1]), float(rel_arr[2])),
                left_mobility=float(bkfs_cfg.get('left_mobility', 1.0)),
                right_mobility=float(bkfs_cfg.get('right_mobility', 0.0)),
                right_max_z_m=bkfs_cfg.get('right_max_z_m', REAL_POUR_RIGHT_MAX_Z_POUR_M),
                right_max_pitch_rad=bkfs_cfg.get('right_max_pitch_rad', REAL_POUR_RIGHT_MAX_PITCH_POUR_RAD),
                step_gain=step_gain,
                ramp_steps=ramp_steps,
                corridor_speed_mps=bimanual_speed,
                corridor_accel_mps2=bimanual_accel,
                joint_inset=joint_inset,
                fps=exec_fps,
            )
            return mode, target, {
                'active': True,
                'mode': mode,
                'stage': stage,
                'stage_mode': target.mode,
                'phase': stage,
                'target_xyz_m': [round(float(v), 4) for v in rel_arr],
                'corridor_speed_mps': round(bimanual_speed, 4),
                'fps': round(exec_fps, 2),
            }

        return mode, SteeringTarget(mode='none'), {
            'active': False,
            'mode': mode,
            'stage': stage,
            'stage_mode': 'none',
            'reason': 'stage_unsteered',
        }

    def sample(
        self,
        denoise,
        noise: torch.Tensor,
        *,
        state_now: np.ndarray,
        bkfs_cfg: dict[str, Any],
        prompt: str,
        num_steps: int = 10,
        action_dims: int = 14,
        rtc_request=None,
        rtc_reference: torch.Tensor | None = None,
        rtc_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run BKFS or Post-Hoc DGN inside the Euler flow loop with exact RTC prefix compatibility."""
        from x1_inference.rtc_math import frozen_steps

        mode, target, info = self.resolve_request(bkfs_cfg, prompt, state_now)
        if target.mode == 'none':
            raise ValueError('BkfsRuntime.sample called on an unsteered target; caller should fall through to stock')

        horizon = int(noise.shape[1])
        rtc_applied = rtc_request is not None and rtc_reference is not None
        rtc_frozen_all = frozen_steps(rtc_request, horizon) if rtc_applied else 0
        rtc_dims = rtc_request.dims if rtc_applied else None
        rtc_active_dims = action_dims if rtc_dims is None else min(action_dims, int(rtc_dims))
        rtc_guided = bool(rtc_applied and rtc_request.method == 'guided')
        rtc_soft_blend = bool(rtc_applied and rtc_request.blend_steps is not None)
        rtc_beta = float(rtc_request.beta) if rtc_applied else 5.0

        # When RTC constrains ONLY the left arm (dims=7) while BKFS steers ONLY the right arm
        # (dims 7:13), the right arm has no RTC frozen prefix -> anchor right-arm corridor at start_k=0!
        if rtc_applied and target.mode == 'grasp_right_pregrasp' and rtc_active_dims <= 7:
            corridor_start_k = 0
            rtc_reference_rad = None
        else:
            corridor_start_k = rtc_frozen_all
            rtc_reference_rad = (
                self.norm_bridge.unnormalize(rtc_reference[0].detach().float().cpu().numpy())
                if (rtc_applied and corridor_start_k > 0)
                else None
            )

        # On RTC continuation chunks (`corridor_start_k > 0`), the frozen prefix `0..corridor_start_k-1`
        # is ALREADY on the BKFS-steered manifold from the previous chunk.
        # 1) Keeping `w_ramp = 1.0` (`ramp_steps=0`) prevents an unsteered "sinkhole" right after
        #    `corridor_start_k` (where a restarted 0->1 ramp would yank the arm back toward the
        #    unsteered policy and then forward again, creating >100 rad/s^2 spline spikes in Ruckig!).
        #    The 3D corridor `ref_3d` still starts smoothly from `FK(anchor_row)`!
        # 2) For `grasp_right_pregrasp`, evaluate the smooth standoff->approach->grasp waypoint from the
        #    committed `anchor_row` joint pose (while using live physical gripper `state_now[13]` for lift).
        if rtc_reference_rad is not None and corridor_start_k > 0:
            if target.mode == 'grasp_right_pregrasp' and info.get('cup_xyz_m') is not None:
                wp_state = np.asarray(state_now, dtype=np.float64).copy()
                wp_state[7:13] = rtc_reference_rad[corridor_start_k - 1, 7:13]
                cup_xyz = tuple(float(v) for v in info['cup_xyz_m'])
                wp, eff_handoff, phase = compute_approach_waypoint(
                    cup_xyz,
                    wp_state,
                    self.kin,
                    standoff_enabled=bool(bkfs_cfg.get('standoff', True)),
                    handoff_enabled=bool(bkfs_cfg.get('handoff', False)),
                    right_opened=bkfs_cfg.get('right_opened'),
                    grasp_pullback_m=float(bkfs_cfg.get('grasp_pullback_m', REAL_FINRAY_GRASP_PULLBACK_M)),
                )
                target = _dc_replace(
                    target,
                    cup_xyz_m=(float(wp[0]), float(wp[1]), float(wp[2])),
                    handoff_enabled=eff_handoff,
                    ramp_steps=0,
                )
                info['phase'] = phase
                info['target_xyz_m'] = [round(float(v), 4) for v in wp]
                info['handoff_enabled'] = eff_handoff
            else:
                target = _dc_replace(target, ramp_steps=0)

        if mode == 'bkfs_t05':
            min_steer_step = max(0, int(num_steps) // 2)
            posthoc_iters = 0
        elif mode == 'bkfs_full10':
            min_steer_step = 0
            posthoc_iters = 0
        elif mode == 'posthoc_fullconv':
            min_steer_step = int(num_steps)
            posthoc_iters = 20
        else:
            raise ValueError(f'Unsupported BKFS mode: {mode}')

        t0 = time.perf_counter()
        x_out, loop_report = steered_denoise_loop(
            denoise,
            noise,
            np.asarray(state_now, dtype=np.float64),
            self.norm_bridge,
            self.kin,
            target,
            torch_kin=self.torch_kin,
            triton_dgn=self.triton_dgn,
            num_steps=int(num_steps),
            rtc_reference=rtc_reference if rtc_applied else None,
            rtc_reference_rad=rtc_reference_rad,
            rtc_mask=rtc_mask if rtc_applied else None,
            rtc_frozen=rtc_frozen_all,
            rtc_soft_blend=rtc_soft_blend,
            rtc_active_dims=rtc_active_dims,
            corridor_start_k=corridor_start_k,
            rtc_guided=rtc_guided,
            rtc_beta=rtc_beta,
            posthoc_iters=posthoc_iters,
            action_dims=action_dims,
            record_cuda_timing=(noise.device.type == 'cuda'),
            min_steer_step=min_steer_step,
        )
        wall_ms = (time.perf_counter() - t0) * 1e3

        # Apply braking-aware C2 velocity- and acceleration-limited trajectory shaping on steered
        # free rows so grasp right-arm and pour bimanual trajectories match Ruckig's
        # smooth S-curve dynamics (no step jumps or sharp velocity corners), while keeping the
        # frozen RTC prefix 0..corridor_start_k-1 bit-exact.
        v_max_base = float(bkfs_cfg.get('max_step_rad', 0.020))
        a_max_base = float(bkfs_cfg.get('max_accel_rad_step2', 0.0035))
        if v_max_base > 0.0 and a_max_base > 0.0 and corridor_start_k < horizon:
            q_rad = self.norm_bridge.unnormalize(x_out[0].detach().float().cpu().numpy()).copy()
            lo_r, hi_r = self.kin.limits('right', inset=target.joint_inset)
            lo_l, hi_l = self.kin.limits('left', inset=target.joint_inset)
            if target.mode == 'grasp_right_pregrasp':
                prev_r = (
                    q_rad[corridor_start_k - 1, 7:13].copy()
                    if corridor_start_k > 0
                    else np.asarray(state_now[7:13], dtype=np.float64)
                )
                vel_r = (
                    q_rad[corridor_start_k - 1, 7:13] - q_rad[corridor_start_k - 2, 7:13]
                    if corridor_start_k >= 2
                    else np.zeros(6, dtype=np.float64)
                )
                q_rad[corridor_start_k:, 7:13] = _shape_c2_trajectory(
                    q_rad[corridor_start_k:, 7:13],
                    prev_r,
                    vel_r,
                    lo_r,
                    hi_r,
                    v_max=v_max_base,
                    a_max=a_max_base,
                )
                x_clamped = x_out.clone()
                norm_clamped = self.norm_bridge.normalize(q_rad[corridor_start_k:]).astype(np.float32)
                x_clamped[0, corridor_start_k:, 7:13] = torch.from_numpy(norm_clamped[:, 7:13]).to(
                    device=x_out.device, dtype=x_out.dtype
                )
                x_out = x_clamped
                t_end, _ = self.kin.fk_and_jacobian('right', q_rad[-1, 7:13], tcp_offset=DEFAULT_TCP_OFFSET)
                tgt_p = np.asarray(target.cup_xyz_m, dtype=np.float64)
                final_end_err_m = float(np.linalg.norm(tgt_p - t_end[:3, 3]))
            elif target.mode == 'bimanual_pour_relative':
                prev_l = (
                    q_rad[corridor_start_k - 1, :6].copy()
                    if corridor_start_k > 0
                    else np.asarray(state_now[:6], dtype=np.float64)
                )
                vel_l = (
                    q_rad[corridor_start_k - 1, :6] - q_rad[corridor_start_k - 2, :6]
                    if corridor_start_k >= 2
                    else np.zeros(6, dtype=np.float64)
                )
                prev_r = (
                    q_rad[corridor_start_k - 1, 7:13].copy()
                    if corridor_start_k > 0
                    else np.asarray(state_now[7:13], dtype=np.float64)
                )
                vel_r = (
                    q_rad[corridor_start_k - 1, 7:13] - q_rad[corridor_start_k - 2, 7:13]
                    if corridor_start_k >= 2
                    else np.zeros(6, dtype=np.float64)
                )
                vm_l = np.array([v_max_base] * 5 + [max(0.055, v_max_base)], dtype=np.float64)
                am_l = np.array([a_max_base] * 5 + [max(0.008, a_max_base)], dtype=np.float64)
                r_vmax = min(v_max_base, 0.015)
                r_amax = min(a_max_base, 0.0030)
                vm_r = np.full(6, r_vmax, dtype=np.float64)
                am_r = np.full(6, r_amax, dtype=np.float64)
                # Left J1..J5 carry the soda-water container position: shape them as one coordinated group so the
                # Cartesian path stays straight. L_J6 (pour roll) keeps its own looser limits.
                q_rad[corridor_start_k:, :5] = _shape_c2_trajectory(
                    q_rad[corridor_start_k:, :5], prev_l[:5], vel_l[:5], lo_l[:5], hi_l[:5],
                    v_max=vm_l[:5], a_max=am_l[:5], coordinated=True,
                )
                q_rad[corridor_start_k:, 5:6] = _shape_c2_trajectory(
                    q_rad[corridor_start_k:, 5:6], prev_l[5:6], vel_l[5:6], lo_l[5:6], hi_l[5:6],
                    v_max=vm_l[5:6], a_max=am_l[5:6],
                )
                q_rad[corridor_start_k:, 7:13] = _shape_c2_trajectory(
                    q_rad[corridor_start_k:, 7:13], prev_r, vel_r, lo_r, hi_r, v_max=vm_r, a_max=am_r,
                    coordinated=True,
                )
                x_clamped = x_out.clone()
                norm_clamped = self.norm_bridge.normalize(q_rad[corridor_start_k:]).astype(np.float32)
                x_clamped[0, corridor_start_k:, :6] = torch.from_numpy(norm_clamped[:, :6]).to(
                    device=x_out.device, dtype=x_out.dtype
                )
                x_clamped[0, corridor_start_k:, 7:13] = torch.from_numpy(norm_clamped[:, 7:13]).to(
                    device=x_out.device, dtype=x_out.dtype
                )
                x_out = x_clamped
                t_le, _ = self.kin.fk_and_jacobian('left', q_rad[-1, :6], tcp_offset=DEFAULT_TCP_OFFSET)
                t_re, _ = self.kin.fk_and_jacobian('right', q_rad[-1, 7:13], tcp_offset=DEFAULT_TCP_OFFSET)
                final_end_err_m = float(
                    np.linalg.norm((t_re[:3, 3] + np.asarray(target.pour_rel_xyz_m, dtype=np.float64)) - t_le[:3, 3])
                )
            else:
                final_end_err_m = float(loop_report.get('final_diag', {}).get('end_err_m', 0.0))
        else:
            final_end_err_m = float(loop_report.get('final_diag', {}).get('end_err_m', 0.0))

        diag = loop_report.get('final_diag', {})
        report = dict(
            info,
            min_steer_step=min_steer_step,
            posthoc_iters=posthoc_iters,
            rtc_applied=rtc_applied,
            rtc_frozen=rtc_frozen_all,
            rtc_dims=rtc_dims,
            corridor_start_k=corridor_start_k,
            end_err_cm=round(final_end_err_m * 100.0, 2),
            anchor_dist_cm=round(float(diag.get('anchor_dist_m', 0.0)) * 100.0, 2),
            handoff_alpha=round(float(diag.get('handoff_alpha', 1.0)), 3),
            dgn_ms=float(loop_report.get('dgn_overhead_ms', 0.0)),
            denoise_ms=round(float(loop_report.get('total_denoise_ms', wall_ms)), 2),
            triton=bool(self.triton_dgn.supported and noise.device.type == 'cuda'),
        )
        return x_out, report
