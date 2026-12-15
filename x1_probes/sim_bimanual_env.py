"""Closed-Loop Dual-Arm Quanta X1 MuJoCo Simulation Suite for Paper 1 (RA-L) & Paper 2 (CoRL).

Extends the bundled manufacturer URDF/mesh MuJoCo scene (`piper_x1_teleop.teleop.mujoco_model`)
with:
  - Exact `lift_link` alignment (`Z_LIFT = 0.75 m`) matching `X1BimanualKinematics` & `TritonBimanualDGN`.
  - Real contact physics: tabletop, wooden tray, free-body cup (configurable 3D position + RGBA
    color/opacity + optional dynamic mid-reach perturbation), optional obstacle bottle, soda-water
    bottle mounted in left gripper, and high-friction collision pads on right gripper fingers.
  - 3 EGL-rendered 224x224 cameras (`front` head RGB-D + `left` wrist + `right` wrist) matching
    the exact Quanta X1 observation contract (`14-D absolute joint + 0-1 gripper @ 30 Hz`).
  - Two distinct bimanual closed-loop manipulation tasks:
      Task 1 (`bimanual_grasp_align`): left holds soda water while right reaches/grasps/lifts cup ->
             left aligns bottle spout above cup rim & tilts J6 to pour.
      Task 2 (`bimanual_reposition_pour`): right grasps cup at arbitrary tabletop location and
             carries it to an offset pour height/zone while left dynamically tracks & pours.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

# Ensure headless GPU EGL rendering on Linux servers unless explicitly overridden
os.environ.setdefault('MUJOCO_GL', 'egl')

import mujoco

from piper_x1_teleop.teleop.mujoco_model import build_dual_scene

from .flow_steering import DEFAULT_POUR_REL_OFFSET_M
from .kinematics_bimanual import DEFAULT_TCP_OFFSET, X1BimanualKinematics

Z_LIFT = 0.75
TABLE_TOP_Z_LIFT = 0.165        # tabletop height in lift_link -> world z = 0.915 m
CUP_RADIUS = 0.030              # 6.0 cm diameter fits cleanly inside 9.75 cm open X1 jaws
CUP_HEIGHT = 0.110              # 11.0 cm tall cup -> grasp center at z_lift = 0.220 m (matches real X1!)
GRIPPER_HALF_STROKE = 0.04875   # exact URDF prismatic stroke per finger (m)

# Canonical single-position / single-color training distribution (mirrors real X1 Stage B!)
NOMINAL_CUP_XY_LIFT = (0.745, -0.020)

CUP_COLORS_RGBA: dict[str, tuple[float, float, float, float]] = {
    'clear_plastic': (0.86, 0.89, 0.92, 0.45),
    'red':           (0.85, 0.12, 0.12, 1.00),
    'blue':          (0.12, 0.32, 0.86, 1.00),
    'green':         (0.14, 0.68, 0.24, 1.00),
    'black':         (0.08, 0.08, 0.09, 1.00),
    'white':         (0.95, 0.95, 0.93, 1.00),
    'yellow':        (0.92, 0.80, 0.12, 1.00),
    'metallic':      (0.65, 0.68, 0.72, 1.00),
}

# Realistic initial dual-arm ready pose (left holds soda-water bottle upright, right ready to grasp cup)
INIT_LEFT_Q = np.array([-0.18, 0.88, -0.98, 0.28, 0.04, -0.10], dtype=np.float64)
INIT_RIGHT_Q = np.array([0.48, 1.15, -0.78, -0.45, 0.02, 0.08], dtype=np.float64)
INIT_STATE_14 = np.concatenate([INIT_LEFT_Q, [0.28], INIT_RIGHT_Q, [0.95]]).astype(np.float64)

# Stage prompts matching the canonical 3-stage pouring soda water format verbatim
PROMPT_GRASP = '[both arms] grasp the soda water with the left hand and the cup with the right hand'
PROMPT_POUR = '[both arms] lift both and pour the soda water into the cup'
PROMPT_REPOS = '[both arms] reposition the cup and pour the soda water into the cup'


@dataclass(frozen=True)
class SimEpisodeConfig:
    task: str = 'bimanual_grasp_align'           # 'bimanual_grasp_align' | 'bimanual_reposition_pour'
    cup_xy_lift: tuple[float, float] = NOMINAL_CUP_XY_LIFT
    cup_color: str = 'clear_plastic'
    obstacle_xy_lift: tuple[float, float] | None = None
    dynamic_shift_step: int | None = None      # step at which cup slides dynamically (L4)
    dynamic_shift_dxy: tuple[float, float] = (0.0, 0.0)
    pour_lift_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.055)


def _quat_wxyz_from_rot(rot_mat: np.ndarray) -> str:
    q = Rotation.from_matrix(rot_mat).as_quat()  # xyzw
    return f'{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}'


def build_bimanual_mjcf(
    *,
    cup_xy_lift: tuple[float, float] = NOMINAL_CUP_XY_LIFT,
    cup_rgba: tuple[float, float, float, float] = CUP_COLORS_RGBA['clear_plastic'],
    obstacle_xy_lift: tuple[float, float] | None = None,
) -> tuple[str, dict[str, bytes]]:
    """Build complete dual-arm Quanta X1 bimanual MuJoCo MJCF with cameras & contact physics."""
    xml_str, files = build_dual_scene()
    root = ET.fromstring(xml_str)
    root.set('model', 'quanta_x1_bimanual_sim')

    # MuJoCo 2.3.7 compatibility: move `<position kv="..."/>` into joint `damping`
    act_elem = root.find('actuator')
    if act_elem is not None:
        joints_by_name = {j.get('name'): j for j in root.findall('.//joint') if j.get('name')}
        for pos_act in act_elem.findall('position'):
            kv_str = pos_act.attrib.pop('kv', None)
            if kv_str is not None:
                jname = pos_act.get('joint')
                if jname in joints_by_name:
                    j_elem = joints_by_name[jname]
                    cur_d = float(j_elem.get('damping', '0.0'))
                    j_elem.set('damping', f'{max(cur_d, float(kv_str)):.4f}')

    # Physics tuning for crisp finger-cup contact stability
    opt = root.find('option')
    opt.set('timestep', '0.002')
    opt.set('cone', 'elliptic')
    opt.set('iterations', '60')
    opt.set('noslip_iterations', '6')

    visual = root.find('visual')
    vis_glob = visual.find('global')
    vis_glob.set('offwidth', '320')
    vis_glob.set('offheight', '320')

    world = root.find('worldbody')
    z_table = Z_LIFT + TABLE_TOP_Z_LIFT

    # Overhead + front lights
    ET.SubElement(world, 'light', pos='0.75 0.0 2.0', dir='0 0 -1', directional='true',
                  ambient='0.30 0.30 0.30', diffuse='0.70 0.70 0.70')

    # Tabletop (gray mat like real X1 desk) + wooden tray
    ET.SubElement(world, 'geom', name='table_top', type='box',
                  pos=f'0.72 0.0 {z_table - 0.025:.4f}', size='0.36 0.55 0.025',
                  rgba='0.44 0.45 0.47 1', friction='1.2 0.01 0.005',
                  contype='1', conaffinity='1')
    ET.SubElement(world, 'geom', name='wood_tray', type='box',
                  pos=f'0.74 -0.02 {z_table + 0.002:.4f}', size='0.14 0.18 0.002',
                  rgba='0.38 0.24 0.14 1', contype='0', conaffinity='0')

    # Head RGB-D camera positioned in lift_link looking down at full dual-arm tabletop workspace
    # MuJoCo camera looks along local -Z with +Y up and +X right.
    cam_pos = np.array([0.05, 0.0, Z_LIFT + 0.48], dtype=np.float64)
    cam_look = np.array([0.70, 0.0, z_table + 0.03], dtype=np.float64)
    z_axis = cam_pos - cam_look
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(np.array([0.0, 0.0, 1.0]), z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    r_head_cam = np.column_stack([x_axis, y_axis, z_axis])
    ET.SubElement(world, 'camera', name='head_cam',
                  pos=f'{cam_pos[0]:.4f} {cam_pos[1]:.4f} {cam_pos[2]:.4f}',
                  quat=_quat_wxyz_from_rot(r_head_cam), fovy='56')

    # Add wrist cameras & collision finger pads + left module to existing URDF arm bodies
    for side in ('left', 'right'):
        gbase = world.find(f".//body[@name='{side}_arm_gripper_base_link']")
        if gbase is None:
            raise RuntimeError(f'Missing {side}_arm_gripper_base_link in MJCF')

        # Wrist camera mounted cleanly forward of the gripper bracket, looking at TCP jaws
        z_c = np.array([-0.82, 0.0, 0.57], dtype=np.float64)
        z_c /= np.linalg.norm(z_c)
        x_c = np.cross(np.array([0.0, 0.0, 1.0]), z_c)
        x_c /= np.linalg.norm(x_c)
        y_c = np.cross(z_c, x_c)
        r_wcam = np.column_stack([x_c, y_c, z_c])
        ET.SubElement(gbase, 'camera', name=f'{side}_wrist_cam',
                      pos='0.095 0.0 0.098', quat=_quat_wxyz_from_rot(r_wcam), fovy='66')

        # TCP reference site at exact DEFAULT_TCP_OFFSET [0.135, 0, 0]
        ET.SubElement(gbase, 'site', name=f'{side}_tcp_site',
                      pos=f'{DEFAULT_TCP_OFFSET[0]:.4f} {DEFAULT_TCP_OFFSET[1]:.4f} {DEFAULT_TCP_OFFSET[2]:.4f}',
                      size='0.005', rgba='0.1 0.9 0.2 0.0')

        if side == 'left':
            # Metallic bimanual module rigidly held in left gripper (positioned cleanly below wrist cam FOV)
            ET.SubElement(gbase, 'geom', name='primary_body', type='cylinder',
                          pos='0.125 0.0 -0.025', size='0.032 0.062',
                          rgba='0.78 0.80 0.84 1.0', contype='0', conaffinity='0')
            ET.SubElement(gbase, 'geom', name='primary_cap', type='cylinder',
                          pos='0.125 0.0 0.044', size='0.019 0.012',
                          rgba='0.18 0.19 0.21 1.0', contype='0', conaffinity='0')
        else:
            # High-friction right-gripper finger collision pads aligned with TCP [0.135, 0, 0]
            for finger, y_sign in (('left', +1.0), ('right', -1.0)):
                flink = gbase.find(f".//body[@name='right_arm_gripper_{finger}_link']")
                # Finger link origin is at x=0.080074, z=+/-0.018 relative to gripper_base.
                # Pad spans x in [0.032, 0.078] (center 0.055 -> world local x=0.135 = TCP!).
                pad_z = 0.018 if finger == 'left' else -0.018
                ET.SubElement(
                    flink, 'geom', name=f'right_finger_{finger}_pad', type='box',
                    pos=f'0.055 {y_sign * 0.007:.4f} {pad_z:.4f}',
                    size='0.024 0.006 0.016',
                    rgba='0.12 0.13 0.15 1.0',
                    friction='2.2 0.02 0.005',
                    solref='0.006 1.0', solimp='0.95 0.99 0.001',
                    contype='1', conaffinity='1',
                )

    # Free-body cup on tabletop
    cx, cy = float(cup_xy_lift[0]), float(cup_xy_lift[1])
    cz = z_table + 0.5 * CUP_HEIGHT + 0.001
    cup_body = ET.SubElement(world, 'body', name='cup_body', pos=f'{cx:.4f} {cy:.4f} {cz:.4f}')
    ET.SubElement(cup_body, 'freejoint', name='cup_free')
    ET.SubElement(cup_body, 'inertial', pos='0 0 -0.01', mass='0.085', diaginertia='0.00012 0.00012 0.00008')
    rgba_str = ' '.join(f'{c:.3f}' for c in cup_rgba)
    ET.SubElement(cup_body, 'geom', name='cup_geom', type='cylinder',
                  pos='0 0 0', size=f'{CUP_RADIUS:.4f} {0.5 * CUP_HEIGHT:.4f}',
                  rgba=rgba_str, friction='2.0 0.02 0.005',
                  solref='0.006 1.0', solimp='0.95 0.99 0.001',
                  contype='1', conaffinity='1')
    # Opaque rim ring & bottom base (alpha=1.0 so clear cups still register cleanly in head RGB-D depth)
    rim_rgba = f'{cup_rgba[0]:.3f} {cup_rgba[1]:.3f} {cup_rgba[2]:.3f} 1.000'
    ET.SubElement(cup_body, 'geom', name='cup_rim_ring', type='cylinder',
                  pos=f'0 0 {0.5 * CUP_HEIGHT - 0.005:.4f}',
                  size=f'{CUP_RADIUS + 0.001:.4f} 0.005',
                  rgba=rim_rgba, contype='0', conaffinity='0')
    ET.SubElement(cup_body, 'geom', name='cup_base_disc', type='cylinder',
                  pos=f'0 0 {-0.5 * CUP_HEIGHT + 0.012:.4f}',
                  size=f'{CUP_RADIUS - 0.002:.4f} 0.012',
                  rgba=rim_rgba, contype='0', conaffinity='0')
    ET.SubElement(cup_body, 'site', name='cup_center_site', pos='0 0 0', size='0.004', rgba='1 0 0 0')

    # Optional distractor / obstacle bottle
    if obstacle_xy_lift is not None:
        ox, oy = float(obstacle_xy_lift[0]), float(obstacle_xy_lift[1])
        ET.SubElement(world, 'geom', name='obstacle_bottle', type='cylinder',
                      pos=f'{ox:.4f} {oy:.4f} {z_table + 0.095:.4f}',
                      size='0.032 0.095', rgba='0.35 0.18 0.08 1.0',
                      contype='1', conaffinity='1')

    return ET.tostring(root, encoding='unicode'), files


class X1BimanualSimEnv:
    """Closed-loop 30 Hz Dual-Arm Quanta X1 MuJoCo environment matching real X1 14-D contract."""

    def __init__(self, cfg: SimEpisodeConfig | None = None, *, render_size: int = 224, render_images: bool = True):
        self.cfg = cfg or SimEpisodeConfig()
        self.render_size = int(render_size)
        self.render_images = bool(render_images)
        self.kin = X1BimanualKinematics()
        self._renderer: mujoco.Renderer | None = None
        self._build_model(self.cfg)

    def _build_model(self, cfg: SimEpisodeConfig) -> None:
        rgba = CUP_COLORS_RGBA.get(cfg.cup_color, CUP_COLORS_RGBA['clear_plastic'])
        xml_str, assets = build_bimanual_mjcf(
            cup_xy_lift=cfg.cup_xy_lift,
            cup_rgba=rgba,
            obstacle_xy_lift=cfg.obstacle_xy_lift,
        )
        self.model = mujoco.MjModel.from_xml_string(xml_str, assets)
        self.data = mujoco.MjData(self.model)

        self._left_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'left_arm_joint{i}') for i in range(1, 7)]
        self._right_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'right_arm_joint{i}') for i in range(1, 7)]
        self._left_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self._left_jids]
        self._right_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self._right_jids]

        self._l_g_left_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'left_arm_gripper_left_joint')])
        self._l_g_right_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'left_arm_gripper_right_joint')])
        self._r_g_left_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'right_arm_gripper_left_joint')])
        self._r_g_right_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'right_arm_gripper_right_joint')])

        # Actuator indices
        self._left_act = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'left_arm_joint{i}_servo') for i in range(1, 7)]
        self._right_act = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'right_arm_joint{i}_servo') for i in range(1, 7)]
        self._l_g_act = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'left_arm_gripper_left_joint_servo'),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'left_arm_gripper_right_joint_servo'),
        ]
        self._r_g_act = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'right_arm_gripper_left_joint_servo'),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'right_arm_gripper_right_joint_servo'),
        ]

        cup_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'cup_free')
        self._cup_qpos_adr = int(self.model.jnt_qposadr[cup_jid])
        self._cup_qvel_adr = int(self.model.jnt_dofadr[cup_jid])
        self._cup_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'cup_body'))
        self._l_tcp_site = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'left_tcp_site'))
        self._r_tcp_site = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'right_tcp_site'))

        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        if self.render_images:
            self._renderer = mujoco.Renderer(self.model, height=self.render_size, width=self.render_size)

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None

    def reset(self, cfg: SimEpisodeConfig | None = None, *, init_noise_std: float = 0.0, rng: np.random.Generator | None = None) -> dict:
        if cfg is not None:
            self.cfg = cfg
            self._build_model(cfg)
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self.grasp_held_steps = 0
        self.pour_aligned_steps = 0
        self.max_cup_lift_m = 0.0
        self._cup_init_z = Z_LIFT + TABLE_TOP_Z_LIFT + 0.5 * CUP_HEIGHT

        q_init = INIT_STATE_14.copy()
        if init_noise_std > 0.0:
            gen = rng if rng is not None else np.random.default_rng()
            q_init[:6] += gen.normal(0.0, init_noise_std, size=6)
            q_init[7:13] += gen.normal(0.0, init_noise_std, size=6)
            lo_l, hi_l = self.kin.limits('left', inset=0.055)
            lo_r, hi_r = self.kin.limits('right', inset=0.055)
            q_init[:6] = np.clip(q_init[:6], lo_l, hi_l)
            q_init[7:13] = np.clip(q_init[7:13], lo_r, hi_r)

        self._set_arm_qpos_and_ctrl(q_init)
        for _ in range(15):
            mujoco.mj_step(self.model, self.data)
        self._cup_init_z = float(self.data.xpos[self._cup_body_id, 2])
        return self.get_obs()

    def _set_arm_qpos_and_ctrl(self, q14: np.ndarray) -> None:
        for i, adr in enumerate(self._left_qpos_adr):
            self.data.qpos[adr] = float(q14[i])
            self.data.ctrl[self._left_act[i]] = float(q14[i])
        for i, adr in enumerate(self._right_qpos_adr):
            self.data.qpos[adr] = float(q14[7 + i])
            self.data.ctrl[self._right_act[i]] = float(q14[7 + i])
        lg = float(np.clip(q14[6], 0.0, 1.0)) * GRIPPER_HALF_STROKE
        rg = float(np.clip(q14[13], 0.0, 1.0)) * GRIPPER_HALF_STROKE
        self.data.qpos[self._l_g_left_adr] = lg
        self.data.qpos[self._l_g_right_adr] = -lg
        self.data.qpos[self._r_g_left_adr] = rg
        self.data.qpos[self._r_g_right_adr] = -rg
        self.data.ctrl[self._l_g_act[0]] = lg
        self.data.ctrl[self._l_g_act[1]] = -lg
        self.data.ctrl[self._r_g_act[0]] = rg
        self.data.ctrl[self._r_g_act[1]] = -rg

    def get_state_14(self) -> np.ndarray:
        s = np.empty(14, dtype=np.float64)
        for i, adr in enumerate(self._left_qpos_adr):
            s[i] = self.data.qpos[adr]
        s[6] = np.clip(0.5 * (self.data.qpos[self._l_g_left_adr] - self.data.qpos[self._l_g_right_adr]) / GRIPPER_HALF_STROKE, 0.0, 1.0)
        for i, adr in enumerate(self._right_qpos_adr):
            s[7 + i] = self.data.qpos[adr]
        s[13] = np.clip(0.5 * (self.data.qpos[self._r_g_left_adr] - self.data.qpos[self._r_g_right_adr]) / GRIPPER_HALF_STROKE, 0.0, 1.0)
        return s

    def get_cup_pose_lift(self) -> tuple[np.ndarray, float]:
        """Return `(cup_center_lift_m [3], cup_tilt_deg)`."""
        pos_w = self.data.xpos[self._cup_body_id].copy()
        pos_lift = pos_w - np.array([0.0, 0.0, Z_LIFT])
        rot_w = self.data.xmat[self._cup_body_id].reshape(3, 3)
        z_up = float(np.clip(rot_w[2, 2], -1.0, 1.0))
        tilt_deg = float(np.degrees(np.arccos(z_up)))
        return pos_lift, tilt_deg

    def get_tcp_positions_lift(self) -> tuple[np.ndarray, np.ndarray]:
        pl = self.data.site_xpos[self._l_tcp_site].copy() - np.array([0.0, 0.0, Z_LIFT])
        pr = self.data.site_xpos[self._r_tcp_site].copy() - np.array([0.0, 0.0, Z_LIFT])
        return pl, pr

    def render_cameras(self, *, include_depth: bool = False) -> dict[str, np.ndarray]:
        if self._renderer is None:
            return {}
        imgs = {}
        self._renderer.disable_depth_rendering()
        for key, cam_name in (('front', 'head_cam'), ('left', 'left_wrist_cam'), ('right', 'right_wrist_cam')):
            self._renderer.update_scene(self.data, camera=cam_name)
            imgs[key] = self._renderer.render().copy()
        if include_depth:
            self._renderer.enable_depth_rendering()
            self._renderer.update_scene(self.data, camera='head_cam')
            imgs['front_depth_m'] = self._renderer.render().copy()
            self._renderer.disable_depth_rendering()
        return imgs

    def localize_cup_from_depth(self, depth_m: np.ndarray, *, exclude_xy: tuple[float, float] | None = None) -> np.ndarray | None:
        """Color-agnostic 3D cup localization in `lift_link` from MuJoCo `head_cam` depth buffer."""
        cam_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, 'head_cam'))
        cam_pos = self.data.cam_xpos[cam_id].copy()
        cam_mat = self.data.cam_xmat[cam_id].reshape(3, 3)  # columns are camera +X, +Y, +Z (looks along -Z)
        fovy_rad = np.deg2rad(float(self.model.cam_fovy[cam_id]))
        h, w = depth_m.shape
        fy = 0.5 * h / np.tan(0.5 * fovy_rad)
        fx = fy
        cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)

        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        z = depth_m.astype(np.float64)
        valid = np.isfinite(z) & (z > 0.15) & (z < 2.2)
        if not np.any(valid):
            return None
        # MuJoCo camera frame: +X right, +Y up (so -(v - cy)), -Z forward
        x_c = (u[valid] - cx) * z[valid] / fx
        y_c = -(v[valid] - cy) * z[valid] / fy
        z_c = -z[valid]
        pts_c = np.stack([x_c, y_c, z_c], axis=-1)
        pts_w = pts_c @ cam_mat.T + cam_pos
        pts_lift = pts_w - np.array([0.0, 0.0, Z_LIFT], dtype=np.float64)

        # Keep tabletop cup-height slice above table and inside workspace ROI, excluding robot arm links
        mask = (
            (pts_lift[:, 0] > 0.56) & (pts_lift[:, 0] < 0.92)
            & (pts_lift[:, 1] > -0.22) & (pts_lift[:, 1] < 0.22)
            & (pts_lift[:, 2] > TABLE_TOP_Z_LIFT + 0.012)
            & (pts_lift[:, 2] < TABLE_TOP_Z_LIFT + CUP_HEIGHT + 0.010)
        )
        if exclude_xy is not None:
            ex, ey = float(exclude_xy[0]), float(exclude_xy[1])
            mask &= (np.hypot(pts_lift[:, 0] - ex, pts_lift[:, 1] - ey) > 0.065)
        pts = pts_lift[mask]
        if len(pts) < 15:
            return None

        # Exclude robot right-arm links/gripper points using proprioceptive link positions (self-masking)
        # so the approaching arm never corrupts the RGB-D cup centroid!
        arm_body_names = (
            'right_arm_link4', 'right_arm_link5', 'right_arm_link6',
            'right_arm_gripper_base_link', 'right_arm_gripper_left_link', 'right_arm_gripper_right_link',
        )
        arm_pts_list = []
        for bname in arm_body_names:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                arm_pts_list.append(self.data.xpos[bid] - np.array([0.0, 0.0, Z_LIFT], dtype=np.float64))
        _, pr = self.get_tcp_positions_lift()
        arm_pts_list.append(pr)
        # Interpolate points along forearm->gripper->TCP capsules
        dense_arm = list(arm_pts_list)
        for a, b in zip(arm_pts_list[:-1], arm_pts_list[1:]):
            dense_arm.append(0.5 * (a + b))
        arm_arr = np.asarray(dense_arm, dtype=np.float64)  # [M, 3]
        d_arm = np.min(np.linalg.norm(pts[:, None, :] - arm_arr[None, :, :], axis=-1), axis=1)
        pts = pts[d_arm > 0.072]
        if len(pts) < 12:
            return None

        # Separate cup (height <= TABLE + 0.115) from taller obstacle bottle (height ~0.19)
        full_mask = (
            (pts_lift[:, 0] > 0.56) & (pts_lift[:, 0] < 0.92)
            & (pts_lift[:, 1] > -0.22) & (pts_lift[:, 1] < 0.22)
            & (pts_lift[:, 2] > TABLE_TOP_Z_LIFT + 0.012)
            & (pts_lift[:, 2] < TABLE_TOP_Z_LIFT + 0.22)
        )
        tall_pts = pts_lift[full_mask & (pts_lift[:, 2] > TABLE_TOP_Z_LIFT + CUP_HEIGHT + 0.025)]
        if len(tall_pts) > 10:
            # Exclude robot arm from tall_pts so high arm links don't mask out the cup underneath!
            d_tall_arm = np.min(np.linalg.norm(tall_pts[:, None, :] - arm_arr[None, :, :], axis=-1), axis=1)
            tall_pts = tall_pts[d_tall_arm > 0.080]
        if len(tall_pts) > 10:
            sub_tall = tall_pts[::max(1, len(tall_pts) // 64)]
            d2 = (pts[:, 0:1] - sub_tall[:, 0:1].T) ** 2 + (pts[:, 1:2] - sub_tall[:, 1:2].T) ** 2
            pts = pts[np.min(d2, axis=1) > 0.048 ** 2]
            if len(pts) < 12:
                return None

        # Reject sparse outliers via 2D spatial clustering around densest 4 cm neighborhood
        med_xy = np.median(pts[:, :2], axis=0)
        inliers = np.linalg.norm(pts[:, :2] - med_xy[None, :], axis=1) < 0.055
        if int(np.sum(inliers)) >= 10:
            med_xy = np.median(pts[inliers, :2], axis=0)

        # Pure-geometry cylinder center recovery along horizontal camera ray:
        #   - Opaque cylinder: camera sees front semicircle (ray span ~ R) -> shift by (R - 0.5*span)
        #   - Translucent rim/base: camera sees full ring (ray span ~ 2*R) -> midpoint is already center!
        ray = med_xy - cam_pos[:2]
        ray_norm = float(np.linalg.norm(ray))
        if ray_norm > 1e-6:
            u_ray = ray / ray_norm
            inlier_xy = pts[inliers, :2] if int(np.sum(inliers)) >= 10 else pts[:, :2]
            proj = (inlier_xy - med_xy[None, :]) @ u_ray
            p05, p95 = float(np.percentile(proj, 5)), float(np.percentile(proj, 95))
            span = max(0.0, p95 - p05)
            # Midpoint between front edge and true back edge = front_edge + CUP_RADIUS
            front_edge = p05
            center_shift = front_edge + CUP_RADIUS if span < 1.55 * CUP_RADIUS else 0.5 * (p05 + p95)
            med_xy = med_xy + center_shift * u_ray
        return np.array([med_xy[0], med_xy[1], TABLE_TOP_Z_LIFT + 0.5 * CUP_HEIGHT], dtype=np.float64)

    def get_obs(self, *, include_depth: bool = False) -> dict:
        cup_pos, cup_tilt = self.get_cup_pose_lift()
        pl, pr = self.get_tcp_positions_lift()
        return {
            'state': self.get_state_14().astype(np.float32),
            'images': self.render_cameras(include_depth=include_depth),
            'cup_pos_lift': cup_pos,
            'cup_tilt_deg': cup_tilt,
            'left_tcp_lift': pl,
            'right_tcp_lift': pr,
        }

    def step(self, action_14: np.ndarray, *, substeps: int = 16) -> dict:
        """Advance one 30 Hz control step (16 x 2 ms = 32 ms) with joint-limit & velocity clamping."""
        a = np.asarray(action_14, dtype=np.float64).copy()
        lo_l, hi_l = self.kin.limits('left', inset=0.015)
        lo_r, hi_r = self.kin.limits('right', inset=0.015)
        a[:6] = np.clip(a[:6], lo_l, hi_l)
        a[7:13] = np.clip(a[7:13], lo_r, hi_r)

        for i, act_id in enumerate(self._left_act):
            self.data.ctrl[act_id] = float(a[i])
        for i, act_id in enumerate(self._right_act):
            self.data.ctrl[act_id] = float(a[7 + i])
        lg = float(np.clip(a[6], 0.0, 1.0)) * GRIPPER_HALF_STROKE
        rg = float(np.clip(a[13], 0.0, 1.0)) * GRIPPER_HALF_STROKE
        self.data.ctrl[self._l_g_act[0]] = lg
        self.data.ctrl[self._l_g_act[1]] = -lg
        self.data.ctrl[self._r_g_act[0]] = rg
        self.data.ctrl[self._r_g_act[1]] = -rg

        # Optional L4 dynamic mid-reach cup slide
        if (
            self.cfg.dynamic_shift_step is not None
            and self.step_count == self.cfg.dynamic_shift_step
            and self.max_cup_lift_m < 0.015
        ):
            self.data.qpos[self._cup_qpos_adr + 0] += float(self.cfg.dynamic_shift_dxy[0])
            self.data.qpos[self._cup_qpos_adr + 1] += float(self.cfg.dynamic_shift_dxy[1])
            self.data.qvel[self._cup_qvel_adr : self._cup_qvel_adr + 6] = 0.0

        for _ in range(int(substeps)):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        # Update physical task progress metrics
        cup_pos, cup_tilt = self.get_cup_pose_lift()
        pl, pr = self.get_tcp_positions_lift()
        cup_lift = float(self.data.xpos[self._cup_body_id, 2] - self._cup_init_z)
        if cup_tilt < 35.0:
            self.max_cup_lift_m = max(self.max_cup_lift_m, cup_lift)
        dist_r_cup = float(np.linalg.norm(pr - cup_pos))
        if cup_lift >= 0.025 and cup_tilt < 35.0 and dist_r_cup < 0.055:
            self.grasp_held_steps += 1

        # Pouring alignment: module TCP sits near cup_pos + DEFAULT_POUR_REL_OFFSET_M AND left J6 tilted
        s14 = self.get_state_14()
        pour_target = cup_pos + DEFAULT_POUR_REL_OFFSET_M
        pour_xy_err = float(np.linalg.norm(pl[:2] - pour_target[:2]))
        pour_z_err = abs(float(pl[2] - pour_target[2]))
        if (
            cup_lift >= 0.020
            and cup_tilt < 35.0
            and pour_xy_err < 0.045
            and pour_z_err < 0.055
            and abs(float(s14[5])) > 0.65
        ):
            self.pour_aligned_steps += 1

        return self.get_obs()

    def evaluate_success(self) -> dict:
        cup_pos, cup_tilt = self.get_cup_pose_lift()
        grasp_ok = bool(self.max_cup_lift_m >= 0.025 and self.grasp_held_steps >= 8 and cup_tilt < 35.0)
        pour_ok = bool(grasp_ok and self.pour_aligned_steps >= 8)
        return {
            'grasp_success': grasp_ok,
            'pour_success': pour_ok,
            'max_cup_lift_cm': round(self.max_cup_lift_m * 100.0, 2),
            'grasp_held_steps': int(self.grasp_held_steps),
            'pour_aligned_steps': int(self.pour_aligned_steps),
            'final_cup_tilt_deg': round(cup_tilt, 1),
            'final_cup_pos_lift_m': cup_pos.round(4).tolist(),
        }


def _solve_ik_target(kin: X1BimanualKinematics, side: str, q_init: np.ndarray, p_des: np.ndarray, n_iters: int = 25) -> np.ndarray:
    q = q_init.copy()
    for _ in range(n_iters):
        dq, err, _ = kin.single_arm_dgn_step(side, q, p_des, damping=1e-2, max_dq=0.20, joint_inset=0.055)
        q = q + dq
        if err < 5e-4:
            break
    return q


def run_scripted_expert_episode(env: X1BimanualSimEnv, cfg: SimEpisodeConfig, *, rng: np.random.Generator | None = None) -> tuple[list[dict], dict]:
    """Generate one closed-loop physics demonstration using URDF IK for Task 1 or Task 2.

    Returns `(frames, metrics)` where each frame contains `{state, action, images, prompt, stage}`.
    """
    gen = rng if rng is not None else np.random.default_rng()
    obs = env.reset(cfg, init_noise_std=0.012, rng=gen)
    kin = env.kin
    frames: list[dict] = []

    cup_pos = obs['cup_pos_lift'].copy()
    q_cur = obs['state'].astype(np.float64)

    # Approach cleanly along the gripper's actual +X jaw axis at grasp pose so fingers never hit cup laterally!
    p_grasp = cup_pos + np.array([0.0, 0.0, 0.0], dtype=np.float64)
    lift_off = np.asarray(cfg.pour_lift_offset_m, dtype=np.float64)
    if cfg.task == 'bimanual_reposition_pour':
        p_lift = cup_pos + np.array([-0.04, 0.06, 0.075], dtype=np.float64)
    else:
        p_lift = p_grasp + lift_off

    # Solve grasp pose from neutral ready configuration, then back off along its TCP +X axis
    q_r_grasp = _solve_ik_target(kin, 'right', q_cur[7:13], p_grasp)
    t_grasp = kin.fk_tcp('right', q_r_grasp) if hasattr(kin, 'fk_tcp') else kin.fk_and_jacobian('right', q_r_grasp)[0]
    x_dir = t_grasp[:3, 0] if t_grasp.ndim == 2 else np.array([1.0, 0.0, 0.0])
    x_dir_xy = np.array([x_dir[0], x_dir[1], 0.0], dtype=np.float64)
    n_xy = float(np.linalg.norm(x_dir_xy))
    x_dir_xy = x_dir_xy / n_xy if n_xy > 1e-6 else np.array([1.0, 0.0, 0.0])
    p_pre = p_grasp - 0.095 * x_dir_xy + np.array([0.0, 0.0, 0.012], dtype=np.float64)
    q_r_pre = _solve_ik_target(kin, 'right', q_r_grasp, p_pre)
    # Re-refine grasp from q_r_pre so linear joint interpolation moves smoothly straight onto cup
    q_r_grasp = _solve_ik_target(kin, 'right', q_r_pre, p_grasp)
    q_r_lift = _solve_ik_target(kin, 'right', q_r_grasp, p_lift)

    p_pour_l = p_lift + DEFAULT_POUR_REL_OFFSET_M
    q_l_ready = q_cur[:6].copy()
    q_l_above = _solve_ik_target(kin, 'left', q_l_ready, p_pour_l)
    q_l_pour = q_l_above.copy()
    lo_l, hi_l = kin.limits('left', inset=0.055)
    q_l_pour[5] = float(np.clip(q_l_above[5] + 1.15, lo_l[5], hi_l[5]))

    def _emit_segment(q_l_start, q_l_end, q_r_start, q_r_end, g_r_start, g_r_end, n_steps: int, stage: str, prompt: str, sway_amp: float = 0.0):
        nonlocal obs
        for k in range(1, n_steps + 1):
            s = k / float(n_steps)
            s_sm = s * s * (3.0 - 2.0 * s)
            ql = (1.0 - s_sm) * q_l_start + s_sm * q_l_end
            if sway_amp > 0.0:
                ql = ql.copy()
                ql[5] = float(np.clip(ql[5] + sway_amp * np.sin(2.0 * np.pi * s), lo_l[5], hi_l[5]))
            qr = (1.0 - s_sm) * q_r_start + s_sm * q_r_end
            gr = (1.0 - s) * g_r_start + s * g_r_end
            act = np.concatenate([ql, [0.28], qr, [gr]]).astype(np.float32)
            frames.append({
                'state': obs['state'].copy(),
                'action': act.copy(),
                'images': obs['images'],
                'prompt': prompt,
                'stage': stage,
            })
            obs = env.step(act)

    # Phase 1 (grasp_soda_and_cup): left steadies soda water while right approaches, surrounds, closes, and lifts cup
    _emit_segment(q_l_ready, q_l_ready, q_cur[7:13], q_r_pre, 0.95, 0.95, 22, 'grasp_soda_and_cup', PROMPT_GRASP, sway_amp=0.15)
    _emit_segment(q_l_ready, q_l_ready, q_r_pre, q_r_grasp, 0.95, 0.95, 18, 'grasp_soda_and_cup', PROMPT_GRASP, sway_amp=0.10)
    _emit_segment(q_l_ready, q_l_ready, q_r_grasp, q_r_grasp, 0.95, 0.25, 14, 'grasp_soda_and_cup', PROMPT_GRASP, sway_amp=0.0)
    _emit_segment(q_l_ready, q_l_ready, q_r_grasp, q_r_lift, 0.25, 0.25, 18, 'grasp_soda_and_cup', PROMPT_GRASP, sway_amp=0.0)

    # Phase 2 (pour_soda_water): left moves bottle spout above cup rim and tilts J6 to pour
    pour_prompt = PROMPT_REPOS if cfg.task == 'bimanual_reposition_pour' else PROMPT_POUR
    _emit_segment(q_l_ready, q_l_above, q_r_lift, q_r_lift, 0.25, 0.25, 24, 'pour_soda_water', pour_prompt)
    _emit_segment(q_l_above, q_l_pour, q_r_lift, q_r_lift, 0.25, 0.25, 16, 'pour_soda_water', pour_prompt)
    _emit_segment(q_l_pour, q_l_pour, q_r_lift, q_r_lift, 0.25, 0.25, 16, 'pour_soda_water', pour_prompt)

    return frames, env.evaluate_success()
