"""Integration tests for BKFS in x1_inference (controller, RGB-D localizer, GUI, and RTC policy)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from x1_inference.bkfs_depth import CupTrackFilter, default_color_from_lift, project_cup_uv_norm
from x1_inference.controller import Controller
from x1_inference.core import defaults, models
from x1_probes.cup_detector_rgbd import (
    DEFAULT_HEAD_DEPTH_INTRINSICS,
    backproject_depth_with_transform,
    detect_cup_3d_from_points,
    mask_robot_arms_from_points,
)
from x1_probes.kinematics_bimanual import X1BimanualKinematics


def test_depth_front_arc_ray_compensation_recovers_true_cylinder_center():
    """A single-view front cylinder arc must recover the true cup center within 1 cm."""
    true_center = np.array([0.78, -0.11, 0.225], dtype=np.float64)
    table_z = 0.160
    radius = 0.042
    cam_pos = np.array([0.16, 0.01, 0.35], dtype=np.float64)

    # Tabletop grid
    gx, gy = np.meshgrid(np.linspace(0.50, 0.92, 45), np.linspace(-0.30, 0.20, 45))
    table_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, table_z)])

    # Front ~160 deg arc of cylinder facing camera (only points with outward normal facing cam)
    ray = true_center[:2] - cam_pos[:2]
    ray_ang = float(np.arctan2(ray[1], ray[0]))
    thetas = np.linspace(ray_ang + np.pi - 1.35, ray_ang + np.pi + 1.35, 36)
    zs = np.linspace(table_z + 0.032, table_z + 0.145, 22)
    th_grid, z_grid = np.meshgrid(thetas, zs)
    cx = true_center[0] + radius * np.cos(th_grid.ravel())
    cy = true_center[1] + radius * np.sin(th_grid.ravel())
    cup_pts = np.column_stack([cx, cy, z_grid.ravel()])

    pts = np.vstack([table_pts, cup_pts])
    det = detect_cup_3d_from_points(pts, camera_pos_lift=cam_pos)
    assert det is not None
    xy_err_m = float(np.linalg.norm(det.center_lift_m[:2] - true_center[:2]))
    z_err_m = abs(float(det.center_lift_m[2] - true_center[2]))
    assert xy_err_m < 0.010, f'front-arc XY error too large: {xy_err_m * 100:.2f} cm'
    assert z_err_m < 0.010, f'Z error too large: {z_err_m * 100:.2f} cm'
    assert abs(det.radius_est_m - radius) < 0.012


def test_arm_self_masking_removes_forearm_points_and_keeps_cup():
    kin = X1BimanualKinematics()
    state_14 = np.zeros(14, dtype=np.float64)
    state_14[0:6] = [0.2, 1.4, -1.2, 0.0, 0.4, 0.0]
    state_14[7:13] = [-0.2, 1.3, -1.1, 0.0, 0.4, 0.0]
    t_l, _ = kin.fk_and_jacobian('left', state_14[0:6])
    p_left_tcp = t_l[:3, 3]

    arm_noise = p_left_tcp[None, :] + np.random.default_rng(0).normal(0.0, 0.02, size=(80, 3))
    cup_cloud = np.array([0.82, -0.15, 0.22])[None, :] + np.random.default_rng(1).normal(0.0, 0.01, size=(60, 3))
    pts = np.vstack([arm_noise, cup_cloud])

    masked = mask_robot_arms_from_points(pts, state_14, kin, clear_radius_m=0.115)
    assert len(masked) == len(cup_cloud)
    assert float(np.linalg.norm(np.median(masked, axis=0) - np.array([0.82, -0.15, 0.22]))) < 0.01


def test_real_recorded_head_depth_backprojection_and_rgb_overlay_projection():
    """Smoke-test real calibrated DaBai depth backprojection + RGB crosshair projection."""
    uv_nom = project_cup_uv_norm([0.733, -0.243, 0.194])
    assert uv_nom is not None
    assert 0.15 <= uv_nom[0] <= 0.95 and 0.15 <= uv_nom[1] <= 0.95, uv_nom
    assert default_color_from_lift().shape == (4, 4)

    sample_depth = Path(os.environ.get('X1_SAMPLE_DEPTH_NPY', ''))
    sample_json = Path(os.environ.get('X1_SAMPLE_DEPTH_JSON', ''))
    if sample_depth.is_file() and sample_json.is_file():
        depth = np.load(sample_depth)
        meta = json.loads(sample_json.read_text())
        assert depth.shape == (DEFAULT_HEAD_DEPTH_INTRINSICS.height, DEFAULT_HEAD_DEPTH_INTRINSICS.width)
        t_mat = np.asarray(meta['transform_target_from_depth'], dtype=np.float64)
        pts = backproject_depth_with_transform(depth, t_mat, stride=4)
        assert len(pts) > 500 and np.isfinite(pts).all()

        # Verify pure-Python uint16 PNG decoder matches OpenCV bit-for-bit (with ROS 12-byte compressedDepth prefix)
        cv2 = pytest.importorskip('cv2')
        from x1_inference.bkfs_depth_worker import _decode_png_grayscale_pure
        ok, enc = cv2.imencode('.png', depth.astype(np.uint16))
        assert ok
        ros_compressed = b'\x00' * 12 + enc.tobytes()
        decoded = _decode_png_grayscale_pure(ros_compressed)
        np.testing.assert_array_equal(decoded, depth.astype(np.uint16))


def test_controller_bkfs_observation_routing_and_safety():
    settings = defaults()
    ctrl = Controller(settings)
    obs = {
        'state': np.zeros(14, dtype=np.float32),
        'images': {},
        'prompt': '[both arms] grasp the soda water with the left hand and the cup with the right hand',
    }
    # Default off -> exact untouched observation (no bkfs key)
    out_off = ctrl._prepare_observation(obs, ('left', 'right'))
    assert 'bkfs' not in out_off and 'rtc' not in out_off

    # Enable BKFS -> attaches bkfs dict and suppresses EXPO
    ctrl.settings['bkfs_mode'] = 'bkfs_t05'
    ctrl.settings['bkfs_cup_xyz'] = [0.733, -0.243, 0.194]
    ctrl.settings['bkfs_pour_rel_xyz'] = [0.025, 0.080, 0.138]
    ctrl.settings['expo_live'] = True
    assert ctrl._bkfs_enabled() is True
    assert ctrl._expo_enabled() is False

    out_sync = ctrl._prepare_observation(obs, ('left', 'right'))
    assert out_sync['bkfs']['mode'] == 'bkfs_t05'
    assert out_sync['bkfs']['cup_xyz_m'] == [0.733, -0.243, 0.194]
    assert out_sync['bkfs']['pour_rel_xyz_m'] == [0.025, 0.080, 0.138]
    assert out_sync['bkfs']['fps'] == pytest.approx(float(ctrl.settings['fps']))
    assert 'expo_samples' not in out_sync

    # Left-only grasp RTC (dims=7) AND full 14-D RTC both carry bkfs cleanly
    req_left = {'session': 's', 'request_id': 1, 'k0': 0, 'delay': 2, 'execute': 5, 'dims': 7}
    out_rtc7 = ctrl._prepare_observation(obs, ('left', 'right'), rtc=req_left)
    assert out_rtc7['rtc']['dims'] == 7 and out_rtc7['bkfs']['mode'] == 'bkfs_t05'

    req_full = {'session': 's', 'request_id': 2, 'k0': 5, 'delay': 3, 'execute': 10}
    out_rtc14 = ctrl._prepare_observation(obs, ('left', 'right'), rtc=req_full)
    assert out_rtc14['rtc'] == req_full and out_rtc14['bkfs']['mode'] == 'bkfs_t05'

    # Server capability, mutual exclusion, & workspace validation inside start()
    ctrl.client = SimpleNamespace()
    ctrl.metadata = {'robot_type': 'quanta_x1', 'action_mode': 'absolute', 'dimension': 14, 'adapt_to_pi': False}
    with pytest.raises(ValueError, match='BKFS 空间引导与 EXPO 不可同时开启'):
        ctrl.start(obs['prompt'], ('left', 'right'), live=False, once=True)

    ctrl.settings['expo_live'] = False
    with pytest.raises(ValueError, match='未启用 BKFS'):
        ctrl.start(obs['prompt'], ('left', 'right'), live=False, once=True)

    ctrl.metadata['bkfs'] = {'supported': True}
    ctrl.settings['bkfs_cup_xyz'] = [2.5, 0.0, 0.22]
    with pytest.raises(ValueError, match='安全桌面工作区'):
        ctrl.start(obs['prompt'], ('left', 'right'), live=False, once=True)

    ctrl.settings['bkfs_cup_xyz'] = [0.733, -0.243, 0.194]
    ctrl.settings['bkfs_pour_rel_xyz'] = [0.40, 0.076, 0.135]
    with pytest.raises(ValueError, match='倒水相对偏移'):
        ctrl.start(obs['prompt'], ('left', 'right'), live=False, once=True)


def test_cup_track_filter_ema_dynamic_shift_and_grasp_latch():
    flt = CupTrackFilter([0.76, 0.00, 0.18])
    # 1. Small 1 cm shift -> smooth EMA update immediately
    changed, xyz, tag = flt.update(np.array([0.77, 0.00, 0.18]))
    assert changed and tag == 'ema' and 0.763 < xyz[0] < 0.768

    # 2. Single-frame spurious 10 cm glitch -> rejected / pending confirmation
    changed, xyz_before, tag = flt.update(np.array([0.76, -0.11, 0.18]))
    assert not changed and tag == 'pending_confirm'
    # If next frame goes back near old position, glitch is discarded
    changed, _, tag = flt.update(np.array([0.765, 0.00, 0.18]))
    assert changed and tag == 'ema'

    # 3. Genuine 10 cm L4 dynamic slide (2 consecutive agreeing frames) -> snaps cleanly!
    c1, _, t1 = flt.update(np.array([0.76, -0.10, 0.18]))
    c2, xyz_new, t2 = flt.update(np.array([0.762, -0.103, 0.18]))
    assert (not c1 and t1 == 'pending_confirm') and (c2 and t2 == 'dynamic_shift')
    assert abs(xyz_new[1] - (-0.1015)) < 0.005

    # 4. Near-field proximity (<= 24 cm) pauses updates without permanently latching
    ok, _ = flt.check_guard(stage='grasp_soda_and_cup', right_tcp=np.array([0.72, -0.10, 0.18]), right_grip=0.90, right_opened=True)
    assert not ok and not flt.latched

    # 4b. Camera-ray viewing-corridor guard pauses diagonal occlusion even beyond 24 cm
    ray_flt = CupTrackFilter([0.845, 0.102, 0.218])
    cam_pos = np.array([0.202, 0.0, 0.511])
    # Resting right arm well off the viewing ray -> allowed
    ok_clear, _ = ray_flt.check_guard(
        stage='grasp_soda_and_cup',
        right_tcp=np.array([0.40, -0.25, 0.34]),
        right_grip=0.90,
        right_opened=True,
        cam_pos=cam_pos,
    )
    assert ok_clear and not ray_flt.latched
    # Diagonal approach crossing camera->cup ray at dist_3d ~30 cm (> 24 cm) but ray_dist ~9 cm (<= 14 cm) -> paused!
    ok_ray, reason_ray = ray_flt.check_guard(
        stage='grasp_soda_and_cup',
        right_tcp=np.array([0.60, -0.03, 0.33]),
        right_grip=0.90,
        right_opened=True,
        cam_pos=cam_pos,
    )
    assert (not ok_ray) and (not ray_flt.latched) and ('视线走廊' in reason_ray)
    # Close diagonal approach (dist_3d ~21.6 cm) -> paused!
    ok_close, _ = ray_flt.check_guard(
        stage='grasp_soda_and_cup',
        right_tcp=np.array([0.683, -0.016, 0.297]),
        right_grip=0.90,
        right_opened=True,
        cam_pos=cam_pos,
    )
    assert not ok_close and not ray_flt.latched

    # 5. Gripper closing on cup permanently latches cup coordinate
    ok, _ = flt.check_guard(stage='grasp_soda_and_cup', right_tcp=np.array([0.75, -0.10, 0.18]), right_grip=0.30, right_opened=True)
    assert not ok and flt.latched

    # 6. Fresh-acquire mode ignores stale coordinates from previous runs until left arm clears + 2 fresh frames agree
    fresh = CupTrackFilter([0.581, 0.172, 0.22], require_fresh_acquire=True)
    assert not fresh.acquired
    # Even if right_tcp sits right on the stale coordinate, near-field guard must NOT block fresh acquisition!
    ok_low, _ = fresh.check_guard(stage='grasp_soda_and_cup', right_tcp=np.array([0.58, 0.17, 0.22]), right_grip=0.85,
                                  left_tcp=np.array([0.53, 0.00, 0.22]))
    assert not ok_low  # left arm still low blocking cup
    ok_clr, _ = fresh.check_guard(stage='grasp_soda_and_cup', right_tcp=np.array([0.58, 0.17, 0.22]), right_grip=0.85,
                                  left_tcp=np.array([0.54, 0.22, 0.35]))
    assert ok_clr and not fresh.acquired
    c1, _, t1 = fresh.update(np.array([0.82, -0.03, 0.218]))
    c2, xyz_acq, t2 = fresh.update(np.array([0.824, -0.032, 0.218]))
    assert (not c1 and t1 == 'acquiring_confirm') and (c2 and t2 == 'acquired') and fresh.acquired
    assert abs(xyz_acq[0] - 0.822) < 1e-4


def test_gui_bkfs_panel_mutual_exclusion_persistence_and_overlay(tmp_path):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    PyQt5 = pytest.importorskip('PyQt5')
    from PyQt5 import QtGui, QtWidgets as W
    from x1_inference.gui import Window

    app = W.QApplication.instance() or W.QApplication([])
    settings_path = tmp_path / 'settings.json'
    win = Window(settings=defaults(), settings_path=settings_path)
    try:
        assert win.bkfs_mode_combo.currentData() == 'off'
        # Mutual exclusion: enabling BKFS turns off cup_grasp, expo_live, expo_preview, grasp_teleop
        win.cup_grasp.setChecked(True)
        win.expo_live.setChecked(True)
        win.grasp_teleop_check.setChecked(True)
        win.bkfs_mode_combo.setCurrentIndex(win.bkfs_mode_combo.findData('bkfs_t05'))
        assert win.bkfs_mode_combo.currentData() == 'bkfs_t05'
        assert not win.cup_grasp.isChecked()
        assert not win.expo_live.isChecked()
        assert not win.expo_preview.isChecked()
        assert not win.grasp_teleop_check.isChecked()
        # Head RGB stays clean (no crosshair) until an explicit manual「RGB-D 3D 定位」
        assert win.cameras['head']._overlay is None

        # Simulate depth detection completion
        win.worker_done('bkfs_detect', {
            'status': 'ok',
            'cup_xyz_m': [0.785, -0.095, 0.224],
            'table_z_m': 0.159,
            'radius_cm': 4.1,
            'height_cm': 11.2,
            'point_count': 310,
            't_color_lift': default_color_from_lift().tolist(),
        })
        assert abs(win.bkfs_cup_x.value() - 0.785) < 1e-4
        assert abs(win.bkfs_cup_y.value() - (-0.095)) < 1e-4
        assert abs(win.bkfs_cup_z.value() - 0.224) < 1e-4

        # Settings persisted cleanly
        saved = json.loads(settings_path.read_text())
        assert saved['bkfs_mode'] == 'bkfs_t05'
        assert saved['bkfs_vision_mode'] == 'lingbot_yolo26'
        assert saved['bkfs_cup_xyz'] == [0.785, -0.095, 0.224]
        assert saved['bkfs_pour_rel_xyz'] == [0.021, 0.076, 0.135]

        # Switching vision localization between LingBot+YOLO26 and pure LingBot persists immediately
        assert win.bkfs_vision_combo.currentData() == 'lingbot_yolo26'
        win.bkfs_vision_combo.setCurrentIndex(win.bkfs_vision_combo.findData('lingbot'))
        assert win.controller.settings['bkfs_vision_mode'] == 'lingbot'
        assert json.loads(settings_path.read_text())['bkfs_vision_mode'] == 'lingbot'
        win.bkfs_vision_combo.setCurrentIndex(win.bkfs_vision_combo.findData('lingbot_yolo26'))
        assert win.controller.settings['bkfs_vision_mode'] == 'lingbot_yolo26'

        # Editing pour offset spinboxes updates controller & persists immediately without restarting server
        win.bkfs_pour_dx.setValue(0.028)
        win.bkfs_pour_dy.setValue(0.082)
        win.bkfs_pour_dz.setValue(0.140)
        assert win.controller.settings['bkfs_pour_rel_xyz'] == [0.028, 0.082, 0.140]
        assert json.loads(settings_path.read_text())['bkfs_pour_rel_xyz'] == [0.028, 0.082, 0.140]
        win.reset_bkfs_pour_rel()
        assert win.controller.settings['bkfs_pour_rel_xyz'] == [0.021, 0.076, 0.135]

        # Test OverlayCameraPane painting onto a real QPixmap (shown only when idle after explicit detect)
        head_pane = win.cameras['head']
        head_pane.pixmap = QtGui.QPixmap(320, 180)
        head_pane.pixmap.fill(QtGui.QColor('#1e293b'))
        win._update_bkfs_head_overlay()
        assert head_pane._overlay is not None
        head_pane.rescale()
        assert head_pane.image.pixmap() is not None and not head_pane.image.pixmap().isNull()

        # Overlay hides automatically while running (live LingBot-Depth tracking stays unobtrusive)
        win.controller.running = True
        win._update_bkfs_head_overlay()
        assert head_pane._overlay is None
        win.controller.running = False
        win._update_bkfs_head_overlay()
        assert head_pane._overlay is not None

        # Turning on EXPO resets BKFS back to off (overlay clears once detect info is reset)
        win.bkfs_detect_info = None
        win.expo_live.setChecked(True)
        assert win.bkfs_mode_combo.currentData() == 'off'
        assert head_pane._overlay is None
    finally:
        win.timer.stop()
        win.closed = True
        win.close()
        app.processEvents()


def test_rtc_policy_bkfs_fake_model_exact_seam_and_stage_passthrough(tmp_path):
    """Verify X1RtcPolicy BKFS integration on CPU with a deterministic synthetic denoiser."""
    torch = pytest.importorskip('torch')
    from x1_inference.rtc_policy import X1RtcPolicy
    from x1_probes.bkfs_runtime import BkfsRuntime

    arm_models = models()
    q01 = np.r_[arm_models['left'].limits[:, 0] - 0.1, 0.0, arm_models['right'].limits[:, 0] - 0.1, 0.0]
    q99 = np.r_[arm_models['left'].limits[:, 1] + 0.1, 1.0, arm_models['right'].limits[:, 1] + 0.1, 1.0]
    (tmp_path / 'assets').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'assets' / 'norm_stats.json').write_text(
        json.dumps({'norm_stats': {'actions': {'q01': q01.tolist(), 'q99': q99.tolist()}}}),
        encoding='utf-8',
    )

    rt = BkfsRuntime(tmp_path, 'cpu')
    horizon, total_dims = 50, 32
    state_mid = np.r_[
        np.mean(arm_models['left'].limits, axis=1), 0.2,
        np.mean(arm_models['right'].limits, axis=1), 0.9,
    ].astype(np.float32)

    class FakeModel:
        config = SimpleNamespace(action_horizon=horizon, action_dim=total_dims)
        def requires_grad_(self, _): pass
        def sample_noise(self, shape, device):
            gen = torch.Generator().manual_seed(7)
            return torch.randn(shape, generator=gen, device=device)

    class FakePolicy:
        _model = FakeModel()
        metadata = {'dimension': 14}
        def _sample_actions(self, device, obs, **kwargs):
            # Constant zero-velocity stock flow from state_mid
            x = torch.zeros((1, horizon, total_dims), dtype=torch.float32)
            x[0, :, :14] = torch.from_numpy(rt.norm_bridge.normalize(state_mid).astype(np.float32))
            return x
        def infer(self, obs, noise=None):
            fake_obs = SimpleNamespace(state=torch.from_numpy(np.asarray(obs['state'], dtype=np.float32))[None])
            out = self._sample_actions('cpu', fake_obs, **({'noise': noise} if noise is not None else {}))
            acts = rt.norm_bridge.unnormalize(out[0].detach().cpu().numpy()).astype(np.float32)
            return {'actions': acts}

    from x1_inference import rtc_policy as rp
    orig_denoiser = rp.model_denoiser
    base_norm = torch.from_numpy(rt.norm_bridge.normalize(state_mid).astype(np.float32))
    target_x = torch.zeros((1, horizon, total_dims), dtype=torch.float32)
    target_x[0, :, :14] = base_norm
    rp.model_denoiser = lambda model, obs, batch=1: (lambda x, t: (x - target_x) / torch.clamp(t[:, None, None], min=1e-3))
    try:
        policy = X1RtcPolicy(FakePolicy(), action_dims=14)
        policy.bkfs_runtime = rt

        # 1. Unsteered stage (place_soda_and_cup) passes through untouched
        place_prompt = '[both arms] place the cup on the tray, put the soda water back on the left, and return'
        r_place_off = policy.infer({'state': state_mid, 'prompt': place_prompt})
        r_place_bkfs = policy.infer({
            'state': state_mid,
            'prompt': place_prompt,
            'bkfs': {'mode': 'bkfs_t05', 'stage': 'place_soda_and_cup', 'cup_xyz_m': [0.733, -0.243, 0.194]},
        })
        np.testing.assert_array_equal(r_place_off['actions'], r_place_bkfs['actions'])
        assert r_place_bkfs['bkfs']['active'] is False

        # 1b. Grasp with cup_acquired=False (waiting for fresh visual lock) passes through untouched
        grasp_prompt = '[both arms] grasp the soda water with the left hand and the cup with the right hand'
        r_wait = policy.infer({
            'state': state_mid,
            'prompt': grasp_prompt,
            'bkfs': {'mode': 'bkfs_t05', 'stage': 'grasp_soda_and_cup', 'cup_xyz_m': [0.58, 0.17, 0.22], 'cup_acquired': False},
        })
        assert r_wait['bkfs']['active'] is False and r_wait['bkfs']['reason'] == 'waiting_cup_lock'

        # 2. Chained left-only grasp RTC (dims=7, soft_inpaint) + BKFS grasp_right_pregrasp
        for mode in ('bkfs_t05', 'bkfs_full10', 'posthoc_fullconv'):
            r1 = policy.infer({
                'state': state_mid,
                'prompt': grasp_prompt,
                'rtc': {'session': f'gr-{mode}', 'request_id': 1, 'k0': 0, 'delay': 4, 'execute': 10,
                        'method': 'inpaint', 'blend_steps': 16, 'dims': 7},
                'bkfs': {'mode': mode, 'stage': 'grasp_soda_and_cup', 'cup_xyz_m': [0.733, -0.243, 0.194], 'standoff': False},
            })
            r2 = policy.infer({
                'state': state_mid,
                'prompt': grasp_prompt,
                'rtc': {'session': f'gr-{mode}', 'request_id': 2, 'prev_request_id': 1, 'k0': 5, 'delay': 4,
                        'execute': 10, 'method': 'inpaint', 'blend_steps': 16, 'dims': 7},
                'bkfs': {'mode': mode, 'stage': 'grasp_soda_and_cup', 'cup_xyz_m': [0.733, -0.243, 0.194], 'standoff': False},
            })
            assert r2['rtc']['applied'] is True and r2['rtc']['dims'] == 7
            assert r2['bkfs']['active'] is True and r2['bkfs']['corridor_start_k'] == 0
            # Left arm frozen prefix (0..3, dims 0..6) equals r1 shifted by k0=5 to machine precision!
            left_seam = float(np.max(np.abs(r2['actions'][:4, :7] - r1['actions'][5:9, :7])))
            assert left_seam < 1e-5, (mode, left_seam)
            assert r2['bkfs']['end_err_cm'] < 2.0, (mode, r2['bkfs'])
            # Must NEVER trigger condition_chunk false truncation and must obey C2 smoothness!
            from x1_inference.chunk_trajectory import condition_chunk
            _, cond_rep = condition_chunk(r2['actions'], 14, None, free_start=0)
            assert cond_rep['valid_prefix'] == horizon, (mode, cond_rep)
            r_d2 = float(np.max(np.abs(np.diff(r2['actions'][:, 7:13], n=2, axis=0))))
            assert r_d2 <= 0.0040, (mode, r_d2)

        # 3. Chained full 14-D soft-inpaint RTC + BKFS bimanual_pour_relative
        # Verify calibrated soda-water pour offset + right-arm height/pitch leveling ceilings + zero right_mobility
        _, tgt_pour, _ = rt.resolve_request({'mode': 'bkfs_t05', 'stage': 'pour_soda_water'}, '', state_mid)
        assert tgt_pour.right_mobility == pytest.approx(0.0)
        assert tgt_pour.pour_rel_xyz_m == pytest.approx((0.021, 0.076, 0.135))
        assert tgt_pour.right_max_z_m == pytest.approx(0.288)
        assert tgt_pour.right_max_pitch_rad == pytest.approx(-0.095)

        pour_prompt = '[both arms] lift both and pour the soda water into the cup'
        for mode in ('bkfs_t05', 'bkfs_full10', 'posthoc_fullconv'):
            p1 = policy.infer({
                'state': state_mid,
                'prompt': pour_prompt,
                'rtc': {'session': f'pr-{mode}', 'request_id': 1, 'k0': 0, 'delay': 4, 'execute': 10,
                        'method': 'inpaint', 'blend_steps': 20},
                'bkfs': {'mode': mode, 'stage': 'pour_soda_water', 'bimanual_pour': True},
            })
            p2 = policy.infer({
                'state': state_mid,
                'prompt': pour_prompt,
                'rtc': {'session': f'pr-{mode}', 'request_id': 2, 'prev_request_id': 1, 'k0': 5, 'delay': 4,
                        'execute': 10, 'method': 'inpaint', 'blend_steps': 20},
                'bkfs': {'mode': mode, 'stage': 'pour_soda_water', 'bimanual_pour': True},
            })
            assert p2['rtc']['applied'] is True
            assert p2['bkfs']['active'] is True and p2['bkfs']['corridor_start_k'] == 4
            full_seam = float(np.max(np.abs(p2['actions'][:4, :14] - p1['actions'][5:9, :14])))
            assert full_seam < 1e-5, (mode, full_seam)
            assert p2['bkfs']['end_err_cm'] < p2['bkfs']['anchor_dist_cm'] - 15.0, (mode, p2['bkfs'])
            _, cond_p = condition_chunk(p2['actions'], 14, None, free_start=4)
            assert cond_p['valid_prefix'] == horizon, (mode, cond_p)
            # Check C2 smoothness ACROSS the frozen->free seam (k=2..49), verifying no unsteered V-dip!
            l_d2_across = float(np.max(np.abs(np.diff(p2['actions'][2:, :5], n=2, axis=0))))
            assert l_d2_across <= 0.0045, (mode, l_d2_across)

        # 4. Chained full 14-D soft-inpaint RTC + BKFS grasp (exact right-arm seam & no V-dip!)
        t1 = policy.infer({
            'state': state_mid,
            'prompt': grasp_prompt,
            'rtc': {'session': 'gr14', 'request_id': 1, 'k0': 0, 'delay': 6, 'execute': 10,
                    'method': 'inpaint', 'blend_steps': 18},
            'bkfs': {'mode': 'bkfs_t05', 'stage': 'grasp_soda_and_cup', 'cup_xyz_m': [0.733, -0.243, 0.194], 'standoff': True},
        })
        t2 = policy.infer({
            'state': state_mid,
            'prompt': grasp_prompt,
            'rtc': {'session': 'gr14', 'request_id': 2, 'prev_request_id': 1, 'k0': 10, 'delay': 6,
                    'execute': 10, 'method': 'inpaint', 'blend_steps': 18},
            'bkfs': {'mode': 'bkfs_t05', 'stage': 'grasp_soda_and_cup', 'cup_xyz_m': [0.733, -0.243, 0.194], 'standoff': True},
        })
        assert t2['rtc']['applied'] is True and t2['rtc']['dims'] is None
        assert t2['bkfs']['corridor_start_k'] == 6
        gr14_seam = float(np.max(np.abs(t2['actions'][:6, :14] - t1['actions'][10:16, :14])))
        assert gr14_seam < 1e-5, gr14_seam
        r_d2_across = float(np.max(np.abs(np.diff(t2['actions'][4:, 7:13], n=2, axis=0))))
        assert r_d2_across <= 0.0045, r_d2_across
    finally:
        rp.model_denoiser = orig_denoiser


def test_bridge_stage_entry_c2_smooth_and_gripper_discrete():
    from x1_inference.chunk_trajectory import bridge_stage_entry

    anchor = np.zeros(14, dtype=float)
    anchor[6], anchor[13] = 0.0, 1.0
    new = np.tile(np.full(14, 0.20, dtype=float), (30, 1))
    new[:, 6] = 0.05
    new[:, 13] = 0.95

    bridged = bridge_stage_entry(anchor, new, transition=12)
    # Row 0 matches anchor on all 12 joints (zero step jump into Ruckig), grippers untouched!
    joint_cols = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    np.testing.assert_allclose(bridged[0, joint_cols], anchor[joint_cols], atol=1e-12)
    np.testing.assert_allclose(bridged[:, 6], 0.05, atol=1e-12)
    np.testing.assert_allclose(bridged[:, 13], 0.95, atol=1e-12)
    # Strictly convex (no overshoot) and exact match after transition
    assert float(np.min(bridged[:, joint_cols])) >= -1e-12
    assert float(np.max(bridged[:, joint_cols])) <= 0.20 + 1e-12
    np.testing.assert_allclose(bridged[12:, joint_cols], new[12:, joint_cols], atol=1e-12)
    # Smooth C2 step & acceleration bounds
    d1 = float(np.max(np.abs(np.diff(bridged[:, joint_cols], axis=0))))
    d2 = float(np.max(np.abs(np.diff(bridged[:, joint_cols], n=2, axis=0))))
    assert d1 < 0.035 and d2 < 0.010, (d1, d2)

    # Large 0.58 rad BKFS grasp->pour transition bridged cleanly below the 0.10 rad/step limit
    new_big = np.tile(np.full(14, 0.58, dtype=float), (30, 1))
    bridged_big = bridge_stage_entry(anchor, new_big, transition=14)
    np.testing.assert_allclose(bridged_big[0, joint_cols], anchor[joint_cols], atol=1e-12)
    assert float(np.max(np.abs(np.diff(bridged_big[:, joint_cols], axis=0)))) < 0.085


def test_right_arm_pour_leveling_fixes_high_shake_exit_without_touching_nominal():
    torch = pytest.importorskip('torch')
    from x1_probes.flow_steering import SteeringTarget, apply_kinematic_dgn_chunk, apply_kinematic_dgn_gpu, _prepare_corridor_gpu
    from x1_probes.kinematics_bimanual import DEFAULT_TCP_OFFSET, TorchBimanualKinematics

    kin = X1BimanualKinematics()
    tkin = TorchBimanualKinematics(kin, 'cpu')

    # 1. Exact 062854 shake_end state (R_z=0.374 m, R_pitch=-0.3 deg) -> must lower R_z <= 0.285 m and pitch <= -5.0 deg!
    q_high = np.array([-0.271, 0.806, -1.079, 0.413, 0.097, -0.086, 0.2,
                       0.545, 1.421, -1.146, -0.280, -0.068, 0.059, 0.35], dtype=np.float64)
    chunk_high = np.tile(q_high[None, :], (50, 1))
    tgt = SteeringTarget(
        mode='bimanual_pour_relative',
        pour_rel_xyz_m=(0.037, 0.136, 0.114),
        left_mobility=1.0,
        right_mobility=0.0,
        right_max_z_m=0.280,
        right_max_pitch_rad=-0.105,
        ramp_steps=10,
        corridor_speed_mps=0.22,
    )
    out_np, diag_np = apply_kinematic_dgn_chunk(chunk_high, q_high, tgt, kin, frozen_steps=0, gain=1.0, n_inner=6)
    tr_np, _ = kin.fk_and_jacobian('right', out_np[-1, 7:13], tcp_offset=DEFAULT_TCP_OFFSET)
    pitch_np = float(np.degrees(np.arcsin(np.clip(-tr_np[2, 0], -1.0, 1.0))))
    assert tr_np[2, 3] <= 0.285 and pitch_np <= -5.0 and diag_np['end_err_m'] < 0.015, (tr_np[:3, 3], pitch_np, diag_np)

    # Same check through PyTorch GPU/CPU path
    corridor = _prepare_corridor_gpu(50, q_high, None, 0, tgt, kin, torch.device('cpu'))
    out_t = apply_kinematic_dgn_gpu(
        torch.tensor(chunk_high[None], dtype=torch.float32), corridor, tgt, tkin, gain=1.0, triton_dgn=None
    )[0].numpy()
    tr_t, _ = kin.fk_and_jacobian('right', out_t[-1, 7:13], tcp_offset=DEFAULT_TCP_OFFSET)
    tl_t, _ = kin.fk_and_jacobian('left', out_t[-1, :6], tcp_offset=DEFAULT_TCP_OFFSET)
    pitch_t = float(np.degrees(np.arcsin(np.clip(-tr_t[2, 0], -1.0, 1.0))))
    rel_err_t = float(np.linalg.norm((tr_t[:3, 3] + np.array(tgt.pour_rel_xyz_m)) - tl_t[:3, 3]))
    assert tr_t[2, 3] <= 0.285 and pitch_t <= -5.0 and rel_err_t < 0.015, (tr_t[:3, 3], pitch_t, rel_err_t)

    # 2. Exact 044457 nominal state (R_z=0.269 m <= 0.280, R_pitch=-8.1 deg <= -6.0 deg) -> exact ZERO leveling delta!
    qr_nom = np.array([[0.437, 1.563, -0.669, -1.041, 0.262, 0.070]], dtype=np.float64)
    qr_lvl_np = kin.right_arm_level_dgn_batch(qr_nom, z_cap=np.array([0.280]), pitch_cap=np.array([-0.105]))
    np.testing.assert_allclose(qr_lvl_np, qr_nom, atol=1e-12)
    qr_lvl_t = tkin.right_arm_level_dgn(
        torch.tensor(qr_nom, dtype=torch.float32),
        z_cap=torch.tensor([0.280], dtype=torch.float32),
        pitch_cap=torch.tensor([-0.105], dtype=torch.float32),
    ).numpy()
    np.testing.assert_allclose(qr_lvl_t, qr_nom, atol=1e-6)


def test_align_depth_to_color_and_front_percentile():
    from x1_probes.cup_detector_rgbd import (
        DEFAULT_HEAD_COLOR_INTRINSICS,
        DEFAULT_HEAD_DEPTH_INTRINSICS,
        align_depth_to_color,
        list_cup_candidates_from_points,
    )

    depth_mm = np.full((400, 640), 900, dtype=np.uint16)
    t_cd = np.eye(4, dtype=np.float64)
    t_cd[:3, 3] = [-0.012, 0.0, -0.002]
    aligned, intr = align_depth_to_color(
        depth_mm, DEFAULT_HEAD_DEPTH_INTRINSICS, DEFAULT_HEAD_COLOR_INTRINSICS, t_cd, out_width=640, out_height=360
    )
    assert aligned.shape == (360, 640) and intr.width == 640 and intr.height == 360
    valid = aligned[aligned > 0.1]
    assert len(valid) > 10000 and abs(float(np.median(valid)) - 0.898) < 0.01

    # Verify front_percentile=5.0 recovers full-rim cylinder center accurately
    true_center = np.array([0.81, 0.00, 0.22], dtype=np.float64)
    table_z = 0.125
    radius = 0.038
    cam_pos = np.array([0.20, 0.0, 0.51], dtype=np.float64)
    gx, gy = np.meshgrid(np.linspace(0.50, 0.92, 40), np.linspace(-0.25, 0.20, 40))
    table_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, table_z)])
    # Full 360-deg rim + front wall (as seen by LingBot-Depth looking down at open cup)
    th = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    zs = np.linspace(table_z + 0.035, table_z + 0.105, 16)
    tg, zg = np.meshgrid(th, zs)
    cup_pts = np.column_stack([true_center[0] + radius * np.cos(tg.ravel()),
                               true_center[1] + radius * np.sin(tg.ravel()), zg.ravel()])
    _, cands = list_cup_candidates_from_points(
        np.vstack([table_pts, cup_pts]),
        camera_pos_lift=cam_pos,
        grasp_height_offset_m=0.095,
        min_ray_radius_m=0.025,
        front_percentile=5.0,
    )
    assert cands and float(np.linalg.norm(cands[0].center_lift_m[:2] - true_center[:2])) < 0.010


def test_compute_approach_waypoint_pullback_and_vertical_lift():
    pytest.importorskip('torch')
    from x1_probes.bkfs_runtime import REAL_FINRAY_GRASP_PULLBACK_M, compute_approach_waypoint

    kin = X1BimanualKinematics()
    cup = (0.815, 0.0, 0.220)
    st_far = np.zeros(14, dtype=np.float64)
    st_far[13] = 0.9

    # Explicit pullback=0.0 -> aims directly at cup center; default uses calibrated 1.2 cm palm clearance
    wp0, _, ph0 = compute_approach_waypoint(cup, st_far, kin, standoff_enabled=False, grasp_pullback_m=0.0)
    assert ph0 == 'grasp'
    np.testing.assert_allclose(wp0, cup, atol=1e-6)

    wp_def, _, _ = compute_approach_waypoint(cup, st_far, kin, standoff_enabled=False)
    assert abs(float(np.linalg.norm(wp_def[:2] - np.array(cup[:2]))) - REAL_FINRAY_GRASP_PULLBACK_M) < 1e-5
    assert abs(float(wp_def[2] - cup[2])) < 1e-6

    # Guard must pause grasp tracking while the left arm is still low near front-center blocking the cup
    flt = CupTrackFilter([0.82, -0.10, 0.22])
    ok_low, _ = flt.check_guard(stage='grasp_soda_and_cup', right_tcp=np.array([0.4, -0.25, 0.34]), right_grip=0.0,
                                left_tcp=np.array([0.52, 0.01, 0.22]))
    assert ok_low is False
    ok_lifted, _ = flt.check_guard(stage='grasp_soda_and_cup', right_tcp=np.array([0.4, -0.25, 0.34]), right_grip=0.0,
                                   left_tcp=np.array([0.54, 0.14, 0.31]))
    assert ok_lifted is True


def _render_synthetic_rgbd_scene(objects):
    """Ray-cast tabletop (z=0.125 m) + vertical cylinders into a (360, 640) calibrated head depth map."""
    from x1_inference.bkfs_depth import _invert_se3, default_color_from_lift
    from x1_probes.cup_detector_rgbd import DEFAULT_HEAD_COLOR_INTRINSICS, DepthIntrinsics

    t_color_lift = default_color_from_lift()
    t_lift_color = _invert_se3(t_color_lift)
    out_w, out_h = 640, 360
    sx = out_w / float(DEFAULT_HEAD_COLOR_INTRINSICS.width)
    sy = out_h / float(DEFAULT_HEAD_COLOR_INTRINSICS.height)
    intr = DepthIntrinsics(
        fx=DEFAULT_HEAD_COLOR_INTRINSICS.fx * sx,
        fy=DEFAULT_HEAD_COLOR_INTRINSICS.fy * sy,
        cx=DEFAULT_HEAD_COLOR_INTRINSICS.cx * sx,
        cy=DEFAULT_HEAD_COLOR_INTRINSICS.cy * sy,
        width=out_w,
        height=out_h,
    )
    table_z = 0.125
    v, u = np.mgrid[0:out_h, 0:out_w]
    rays_cam = np.stack([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, np.ones_like(u, dtype=np.float64)], axis=-1)
    cam_pos = t_lift_color[:3, 3]
    rays_lift = rays_cam @ t_lift_color[:3, :3].T
    denom = np.where(np.abs(rays_lift[..., 2]) > 1e-6, rays_lift[..., 2], np.nan)
    t_plane = (table_z - cam_pos[2]) / denom
    dep_m = np.where((t_plane > 0.25) & (t_plane < 2.2), t_plane, 0.0)
    mask_map = np.zeros((out_h, out_w), dtype=np.uint8)

    for obj in objects:
        cx, cy = obj['xy']
        rad, h_top = obj['r'], obj['h']
        inst_id = int(obj.get('inst_id', 0))
        ox, oy, oz = cam_pos
        dx, dy, dz = rays_lift[..., 0], rays_lift[..., 1], rays_lift[..., 2]
        a = dx * dx + dy * dy
        b = 2.0 * ((ox - cx) * dx + (oy - cy) * dy)
        c = (ox - cx) ** 2 + (oy - cy) ** 2 - rad * rad
        disc = b * b - 4.0 * a * c
        hit = (disc >= 0.0) & (a > 1e-8)
        t1 = np.where(hit, (-b - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * np.maximum(a, 1e-8)), np.inf)
        z1 = oz + t1 * dz
        valid = hit & (t1 > 0.25) & (z1 >= table_z) & (z1 <= table_z + h_top)
        closer = valid & ((dep_m <= 0.0) | (t1 < dep_m))
        dep_m[closer] = t1[closer]
        if inst_id > 0:
            mask_map[closer] = np.uint8(inst_id)

    depth_mm = np.clip(np.round(dep_m * 1000.0), 0.0, 65535.0).astype(np.uint16)
    return depth_mm, mask_map, intr, t_lift_color, table_z


def test_yolo_mask_fusion_rejects_clutter_module_and_bleed_with_sub_cm_accuracy():
    """Zero-shot YOLO26s-seg + LingBot-Depth fusion must reject non-cup clutter, tall modules,
    out-of-workspace background cups, and 2-3 px silhouette bleed while recovering <1 cm XY center."""
    from x1_probes.cup_detector_rgbd import list_cup_candidates_from_points, list_cup_candidates_from_yolo_masks

    true_cup_xy = (0.83, 0.11)
    clutter_xy = (0.76, -0.10)
    # Unoccluded clutter cylinder at prior fools pure geometry, while YOLO omits clutter
    # and even mislabels a tall foreground module (h=0.205 m) and far background cup (X=1.12 m) as 'cup'.
    depth_mm, mask_map, intr, t_lift_color, table_z = _render_synthetic_rgbd_scene([
        {'xy': true_cup_xy, 'r': 0.041, 'h': 0.110, 'inst_id': 1},     # true cup
        {'xy': clutter_xy, 'r': 0.042, 'h': 0.110, 'inst_id': 0},      # non-cup clutter at prior
        {'xy': (0.62, 0.00), 'r': 0.042, 'h': 0.205, 'inst_id': 2},    # tall module mislabeled as 'cup'
        {'xy': (1.12, -0.05), 'r': 0.042, 'h': 0.110, 'inst_id': 3},   # far background cup outside workspace
    ])
    # Simulate 3-px horizontal silhouette bleed around inst_id=1 onto background pixels
    bleed = mask_map == 1
    mask_map[:, 3:] = np.where(bleed[:, :-3] & (mask_map[:, 3:] == 0), np.uint8(1), mask_map[:, 3:])
    mask_map[:, :-3] = np.where(bleed[:, 3:] & (mask_map[:, :-3] == 0), np.uint8(1), mask_map[:, :-3])

    pts_lift = backproject_depth_with_transform(depth_mm, t_lift_color, intrinsics=intr, stride=2)
    _, geom_cands = list_cup_candidates_from_points(
        pts_lift,
        workspace_x=(0.45, 0.95),
        grasp_height_offset_m=0.093,
        camera_pos_lift=t_lift_color[:3, 3],
        prior_xy_lift=clutter_xy,
        min_ray_radius_m=0.025,
        front_percentile=5.0,
        min_points=80,
    )
    # Confirm clutter genuinely fools pure geometry (lands on clutter instead of true_cup_xy)
    assert geom_cands and float(np.linalg.norm(geom_cands[0].center_lift_m[:2] - np.array(clutter_xy))) < 0.02

    yolo_cups = [
        {'id': 3, 'conf': 0.91},
        {'id': 1, 'conf': 0.88},
        {'id': 2, 'conf': 0.72},
    ]
    fused = list_cup_candidates_from_yolo_masks(
        depth_mm,
        mask_map,
        yolo_cups,
        t_lift_color,
        intr,
        table_z,
        workspace_x=(0.45, 0.95),
        grasp_height_offset_m=0.093,
        camera_pos_lift=t_lift_color[:3, 3],
        prior_xy_lift=clutter_xy,
        min_ray_radius_m=0.025,
        front_percentile=5.0,
        min_points=80,
    )
    assert len(fused) == 1
    assert fused[0].yolo_conf == 0.88
    err_xy = float(np.linalg.norm(fused[0].center_lift_m[:2] - np.array(true_cup_xy)))
    assert err_xy < 0.010, f'YOLO+LingBot XY error too large: {err_xy * 100:.2f} cm'


def test_localize_cup_candidates_yolo_primary_and_geometric_fallback():
    from x1_inference.bkfs_depth import _localize_cup_candidates, format_perception_tag

    true_cup_xy = (0.81, -0.10)
    depth_mm, mask_map, intr, t_lift_color, _ = _render_synthetic_rgbd_scene([
        {'xy': true_cup_xy, 'r': 0.041, 'h': 0.108, 'inst_id': 1},
        {'xy': (0.76, 0.00), 'r': 0.042, 'h': 0.108, 'inst_id': 0},
    ])
    pts_lift = backproject_depth_with_transform(depth_mm, t_lift_color, intrinsics=intr, stride=2)
    kin = X1BimanualKinematics()
    perc = {
        'pts_lift': pts_lift,
        'cam_pos_lift': t_lift_color[:3, 3],
        'depth_backend': 'lingbot_v0.5',
        'lingbot_ms': 66.0,
        'height_offset_m': 0.093,
        'min_ray_r_m': 0.025,
        'front_pct': 5.0,
        'depth_mm_dense': depth_mm,
        'scaled_intr': intr,
        't_lift_color': t_lift_color,
        'mask_id_map': mask_map,
        'yolo_cups': [{'id': 1, 'conf': 0.86}],
        'yolo_ms': 4.5,
    }

    # 1. Primary path: YOLO26s-seg fused cleanly and beats clutter at prior
    _, cands_y, mode_y, _ = _localize_cup_candidates(perc, state_14=None, kin=kin, prior_xy_lift=(0.76, 0.00))
    assert mode_y == 'lingbot_yolo26' and len(cands_y) == 1
    assert cands_y[0].yolo_conf == 0.86
    assert float(np.linalg.norm(cands_y[0].center_lift_m[:2] - np.array(true_cup_xy))) < 0.010

    # 2. Automatic fallback when YOLO misses (empty yolo_cups) -> pure 3D geometry still returns valid cup
    perc_miss = dict(perc, mask_id_map=None, yolo_cups=[])
    _, cands_fb, mode_fb, _ = _localize_cup_candidates(perc_miss, state_14=None, kin=kin, prior_xy_lift=(0.76, 0.00))
    assert mode_fb == 'lingbot_geom_fallback' and len(cands_fb) >= 1 and cands_fb[0].yolo_conf is None

    # 2b. Pure LingBot mode (use_yolo_seg=False -> yolo_ms is None) -> loc_mode == 'lingbot_geom'
    perc_pure = dict(perc, mask_id_map=None, yolo_cups=[], yolo_ms=None)
    _, cands_pure, mode_pure, _ = _localize_cup_candidates(perc_pure, state_14=None, kin=kin, prior_xy_lift=(0.76, 0.00))
    assert mode_pure == 'lingbot_geom' and len(cands_pure) >= 1 and cands_pure[0].yolo_conf is None

    # 3. Concise perception tag formatting
    assert format_perception_tag('lingbot_v0.5', 66.0, loc_mode='lingbot_yolo26', yolo_ms=4.5, yolo_conf=0.86) == 'LingBot+YOLO26 66+4ms (cup 0.86)'
    assert format_perception_tag('lingbot_v0.5', 66.0, loc_mode='lingbot_geom_fallback') == 'LingBot 66ms (几何回退)'
    assert format_perception_tag('lingbot_v0.5', 66.0, loc_mode='lingbot_geom') == 'LingBot 66ms'
    assert format_perception_tag('raw_dabai', None) == 'DaBai'


def test_bimanual_corridor_speed_accel_fps_and_c1_continuation():
    pytest.importorskip('torch')
    from x1_probes.flow_steering import SteeringTarget, bimanual_rel_corridor

    tgt = SteeringTarget(mode='bimanual_pour_relative', corridor_speed_mps=0.15, corridor_accel_mps2=0.6, fps=50.0)
    start = np.array([-0.124, 0.250, 0.067])
    goal = np.array([0.021, 0.076, 0.135])
    vm, am = 0.15 / 50.0, 0.6 / 2500.0

    ref = bimanual_rel_corridor(start, goal, 150, tgt)
    path = np.vstack((start, ref))
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1)
    accel = np.linalg.norm(np.diff(path, n=2, axis=0), axis=1)
    assert speed.max() <= vm + 1e-9 and accel.max() <= am + 1e-9
    assert np.linalg.norm(ref[-1] - goal) < 1e-3
    # Straight line: no bulge away from the start->goal segment (old per-joint shaping lifted 9 cm).
    d = (goal - start) / np.linalg.norm(goal - start)
    lateral = np.linalg.norm((path - start) - np.outer((path - start) @ d, d), axis=1)
    assert lateral.max() < 1e-6

    # The same metric speed at 30 Hz rows uses larger per-row steps.
    ref30 = bimanual_rel_corridor(start, goal, 150, SteeringTarget(mode='bimanual_pour_relative', corridor_speed_mps=0.15,
                                                                   corridor_accel_mps2=0.6, fps=30.0))
    assert np.linalg.norm(np.diff(np.vstack((start, ref30)), axis=0), axis=1).max() == pytest.approx(0.15 / 30.0, rel=1e-6)

    # Continuation inherits the frozen prefix velocity (no restart from rest at k = frozen).
    v0 = d * vm
    cont = bimanual_rel_corridor(start, goal, 10, tgt, v0)
    first = cont[0] - start
    assert np.linalg.norm(first - v0) <= am + 1e-9
    assert np.linalg.norm(cont[1] - cont[0]) >= vm - am - 1e-9


def test_resolve_request_bimanual_uses_exec_fps_and_stage_speeds():
    pytest.importorskip('torch')
    from x1_probes.bkfs_runtime import BkfsRuntime, REAL_POUR_CORRIDOR_SPEED_MPS

    rt = BkfsRuntime.__new__(BkfsRuntime)
    rt.kin = X1BimanualKinematics()
    state = np.zeros(14)
    _, pour50, info = rt.resolve_request({'mode': 'bkfs_t05', 'stage': 'pour_soda_water', 'fps': 50}, '', state)
    _, pour30, _ = rt.resolve_request({'mode': 'bkfs_t05', 'stage': 'pour_soda_water'}, '', state)
    assert pour50.fps == pytest.approx(50.0) and pour30.fps == pytest.approx(30.0)
    assert pour50.corridor_speed_mps == pytest.approx(REAL_POUR_CORRIDOR_SPEED_MPS)
    assert pour30.corridor_speed_mps == pytest.approx(REAL_POUR_CORRIDOR_SPEED_MPS)
    assert info['fps'] == pytest.approx(50.0)
    _, custom, _ = rt.resolve_request({'mode': 'bkfs_t05', 'stage': 'pour_soda_water', 'corridor_speed_mps': 0.1}, '', state)
    assert custom.corridor_speed_mps == pytest.approx(0.1)


def test_coordinated_c2_shaping_keeps_joint_direction_when_one_joint_saturates():
    pytest.importorskip('torch')
    from x1_probes.bkfs_runtime import _shape_c2_trajectory

    # Target ramps: joint 0 at 0.037 rad/step (saturates 0.020), joint 1 at 0.018 rad/step.
    k = np.arange(1, 41)[:, None]
    target = np.hstack((0.037 * k, -0.018 * k, np.zeros((40, 3))))
    lo, hi = np.full(5, -5.0), np.full(5, 5.0)
    kw = dict(v_max=np.full(5, 0.020), a_max=np.full(5, 0.0035))
    indep = _shape_c2_trajectory(target, np.zeros(5), np.zeros(5), lo, hi, **kw)
    coord = _shape_c2_trajectory(target, np.zeros(5), np.zeros(5), lo, hi, coordinated=True, **kw)
    ratio_target = -0.018 / 0.037
    ratio_indep = indep[:25, 1] / indep[:25, 0]
    ratio_coord = coord[:25, 1] / coord[:25, 0]
    # Independent limiting lets joint 1 race ahead of joint 0 (path distortion) ...
    assert np.max(np.abs(ratio_indep - ratio_target)) > 0.2
    # ... coordinated limiting keeps the commanded joint-space direction.
    assert np.max(np.abs(ratio_coord - ratio_target)) < 0.02
    steps = np.diff(np.vstack((np.zeros(5), coord)), axis=0)
    assert np.abs(steps).max() <= 0.020 + 1e-12
    assert np.abs(np.diff(steps, axis=0)).max() <= 0.0035 + 1e-12


def test_stage_entry_bridge_has_no_slingshot_on_moving_target():
    from x1_inference.chunk_trajectory import bridge_stage_entry, stage_entry_bridge

    # Replay of stage transition (grasp_soda_and_cup -> pour_soda_water): last sent target is
    # nearly at rest, the new chunk starts 0.086 rad ahead on L_J2 and already moves 0.02 rad/row.
    anchor = np.zeros(14)
    anchor[6] = anchor[13] = 1.0
    rows = np.tile(anchor, (40, 1))
    rows[:, 1] = 0.086 + 0.020 * np.arange(40)
    rows[:, 2] = -0.048 - 0.018 * np.arange(40)
    old = bridge_stage_entry(anchor, rows, transition=12)
    new = stage_entry_bridge(anchor, np.zeros(14), rows)
    old_peak = np.abs(np.diff(np.vstack((anchor, old))[:, :6], axis=0)).max()
    new_steps = np.diff(np.vstack((anchor, new))[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]], axis=0)
    assert old_peak > 0.044                       # the slingshot seen on the robot (2.3 rad/s)
    assert np.abs(new_steps).max() <= 0.032 + 1e-9
    assert np.abs(np.diff(new_steps, axis=0)).max() <= 0.004 + 1e-9
    # Catches up with the chunk within the RTC bridge window and leaves grippers untouched.
    assert np.abs(new[22:, :6] - rows[22:, :6]).max() < 0.01
    np.testing.assert_array_equal(new[:, [6, 13]], rows[:, [6, 13]])

    # A continuing arm keeps moving instead of stalling for a tick at the anchor.
    vel = np.zeros(14)
    vel[1] = 0.015
    cont = stage_entry_bridge(anchor, vel, rows)
    assert cont[0, 1] - anchor[1] >= 0.015 - 1e-9


def test_controller_tail_velocity_reads_executing_chunk():
    from x1_inference.rtc import Chunk

    actions = np.zeros((50, 14))
    actions[:, 1] = 0.01 * np.arange(50)
    pipe = SimpleNamespace(current=Chunk(request_id=1, actions=actions, stamp_ns=0, obs_tick=100, arrival_tick=110,
                                         first_row=10, valid_rows=50))
    pipe.row_for = lambda tick: ((pipe.current, tick - 100) if 10 <= tick - 100 < 50 else None)
    vel = Controller._tail_velocity(pipe, 120)
    assert vel[1] == pytest.approx(0.01) and abs(vel[0]) < 1e-12
    assert Controller._tail_velocity(pipe, 110) is None   # first executable row: no previous row
    assert Controller._tail_velocity(pipe, 200) is None
