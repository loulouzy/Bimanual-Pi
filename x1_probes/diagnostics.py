"""Offline Quantitative Diagnostics on Real X1 pi0.5 Checkpoints.

Runs deterministic-noise inference on real LeRobot v2.1 frames (stage demos & RECAP rollouts)
to quantitatively measure four failure pathologies:
  A. 3D workspace spread of right-hand target grasp & bimanual relative alignment pose (URDF FK).
  B. Appearance / color sensitivity (global hue shift, grayscale, target-region counterfactual tints).
  C. Head-camera spatial sensitivity (horizontal pixel shifts matching OpenPI crop/rot & real moves)
     and modality ablation (head vs wrist drop).
  D. Bimanual proprioceptive shortcut (perturbing ONLY contralateral left-arm state `q_left` while
     keeping all 3 images and `q_right` identical, measuring spurious drift in right-arm actions!).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

from .kinematics_bimanual import DEFAULT_TCP_OFFSET, X1BimanualKinematics


DEFAULT_DEMO_DIR = Path(os.environ.get('X1_DEMO_DATA', str(Path.home() / 'x1_data/lerobot_stage_soda_water')))
DEFAULT_ROLLOUT_DIR = Path(os.environ.get('X1_ROLLOUT_DATA', str(Path.home() / 'x1_data/lerobot_recap_rollouts')))
DEFAULT_CKPT = Path(os.environ.get('X1_CKPT', str(Path.home() / 'x1_checkpoints/x1_stage_soda_water/30000')))
DEFAULT_OUT = Path('outputs/diagnostics.json')


def compute_workspace_spread(kin: X1BimanualKinematics, demo_dir: Path, rollout_dir: Path | None) -> dict:
    """Measure 3D right-arm grasp pose spread and bimanual pour relative offset in lift_link."""
    def _scan(ds_dir: Path, label: str) -> dict:
        tasks = {}
        for line in (ds_dir / 'meta/tasks.jsonl').read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            tasks[int(row['task_index'])] = row['task']

        grasp_pts = []
        grasp_qs = []
        pour_rel_pts = []
        pour_left_pts = []
        pour_right_pts = []
        for p in sorted((ds_dir / 'data').rglob('*.parquet')):
            tbl = pq.read_table(p, columns=['observation.state', 'task_index'])
            states = np.asarray(tbl['observation.state'].to_pylist(), dtype=np.float64)
            tidxs = np.asarray(tbl['task_index'].to_pylist(), dtype=np.int64)

            # Right-hand cup grasp moment: during grasp_soda_and_cup, first frame after opening (>0.72) that closes (<0.55)
            is_grasp = np.array(['grasp the soda water' in tasks.get(int(t), '').lower() for t in tidxs])
            if np.any(is_grasp):
                gr_idx = np.flatnonzero(is_grasp)
                r_grip = states[gr_idx, 13]
                opened = np.flatnonzero(r_grip > 0.72)
                if len(opened):
                    after = gr_idx[opened[0]:]
                    closed = np.flatnonzero(states[after, 13] < 0.55)
                    if len(closed):
                        k = int(after[closed[0]])
                        t_r, _ = kin.fk_and_jacobian('right', states[k, 7:13], tcp_offset=DEFAULT_TCP_OFFSET)
                        grasp_pts.append(t_r[:3, 3])
                        grasp_qs.append(states[k, 7:13])

            # Pouring peak: during pour_soda_water stage, frame with maximum |left J6|
            is_pour = np.array(['lift both and pour' in tasks.get(int(t), '').lower() for t in tidxs])
            if np.any(is_pour):
                p_idx = np.flatnonzero(is_pour)
                k = int(p_idx[int(np.argmax(np.abs(states[p_idx, 5])))])
                t_l, _ = kin.fk_and_jacobian('left', states[k, :6], tcp_offset=DEFAULT_TCP_OFFSET)
                t_r, _ = kin.fk_and_jacobian('right', states[k, 7:13], tcp_offset=DEFAULT_TCP_OFFSET)
                pour_left_pts.append(t_l[:3, 3])
                pour_right_pts.append(t_r[:3, 3])
                pour_rel_pts.append(t_l[:3, 3] - t_r[:3, 3])

        res = {'dataset': label, 'num_grasp_episodes': len(grasp_pts), 'num_pour_episodes': len(pour_rel_pts)}
        if grasp_pts:
            gp = np.asarray(grasp_pts)
            res['right_grasp_xyz_mean_m'] = gp.mean(axis=0).round(4).tolist()
            res['right_grasp_xyz_std_cm'] = (gp.std(axis=0) * 100.0).round(2).tolist()
            res['right_grasp_xyz_span_cm'] = ((gp.max(axis=0) - gp.min(axis=0)) * 100.0).round(2).tolist()
            res['right_grasp_xyz_p05_p95_cm'] = ((np.percentile(gp, 95, axis=0) - np.percentile(gp, 5, axis=0)) * 100.0).round(2).tolist()
        if pour_rel_pts:
            pr = np.asarray(pour_rel_pts)
            res['pour_rel_left_minus_right_mean_m'] = pr.mean(axis=0).round(4).tolist()
            res['pour_rel_left_minus_right_std_cm'] = (pr.std(axis=0) * 100.0).round(2).tolist()
            res['pour_rel_left_minus_right_span_cm'] = ((pr.max(axis=0) - pr.min(axis=0)) * 100.0).round(2).tolist()
        return res

    out = {'demos': _scan(demo_dir, 'soda_water_stage_demos')}
    if rollout_dir is not None and rollout_dir.is_dir():
        out['rollouts'] = _scan(rollout_dir, 'recap_rollouts')
    return out


def _read_video_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open video: {video_path}')
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f'Failed reading frame {frame_idx} from {video_path}')
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def sample_eval_frames(ds_dir: Path, *, max_grasp: int = 12, max_pour: int = 6) -> list[dict]:
    """Sample diverse grasp_soda_and_cup (approach + pre-grasp) and pour_soda_water frames with real video images."""
    tasks = {}
    for line in (ds_dir / 'meta/tasks.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        tasks[int(row['task_index'])] = row['task']

    parquets = sorted((ds_dir / 'data').rglob('*.parquet'))
    grasp_samples: list[dict] = []
    pour_samples: list[dict] = []

    step = max(1, len(parquets) // max(max_grasp, max_pour))
    for pq_path in parquets[::step]:
        ep_name = pq_path.stem  # episode_000000
        chunk_name = pq_path.parent.name  # chunk-000
        tbl = pq.read_table(pq_path, columns=['observation.state', 'action', 'task_index', 'frame_index'])
        states = np.asarray(tbl['observation.state'].to_pylist(), dtype=np.float32)
        actions = np.asarray(tbl['action'].to_pylist(), dtype=np.float32)
        tidxs = np.asarray(tbl['task_index'].to_pylist(), dtype=np.int64)
        fidxs = np.asarray(tbl['frame_index'].to_pylist(), dtype=np.int64)

        def _load_sample(local_i: int, stage_tag: str) -> dict:
            fidx = int(fidxs[local_i])
            imgs = {}
            for cam in ('front', 'left', 'right'):
                vpath = ds_dir / 'videos' / chunk_name / f'observation.images.{cam}' / f'{ep_name}.mp4'
                imgs[cam] = _read_video_frame(vpath, fidx)
            # Ground-truth future 50 steps
            idxs = np.minimum(local_i + np.arange(50), len(actions) - 1)
            gt_chunk = actions[idxs]
            # Also store a same-episode alternate left-arm state ~30 frames shifted for realistic shortcut test
            alt_i = min(len(states) - 1, max(0, local_i + 30))
            return {
                'episode': ep_name,
                'frame_index': fidx,
                'stage': stage_tag,
                'prompt': tasks[int(tidxs[local_i])],
                'state': states[local_i],
                'alt_left_state': states[alt_i, :7].copy(),
                'gt_actions': gt_chunk,
                'images': imgs,
            }

        if len(grasp_samples) < max_grasp:
            gr_idx = np.flatnonzero(['grasp the soda water' in tasks.get(int(t), '').lower() for t in tidxs])
            if len(gr_idx) > 40:
                # Pick pre-grasp approach frame (~20 frames before right gripper closes, or 45% into stage)
                r_grip = states[gr_idx, 13]
                opened = np.flatnonzero(r_grip > 0.72)
                chosen = None
                if len(opened):
                    after = gr_idx[opened[0]:]
                    closed = np.flatnonzero(states[after, 13] < 0.55)
                    if len(closed):
                        close_pos = int(after[closed[0]])
                        chosen = max(int(gr_idx[0]), close_pos - 20)
                if chosen is None:
                    chosen = int(gr_idx[int(len(gr_idx) * 0.45)])
                grasp_samples.append(_load_sample(chosen, 'grasp_pregrasp'))

        if len(pour_samples) < max_pour:
            p_idx = np.flatnonzero(['lift both and pour' in tasks.get(int(t), '').lower() for t in tidxs])
            if len(p_idx) > 30:
                chosen = int(p_idx[int(len(p_idx) * 0.35)])
                pour_samples.append(_load_sample(chosen, 'pour_soda_water'))

        if len(grasp_samples) >= max_grasp and len(pour_samples) >= max_pour:
            break

    return grasp_samples + pour_samples


# ---- Visual perturbations --------------------------------------------------------------------

def apply_hue_shift(img_rgb: np.ndarray, delta_deg: float) -> np.ndarray:
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.int32)
    hsv[..., 0] = (hsv[..., 0] + int(round(delta_deg / 2.0))) % 180
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def apply_grayscale(img_rgb: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return np.stack([g, g, g], axis=-1)


def apply_cup_region_tint(img_rgb: np.ndarray, cam: str, target_rgb: tuple[int, int, int], alpha: float = 0.65) -> np.ndarray:
    """Apply counterfactual opaque/colored tint over the cup interaction ROI in head & right-wrist views.

    Uses luminance-modulated blending so shading/edges remain realistic while changing apparent cup color.
    """
    out = img_rgb.copy().astype(np.float32)
    h, w = out.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    if cam == 'front':
        # Letterboxed 224x224 head view: tray/cup region lies in center horizontal band y in [0.34, 0.56], x in [0.35, 0.58]
        y0, y1 = int(0.32 * h), int(0.56 * h)
        x0, x1 = int(0.34 * w), int(0.58 * w)
        mask[y0:y1, x0:x1] = 1.0
    elif cam == 'right':
        # Right wrist camera: cup sits in lower-center between the two black gripper jaws (excluding dark jaws)
        y0, y1 = int(0.35 * h), int(0.95 * h)
        x0, x1 = int(0.18 * w), int(0.82 * w)
        roi = out[y0:y1, x0:x1]
        lum = roi.mean(axis=-1)
        # Exclude very dark gripper jaw pixels (<55) and bright white wall (>225)
        cup_like = ((lum > 55) & (lum < 225)).astype(np.float32)
        mask[y0:y1, x0:x1] = cup_like
    else:
        return img_rgb

    mask = cv2.GaussianBlur(mask, (7, 7), 0)[..., None]
    lum_norm = np.clip(out.mean(axis=-1, keepdims=True) / 145.0, 0.35, 1.35)
    tint = np.asarray(target_rgb, dtype=np.float32)[None, None, :] * lum_norm
    blended = out * (1.0 - alpha * mask) + tint * (alpha * mask)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def apply_pixel_shift(img_rgb: np.ndarray, dx: int, dy: int = 0) -> np.ndarray:
    m = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    return cv2.warpAffine(img_rgb, m, (img_rgb.shape[1], img_rgb.shape[0]), borderMode=cv2.BORDER_REPLICATE)


# ---- Deterministic policy inference helper ---------------------------------------------------

def load_x1_policy(ckpt_dir: Path, device: str = 'cuda'):
    ckpt_dir = Path(ckpt_dir).resolve()
    repo_root = Path(__file__).resolve().parents[1]
    openpi_src = repo_root / 'third_party/openpi/src'
    openpi_cli = repo_root / 'third_party/openpi/packages/openpi-client/src'
    for p in (str(repo_root), str(openpi_src), str(openpi_cli)):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)
    try:
        from x1_inference.checkpoint import model_profile
        from x1_inference.serve import load_checkpoint

        profile = model_profile(ckpt_dir)
        policy = load_checkpoint(ckpt_dir, device)
        return policy, profile
    except ImportError:
        # Standalone remote fallback (e.g., on a standalone training node without x1_inference)
        from dataclasses import replace
        from types import SimpleNamespace
        from openpi.policies.policy_config import create_trained_policy
        from openpi.training import config as c
        from x1_recap.openpi_recap_adapter import X1RecapTransformFactory

        prof_path = ckpt_dir / 'recap_profile.json'
        prof_dict = json.loads(prof_path.read_text(encoding='utf-8')) if prof_path.is_file() else {}
        asset_id = prof_dict.get('asset_id', 'local/x1_recap_train')
        horizon = int(prof_dict.get('horizon', 50))
        base = c.get_config('pi05_libero')
        data = c.SimpleDataConfig(
            repo_id=asset_id,
            base_config=c.DataConfig(prompt_from_task=True, action_sequence_keys=('action',)),
            data_transforms=X1RecapTransformFactory(dimension=14, advantage_lookup_path=None, uncond_prob=0.0),
        )
        cfg = replace(
            base,
            name=prof_dict.get('config', 'pi05_x1_recap_r1'),
            data=data,
            model=replace(base.model, action_horizon=horizon, discrete_state_input=True, pytorch_compile_mode=None),
        )
        policy = create_trained_policy(cfg, ckpt_dir, pytorch_device=device)
        profile = SimpleNamespace(
            label=prof_dict.get('label', ckpt_dir.parent.name),
            recap=bool(prof_dict.get('recap', True)),
            advantage_prefix=prof_dict.get('advantage_prefix', 'Advantage: positive. '),
            horizon=horizon,
        )
        return policy, profile


def infer_deterministic(policy, state: np.ndarray, images: dict[str, np.ndarray], prompt: str, *, seed: int = 1234) -> np.ndarray:
    """Run stock policy.infer with a fixed noise seed so output diffs reflect ONLY input perturbation."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    res = policy.infer({'state': state.astype(np.float32), 'images': images, 'prompt': prompt})
    return np.asarray(res['actions'], dtype=np.float64)


def run_diagnostics(ckpt_dir: Path, demo_dir: Path, rollout_dir: Path, output_path: Path, *, max_grasp: int = 12, max_pour: int = 6, urdf_path: Path | None = None):
    kin = X1BimanualKinematics(urdf_path) if urdf_path is not None else X1BimanualKinematics()
    print(f'[diag] Computing 3D workspace spread via URDF FK...', flush=True)
    ws = compute_workspace_spread(kin, demo_dir, rollout_dir)

    print(f'[diag] Sampling evaluation frames from {demo_dir.name}...', flush=True)
    samples = sample_eval_frames(demo_dir, max_grasp=max_grasp, max_pour=max_pour)
    print(f'[diag] Loaded {len(samples)} real frames ({sum(s["stage"]=="grasp_pregrasp" for s in samples)} grasp, '
          f'{sum(s["stage"]=="pour_soda_water" for s in samples)} pour)', flush=True)

    print(f'[diag] Loading policy {ckpt_dir} on CUDA...', flush=True)
    t0 = time.perf_counter()
    policy, profile = load_x1_policy(ckpt_dir, 'cuda')
    print(f'[diag] Loaded in {time.perf_counter() - t0:.2f}s (recap={profile.recap}, prefix={profile.advantage_prefix!r})', flush=True)

    def _decorate(prompt: str) -> str:
        if profile.recap and profile.advantage_prefix and not prompt.startswith(profile.advantage_prefix):
            return profile.advantage_prefix + prompt
        return prompt

    # Metrics accumulators
    clean_gt_err_r = []
    clean_gt_tcp_cm = []

    color_variants = {
        'hue_+120': lambda imgs: {k: apply_hue_shift(v, 120.0) for k, v in imgs.items()},
        'hue_+180': lambda imgs: {k: apply_hue_shift(v, 180.0) for k, v in imgs.items()},
        'grayscale': lambda imgs: {k: apply_grayscale(v) for k, v in imgs.items()},
        'cup_red': lambda imgs: {k: apply_cup_region_tint(v, k, (215, 35, 35), 0.70) for k, v in imgs.items()},
        'cup_blue': lambda imgs: {k: apply_cup_region_tint(v, k, (30, 80, 220), 0.70) for k, v in imgs.items()},
        'cup_dark': lambda imgs: {k: apply_cup_region_tint(v, k, (25, 25, 25), 0.75) for k, v in imgs.items()},
    }
    color_metrics = {name: {'right_l1_rad': [], 'right_tcp_cm': [], 'gt_tcp_cm': [], 'grip_delta': [], 'closure_flip': []}
                     for name in color_variants}

    spatial_metrics = {
        'head_shift_+12px': {'right_tcp_cm': [], 'right_l1_rad': []},
        'head_shift_-12px': {'right_tcp_cm': [], 'right_l1_rad': []},
        'head_shift_+24px': {'right_tcp_cm': [], 'right_l1_rad': []},
        'head_blackout': {'right_tcp_cm': [], 'right_l1_rad': []},
        'right_wrist_blackout': {'right_tcp_cm': [], 'right_l1_rad': []},
    }

    shortcut_metrics = {
        'perturb_left_state_swap30': {'right_l1_rad': [], 'right_tcp_cm': [], 'grip_delta': []},
        'perturb_left_state_+0.20rad': {'right_l1_rad': [], 'right_tcp_cm': [], 'grip_delta': []},
        'perturb_right_state_+0.10rad': {'right_l1_rad': [], 'right_tcp_cm': [], 'grip_delta': []},
        'zero_all_state': {'right_l1_rad': [], 'right_tcp_cm': [], 'grip_delta': []},
    }

    for idx, sample in enumerate(samples):
        prompt = _decorate(sample['prompt'])
        state = sample['state']
        imgs = sample['images']
        gt = sample['gt_actions']

        a_clean = infer_deterministic(policy, state, imgs, prompt, seed=1000 + idx)

        def _tcp_end(chunk: np.ndarray, side: str = 'right', step_i: int = 24) -> np.ndarray:
            sl = slice(0, 6) if side == 'left' else slice(7, 13)
            t, _ = kin.fk_and_jacobian(side, chunk[step_i, sl], tcp_offset=DEFAULT_TCP_OFFSET)
            return t[:3, 3]

        clean_r_tcp = _tcp_end(a_clean, 'right', 24)
        gt_r_tcp = _tcp_end(gt, 'right', 24)
        clean_gt_err_r.append(float(np.mean(np.abs(a_clean[:25, 7:13] - gt[:25, 7:13]))))
        clean_gt_tcp_cm.append(float(np.linalg.norm(clean_r_tcp - gt_r_tcp) * 100.0))

        # Only run cup-grasp/color/spatial/shortcut probes on grasp_pregrasp (and color on all)
        clean_closes = bool(np.min(a_clean[:, 13]) < 0.55)

        for cname, fn in color_variants.items():
            a_pert = infer_deterministic(policy, state, fn(imgs), prompt, seed=1000 + idx)
            pert_r_tcp = _tcp_end(a_pert, 'right', 24)
            color_metrics[cname]['right_l1_rad'].append(float(np.mean(np.abs(a_pert[:25, 7:13] - a_clean[:25, 7:13]))))
            color_metrics[cname]['right_tcp_cm'].append(float(np.linalg.norm(pert_r_tcp - clean_r_tcp) * 100.0))
            color_metrics[cname]['gt_tcp_cm'].append(float(np.linalg.norm(pert_r_tcp - gt_r_tcp) * 100.0))
            color_metrics[cname]['grip_delta'].append(float(np.mean(np.abs(a_pert[:, 13] - a_clean[:, 13]))))
            if sample['stage'] == 'grasp_pregrasp':
                pert_closes = bool(np.min(a_pert[:, 13]) < 0.55)
                color_metrics[cname]['closure_flip'].append(int(pert_closes != clean_closes))

        if sample['stage'] == 'grasp_pregrasp':
            # Spatial & modality ablation
            sp_cases = {
                'head_shift_+12px': {**imgs, 'front': apply_pixel_shift(imgs['front'], +12, 0)},
                'head_shift_-12px': {**imgs, 'front': apply_pixel_shift(imgs['front'], -12, 0)},
                'head_shift_+24px': {**imgs, 'front': apply_pixel_shift(imgs['front'], +24, 0)},
                'head_blackout': {**imgs, 'front': np.zeros_like(imgs['front'])},
                'right_wrist_blackout': {**imgs, 'right': np.zeros_like(imgs['right'])},
            }
            for sname, simgs in sp_cases.items():
                a_sp = infer_deterministic(policy, state, simgs, prompt, seed=1000 + idx)
                sp_tcp = _tcp_end(a_sp, 'right', 24)
                spatial_metrics[sname]['right_tcp_cm'].append(float(np.linalg.norm(sp_tcp - clean_r_tcp) * 100.0))
                spatial_metrics[sname]['right_l1_rad'].append(float(np.mean(np.abs(a_sp[:25, 7:13] - a_clean[:25, 7:13]))))

            # Proprioceptive shortcut tests (images held 100% constant!)
            s_swap_l = state.copy()
            s_swap_l[:7] = sample['alt_left_state']

            s_pert_l = state.copy()
            s_pert_l[:6] += np.array([0.15, 0.15, -0.15, 0.10, 0.10, 0.20], dtype=np.float32)

            s_pert_r = state.copy()
            s_pert_r[7:13] += np.array([0.10, 0.08, -0.08, 0.05, 0.05, 0.05], dtype=np.float32)

            s_zero = np.zeros_like(state)

            for sc_name, sc_state in (
                ('perturb_left_state_swap30', s_swap_l),
                ('perturb_left_state_+0.20rad', s_pert_l),
                ('perturb_right_state_+0.10rad', s_pert_r),
                ('zero_all_state', s_zero),
            ):
                a_sc = infer_deterministic(policy, sc_state, imgs, prompt, seed=1000 + idx)
                sc_tcp = _tcp_end(a_sc, 'right', 24)
                shortcut_metrics[sc_name]['right_l1_rad'].append(float(np.mean(np.abs(a_sc[:25, 7:13] - a_clean[:25, 7:13]))))
                shortcut_metrics[sc_name]['right_tcp_cm'].append(float(np.linalg.norm(sc_tcp - clean_r_tcp) * 100.0))
                shortcut_metrics[sc_name]['grip_delta'].append(float(np.mean(np.abs(a_sc[:, 13] - a_clean[:, 13]))))

    def _agg(d: dict) -> dict:
        out = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out[k] = _agg(v)
            else:
                arr = np.asarray(v, dtype=np.float64)
                out[k] = round(float(arr.mean()), 4) if len(arr) else None
        return out

    report = {
        'checkpoint': str(ckpt_dir),
        'profile': {
            'label': profile.label,
            'recap': profile.recap,
            'horizon': profile.horizon,
        },
        'num_samples': len(samples),
        'workspace_spread': ws,
        'clean_vs_gt': {
            'right_l1_rad': round(float(np.mean(clean_gt_err_r)), 4),
            'right_tcp_cm': round(float(np.mean(clean_gt_tcp_cm)), 2),
        },
        'color_sensitivity': _agg(color_metrics),
        'spatial_and_modality': _agg(spatial_metrics),
        'proprioceptive_shortcut': _agg(shortcut_metrics),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'[diag] Saved report -> {output_path}', flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description='Probe 1 Offline Quantitative Diagnostics')
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CKPT)
    p.add_argument('--demo-dir', type=Path, default=DEFAULT_DEMO_DIR)
    p.add_argument('--rollout-dir', type=Path, default=DEFAULT_ROLLOUT_DIR)
    p.add_argument('--output', type=Path, default=DEFAULT_OUT)
    p.add_argument('--max-grasp', type=int, default=12)
    p.add_argument('--max-pour', type=int, default=6)
    p.add_argument('--urdf', type=Path, default=None)
    args = p.parse_args()
    run_diagnostics(args.checkpoint, args.demo_dir, args.rollout_dir, args.output,
                    max_grasp=args.max_grasp, max_pour=args.max_pour, urdf_path=args.urdf)


if __name__ == '__main__':
    main()
