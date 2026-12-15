"""Comprehensive unit & integration tests for the X1 RECAP pipeline and inference integration."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from x1_recap.export_rollouts import (
    _segment_for_timestamp,
    classify_source_type,
    split_kept_clips,
    teleop_intervals_ns,
)
from x1_recap.label_advantages import compute_all_advantages_from_values, shard_indices_by_episode
from x1_recap.merge_recap_dataset import build_oversampled_train_view, merge_canonical_dataset
from x1_recap.openpi_recap_adapter import X1RecapInputs
from x1_recap.returns import (
    ADV_NEG_PREFIX,
    ADV_POS_PREFIX,
    bin_centers,
    binarize_advantages,
    compute_segment_advantages,
    compute_segment_returns,
    compute_stage_scales,
    expected_value_from_logits,
    format_advantage_prompt,
    hl_gauss_targets,
    stage_from_prompt,
    strip_advantage_prefix,
)
from x1_recap.run_recap_train import package_checkpoint_manifest
from x1_recap.value_dataset import normalize_state_quantile, stratified_episode_split


def test_prompt_helpers_and_stage_mapping():
    raw = '[both arms] grasp the soda water with the left hand and the cup with the right hand'
    pos = format_advantage_prompt(raw, +1)
    neg = format_advantage_prompt(raw, -1)
    unc = format_advantage_prompt(pos, 0)
    assert pos == ADV_POS_PREFIX + raw
    assert neg == ADV_NEG_PREFIX + raw
    assert unc == raw
    assert format_advantage_prompt(pos, +1) == pos  # idempotent
    assert strip_advantage_prefix(neg) == raw
    assert stage_from_prompt(pos) == 'grasp_soda_and_cup'
    assert stage_from_prompt('[both arms] lift both and pour the soda water into the cup') == 'pour_soda_water'
    assert stage_from_prompt('[both arms] place the cup on the tray, put the soda water back on the left, and return') == 'place_soda_and_cup'


def test_hl_gauss_projection_and_expected_value():
    vals = np.linspace(-0.95, -0.05, 19, dtype=np.float64)
    probs = hl_gauss_targets(vals, num_bins=201)
    assert probs.shape == (19, 201)
    np.testing.assert_allclose(probs.sum(axis=-1), 1.0, atol=1e-5)
    centers = bin_centers(201)
    recovered = (probs * centers).sum(axis=-1)
    np.testing.assert_allclose(recovered, vals, atol=2e-3)

    # Logits matching log(probs) recover exact same expectation
    logits = np.log(np.clip(probs, 1e-12, 1.0))
    ev = expected_value_from_logits(logits)
    np.testing.assert_allclose(ev, recovered, atol=1e-4)


def test_hl_gauss_torch_parity():
    torch = pytest.importorskip('torch')
    from x1_recap.value_model import expected_value_torch, hl_gauss_ce_loss, hl_gauss_probs_torch

    vals = np.array([-1.0, -0.75, -0.5, -0.25, 0.0], dtype=np.float32)
    np_probs = hl_gauss_targets(vals)
    pt_probs = hl_gauss_probs_torch(torch.tensor(vals)).numpy()
    np.testing.assert_allclose(pt_probs, np_probs, atol=1e-5)

    # Zero-entropy sanity: logits = log(target_probs) minimizes CE loss and matches expected value
    logits = torch.log(torch.clamp(torch.tensor(pt_probs), min=1e-12))
    loss = hl_gauss_ce_loss(logits, torch.tensor(vals))
    assert float(loss) > 0.0 and np.isfinite(float(loss))
    ev = expected_value_torch(logits).numpy()
    np.testing.assert_allclose(ev[1:4], vals[1:4], atol=2e-3)


def test_segment_returns_and_advantages():
    scales = compute_stage_scales({'grasp_soda_and_cup': [100, 200, 300, 400]}, quantile=0.95)
    assert scales['grasp_soda_and_cup'] == pytest.approx(np.quantile([100, 200, 300, 400], 0.95))
    assert scales['pour_soda_water'] == 780.0  # fallback

    r_ok = compute_segment_returns(100, 'success', 200.0)
    assert r_ok[-1] == pytest.approx(0.0)
    assert r_ok[0] == pytest.approx(-99.0 / 200.0)
    assert np.all(np.diff(r_ok) > 0)

    r_sub = compute_segment_returns(100, 'suboptimal', 200.0, suboptimal_penalty=0.25)
    assert r_sub[-1] == pytest.approx(-0.25)
    assert r_sub[0] == pytest.approx(-(99.0 / 200.0 + 0.25))

    r_fail = compute_segment_returns(100, 'failure', 200.0)
    np.testing.assert_allclose(r_fail, -1.0)

    # Exact V(t) = R_t on success => N-step advantage should be identically 0.0!
    adv_zero = compute_segment_advantages(r_ok, 'success', 200.0, horizon=50)
    np.testing.assert_allclose(adv_zero, 0.0, atol=1e-5)

    # Faster-than-expected progress (V jumps upward over 50 steps) => positive advantage
    v_fast = np.linspace(-0.5, 0.0, 100)
    adv_fast = compute_segment_advantages(v_fast, 'success', 200.0, horizon=50)
    assert adv_fast[0] > 0.0


def test_binarize_advantages_priority_rules():
    # 100 frames across demo, autonomous success, suboptimal, failure, and intervention
    adv = np.linspace(-0.5, 0.5, 100)
    stages = ['grasp_soda_and_cup'] * 100
    qualities = ['success'] * 80 + ['suboptimal'] * 10 + ['failure'] * 10
    sources = ['demo'] * 20 + ['base_policy'] * 70 + ['hybrid_teleop'] * 10
    intervs = np.zeros(100, dtype=bool)
    intervs[95:100] = True  # intervention even if overlapping failure must still be +1

    ind, thr, stats = binarize_advantages(
        adv, stages, qualities, sources, intervs,
        pos_fraction=0.40, demo_mode='always_positive', suboptimal_mode='threshold',
    )
    assert np.all(ind[:20] == 1)        # demos always +1
    assert np.all(ind[90:95] == -1)     # non-intervention failure always -1
    assert np.all(ind[95:100] == 1)     # intervention always +1
    assert stats['by_source']['demo']['pos_ratio'] == 1.0
    assert stats['intervention_pos_ratio'] == 1.0
    assert 'grasp_soda_and_cup' in thr


def test_export_helpers(tmp_path: Path):
    frames = [{'timestamp_ns': i * 1_000_000} for i in range(100)]
    clips = split_kept_clips(frames, [(40_000_000, 50_000_000)], min_frames=30)
    assert len(clips) == 2
    assert len(clips[0]) == 40
    assert len(clips[1]) == 50

    # Clip shorter than min_frames gets dropped
    clips2 = split_kept_clips(frames, [(10_000_000, 20_000_000)], min_frames=30)
    assert len(clips2) == 1
    assert len(clips2[0]) == 80

    # teleop_intervals_ns parses open/close and trailing open
    rdir = tmp_path / 'rollout_test'
    rdir.mkdir()
    (rdir / 'events.jsonl').write_text('\n'.join([
        json.dumps({'kind': 'sdk_event', 'event': 'teleop_handoff', 'side': 'right', 'active': True, 'time_ns': 100}),
        json.dumps({'kind': 'sdk_event', 'event': 'teleop_handoff', 'side': 'right', 'active': False, 'time_ns': 250}),
        json.dumps({'kind': 'sdk_event', 'event': 'teleop_handoff', 'side': 'right', 'active': True, 'time_ns': 400}),
    ]) + '\n')
    assert teleop_intervals_ns(rdir, 500) == [(100, 250), (400, 500)]

    segs = [
        {'start_ns': 100, 'end_ns': 200, 'stage': 'grasp_soda_and_cup', 'quality': 'failure'},
        {'start_ns': 200, 'end_ns': 300, 'stage': 'pour_soda_water', 'quality': 'success'},
    ]
    assert _segment_for_timestamp(50, segs, 'fallback') == ('grasp_soda_and_cup', 'failure')
    assert _segment_for_timestamp(150, segs, 'fallback') == ('grasp_soda_and_cup', 'failure')
    assert _segment_for_timestamp(350, segs, 'fallback') == ('pour_soda_water', 'success')

    assert classify_source_type({'settings': {'grasp_right_teleop': True}}, True) == 'hybrid_teleop'
    assert classify_source_type({'settings': {'expo_live': True}}, False) == 'expo_live'
    assert classify_source_type({'settings': {}}, False) == 'base_policy'


def _make_mini_lerobot(root: Path, episodes_spec: list[dict], *, with_sidecar: bool = False):
    """Create a tiny valid LeRobot v2.1 dataset on disk with dummy .mp4 files."""
    root.mkdir(parents=True)
    (root / 'meta').mkdir()
    tasks = [
        '[both arms] grasp the soda water with the left hand and the cup with the right hand',
        '[both arms] lift both and pour the soda water into the cup',
    ]
    info = {
        'codebase_version': 'v2.1',
        'robot_type': 'quanta_x1',
        'total_episodes': len(episodes_spec),
        'total_frames': sum(e['length'] for e in episodes_spec),
        'total_tasks': len(tasks),
        'total_videos': len(episodes_spec) * 3,
        'total_chunks': 1,
        'chunks_size': 1000,
        'fps': 30,
        'splits': {'train': f'0:{len(episodes_spec)}'},
        'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
        'video_path': 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4',
        'features': {
            'observation.state': {'dtype': 'float32', 'shape': [14]},
            'action': {'dtype': 'float32', 'shape': [14]},
            'observation.images.front': {'dtype': 'video', 'shape': [3, 224, 224]},
            'observation.images.left': {'dtype': 'video', 'shape': [3, 224, 224]},
            'observation.images.right': {'dtype': 'video', 'shape': [3, 224, 224]},
            'timestamp': {'dtype': 'float32', 'shape': [1]},
            'frame_index': {'dtype': 'int64', 'shape': [1]},
            'episode_index': {'dtype': 'int64', 'shape': [1]},
            'index': {'dtype': 'int64', 'shape': [1]},
            'task_index': {'dtype': 'int64', 'shape': [1]},
        },
    }
    (root / 'meta/info.json').write_text(json.dumps(info, indent=2))
    (root / 'meta/tasks.jsonl').write_text(
        ''.join(json.dumps({'task_index': i, 'task': t}) + '\n' for i, t in enumerate(tasks))
    )
    ep_lines, stat_lines, sidecar_rows = [], [], []
    gidx = 0
    for ep_i, spec in enumerate(episodes_spec):
        n = spec['length']
        half = n // 2
        t_idx = np.array([0] * half + [1] * (n - half), dtype=np.int64)
        st_arr = np.random.default_rng(ep_i).normal(size=(n, 14)).astype(np.float32)
        act_arr = st_arr + 0.01
        tbl = pa.table({
            'observation.state': pa.array(st_arr.tolist(), type=pa.list_(pa.float32(), 14)),
            'action': pa.array(act_arr.tolist(), type=pa.list_(pa.float32(), 14)),
            'timestamp': pa.array(np.arange(n, dtype=np.float32) / 30.0),
            'frame_index': pa.array(np.arange(n, dtype=np.int64)),
            'episode_index': pa.array(np.full(n, ep_i, dtype=np.int64)),
            'index': pa.array(np.arange(gidx, gidx + n, dtype=np.int64)),
            'task_index': pa.array(t_idx),
        })
        pq_path = root / f'data/chunk-000/episode_{ep_i:06d}.parquet'
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(tbl, pq_path)
        for vkey in ('observation.images.front', 'observation.images.left', 'observation.images.right'):
            vp = root / f'videos/chunk-000/{vkey}/episode_{ep_i:06d}.mp4'
            vp.parent.mkdir(parents=True, exist_ok=True)
            vp.write_bytes(f'dummy-{root.name}-{ep_i}-{vkey}'.encode())
        ep_lines.append(json.dumps({'episode_index': ep_i, 'tasks': tasks, 'length': n}))
        stat_lines.append(json.dumps({'episode_index': ep_i, 'stats': {
            'episode_index': {'min': [ep_i], 'max': [ep_i], 'mean': [float(ep_i)], 'std': [0.0], 'count': [n]},
            'index': {'min': [gidx], 'max': [gidx + n - 1], 'mean': [float(gidx)], 'std': [1.0], 'count': [n]},
            'task_index': {'min': [0], 'max': [1], 'mean': [0.5], 'std': [0.5], 'count': [n]},
        }}))
        if with_sidecar:
            for fi in range(n):
                is_grasp = fi < half
                sidecar_rows.append({
                    'episode_index': ep_i,
                    'frame_index': fi,
                    'global_index': gidx + fi,
                    'source_timestamp_ns': fi * 33_333_333,
                    'source_rollout_id': f'rollout_{ep_i}',
                    'clip_index': 0,
                    'source_type': spec['source_type'],
                    'stage': 'grasp_soda_and_cup' if is_grasp else 'pour_soda_water',
                    'quality': spec['quality'] if is_grasp else 'success',
                    'is_intervention': bool(spec.get('intervention') and is_grasp),
                    'segment_id': ep_i * 2 + (1 if is_grasp else 2),
                })
        gidx += n
    (root / 'meta/episodes.jsonl').write_text('\n'.join(ep_lines) + '\n')
    (root / 'meta/episodes_stats.jsonl').write_text('\n'.join(stat_lines) + '\n')
    if with_sidecar:
        pq.write_table(pa.Table.from_pylist(sidecar_rows), root / 'recap_sidecar.parquet')


def test_merge_label_and_oversampled_train_view_end_to_end(tmp_path: Path):
    demo_dir = tmp_path / 'demos'
    roll_dir = tmp_path / 'rollouts'
    canon_dir = tmp_path / 'canonical'
    train_dir = tmp_path / 'train_view'

    _make_mini_lerobot(demo_dir, [{'length': 60}, {'length': 80}], with_sidecar=False)
    _make_mini_lerobot(roll_dir, [
        {'length': 60, 'source_type': 'base_policy', 'quality': 'failure', 'intervention': False},
        {'length': 80, 'source_type': 'hybrid_teleop', 'quality': 'success', 'intervention': True},
    ], with_sidecar=True)

    summary = merge_canonical_dataset(demo_dir, roll_dir, canon_dir)
    assert summary['total_episodes'] == 4
    assert summary['total_frames'] == 280
    assert summary['intervention_frames'] == 40

    # Verify video hardlink (same inode)
    src_vid = demo_dir / 'videos/chunk-000/observation.images.front/episode_000000.mp4'
    dst_vid = canon_dir / 'videos/chunk-000/observation.images.front/episode_000000.mp4'
    assert os.stat(src_vid).st_ino == os.stat(dst_vid).st_ino

    # Episode-stratified split has zero frame leakage
    frame_rows = pq.read_table(canon_dir / 'recap_frames.parquet').to_pylist()
    tr_idx, va_idx, tr_eps, va_eps = stratified_episode_split(frame_rows, val_ratio=0.5, seed=7)
    assert set(tr_eps).isdisjoint(set(va_eps))
    assert set(tr_idx).isdisjoint(set(va_idx))
    assert len(tr_idx) + len(va_idx) == 280

    # Distributed episode sharding covers all frames exactly once
    shards = [shard_indices_by_episode(frame_rows, 2, r) for r in range(2)]
    assert sorted(shards[0] + shards[1]) == list(range(280))

    # Stage 3 pure-CPU advantage computation
    scales = json.loads((canon_dir / 'recap_stage_scales.json').read_text())['stage_scales_frames']
    fake_values = np.array([r['return_target'] for r in frame_rows], dtype=np.float32)
    adv_rows, stats = compute_all_advantages_from_values(frame_rows, fake_values, scales, horizon=10)
    adv_pq = canon_dir / 'recap_advantages.parquet'
    pq.write_table(pa.Table.from_pylist(adv_rows), adv_pq)
    assert stats['by_source']['demo']['pos_ratio'] == 1.0
    assert stats['by_quality']['failure']['pos_ratio'] == 0.0
    assert stats['intervention_pos_ratio'] == 1.0

    # 2x hybrid_teleop train view -> 5 episodes (2 demos + 1 base + 2*1 hybrid), 360 frames
    tv_summary = build_oversampled_train_view(canon_dir, adv_pq, train_dir, hybrid_repeat=2)
    assert tv_summary['total_episodes'] == 5
    assert tv_summary['total_frames'] == 360
    lookup = np.load(train_dir / 'recap_advantage_lookup.npy')
    assert lookup.shape == (360,)
    assert set(np.unique(lookup).tolist()).issubset({-1, 1})

    # Verify X1RecapInputs dynamically injects advantage prefix & CFG dropout
    xform = X1RecapInputs(dimension=14, advantage_lookup_path=str(train_dir / 'recap_advantage_lookup.npy'),
                          uncond_prob=0.0)
    dummy_img = np.zeros((3, 224, 224), dtype=np.float32)
    sample_base = {
        'observation.state': np.zeros(14, dtype=np.float32),
        'action': np.zeros((10, 14), dtype=np.float32),
        'observation.images.front': dummy_img,
        'observation.images.left': dummy_img,
        'observation.images.right': dummy_img,
        'prompt': '[both arms] grasp the soda water with the left hand and the cup with the right hand',
    }
    pos_idx = int(np.where(lookup == 1)[0][0])
    neg_idx = int(np.where(lookup == -1)[0][0])
    assert xform(dict(sample_base, index=pos_idx))['prompt'].startswith(ADV_POS_PREFIX)
    assert xform(dict(sample_base, index=neg_idx))['prompt'].startswith(ADV_NEG_PREFIX)
    # Without index (inference time), prompt passes through unchanged
    assert xform(sample_base)['prompt'] == sample_base['prompt']

    # CFG uncond_prob=1.0 strips advantage prefix cleanly
    xform_unc = X1RecapInputs(dimension=14, advantage_lookup_path=str(train_dir / 'recap_advantage_lookup.npy'),
                              uncond_prob=1.0)
    assert xform_unc(dict(sample_base, index=pos_idx))['prompt'] == sample_base['prompt']


def test_recap_checkpoint_packaging_and_inference_integration(tmp_path: Path):
    from x1_inference.checkpoint import checkpoint_available, is_known_profile, model_profile
    from x1_inference.controller import Controller
    from x1_inference.core import checkpoints
    from x1_inference.serve import verify_checkpoint, warmup_prompt

    weights_root = tmp_path / 'pi05_checkpoints'
    step_dir = weights_root / 'x1_recap_round1' / '10000'
    step_dir.mkdir(parents=True)
    (step_dir / 'model.safetensors').write_bytes(b'fake-safetensors')
    (step_dir / 'metadata.pt').write_bytes(b'fake-metadata')
    norm_src = tmp_path / 'norm_stats.json'
    norm_src.write_text(json.dumps({'norm_stats': {'state': {'q01': [0]*14, 'q99': [1]*14}}}))

    package_checkpoint_manifest(
        step_dir,
        asset_id='local/x1_recap_round1_train',
        label='RECAP R1 · 双臂',
        assets_source=norm_src,
    )

    assert checkpoint_available(step_dir)
    assert is_known_profile(step_dir)
    prof = model_profile(step_dir)
    assert prof.recap is True
    assert prof.advantage_prefix == ADV_POS_PREFIX
    assert prof.horizon == 50
    assert prof.stage_arms == ('both',)
    assert checkpoints(weights_root) == [step_dir]

    # Server verification & warmup prompt
    manifest = verify_checkpoint(step_dir)
    assert manifest['step'] == 10000
    assert warmup_prompt(prof).startswith(ADV_POS_PREFIX)

    # Controller policy_prompt automatically prepends Advantage: positive. when metadata['recap']=True
    ctrl = Controller.__new__(Controller)
    ctrl.harness = None
    ctrl.running = False
    ctrl.metadata = {'recap': True, 'advantage_prefix': ADV_POS_PREFIX}
    base_p = '[both arms] grasp the soda water with the left hand and the cup with the right hand'
    assert ctrl.policy_prompt(base_p) == ADV_POS_PREFIX + base_p
    # Idempotent if already prefixed
    assert ctrl.policy_prompt(ADV_POS_PREFIX + base_p) == ADV_POS_PREFIX + base_p
    assert ctrl._base_prompt(ADV_POS_PREFIX + base_p) == base_p
    # EXPO grasp check works even when prompt carries RECAP Advantage prefix
    ctrl.mode = 'preview'
    ctrl.settings = {'expo_preview': True, 'expo_live': False}
    ctrl._grasping = lambda: True
    grasp_obs = {'prompt': ADV_POS_PREFIX + base_p}
    expo_payload = ctrl._expo_observation(grasp_obs, ('left', 'right'))
    assert expo_payload.get('expo_rank') is True and expo_payload.get('expo_samples') == 4
    # Non-RECAP Stage B checkpoint untouched
    ctrl.metadata = {'recap': False}
    assert ctrl.policy_prompt(base_p) == base_p


def test_normalize_state_quantile():
    q01 = np.zeros(14, dtype=np.float32)
    q99 = np.full(14, 2.0, dtype=np.float32)
    mid = np.ones(14, dtype=np.float32)
    np.testing.assert_allclose(normalize_state_quantile(mid, q01, q99), 0.0, atol=1e-5)
    np.testing.assert_allclose(normalize_state_quantile(q01, q01, q99), -1.0, atol=1e-5)
    np.testing.assert_allclose(normalize_state_quantile(q99, q01, q99), 1.0, atol=1e-4)


def test_parse_policy_log_metrics():
    from x1_recap.run_recap_train import _parse_policy_log_metrics

    parsed = _parse_policy_log_metrics('step=300 loss=0.0241 lr=9.00e-06 grad_norm=1.45 time=118.4s')
    assert parsed is not None
    step, scalars = parsed
    assert step == 300
    assert scalars['loss'] == pytest.approx(0.0241)
    assert scalars['learning_rate'] == pytest.approx(9e-6)
    assert scalars['grad_norm'] == pytest.approx(1.45)
    assert scalars['interval_time_s'] == pytest.approx(118.4)
    assert _parse_policy_log_metrics('Loading weights from checkpoint') is None
