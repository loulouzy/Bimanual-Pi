import json
import os
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from x1_data_collection.auto_segment import COARSE
from x1_data_collection.collector import Collector
from x1_data_collection.core import EpisodeWriter, SampleStore, atomic_json, load_config
from x1_data_collection.stage_prompts import load_index
from x1_data_collection.tasks import SODA_WATER_TASKS
from x1_data_collection.trajectory_editor import import_episode, setup_editor

setup_editor()
from pi05_piper.feedback.bundle import AnnotationStore, ReplayBundle  # noqa: E402

_DUMMY_JPG = cv2.imencode('.jpg', np.zeros((16, 16, 3), np.uint8))[1].tobytes()


def _populate_action(store, stamp, act, sides=('left', 'right')):
    sample_ns = stamp - 10_000_000
    store.ingest(dict(stream='robot_state', source_timestamp_ns=sample_ns, data={'robot_state': 0, 'error_msg': ''}))
    for idx, side in enumerate(sides):
        q = [float(v) for v in act[idx * 7 : idx * 7 + 6]]
        g_ratio = float(act[idx * 7 + 6])
        g_m = g_ratio * float(store.config['x1_gripper_full_open'])
        piper_m = g_ratio * float(store.config['gripper_full_open_m'])
        store.ingest(dict(stream=f'arm_state/{side}', source_timestamp_ns=sample_ns,
                          names=[f'{side}_arm_joint{i}' for i in range(1, 7)], position=q))
        store.ingest(dict(stream=f'arm_command/{side}', source_timestamp_ns=sample_ns, position=q, publisher_gid='abc'))
        store.ingest(dict(stream=f'gripper_state/{side}', source_timestamp_ns=sample_ns,
                          names=[f'{side}_arm_gripper'], position=[g_m]))
        store.ingest(dict(stream=f'piper_gripper/{side}', source_timestamp_ns=sample_ns, opening_m=piper_m))
        store.ingest(dict(stream=f'piper_joints/{side}', source_timestamp_ns=sample_ns, position=q))
    for cam in ('head', 'left_wrist', 'right_wrist'):
        store.ingest(dict(stream=f'camera/{cam}', source_timestamp_ns=sample_ns,
                          path=f'images/{cam}/{sample_ns}.jpg'), _DUMMY_JPG)


def _synthetic_soda_water_action(n_frames=450, fps=30):
    """Compact 15 s dual-arm soda-water trajectory with all 3 causal stages clearly separated."""
    t = np.arange(n_frames) / fps
    a = np.zeros((n_frames, 14))
    # 1. Both grasp: L 1.0..4.0 s (closes to 0.0), R 0.8..3.5 s (holds cup at 0.34)
    a[(t >= 1.0) & (t < 4.0), 6] = 0.85
    a[(t >= 0.8) & (t < 3.5), 13] = 0.86
    a[(t >= 3.5) & (t < 11.8), 13] = 0.34
    # 2. Both lift & converge; left pours (L_J6 positive) 5.0..10.2 s
    a[(t >= 4.5) & (t < 10.5), 0] = -0.42
    a[(t >= 4.5) & (t < 13.0), 7] = 0.40
    a[:, 5] = 1.70 * np.clip((t - 5.2) / 3.2, 0, 1) * (1 - np.clip((t - 9.2) / 1.0, 0, 1))
    # 3. Place cup on tray (R_J1=0.40, release 11.8..13.0 s) & soda on left (L_J1=0.06, release 12.0..13.2 s)
    a[t >= 11.0, 0] = 0.06
    a[(t >= 11.8) & (t < 13.0), 13] = 0.88
    a[(t >= 12.0) & (t < 13.2), 6] = 0.82
    return a


def _make_soda_water_episode(root, *, usable=True, outcome='success', broken=False, fps=30):
    config = load_config()
    config.update(
        output_root=str(root),
        min_free_gb=0.001,
        arm_pairing='same_side',
        motion_direction='native',
        storage_format='legacy_files',
        fps=fps,
    )
    sides = ('left', 'right')
    store = SampleStore(config)
    store.clock_uncertainty_s = 0.001
    writer = EpisodeWriter(config['output_root'], config, SODA_WATER_TASKS['both'], sides, {}, queue_size=10000)
    actions = np.zeros((180, 14)) if broken else _synthetic_soda_water_action(450, fps=fps)
    start = 1_800_000_000_000_000_000
    for i, act in enumerate(actions):
        stamp = start + round(i * 1e9 / fps)
        _populate_action(store, stamp, act, sides)
        for stream, history in store.history.items():
            sample, payload = history[-1]
            writer.submit('event', sample, payload)
        writer.submit('frame', store.frame(stamp, sides))
    disposition = 'keep' if usable else 'unusable'
    writer.close(disposition)
    meta = json.loads((writer.path / 'episode.json').read_text())
    meta.update(usable=usable, outcome=outcome, notes='soda water test')
    atomic_json(writer.path / 'episode.json', meta)
    return writer.path


def test_collector_stop_episode_auto_segments_only_usable_soda_water(tmp_path, monkeypatch):
    monkeypatch.setattr('x1_data_collection.collector.calibrate_clock',
                        lambda host: dict(offset_ns=0, uncertainty_s=0.001))
    monkeypatch.setattr('x1_data_collection.collector.collection_lift_snapshot',
                        lambda cfg, path=None: dict(status='ok', position_m=0.304))

    def run_collection(disposition):
        cfg = load_config()
        soda_root = tmp_path / 'demos'
        cfg.update(output_root=str(soda_root), min_free_gb=0.001,
                   arm_pairing='same_side', motion_direction='native', storage_format='legacy_files')
        c = Collector(cfg)
        c.clock = dict(offset_ns=0, uncertainty_s=0.001)
        c.store.clock_uncertainty_s = 0.001
        writer = EpisodeWriter(soda_root, cfg, SODA_WATER_TASKS['both'], ('left', 'right'), c.clock, queue_size=10000)
        actions = _synthetic_soda_water_action(450, fps=cfg['fps'])
        start = 1_800_000_000_000_000_000
        for i, act in enumerate(actions):
            stamp = start + round(i * 1e9 / cfg['fps'])
            _populate_action(c.store, stamp, act, ('left', 'right'))
            for stream, history in c.store.history.items():
                sample, payload = history[-1]
                writer.submit('event', sample, payload)
            writer.submit('frame', c.store.frame(stamp, ('left', 'right')))
        c.writer = writer
        result = c.stop_episode(disposition, '' if disposition != 'unusable' else 'marked unusable')
        c.close()
        return c, writer.path, result, soda_root

    # 1. Unusable episode must NOT be segmented or indexed
    c_bad, ep_bad, res_bad, soda_root = run_collection('unusable')
    assert res_bad['usable'] is False
    index_path = soda_root / 'auto_segment_index.json'
    assert not index_path.exists()
    assert '自动切分' not in c_bad.message

    # 2. Usable episode MUST be auto-segmented and written into data_root index
    c_ok, ep_ok, res_ok, _ = run_collection('keep')
    assert res_ok['usable'] is True
    assert '自动切分：3 阶段正常' in c_ok.message
    idx = load_index(index_path)
    assert ep_ok.name in idx and ep_bad.name not in idx
    assert idx[ep_ok.name]['verdict'] == 'ok'
    assert idx[ep_ok.name]['task'] == 'soda_water'
    assert [s['name'] for s in idx[ep_ok.name]['stages']] == list(COARSE)


def test_import_and_editor_gui_auto_segment_only_usable_soda_water(tmp_path, monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_data_collection.trajectory_editor_gui import X1Editor

    soda_root = tmp_path / 'demos'
    workspace = tmp_path / 'workspace'

    ep_ok = _make_soda_water_episode(soda_root, usable=True, outcome='success')
    ep_unusable = _make_soda_water_episode(soda_root, usable=False, outcome='failure')
    ep_broken = _make_soda_water_episode(soda_root, usable=True, outcome='success', broken=True)

    # Import usable good episode -> manifest has auto stages + annotations pre-filled with 3 stages
    bundle_ok = import_episode(ep_ok, workspace / 'replays' / 'ok_replay')
    manifest_ok = json.loads((bundle_ok / 'bundle.json').read_text())
    assert manifest_ok['soda_water_auto_stages']['verdict'] == 'ok'
    ann_ok = AnnotationStore(ReplayBundle(bundle_ok)).load()
    assert [s['stage'] for s in ann_ok['segments']] == list(COARSE)
    assert all(s['quality'] == 'success' and s['note'] == 'soda water test' for s in ann_ok['segments'])

    # Import unusable episode -> NO auto segmentation, 1 unlabelled segment
    bundle_unusable = import_episode(ep_unusable, workspace / 'replays' / 'unusable_replay')
    manifest_unusable = json.loads((bundle_unusable / 'bundle.json').read_text())
    assert 'soda_water_auto_stages' not in manifest_unusable
    ann_unusable = AnnotationStore(ReplayBundle(bundle_unusable)).load()
    assert len(ann_unusable['segments']) == 1 and not ann_unusable['segments'][0].get('stage')
    assert ep_unusable.name not in load_index(soda_root / 'auto_segment_index.json')

    # Import usable but defective episode -> verdict='check', annotations NOT auto-committed
    bundle_broken = import_episode(ep_broken, workspace / 'replays' / 'broken_replay')
    manifest_broken = json.loads((bundle_broken / 'bundle.json').read_text())
    assert manifest_broken['soda_water_auto_stages']['verdict'] == 'check'
    ann_broken = AnnotationStore(ReplayBundle(bundle_broken)).load()
    assert len(ann_broken['segments']) == 1 and not ann_broken['segments'][0].get('stage')

    # Legacy pre-imported usable replay (no soda_water_auto_stages in manifest, no stages in annotations)
    legacy_ep = _make_soda_water_episode(soda_root, usable=True, outcome='partial')
    bundle_legacy = import_episode(legacy_ep, workspace / 'replays' / 'legacy_replay')
    m_legacy = json.loads((bundle_legacy / 'bundle.json').read_text())
    m_legacy.pop('soda_water_auto_stages', None)
    atomic_json(bundle_legacy / 'bundle.json', m_legacy)
    rb_legacy = ReplayBundle(bundle_legacy)
    ann_path = AnnotationStore(rb_legacy).path
    a_legacy = json.loads(ann_path.read_text())
    a_legacy['bundle_sha256'] = rb_legacy.fingerprint
    a_legacy['segments'] = [dict(a_legacy['segments'][0], start_ns=rb_legacy.origin, end_ns=rb_legacy.end, stage='')]
    atomic_json(ann_path, a_legacy)

    app = W.QApplication.instance() or W.QApplication([])
    cfg = dict(output_root=str(soda_root))
    monkeypatch.setattr('x1_data_collection.trajectory_editor_gui.load_config', lambda: cfg)
    window = X1Editor(soda_root, workspace)
    window.auto_timer.stop()
    try:
        titles = {Path(window.library.item(i).data(256)).name: window.library.item(i).text()
                  for i in range(window.library.count())}
        assert '切分正常' in titles['ok_replay']
        assert '切分需检查' in titles['broken_replay']
        assert '切分' not in titles['unusable_replay']

        # suspect_only filters down to broken_replay only
        window.suspect_only.setChecked(True)
        filtered = {Path(window.library.item(i).data(256)).name for i in range(window.library.count())}
        assert filtered == {'broken_replay'}
        window.suspect_only.setChecked(False)

        # Open unusable replay -> current_auto_entry() is None, never auto-fills
        window.open_bundle(bundle_unusable)
        assert window.timeline.stage_task == 'soda_water'
        assert window.current_auto_entry() is None
        assert len(window.annotations['segments']) == 1 and not window.annotations['segments'][0].get('stage')

        # Open legacy usable replay -> show_auto_stages displays all 3 stages automatically
        window.open_bundle(bundle_legacy)
        assert window.stage_pending is True
        assert [s['stage'] for s in window.annotations['segments']] == list(COARSE)
        assert all(s['quality'] == 'suboptimal' for s in window.annotations['segments'])
    finally:
        window.close()
        app.processEvents()
