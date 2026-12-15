import json
import os
import time

import numpy as np
import pytest

from x1_data_collection.rollout_editor import export_rollout_clips, import_rollout, stage_entry
from x1_data_collection.trajectory_editor import export_x1_episodes, setup_editor
from x1_inference.rollout import RolloutRecorder, annotate, read_rollout

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
setup_editor()
from pi05_piper.feedback.bundle import AnnotationStore, ReplayBundle
from pi05_piper.feedback.editing import remove_range


@pytest.fixture
def rollout(tmp_path,request):
    sides = ['right']
    names = [f'right_{name}' for name in ('j1','j2','j3','j4','j5','j6','gripper')]
    units = ['rad']*6 + ['ratio_0_closed_1_open']
    writer = RolloutRecorder(tmp_path/'raw_rollouts', dict(mode='live', prompt='Pour the soda water into the cup using both arms.',
        observation_sides=sides, dimension=7, dimension_names=names, units=units), min_free_gb=0)
    obs = dict(state=np.zeros(7), prompt='Pour the soda water into the cup using both arms.',
               images={camera: np.full((12,16,3), 50, np.uint8) for camera in ('front','left','right')})
    for frame in range(4):
        stamp = time.time_ns()
        if frame == 1:
            writer.event('stage_transition', from_stage='grasp_soda_and_cup', to_stage='pour_soda_water')
            writer.event('sdk_event', event='joint_ack', side='right', ack_ns=stamp, target=[.1]*6)
            writer.event('sdk_event', event='gripper_ack', side='right', ack_ns=stamp, target_ratio=.5)
        provenance = {'camera/'+camera: {'aligned_timestamp_ns': stamp}
                      for camera in ('head','left_wrist','right_wrist')}
        writer.observation(obs, stamp, provenance, request_id=frame)
        writer.sample(dict(stream='camera/head', aligned_timestamp_ns=time.time_ns(), suffix='.jpg'),
                      f'native-{frame}'.encode())
    if getattr(request,'param',None) == 'incomplete':
        writer.fail('模拟保存不完整')
    writer.finish('manual_pause')
    annotate(writer.path, 'suboptimal')
    return writer.path


@pytest.mark.parametrize('rollout',['complete','incomplete'],indirect=True)
def test_rollout_editor_import_cut_and_save_keep_native_records_separate(rollout,tmp_path,monkeypatch):
    from PyQt5 import QtWidgets as W
    from PyQt5.QtCore import Qt
    from x1_data_collection.trajectory_editor_gui import X1Editor

    app = W.QApplication.instance() or W.QApplication([])
    demo_workspace = tmp_path/'demonstrations'
    rollout_workspace = tmp_path/'rollout_editor'
    demo = X1Editor(rollout.parent,demo_workspace)
    demo.auto_timer.stop()
    assert demo.library.count() == 0
    window = X1Editor(rollout.parent,rollout_workspace,rollout=True)
    window.auto_timer.stop()
    assert window.library.count() == 1

    originals = (rollout/'events.jsonl').read_bytes()
    window.open_asset(rollout)
    deadline = time.monotonic()+10
    while window.process is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)

    bundle = window.bundle
    assert bundle.root.parent == rollout_workspace/'replays'
    assert window.library.count() == 1
    assert window.library.item(0).data(Qt.UserRole) == str(bundle.root)
    assert window.stage_pending
    assert [row['stage'] for row in window.annotations['segments']] == ['grasp_soda_and_cup','pour_soda_water']
    assert {row['quality'] for row in window.annotations['segments']} == {'suboptimal'}
    assert list(bundle.data['action_available']) == [False,True,True,True]
    np.testing.assert_allclose(bundle.data['action'][1], [.1]*6 + [.5])
    assert (bundle.data['ack_time_ns'][1] <= bundle.times[1]).all()
    with pytest.raises(ValueError, match='原生 X1 导出'):
        export_x1_episodes(bundle.root, demo_workspace/'invalid')

    messages = []
    monkeypatch.setattr(W.QMessageBox,'warning',lambda *args: messages.append(args[2]))
    demo.open_bundle(bundle.root)
    assert demo.bundle is None and messages
    messages.clear()

    window.annotations['edit'] = remove_range(bundle, window.annotations['edit'],
                                               int(bundle.times[1]), int(bundle.times[2]))
    window.dirty = True
    assert window.save_current_mode()
    deadline = time.monotonic()+10
    while window.process is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert window.process is None and not messages

    saved = bundle.root/'saved_data'
    descriptor = json.loads((saved/'cut_rollout.json').read_text())
    assert descriptor['complete'] and descriptor['training_ready'] is False
    saved_project = AnnotationStore(bundle).load()
    assert saved_project['reviewed'] is True
    assert descriptor['annotation_revision'] == saved_project['revision']
    assert '已审阅' in window.library.item(0).text()
    metadata = read_rollout(rollout)
    assert descriptor['source_status'] == metadata['status']
    assert descriptor['source_data_complete'] is metadata['data_complete']
    assert ('保存不完整' in window.banner.text()) == (metadata['status'] == 'incomplete')
    assert len(descriptor['clips']) == 2
    roots = [saved/clip['native_path'] for clip in descriptor['clips']]
    events = [json.loads(line) for root in roots for line in (root/'events.jsonl').read_text().splitlines()]
    assert [row['request_id'] for row in events if row['kind'] == 'policy_observation'] == [0,2,3]
    assert {image.read_bytes() for root in roots for image in (root/'images').iterdir()} == {
        b'native-0', b'native-2', b'native-3',
    }
    assert len(list(saved.glob('native/*/observations/*.npz'))) == 3
    assert {row['stage'] for row in AnnotationStore(ReplayBundle(saved)).load()['segments']} == {
        'grasp_soda_and_cup','pour_soda_water',
    }
    assert (rollout/'events.jsonl').read_bytes() == originals
    assert not (demo_workspace/'replays').exists()
    window.close()
    demo.close()


def test_rollout_native_export_rejects_changed_source_and_discards_staging(rollout,tmp_path):
    project = import_rollout(rollout,tmp_path/'rollout_editor'/'replays'/'manual')
    output = tmp_path/'rollout_editor'/'exports'/'cut'
    with (rollout/'events.jsonl').open('a') as stream:
        stream.write('{}\n')
    with pytest.raises(ValueError, match='索引校验失败'):
        export_rollout_clips(project,output)
    assert not output.exists()


def test_rollout_stage_fallback_uses_prompt_boundaries_or_single_stage():
    times = np.array([10,20,30])
    events = [dict(kind='policy_observation',time_ns=10,prompt='Grasp'),
              dict(kind='policy_observation',time_ns=20,prompt='Pour')]
    proposed = stage_entry({},events,times,40)
    assert proposed['method'] == 'prompt_changes'
    assert proposed['stages'] == [dict(name='Grasp',start=0,end=1),dict(name='Pour',start=1,end=3)]
    assert not stage_entry({},events[:1],times,40)['stages']
    completed = dict(kind='stage_complete',time_ns=35,stage='grasp_soda_and_cup')
    assert stage_entry({},events[:1]+[completed],times,40)['stages'] == [dict(name='grasp_soda_and_cup',start=0,end=3)]

@pytest.mark.parametrize('rollout',['incomplete'],indirect=True)
def test_incomplete_rollout_recovers_readable_frames_from_unsealed_indexes(rollout,tmp_path):
    metadata = rollout/'rollout.json'
    raw = json.loads(metadata.read_text())
    del raw['index_sha256']
    metadata.write_text(json.dumps(raw))
    with (rollout/'events.jsonl').open('ab') as stream:
        stream.write(b'{"unfinished":')
    (rollout/'observations/00000002.npz').unlink()
    (rollout/'samples.jsonl').unlink()

    project = import_rollout(rollout,tmp_path/'rollout_editor'/'replays'/'recovered')
    bundle = ReplayBundle(project)
    assert bundle.data['observation_id'].tolist() == [1,3,4]
    assert bundle.manifest['skipped_observations'] == 1

    output = export_rollout_clips(project,tmp_path/'rollout_editor'/'exports'/'recovered')
    descriptor = json.loads((output/'cut_rollout.json').read_text())
    assert descriptor['source_data_complete'] is False
    assert descriptor['native_recovery'] == dict(
        missing_indexes=['samples.jsonl'], skipped_index_rows={'events.jsonl': 1}, skipped_payloads=1)
    assert len(list(output.glob('native/*/observations/*.npz'))) == 3
    assert not list(output.glob('native/*/samples.jsonl'))


def test_delete_block_trims_all_tracks_and_restores_them_on_undo(rollout,tmp_path):
    from PyQt5 import QtCore, QtWidgets as W
    from pi05_piper.feedback.bundle import new_segment
    from x1_data_collection.trajectory_editor_gui import X1Editor

    app = W.QApplication.instance() or W.QApplication([])
    workspace = tmp_path/'rollout_editor'
    project = import_rollout(rollout,workspace/'replays'/'example')
    bundle = ReplayBundle(project)
    store = AnnotationStore(bundle)
    segment = new_segment(bundle.origin,bundle.end,'failure','bad motion','place_soda_and_cup')
    store.save([segment],store.load()['revision'])
    first, second = map(int,bundle.times[1:3])
    window = X1Editor(rollout.parent,workspace,rollout=True)
    window.auto_timer.stop()
    window.open_bundle(project)
    window.seek_frame(1)
    window.split_rollout()
    window.seek_frame(2)
    window.split_rollout()
    # Splitting a picture block alone leaves the stage and evaluation intact.
    assert window.timeline.segments == [segment]

    window.select_rollout_clip(first,1)
    window.delete_rollout_clip()

    def check_kept_tracks():
        rows = window.timeline.segments
        assert [(row['start_ns'],row['end_ns']) for row in rows] == [
            (bundle.origin,first),(second,bundle.end),
        ]
        assert len({row['id'] for row in rows}) == 2
        assert all((row['stage'],row['quality'],row['note']) == ('place_soda_and_cup','failure','bad motion')
                   for row in rows)
        assert [(start,end,source) for start,end,source in window.timeline.source_intervals()] == [
            (bundle.origin,first,'observation'),(second,bundle.end,'model'),
        ]
        assert window.segment_list.count() == 2
        window.select_segment(window.segment_list.item(1).data(QtCore.Qt.UserRole))
        assert window.bundle.interval(*window.selection) == (second,bundle.end)

    check_kept_tracks()
    window.undo_edit()
    assert window.timeline.segments == [segment]
    assert any(start == first for start, _, _ in window.timeline.source_intervals())
    window.redo_edit()
    check_kept_tracks()

    # Simulate reopening a project saved by the previous UI, with an unclipped
    # annotation spanning a saved deletion. Reopening projects it without a write.
    edit = window.annotations['edit']
    window.dirty = False
    store.save([segment],store.load()['revision'],edit=edit)
    saved = store.path.read_bytes()
    window.open_bundle(project)
    check_kept_tracks()
    assert store.path.read_bytes() == saved
    window.close()
    app.processEvents()


def test_bulk_update_uses_keyboard_selection_and_only_applies_edited_fields(rollout,tmp_path):
    from PyQt5 import QtCore, QtWidgets as W
    from PyQt5.QtTest import QTest
    from pi05_piper.feedback.bundle import new_segment
    from x1_data_collection.trajectory_editor_gui import X1Editor

    app = W.QApplication.instance() or W.QApplication([])
    workspace = tmp_path/'rollout_editor'
    project = import_rollout(rollout,workspace/'replays'/'bulk')
    bundle = ReplayBundle(project)
    store = AnnotationStore(bundle)
    boundaries = [*map(int,bundle.times),bundle.end]
    rows = [new_segment(start,end,quality,f'note {index}',stage)
            for index, (start,end,quality,stage) in enumerate(zip(
                boundaries,boundaries[1:],('success','failure','suboptimal','uncertain'),
                ('grasp_soda_and_cup','pour_soda_water','place_soda_and_cup','pour_soda_water')))]
    store.save(rows,store.load()['revision'])

    window = X1Editor(rollout.parent,workspace,rollout=True)
    window.auto_timer.stop()
    window.show()
    window.open_bundle(project)
    app.processEvents()
    items = window.segment_list
    items.setFocus()
    items.setCurrentRow(0)
    assert window.selected_id == rows[0]['id']

    QTest.keyClick(items,QtCore.Qt.Key_Down,QtCore.Qt.ShiftModifier)
    assert len(items.selectedItems()) == 2
    assert window.state_label.text().startswith('已选 2 个片段')
    QTest.keyClick(items,QtCore.Qt.Key_A,QtCore.Qt.ControlModifier)
    assert len(items.selectedItems()) == 4
    assert window.apply_btn.text() == '更新 4 个片段'
    assert not window.start_spin.isEnabled()
    assert not window.form_dirty

    window.stage_combo.setEditText('place_soda_and_cup')
    window.apply_btn.click()
    edited = [{**row,'stage':'place_soda_and_cup'} for row in rows]
    assert window.annotations['segments'] == edited
    assert len(window.undo_stack) == 1
    assert not window.form_dirty

    window.undo_edit()
    assert window.annotations['segments'] == rows
    assert window.start_spin.isEnabled()
    window.redo_edit()
    assert window.annotations['segments'] == edited
    assert window.save_annotations()
    assert store.load()['segments'] == edited

    window.select_segment(rows[0]['id'])
    items.scrollToItem(items.item(2))
    QTest.mouseClick(items.viewport(),QtCore.Qt.LeftButton,QtCore.Qt.ControlModifier,
                     items.visualItemRect(items.item(2)).center())
    assert {item.data(QtCore.Qt.UserRole) for item in items.selectedItems()} == {rows[0]['id'],rows[2]['id']}
    window.note_edit.setPlainText('reviewed together')
    window.apply_btn.click()
    assert [row['note'] for row in window.annotations['segments']] == [
        'reviewed together','note 1','reviewed together','note 3',
    ]
    assert window.save_annotations()
    window.close()
    app.processEvents()


def test_library_quality_and_duration_follow_saved_retained_frames(rollout,tmp_path):
    from PyQt5 import QtWidgets as W
    from pi05_piper.feedback.bundle import new_segment
    from x1_data_collection.trajectory_editor_gui import X1Editor

    app = W.QApplication.instance() or W.QApplication([])
    workspace = tmp_path/'rollout_editor'
    window = X1Editor(rollout.parent,workspace,rollout=True)
    window.auto_timer.stop()
    assert '次优' in window.library.item(0).text()
    assert '时长' in window.library.item(0).text()

    project = import_rollout(rollout,workspace/'replays'/'overview')
    bundle = ReplayBundle(project)
    store = AnnotationStore(bundle)
    first, second = map(int,bundle.times[1:3])
    rows = [new_segment(bundle.origin,first,'failure'),new_segment(second,bundle.end,'success')]
    saved = store.save(rows,store.load()['revision'])
    window.refresh_library()
    assert '部分标注' in window.library.item(0).text()
    assert '整条 Rollout 评价：次优' in window.library.item(0).toolTip()

    edit = remove_range(bundle,saved['edit'],bundle.origin,second)
    saved = store.save(rows,saved['revision'],edit=edit)
    window.refresh_library()
    item = window.library.item(0)
    assert '成功 · 未审阅 · 剪后 '+window.clock((bundle.end-second)/1e9) in item.text()
    assert '失败' not in item.toolTip()
    assert '剪前回放时长：'+window.clock(bundle.duration) in item.toolTip()
    assert read_rollout(rollout)['quality'] == 'suboptimal'
    window.close()
    app.processEvents()

def test_ctrl_s_auto_reviews_rollout_and_review_can_still_be_cancelled(rollout,tmp_path,monkeypatch):
    from PyQt5 import QtCore, QtWidgets as W
    from PyQt5.QtTest import QTest
    from x1_data_collection.trajectory_editor_gui import X1Editor

    app = W.QApplication.instance() or W.QApplication([])
    workspace = tmp_path/'rollout_editor'
    project = import_rollout(rollout,workspace/'replays'/'review')
    store = AnnotationStore(ReplayBundle(project))
    window = X1Editor(rollout.parent,workspace,rollout=True)
    window.auto_timer.stop()
    window.show()
    window.open_bundle(project)
    app.processEvents()

    warnings = []
    monkeypatch.setattr(W.QMessageBox,'warning',lambda *args:warnings.append(args))
    window.form_dirty = True
    assert not window.save_current_mode()
    assert warnings and store.load().get('reviewed') is not True
    window.form_dirty = False

    QTest.keyClick(window,QtCore.Qt.Key_S,QtCore.Qt.ControlModifier)
    app.processEvents()
    saved = store.load()
    assert saved['reviewed'] is True
    assert '已审阅' in window.library.item(0).text()
    assert window.review_btn.text() == '取消已审阅'

    window.save_btn.click()
    assert store.load()['revision'] == saved['revision']
    window.review_btn.click()
    assert store.load()['reviewed'] is False
    window.save_btn.click()
    assert store.load()['reviewed'] is True
    window.close()
    app.processEvents()


def test_unimported_rollout_can_be_trashed_without_touching_open_project(rollout, tmp_path, monkeypatch):
    from PyQt5 import QtCore, QtWidgets as W
    from x1_data_collection.trajectory_editor_gui import X1Editor

    app = W.QApplication.instance() or W.QApplication([])
    window = X1Editor(rollout.parent, tmp_path/'editor', rollout=True)
    window.auto_timer.stop()
    trash = tmp_path/'trash'
    trash.mkdir()
    moved = []
    warnings = []
    def move(path):
        destination = trash/rollout.name
        Path(path).rename(destination)
        moved.append(path)
        return True, str(destination)
    from pathlib import Path
    monkeypatch.setattr(QtCore.QFile, 'moveToTrash', move)
    monkeypatch.setattr(W.QMessageBox, 'question', lambda *args: W.QMessageBox.Yes)
    monkeypatch.setattr(W.QMessageBox, 'warning', lambda *args: warnings.append(args))
    try:
        item = window.library.item(0)
        assert item.data(QtCore.Qt.UserRole+1) == 'rollout'
        window.library.setCurrentItem(item)
        assert window.delete_asset_btn.isEnabled()
        original = (rollout/'events.jsonl').read_bytes()
        window.delete_asset_btn.click()
        app.processEvents()
        assert not warnings and moved == [str(rollout)]
        assert not rollout.exists() and (trash/rollout.name/'events.jsonl').read_bytes() == original
        assert window.library.count() == 0
    finally:
        window.close()


def test_rollout_delete_checks_active_recording_after_confirmation(rollout, tmp_path, monkeypatch):
    import fcntl
    from PyQt5 import QtCore, QtWidgets as W
    from x1_data_collection.trajectory_editor_gui import X1Editor

    app = W.QApplication.instance() or W.QApplication([])
    window = X1Editor(rollout.parent, tmp_path/'editor', rollout=True)
    window.auto_timer.stop()
    warnings = []
    moved = []
    active = (rollout/'.recording.lock').open('a')
    monkeypatch.setattr(W.QMessageBox, 'warning', lambda *args: warnings.append(args))
    monkeypatch.setattr(QtCore.QFile, 'moveToTrash', lambda path: moved.append(path))
    try:
        window.library.setCurrentRow(0)
        assert window.delete_asset_btn.isEnabled()
        def confirm(*args):
            fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return W.QMessageBox.Yes
        monkeypatch.setattr(W.QMessageBox, 'question', confirm)
        window.delete_asset()
        assert rollout.exists() and not moved and '正在录制或保存' in str(warnings[-1])
        window.update_delete_asset()
        assert not window.delete_asset_btn.isEnabled()
        fcntl.flock(active, fcntl.LOCK_UN)
        window.update_delete_asset()
        assert window.delete_asset_btn.isEnabled()
    finally:
        active.close()
        window.close()
        app.processEvents()
