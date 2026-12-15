from copy import deepcopy
import json
import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

from x1_data_collection.core import EpisodeWriter, SampleStore, load_config, atomic_json, validate_episode
from x1_data_collection.trajectory_editor import import_episode, export_x1_episodes, save_edited_data, setup_editor
from test_collection import populate

setup_editor()
from pi05_piper.feedback.bundle import ReplayBundle, AnnotationStore
from pi05_piper.feedback.editing import remove_range, split_at


@pytest.fixture
def episode(tmp_path, request):
    sides = getattr(request,'param',('left','right'))
    return make_waiting_episode(tmp_path,sides)


def make_waiting_episode(tmp_path,sides=('left','right'),storage_format='legacy_files'):
    config = load_config()
    config.update(output_root=str(tmp_path/'raw'), min_free_gb=.001,
                  arm_pairing='same_side', motion_direction='native',storage_format=storage_format)
    store = SampleStore(config)
    store.clock_uncertainty_s = .001
    writer = EpisodeWriter(config['output_root'],config,'Pour water into the cup.',sides,{})
    start = 1_800_000_000_000_000_000
    for i in range(96):
        stamp = start+round(i*1e9/config['fps'])
        populate(store,stamp,sides)
        for stream, history in store.history.items():
            holding = i >= 10 and stream.startswith(('arm_command/','piper_gripper/','piper_joints/'))
            if holding:
                history.pop()
            else:
                sample,payload = history[-1]
                writer.submit('event',sample,payload)
        writer.submit('frame',store.frame(stamp,sides))
    writer.close('unusable')
    meta = json.loads((writer.path/'episode.json').read_text())
    meta.update(outcome='failure',disposition='unusable',notes='Operator review retained.')
    atomic_json(writer.path/'episode.json',meta)
    return writer.path


def test_auto_import_usable_without_opening_and_preserves_existing(episode,tmp_path):
    from PyQt5 import QtWidgets as W
    from x1_data_collection.trajectory_editor_gui import X1Editor
    import time
    meta_path = episode/'episode.json'
    meta = json.loads(meta_path.read_text())
    meta.update(usable=True,outcome='success')
    atomic_json(meta_path,meta)
    app = W.QApplication.instance() or W.QApplication([])
    window = X1Editor(episode.parent,tmp_path/'workspace')
    window.auto_timer.stop()
    window.auto_import_next()
    deadline = time.monotonic()+30
    while window.auto_process is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert window.auto_process is None
    bundles = list((window.workspace/'replays').glob('*/bundle.json'))
    assert len(bundles) == 1
    assert window.bundle is None
    annotation = bundles[0].parent/'annotations.json'
    before = annotation.read_bytes()
    window.auto_import_next()
    assert window.auto_process is None and annotation.read_bytes() == before
    window.close()


def test_edit_prompt_saved_reopened_and_exported_without_changing_source(episode,tmp_path,monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_data_collection.trajectory_editor_gui import X1Editor
    app = W.QApplication.instance() or W.QApplication([])
    replay = import_episode(episode,tmp_path/'workspace'/'replays'/'sample')
    original = (episode/'episode.json').read_bytes()
    window = X1Editor(episode.parent,tmp_path/'workspace')
    window.auto_timer.stop()
    window.open_bundle(replay)
    monkeypatch.setattr(W.QInputDialog,'getMultiLineText',lambda *args:('Pour water slowly.',True))
    window.edit_prompt()
    assert window.dirty and window.save_annotations()
    window.open_bundle(replay)
    assert window.title_label.text() == 'Pour water slowly.'
    out = export_x1_episodes(replay,tmp_path/'export',window.annotations['revision'])
    exported = next(out.glob('episode_*/episode.json'))
    assert json.loads(exported.read_text())['task'] == 'Pour water slowly.'
    assert (episode/'episode.json').read_bytes() == original
    window.close()
    app.processEvents()


def test_review_mark_persists_and_saved_edit_requires_review_again(episode,tmp_path,monkeypatch):
    from PyQt5 import QtCore, QtWidgets as W
    from x1_data_collection.trajectory_editor_gui import X1Editor
    app = W.QApplication.instance() or W.QApplication([])
    replay = import_episode(episode,tmp_path/'workspace'/'replays'/'sample')
    source = (episode/'episode.json').read_bytes()
    window = X1Editor(episode.parent,tmp_path/'workspace')
    window.auto_timer.stop()
    window.open_bundle(replay)
    window.toggle_review()
    assert window.annotations['reviewed'] is True
    assert '已审阅' in window.library.item(0).text()
    window.open_bundle(replay)
    assert window.annotations['reviewed'] is True
    assert window.review_btn.text() == '取消已审阅'
    monkeypatch.setattr(W.QInputDialog,'getMultiLineText',lambda *args:('Updated task',True))
    window.edit_prompt()
    assert window.save_annotations()
    assert window.annotations['reviewed'] is False
    assert '未审阅' in window.library.item(0).text()
    assert (episode/'episode.json').read_bytes() == source
    window.toggle_review()
    window.toggle_review()
    assert window.annotations['reviewed'] is False
    window.close()
    app.processEvents()


@pytest.mark.parametrize('episode',[('left','right'),('left',),('right',)],indirect=True)
def test_import_exact_signal_units_timestamps_images_and_idle_hold(episode,tmp_path):
    before = (episode/'episode.json').read_bytes()
    output = import_episode(episode,tmp_path/'replay')
    bundle = ReplayBundle(output)
    raw = [json.loads(line) for line in (episode/'frames.jsonl').open()]
    meta = json.loads(before)
    width = 7*len(meta['sides'])
    assert bundle.data['action'].shape == (96,width)
    np.testing.assert_array_equal(bundle.data['state'],[r['observation.state'] for r in raw])
    np.testing.assert_array_equal(bundle.data['action'],[r['action'] for r in raw])
    np.testing.assert_array_equal(bundle.times,[r['timestamp_ns'] for r in raw])
    assert bundle.manifest['signal_contract']['state_units'] == meta['units']
    assert bundle.manifest['source_usable'] is False
    assert AnnotationStore(bundle).load()['segments'][0]['quality'] == 'failure'
    assert bundle.data['action_held'][-1].all()
    for camera,key in [('front','head'),('left','left_wrist'),('right','right_wrist')]:
        assert bundle.image_path(90,camera).read_bytes() == (episode/raw[90]['images'][key]).read_bytes()
    assert (episode/'episode.json').read_bytes() == before


def test_deleted_middle_exports_separate_valid_episodes_with_original_old_sources(episode,tmp_path):
    original_frames = (episode/'frames.jsonl').read_bytes()
    original_meta = (episode/'episode.json').read_bytes()
    replay = import_episode(episode,tmp_path/'replay')
    bundle = ReplayBundle(replay)
    store = AnnotationStore(bundle)
    annotations = store.load()
    edit = remove_range(bundle,annotations['edit'],int(bundle.times[30]),int(bundle.times[60]))
    saved = store.save(annotations['segments'],annotations['revision'],edit=edit)
    output = export_x1_episodes(replay,tmp_path/'cut',saved['revision'])
    clips = sorted(output.glob('episode_*'))
    assert len(clips) == 2
    ranges = set()
    raw = [json.loads(line) for line in original_frames.splitlines()]
    for clip in clips:
        meta = json.loads((clip/'episode.json').read_text())
        a,b = meta['edit_provenance']['source_frame_range']
        ranges.add((a,b))
        rows = [json.loads(line) for line in (clip/'frames.jsonl').open()]
        assert rows == raw[a:b]
        assert not validate_episode(clip,meta)['errors']
        assert meta['disposition'] == 'needs_review' and meta['usable'] is False
        assert meta['outcome'] == 'failure'
        events = [json.loads(line) for line in (clip/'events.jsonl').open()]
        sources = {(e['stream'],e['aligned_timestamp_ns']) for e in events}
        assert all((s['stream'],s['aligned_timestamp_ns']) in sources for r in rows for s in r['sources'].values())
        if a == 60:
            assert rows[0]['sources']['arm_command/left']['aligned_timestamp_ns'] < rows[0]['timestamp_ns']-1_000_000_000
    assert ranges == {(0,30),(60,96)}
    assert (episode/'frames.jsonl').read_bytes() == original_frames
    assert (episode/'episode.json').read_bytes() == original_meta


def test_export_rejects_short_blocks_and_leaves_no_partial_output(episode,tmp_path):
    replay = import_episode(episode,tmp_path/'replay')
    bundle = ReplayBundle(replay)
    store = AnnotationStore(bundle)
    annotations = store.load()
    edit = split_at(bundle,annotations['edit'],int(bundle.times[10]))
    store.save(annotations['segments'],annotations['revision'],edit=edit)
    with pytest.raises(ValueError,match='不足 1 秒'):
        export_x1_episodes(replay,tmp_path/'cut')
    assert not (tmp_path/'cut').exists()


@pytest.mark.parametrize('storage_format',['legacy_files','mcap_zstd'])
def test_save_edited_data_replaces_only_kept_multimodal_data(tmp_path,storage_format):
    from x1_data_collection.storage import iter_rows, EpisodeReader
    episode = make_waiting_episode(tmp_path,storage_format=storage_format)
    replay = import_episode(episode,tmp_path/'replay')
    bundle = ReplayBundle(replay)
    store = AnnotationStore(bundle)
    original = list(iter_rows(episode))
    original_meta = (episode/'episode.json').read_bytes()
    a = store.load()
    edit = remove_range(bundle,a['edit'],int(bundle.times[60]),bundle.end)
    saved = store.save(a['segments'],a['revision'],edit=edit)
    destination = save_edited_data(replay,saved['revision'])
    first_generation = destination.resolve()
    data_episode = next(destination.glob('episode_*'))
    assert list(iter_rows(data_episode)) == original[:60]
    with EpisodeReader(episode) as source, EpisodeReader(data_episode) as result:
        for row in original[:60]:
            for name in row['images'].values():
                assert result.image_bytes(name) == source.image_bytes(name)
    # Repeated saves reuse the same complete version without extra directories.
    assert save_edited_data(replay,saved['revision']).resolve() == first_generation
    edit = remove_range(bundle,saved['edit'],int(bundle.times[30]),int(bundle.times[60]))
    saved = store.save(saved['segments'],saved['revision'],edit=edit)
    save_edited_data(replay,saved['revision'])
    assert destination.resolve() != first_generation and not first_generation.exists()
    assert list(iter_rows(next(destination.glob('episode_*')))) == original[:30]
    assert len(list(replay.glob('.saved-data-*'))) == 1
    assert (episode/'episode.json').read_bytes() == original_meta
    assert list(iter_rows(episode)) == original
    assert len(ReplayBundle(replay).times) == 96  # Import remains available for undo.


def test_save_edited_data_separates_blocks_and_handles_short_and_empty(episode,tmp_path):
    from x1_data_collection.storage import iter_rows
    replay = import_episode(episode,tmp_path/'replay')
    bundle = ReplayBundle(replay)
    store = AnnotationStore(bundle)
    a = store.load()
    edit = remove_range(bundle,a['edit'],int(bundle.times[30]),int(bundle.times[60]))
    saved = store.save(a['segments'],a['revision'],edit=edit)
    output = save_edited_data(replay,saved['revision'])
    ranges = {tuple(json.loads(p.read_text())['edit_provenance']['source_frame_range'])
              for p in output.glob('episode_*/episode.json')}
    assert ranges == {(0,30),(60,96)}
    edit = remove_range(bundle,a['edit'],int(bundle.times[5]),bundle.end)
    saved = store.save(saved['segments'],saved['revision'],edit=edit)
    save_edited_data(replay,saved['revision'])
    short = next(output.glob('episode_*'))
    assert len(list(iter_rows(short))) == 5
    assert json.loads((short/'validation.json').read_text())['errors'] == ['有效时长不足 1 秒']
    edit = remove_range(bundle,a['edit'],bundle.origin,bundle.end)
    saved = store.save(saved['segments'],saved['revision'],edit=edit)
    save_edited_data(replay,saved['revision'])
    assert not list(output.glob('episode_*'))
    assert json.loads((output/'x1_edit_export.json').read_text())['episodes'] == []


def test_save_failure_and_concurrent_change_preserve_previous_data(episode,tmp_path,monkeypatch):
    import x1_data_collection.trajectory_editor as editor
    replay = import_episode(episode,tmp_path/'replay')
    bundle = ReplayBundle(replay)
    store = AnnotationStore(bundle)
    a = store.load()
    a = store.save(a['segments'],a['revision'],edit=remove_range(bundle,a['edit'],int(bundle.times[60]),bundle.end))
    output = save_edited_data(replay,a['revision'])
    previous = output.resolve()
    before = (output/'x1_edit_export.json').read_bytes()
    saved = store.save(a['segments'],a['revision'],edit=remove_range(bundle,a['edit'],int(bundle.times[30]),int(bundle.times[60])))
    original_export = editor.export_x1_episodes
    def change_during_export(*args,**kwargs):
        result = original_export(*args,**kwargs)
        store.save(saved['segments'],saved['revision'],edit=saved['edit'])
        return result
    monkeypatch.setattr(editor,'export_x1_episodes',change_during_export)
    with pytest.raises(ValueError,match='保存数据期间发生变化'):
        save_edited_data(replay,saved['revision'])
    assert output.resolve() == previous and (output/'x1_edit_export.json').read_bytes() == before
    assert not list(replay.parent.glob('.replay.save-*'))
    monkeypatch.setattr(editor,'export_x1_episodes',original_export)
    with (replay/'source_episode'/'episode.json').open('a') as handle:
        handle.write('\n')
    with pytest.raises(ValueError,match='副本已改变'):
        save_edited_data(replay,store.load()['revision'])
    assert output.resolve() == previous


def test_save_never_overwrites_unmanaged_data_or_external_symlink(episode,tmp_path):
    import shutil
    replay = import_episode(episode,tmp_path/'replay')
    destination = replay/'saved_data'
    destination.mkdir()
    sentinel = destination/'keep.txt'
    sentinel.write_text('unrelated data')
    with pytest.raises(ValueError,match='占用'):
        save_edited_data(replay)
    assert sentinel.read_text() == 'unrelated data'
    shutil.rmtree(destination)
    destination.symlink_to(episode,target_is_directory=True)
    raw = (episode/'episode.json').read_bytes()
    with pytest.raises(ValueError,match='占用'):
        save_edited_data(replay)
    assert (episode/'episode.json').read_bytes() == raw


def test_unedited_save_creates_no_entries_and_undo_removes_old_saved_copy(episode,tmp_path):
    replay = import_episode(episode,tmp_path/'replay')
    bundle = ReplayBundle(replay)
    store = AnnotationStore(bundle)
    original = store.load()
    entries = {p.name for p in replay.iterdir()}
    assert save_edited_data(replay,original['revision']) is None
    assert {p.name for p in replay.iterdir()} == entries
    edited = store.save(original['segments'],original['revision'],edit=remove_range(bundle,original['edit'],int(bundle.times[60]),bundle.end))
    output = save_edited_data(replay,edited['revision'])
    assert output.is_dir()
    generation = output.resolve()
    # Also clean up the lock from the previous implementation.
    (replay/'.saved_data.lock').touch()
    restored = store.save(original['segments'],edited['revision'],edit=original['edit'])
    assert save_edited_data(replay,restored['revision']) is None
    assert {p.name for p in replay.iterdir()} == entries
    assert not generation.exists()
    assert (replay/'source_episode'/'frames.jsonl').read_bytes() == (episode/'frames.jsonl').read_bytes()


def test_ctrl_s_without_timeline_edits_only_saves_prompt_and_annotations(episode,tmp_path,monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_data_collection.trajectory_editor_gui import X1Editor
    app = W.QApplication.instance() or W.QApplication([])
    replay = import_episode(episode,tmp_path/'workspace'/'replays'/'sample')
    entries = {p.name for p in replay.iterdir()}
    window = X1Editor(episode.parent,tmp_path/'workspace')
    window.auto_timer.stop()
    window.open_bundle(replay)
    window.annotations['task_prompt'] = 'Pour the soda water into the cup using both arms.'
    window.dirty = True
    monkeypatch.setattr(window,'start_job',lambda *args,**kwargs:pytest.fail('unedited save must not generate data'))
    assert window.save_current_mode()
    assert {p.name for p in replay.iterdir()} == entries
    saved = AnnotationStore(ReplayBundle(replay)).load()
    assert saved['task_prompt'] == 'Pour the soda water into the cup using both arms.'
    assert saved['reviewed'] is True
    assert '已审阅' in window.library.item(0).text()
    assert window.review_btn.text() == '取消已审阅'
    window.save_btn.click()
    assert window.process is None
    assert AnnotationStore(ReplayBundle(replay)).load()['revision'] == saved['revision']
    window.review_btn.click()
    assert AnnotationStore(ReplayBundle(replay)).load()['reviewed'] is False
    window.save_btn.click()
    assert AnnotationStore(ReplayBundle(replay)).load()['reviewed'] is True
    window.close()
    app.processEvents()


def test_ctrl_s_and_save_button_write_data_without_export_dialog(episode,tmp_path,monkeypatch):
    import time
    from PyQt5 import QtWidgets as W, QtCore, QtTest
    from x1_data_collection.trajectory_editor_gui import X1Editor
    from x1_data_collection.storage import iter_rows
    app = W.QApplication.instance() or W.QApplication([])
    replay = import_episode(episode,tmp_path/'workspace'/'replays'/'sample')
    window = X1Editor(episode.parent,tmp_path/'workspace')
    window.auto_timer.stop()
    warnings = []
    monkeypatch.setattr(W.QMessageBox,'warning',lambda *args:warnings.append(args))
    monkeypatch.setattr(W.QFileDialog,'getExistingDirectory',lambda *args:pytest.fail('save must not ask for an export folder'))
    window.show()
    window.open_bundle(replay)
    app.processEvents()
    window.annotations['edit'] = remove_range(window.bundle,window.annotations['edit'],int(window.bundle.times[60]),window.bundle.end)
    window.dirty = True
    window.refresh_cuts()
    QtTest.QTest.keyClick(window,QtCore.Qt.Key_S,QtCore.Qt.ControlModifier)
    app.processEvents()
    assert window.process is not None
    def wait_saved():
        deadline = time.monotonic()+30
        while window.process is not None and time.monotonic()<deadline:
            app.processEvents()
            time.sleep(.01)
        assert window.process is None and not warnings
    wait_saved()
    assert len(list(iter_rows(next((replay/'saved_data').glob('episode_*'))))) == 60
    assert AnnotationStore(ReplayBundle(replay)).load()['reviewed'] is True
    assert '已审阅' in window.library.item(0).text()
    assert '剪后数据已保存' in window.library.item(0).text()
    window.save_btn.click()
    wait_saved()
    window.close()
    app.processEvents()


def test_recording_rejected_and_existing_destination_never_overwritten(episode,tmp_path):
    meta = json.loads((episode/'episode.json').read_text())
    recording = deepcopy(meta)
    recording['status'] = 'recording'
    atomic_json(episode/'episode.json',recording)
    with pytest.raises(ValueError,match='仍在录制'):
        import_episode(episode,tmp_path/'replay')
    assert not (tmp_path/'replay').exists()
    atomic_json(episode/'episode.json',meta)
    (tmp_path/'replay').mkdir()
    with pytest.raises(ValueError,match='全新'):
        import_episode(episode,tmp_path/'replay')


def test_modified_source_snapshot_and_stale_revision_rejected(episode,tmp_path):
    replay = import_episode(episode,tmp_path/'replay')
    with pytest.raises(ValueError,match='版本已改变'):
        export_x1_episodes(replay,tmp_path/'cut',99)
    meta_path = replay/'source_episode/episode.json'
    meta_path.write_text(meta_path.read_text()+'\n')
    with pytest.raises(ValueError,match='已改变'):
        export_x1_episodes(replay,tmp_path/'cut')
    assert not (tmp_path/'cut').exists()


@pytest.mark.parametrize('episode',[('left','right'),('right',)],indirect=True)
def test_x1_editor_links_cameras_signals_and_undoes_cuts(episode,tmp_path,monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_data_collection.trajectory_editor_gui import X1Editor
    app = W.QApplication.instance() or W.QApplication([])
    warnings = []
    monkeypatch.setattr(W.QMessageBox,'warning',lambda *args:warnings.append(args))
    replay = import_episode(episode,tmp_path/'replay')
    window = X1Editor(episode.parent,tmp_path/'workspace')
    window.show()
    window.open_bundle(replay)
    app.processEvents()
    try:
        assert window.bundle is not None and not warnings
        assert window.joint_combo.count() == window.bundle.data['state'].shape[1]
        window.seek_frame(60)
        assert window.timeline.frame == window.trajectory.frame == 60
        assert not window.viewer.pixmap().isNull()
        assert '等待保持' in window.frame_info.text()
        window.split_rollout()
        assert len(window.cut_clips) == 2
        window.undo_edit()
        assert len(window.cut_clips) == 1
        window.redo_edit()
        assert len(window.cut_clips) == 2
        window.joint_combo.setCurrentIndex(window.joint_combo.count()-1)
        app.processEvents()
        assert window.trajectory.joint == window.joint_combo.count()-1
        column = window.joint_combo.count()-1
        np.testing.assert_array_equal(window.trajectory.plotted_values(),
            np.column_stack((window.bundle.data['state'][:,column],window.bundle.data['action'][:,column])))
        assert '50.0%' in window.comparison_label.text()
        assert '42.9%' in window.comparison_label.text()
        assert '+7.1 个百分点' in window.comparison_label.text()
        pixels = window.trajectory.grab().toImage()
        colors = [pixels.pixelColor(x,y) for x in range(pixels.width()) for y in range(34,pixels.height())]
        # Antialiasing blends fractional-width strokes with the background.
        assert sum(c.green()>100 and c.green()>c.red()+60 and c.blue()>c.red()+50 for c in colors) > 20
        assert sum(c.red()>140 and c.red()>c.green()+40 and c.green()>c.blue()+40 for c in colors) > 20
    finally:
        window.dirty = window.form_dirty = False
        window.close()
        app.processEvents()


def test_upper_right_editor_button_launches_independently_of_collection(tmp_path,monkeypatch):
    from PyQt5 import QtCore, QtWidgets as W
    from x1_data_collection.gui import Window
    app = W.QApplication.instance() or W.QApplication([])
    config = load_config()
    config['output_root'] = str(tmp_path/'raw')
    atomic_json(tmp_path/'config.json',config)
    calls = []
    monkeypatch.setattr('x1_data_collection.trajectory_editor.launch_editor',lambda *args:calls.append(args))
    window = Window(tmp_path/'config.json')
    window.show()
    app.processEvents()
    try:
        window.busy = True
        window.editor_btn.click()
        assert calls == [(str(tmp_path/'raw'),)]
        point = window.editor_btn.mapTo(window,QtCore.QPoint())
        assert point.x() > window.width()/2 and point.y() < 80
        assert window.collector.writer is None
        assert not window.follow.snapshot()['running']
    finally:
        window.busy = False
        window.close()
        import time
        deadline = time.monotonic()+2
        while not window.resources_closed and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        assert window.resources_closed


@pytest.fixture
def deletion_editor(episode,tmp_path,monkeypatch):
    from PyQt5 import QtCore, QtWidgets as W
    from x1_data_collection.trajectory_editor_gui import X1Editor
    app = W.QApplication.instance() or W.QApplication([])
    workspace = tmp_path/'workspace'
    replay = import_episode(episode,workspace/'replays'/'imported')
    window = X1Editor(episode.parent,workspace)
    window.open_bundle(replay)
    trash = tmp_path/'trash'
    trash.mkdir()
    calls,warnings = [],[]
    def move(path):
        from pathlib import Path
        path = Path(path)
        calls.append(path)
        destination = trash/path.name
        path.rename(destination)
        return True,str(destination)
    monkeypatch.setattr(QtCore.QFile,'moveToTrash',move)
    monkeypatch.setattr(W.QMessageBox,'question',lambda *args:W.QMessageBox.Yes)
    monkeypatch.setattr(W.QMessageBox,'warning',lambda *args:warnings.append(args))
    yield app,window,replay,trash,calls,warnings
    window.process = None
    window.dirty = window.form_dirty = False
    monkeypatch.setattr(window,'confirm_unsaved',lambda:True)
    window.close()
    app.processEvents()


def select_asset(window,path):
    from PyQt5 import QtCore
    for i in range(window.library.count()):
        item = window.library.item(i)
        if item.data(QtCore.Qt.UserRole) == str(path):
            window.library.setCurrentItem(item)
            return item
    raise AssertionError(f'Asset not listed: {path}')


def test_delete_current_import_preserves_source_clears_editor_and_can_reopen(deletion_editor,episode,monkeypatch):
    from PyQt5 import QtCore
    app,window,replay,trash,calls,warnings = deletion_editor
    original = (episode/'frames.jsonl').read_bytes()
    window.seek_frame(30)
    window.split_rollout()
    assert window.dirty
    unsaved = []
    monkeypatch.setattr(window,'confirm_unsaved',lambda:unsaved.append(True) or True)
    select_asset(window,replay)
    window.delete_asset_btn.click()
    app.processEvents()
    assert calls == [replay] and unsaved == [True] and not warnings
    assert not replay.exists() and (trash/replay.name/'bundle.json').is_file()
    assert (episode/'frames.jsonl').read_bytes() == original
    assert window.bundle is window.timeline.bundle is window.trajectory.bundle is None
    assert not window.dirty and not window.form_dirty and not window.undo_stack
    assert not window.play_btn.isEnabled() and not window.cut_export_btn.isEnabled()
    assert not window.seek_slider.isEnabled() and window.viewer.pixmap() is None
    assert window.segment_list.count() == 0 and window.joint_combo.count() == 0
    assert window.cut_clips == [] and window.cut_mapping is None
    assert window.library.count() == 1
    assert window.library.item(0).data(QtCore.Qt.UserRole) == str(episode)
    window.open_bundle(trash/replay.name)
    assert window.bundle is not None and window.seek_slider.isEnabled()
    assert not window.dirty and not window.form_dirty


def test_delete_short_raw_episode_with_library_delete_keeps_open_import(deletion_editor,episode,monkeypatch):
    from PyQt5 import QtCore, QtTest, QtWidgets as W
    app,window,replay,trash,calls,warnings = deletion_editor
    short = episode.parent/'episode_short'
    short.mkdir()
    meta = json.loads((episode/'episode.json').read_text())
    meta['frames'] = 13
    atomic_json(short/'episode.json',meta)
    (short/'payload').write_bytes(b'short episode contents')
    window.refresh_library()
    select_asset(window,short)
    window.seek_frame(30)
    window.split_rollout()
    window.selected_clip_start = window.cut_clips[0]['start_ns']
    clips_before = deepcopy(window.cut_clips)
    monkeypatch.setattr(window,'confirm_unsaved',lambda:pytest.fail('unrelated edit must be retained'))
    window.library.setFocus()
    QtTest.QTest.keyClick(window.library,QtCore.Qt.Key_Delete)
    app.processEvents()
    assert calls == [short] and not warnings
    assert not short.exists() and (trash/short.name/'payload').read_bytes() == b'short episode contents'
    assert window.bundle.root == replay and replay.exists() and episode.exists()
    assert window.dirty and window.cut_clips == clips_before


def test_delete_cancel_failure_busy_and_recording_leave_data_intact(deletion_editor,episode,monkeypatch):
    from PyQt5 import QtCore, QtWidgets as W
    app,window,replay,trash,calls,warnings = deletion_editor
    select_asset(window,replay)
    window.seek_frame(30)
    window.split_rollout()
    monkeypatch.setattr(window,'confirm_unsaved',lambda:False)
    window.delete_asset()
    assert replay.exists() and not calls
    monkeypatch.setattr(window,'confirm_unsaved',lambda:True)
    monkeypatch.setattr(W.QMessageBox,'question',lambda *args:W.QMessageBox.No)
    window.delete_asset()
    assert replay.exists() and not calls
    monkeypatch.setattr(W.QMessageBox,'question',lambda *args:W.QMessageBox.Yes)
    monkeypatch.setattr(QtCore.QFile,'moveToTrash',lambda path:(False,''))
    window.delete_asset()
    assert warnings and replay.exists() and window.bundle.root == replay and window.dirty
    window.process = object()
    window.update_frame()
    assert not window.delete_asset_btn.isEnabled()
    window.delete_asset()
    assert replay.exists() and not calls
    window.process = None
    meta = json.loads((episode/'episode.json').read_text())
    meta['status'] = 'recording'
    atomic_json(episode/'episode.json',meta)
    window.refresh_library()
    select_asset(window,episode)
    assert not window.delete_asset_btn.isEnabled()
    window.delete_asset()
    assert episode.exists() and not calls and '正在录制或保存' in str(warnings[-1])


def test_delete_rechecks_recording_status_after_confirmation(deletion_editor,episode,monkeypatch):
    from PyQt5 import QtWidgets as W
    app,window,replay,trash,calls,warnings = deletion_editor
    item = select_asset(window,replay)
    original = window.original_asset_item(item)
    assert original is not None
    def confirm(*args):
        meta = json.loads((episode/'episode.json').read_text())
        meta['status'] = 'recording'
        atomic_json(episode/'episode.json',meta)
        return W.QMessageBox.Yes
    monkeypatch.setattr(W.QMessageBox,'question',confirm)
    window.delete_asset(original)
    assert not calls and episode.exists() and warnings


def test_delete_rejects_symlinks_and_outside_library_paths(deletion_editor,tmp_path):
    from PyQt5 import QtCore, QtWidgets as W
    app,window,replay,trash,calls,warnings = deletion_editor
    link = window.workspace/'replays'/'linked'
    link.symlink_to(replay,target_is_directory=True)
    item = W.QListWidgetItem()
    item.setData(QtCore.Qt.UserRole+1,'replay')
    item.setData(QtCore.Qt.UserRole,str(link))
    with pytest.raises(ValueError,match='符号链接'):
        window.asset_for_deletion(item)
    outside = tmp_path/'outside'
    outside.mkdir()
    item.setData(QtCore.Qt.UserRole,str(outside))
    with pytest.raises(ValueError,match='独立回放包'):
        window.asset_for_deletion(item)


def test_library_merges_raw_and_import_opens_edit_and_can_delete_original(deletion_editor,episode,monkeypatch):
    from PyQt5 import QtCore
    app,window,replay,trash,calls,warnings = deletion_editor
    assert window.library.count() == 1
    item = select_asset(window,replay)
    assert episode.name in item.text() and '已导入剪辑' in item.text()
    assert item.data(QtCore.Qt.UserRole+2) == str(episode)
    opened = []
    monkeypatch.setattr(window,'open_bundle',lambda path:opened.append(path))
    window.open_asset(item.data(QtCore.Qt.UserRole))
    assert opened == [replay]
    # The hidden original remains independently deletable through the context menu.
    window.delete_asset(window.original_asset_item(item))
    assert calls == [episode] and not warnings
    assert not episode.exists() and replay.is_dir() and window.bundle.root == replay
    assert window.library.count() == 1
    assert window.library.item(0).data(QtCore.Qt.UserRole+2) is None
    assert (trash/episode.name/'frames.jsonl').is_file()


def test_library_switch_excludes_other_roots_even_with_same_episode_name(deletion_editor,episode,tmp_path,monkeypatch):
    from PyQt5 import QtCore
    app,window,replay,trash,calls,warnings = deletion_editor
    other = tmp_path/'other'/episode.name
    other.mkdir(parents=True)
    (other/'episode.json').write_bytes((episode/'episode.json').read_bytes())
    window.dirty = True
    monkeypatch.setattr(window,'confirm_unsaved',lambda:False)
    assert not window.change_data_root(other.parent)
    assert window.data_root == episode.parent and window.bundle.root == replay
    monkeypatch.setattr(window,'confirm_unsaved',lambda:True)
    assert window.change_data_root(other.parent)
    assert window.bundle is None and window.segment_list.count() == 0
    assert window.library.count() == 1
    assert window.library.item(0).data(QtCore.Qt.UserRole) == str(other)
    assert window.change_data_root(episode)
    assert window.library.count() == 1 and window.library.item(0).data(QtCore.Qt.UserRole) == str(replay)


def test_task_selector_filters_raw_and_imported_assets(episode,tmp_path,monkeypatch):
    from PyQt5 import QtCore, QtWidgets as W
    from x1_data_collection.trajectory_editor_gui import X1Editor
    from x1_data_collection.tasks import SODA_WATER_TASKS
    app = W.QApplication.instance() or W.QApplication([])
    config = dict(output_root=str(episode.parent))
    other_root = tmp_path/'other_demos'
    other_root.mkdir()
    monkeypatch.setattr('x1_data_collection.trajectory_editor_gui.load_config',lambda:config)
    workspace = tmp_path/'workspace'
    old = import_episode(episode,workspace/'replays'/'bimanual')
    raw = other_root/episode.name
    raw.mkdir(parents=True)
    meta = json.loads((episode/'episode.json').read_text())
    meta['task'] = SODA_WATER_TASKS['both']
    atomic_json(raw/'episode.json',meta)
    copy = workspace/'replays'/'other'
    copy.mkdir()
    manifest = json.loads((old/'bundle.json').read_text())
    manifest.update(source_root=str(other_root/'episode_offline'),prompt=meta['task'])
    atomic_json(copy/'bundle.json',manifest)
    window = X1Editor(other_root,workspace)
    try:
        def assets():
            return {window.library.item(i).data(QtCore.Qt.UserRole) for i in range(window.library.count())}
        assert assets() == {str(raw),str(copy)} and not window.suspect_only.isHidden()
        window.library_selector.setCurrentIndex(window.library_selector.findData(str(episode.parent)))
        assert assets() == {str(old)}
        window.open_bundle(old)
        window.dirty = True
        monkeypatch.setattr(window,'confirm_unsaved',lambda:False)
        assert not window.change_data_root(other_root)
        assert window.library_selector.currentText() == '倒苏打水示教素材库' and window.bundle.root == old
        monkeypatch.setattr(window,'confirm_unsaved',lambda:True)
        window.suspect_only.setChecked(True)
        assert window.change_data_root(other_root)
        assert window.bundle is None and assets() == set()
        window.suspect_only.setChecked(False)
        assert assets() == {str(raw),str(copy)}
    finally:
        window.close()
        app.processEvents()


def test_timeline_annotation_tracks_support_multiselect_and_still_drag_ranges(episode,tmp_path):
    from PyQt5 import QtCore, QtWidgets as W
    from PyQt5.QtTest import QTest
    from pi05_piper.feedback.bundle import new_segment
    from x1_data_collection.trajectory_editor_gui import X1Editor

    app = W.QApplication.instance() or W.QApplication([])
    workspace = tmp_path/'workspace'
    replay = import_episode(episode,workspace/'replays'/'example')
    bundle = ReplayBundle(replay)
    starts = [0,24,48,72]
    bounds = [int(bundle.times[index]) for index in starts] + [bundle.end]
    rows = [new_segment(start,end,'success',stage=stage) for start,end,stage in
            zip(bounds,bounds[1:],('grasp_soda_and_cup','pour_soda_water','place_soda_and_cup','pour_soda_water'))]
    store = AnnotationStore(bundle)
    store.save(rows,store.load()['revision'])

    window = X1Editor(episode.parent,workspace)
    window.auto_timer.stop()
    window.resize(1500,1050)
    window.show()
    window.open_bundle(replay)
    app.processEvents()
    timeline = window.timeline
    timeline.scale = 150
    timeline.resize_for_bundle()

    def point(frame, y):
        return QtCore.QPoint(round(timeline.x(bundle.seconds[frame])),y)

    def click(frame, y, modifier=QtCore.Qt.NoModifier):
        QTest.mouseClick(timeline,QtCore.Qt.LeftButton,modifier,point(frame,y))

    def selected():
        return {item.data(QtCore.Qt.UserRole) for item in window.segment_list.selectedItems()}

    click(12,100)
    assert timeline.hasFocus()
    assert selected() == {rows[0]['id']}
    click(60,185,QtCore.Qt.ShiftModifier)
    assert selected() == {row['id'] for row in rows[:3]}
    click(36,185,QtCore.Qt.ControlModifier)
    assert selected() == {rows[0]['id'],rows[2]['id']}
    assert timeline.batch_selection == selected()

    QTest.keyClick(timeline,QtCore.Qt.Key_A,QtCore.Qt.ControlModifier)
    assert selected() == {row['id'] for row in rows}
    assert window.apply_btn.text() == '更新 4 个片段'
    window.stage_combo.setEditText('place_soda_and_cup')
    window.apply_btn.click()
    assert [row['stage'] for row in window.annotations['segments']] == ['place_soda_and_cup']*4

    a, b = point(12,100), point(38,100)
    QTest.mousePress(timeline,QtCore.Qt.LeftButton,QtCore.Qt.ShiftModifier,a)
    QTest.mouseMove(timeline,b)
    QTest.mouseRelease(timeline,QtCore.Qt.LeftButton,QtCore.Qt.ShiftModifier,b)
    assert not selected()
    assert window.batch_changes is None
    assert window.selection == (timeline.index(a.x()),timeline.index(b.x()))
    window.new_selection()
    window.dirty = False
    window.close()
    app.processEvents()
