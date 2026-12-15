"""Real Qt editor interaction tests; deliberately independent of ROS."""
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import sys

import pytest
from PyQt5.QtCore import Qt, QPoint, QRect
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMessageBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"gui"))
from feedback_editor import FeedbackEditor
from pi05_piper.feedback.demo import create_demo


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def editor(app, tmp_path):
    bundle = tmp_path/"replays/demo"
    create_demo(bundle)
    window = FeedbackEditor(tmp_path)
    window.show()
    window.open_bundle(bundle)
    app.processEvents()
    yield window
    window.dirty = False
    window.form_dirty = False
    window.close()
    window.deleteLater()
    app.processEvents()


def test_frame_camera_and_selection_are_linked(editor):
    editor.seek_frame(60)
    assert editor.timeline.frame == 60 and editor.trajectory.frame == 60
    editor.camera_combo.setCurrentIndex(2)
    assert not editor.viewer.pixmap().isNull()
    editor.set_selection(20, 50)
    assert editor.start_spin.value() == 1.0
    assert editor.end_spin.value() == 2.55
    assert "合成" in editor.banner.text()


@pytest.mark.parametrize("size", [(1480, 1020), (1050, 760)])
def test_horizontal_inspector_is_above_timeline_without_clipping(editor, app, size):
    editor.resize(*size)
    app.processEvents()

    def bounds(widget):
        return QRect(widget.mapTo(editor, QPoint()), widget.size())

    panel = bounds(editor.inspector_panel)
    assert bounds(editor.trajectory).bottom() < panel.top()
    assert panel.bottom() < bounds(editor.timeline_scroll).top()
    assert panel.width() > editor.width() * .9
    assert bounds(editor.timeline_scroll).bottom() < editor.height()
    for widget in (editor.start_spin, editor.end_spin, editor.in_btn, editor.out_btn,
                   editor.quality_combo, editor.stage_combo, editor.note_edit,
                   editor.apply_btn, editor.new_btn, editor.split_btn,
                   editor.delete_btn, editor.segment_list):
        assert widget.isVisible() and panel.contains(bounds(widget))
    assert bounds(editor.viewer).bottom() < bounds(editor.play_btn).top()


def test_add_edit_save_delete_with_history(editor):
    editor.set_selection(10, 30)
    editor.quality_combo.setCurrentIndex(editor.quality_combo.findData("excellent"))
    editor.note_edit.setPlainText("抓取平稳")
    editor.apply_segment()
    assert editor.segment_list.count() == 1 and editor.dirty
    editor.set_selection(10, 40)
    editor.quality_combo.setCurrentIndex(editor.quality_combo.findData("bad"))
    editor.apply_segment()
    assert len(editor.annotations["segments"]) == 1
    assert editor.annotations["segments"][0]["quality"] == "bad"
    assert editor.save_annotations()
    assert editor.annotations["revision"] == 1
    editor.delete_segment()
    assert editor.save_annotations()
    assert (editor.bundle.root/"annotation_history/revision_000001.json").exists()


def test_overlapping_segment_is_not_silently_added(editor, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    editor.set_selection(0, 20)
    editor.apply_segment()
    editor.new_selection()
    editor.set_selection(10, 30)
    editor.apply_segment()
    assert len(editor.annotations["segments"]) == 1 and warnings


def test_timeline_drag_selects_and_zoom_preserves_seconds(editor, app):
    timeline = editor.timeline
    x1, x2 = int(timeline.x(1)), int(timeline.x(2))
    QTest.mousePress(timeline, Qt.LeftButton, pos=QPoint(x1, 188))
    QTest.mouseMove(timeline, QPoint(x2, 188), delay=5)
    QTest.mouseRelease(timeline, Qt.LeftButton, pos=QPoint(x2, 188))
    app.processEvents()
    assert editor.selection[1] > editor.selection[0]
    before = editor.selection
    editor.zoom_slider.setValue(180)
    assert editor.selection == before and editor.timeline.scale == 180


def test_empty_window_has_no_robot_or_training_controls(app, tmp_path):
    window = FeedbackEditor(tmp_path)
    assert not window.play_btn.isEnabled()
    assert not window.export_btn.isEnabled()
    assert "不连接机械臂" in window.banner.text()
    window.close()


def test_split_and_undo_redo_are_non_destructive(editor):
    editor.set_selection(10, 50)
    editor.apply_segment()
    editor.seek_frame(30)
    editor.split_segment()
    segments = sorted(editor.annotations["segments"], key=lambda row: row["start_ns"])
    assert len(segments) == 2 and segments[0]["end_ns"] == segments[1]["start_ns"]
    editor.undo_edit()
    assert len(editor.annotations["segments"]) == 1
    editor.redo_edit()
    assert len(editor.annotations["segments"]) == 2
    assert editor.bundle.image_path(0).exists()


def test_unapplied_inspector_changes_cannot_be_silently_saved(editor, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    editor.set_selection(0, 20)
    editor.note_edit.setPlainText("有未应用的片段备注")
    assert editor.form_dirty
    assert not editor.save_annotations() and warnings
    editor.apply_segment()
    assert editor.save_annotations()


def test_text_entry_does_not_trigger_playback_or_trim_shortcuts(editor):
    editor.note_edit.setFocus()
    before = editor.selection
    QTest.keyClicks(editor.note_edit, "I O smooth motion")
    assert editor.note_edit.toPlainText() == "I O smooth motion"
    assert editor.selection == before and not editor.playing


def test_live_grows_while_editor_is_paused_and_saved_labels_survive(app, tmp_path):
    from pi05_piper.feedback.live import LiveRecorder
    from test_feedback_live import images, wait_rows
    import numpy as np
    recorder = LiveRecorder(tmp_path, "test", "checkpoint")
    base = 1_800_000_000_000_000_000
    window = FeedbackEditor(tmp_path, follow_latest=True)
    try:
        for i in range(3):
            recorder.submit(base+i*50_000_000, np.zeros(14), np.zeros(14), images(base+i*50_000_000))
        wait_rows(recorder, 3)
        window.poll_live()
        assert len(window.bundle.times) == 3
        window.drag_selection(0, 1)
        window.quality_combo.setCurrentIndex(window.quality_combo.findData("excellent"))
        window.apply_segment()
        assert window.save_annotations()
        selected = dict(window.annotations["segments"][0])
        window.seek_frame(0)
        recorder.submit(base+150_000_000, np.zeros(14), np.ones(14)*.01, images(base+150_000_000))
        wait_rows(recorder, 4)
        window.poll_live()
        assert len(window.bundle.times) == 4 and window.frame == 0
        assert window.store.load()["segments"] == [selected]
        assert recorder.metadata["status"] == "recording"
    finally:
        recorder.close()
        window.dirty = window.form_dirty = False
        window.close()
        window.deleteLater()


def test_collection_root_lists_old_episodes_not_missing_session_error(app, tmp_path):
    source = tmp_path/"recordings"
    episode = source/"episode_example"
    episode.mkdir(parents=True)
    (episode/"episode.json").write_text('{"status":"recorded"}')
    window = FeedbackEditor(tmp_path/"editor")
    window.import_recording(str(source))
    assert any(window.library.item(i).data(Qt.UserRole) == str(episode)
               for i in range(window.library.count()))
    assert window.process is None
    window.close()


def test_editor_screenshot(editor, app):
    editor.set_selection(30, 75)
    editor.quality_combo.setCurrentIndex(editor.quality_combo.findData("excellent"))
    editor.note_edit.setPlainText("示例标注：抓取稳定（合成数据）")
    editor.apply_segment()
    editor.save_annotations()
    editor.new_selection()
    editor.set_selection(180, 218)
    editor.quality_combo.setCurrentIndex(editor.quality_combo.findData("bad"))
    editor.note_edit.setPlainText("示例标注：放置偏移（合成数据）")
    editor.apply_segment()
    editor.save_annotations()
    editor.seek_frame(195)
    app.processEvents()
    output = os.environ.get("FEEDBACK_EDITOR_SCREENSHOT")
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        assert editor.grab().save(output)
