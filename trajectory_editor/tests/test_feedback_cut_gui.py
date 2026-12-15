"""Actual linked-cut buttons, preview and background MP4 export; offline Qt."""
import json
from pathlib import Path
import time

import numpy as np
import pytest
from PyQt5.QtCore import Qt, QPoint
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QMessageBox, QFileDialog
from test_feedback_editor_gui import app, editor


def test_cut_video_and_action_without_adding_quality_labels(editor):
    editor.seek_frame(20)
    editor.cut_split_btn.click()
    assert len(editor.cut_clips) == 2 and not editor.annotations["segments"]
    assert editor.timeline.clips == editor.cut_clips
    assert editor.cut_delete_btn.isEnabled()
    editor.cut_delete_btn.click()
    assert len(editor.cut_mapping["indices"]) == 20
    assert editor.bundle.data["action"].shape == (240, 14)
    assert editor.bundle.image_path(30).exists()
    assert editor.save_annotations()
    assert editor.store.load()["edit"]["deleted"]
    editor.undo_edit()
    assert len(editor.cut_clips) == 2
    editor.redo_edit()
    assert len(editor.cut_mapping["indices"]) == 20


def test_time_range_delete_and_step_skip_removed_data(editor):
    editor.set_selection(20, 39)
    editor.delete_rollout_range()
    editor.seek_frame(19)
    editor.next_btn.click()
    assert editor.frame == 40 and editor.timeline.frame == editor.trajectory.frame == 40
    editor.back_btn.click()
    assert editor.frame == 19
    editor.cut_preview_check.setChecked(False)
    editor.seek_frame(30)
    assert editor.frame == 30
    editor.cut_preview_check.setChecked(True)
    assert editor.frame == 40
    editor.play_seconds = .95
    editor.play_origin = time.monotonic()-.1
    editor.play_tick()
    assert editor.frame >= 40


def test_video_lane_selects_linked_block_and_b_delete_work(editor, app):
    timeline = editor.timeline
    QTest.mouseClick(timeline, Qt.LeftButton, pos=QPoint(int(timeline.x(1)), 60))
    app.processEvents()
    assert editor.selected_clip_start == editor.bundle.origin
    assert editor.frame == 20
    editor.viewer.setFocus()
    QTest.keyClick(editor, Qt.Key_B)
    assert len(editor.cut_clips) == 2
    QTest.keyClick(editor, Qt.Key_Delete)
    assert len(editor.cut_mapping["indices"]) == 20


def test_trim_and_all_deleted_are_undoable(editor):
    editor.select_rollout_clip(editor.bundle.origin, 0)
    editor.set_selection(20, 39)
    editor.cut_trim_btn.click()
    assert editor.cut_mapping["indices"].tolist() == list(range(20, 40))
    editor.select_rollout_clip(editor.cut_clips[0]["start_ns"], 20)
    editor.cut_delete_btn.click()
    assert not editor.cut_clips
    assert "全部块" in editor.viewer.text()
    editor.undo_edit()
    assert len(editor.cut_mapping["indices"]) == 20


def test_saved_cuts_reopen_and_original_annotation_delete_is_separate(editor):
    editor.set_selection(20, 39)
    editor.delete_rollout_range()
    assert editor.save_annotations()
    editor.open_bundle(editor.bundle.root)
    assert len(editor.cut_mapping["indices"]) == 220
    editor.set_selection(0, 10)
    editor.apply_segment()
    before = editor.annotations["edit"].copy()
    editor.delete_segment()
    assert editor.annotations["edit"] == before and not editor.annotations["segments"]


def test_cut_shortcuts_do_not_destroy_text_notes(editor):
    editor.note_edit.setFocus()
    QTest.keyClicks(editor.note_edit, "B cut label")
    assert editor.note_edit.toPlainText() == "B cut label"
    assert len(editor.cut_clips) == 1


def test_background_export_writes_real_video_and_action_chunks(editor, app, tmp_path, monkeypatch):
    messages, errors = [], []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: messages.append(args))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    editor.select_rollout_clip(editor.bundle.origin, 0)
    editor.set_selection(0, 4)
    editor.trim_rollout_clip()
    editor.export_rollout_dialog()
    deadline = time.monotonic()+30
    while editor.process is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert editor.process is None and not errors, errors
    exported = list(tmp_path.glob("cut_rollout_*/cut_rollout.json"))
    assert len(exported) == 1
    descriptor = json.loads(exported[0].read_text())
    assert descriptor["complete"] and len(descriptor["clips"]) == 1
    assert (exported[0].parent/"preview_front.mp4").is_file()
    with np.load(exported[0].parent/"trajectory.npz", allow_pickle=False) as data:
        assert len(data["action"]) == 5
