"""Qt composer interactions. No ROS, robot, model server or optimizer."""
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import sys
import time

import pytest
from PyQt5.QtCore import Qt, QMimeData, QPointF
from PyQt5.QtGui import QDropEvent
from PyQt5.QtWidgets import QApplication, QMessageBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"gui"))
from skill_composer import MIME, STEP_MIME, SkillComposer
from feedback_editor import FeedbackEditor


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def composer(app, tmp_path):
    window = FeedbackEditor(tmp_path)
    window.show()
    window.mode_tabs.setCurrentIndex(1)
    app.processEvents()
    yield window.composer
    window.composer.dirty = window.composer.inspector_dirty = False
    window.composer.cancel_preview()
    window.close()
    window.deleteLater()
    app.processEvents()


def test_existing_editor_has_separate_composition_and_review(composer):
    assert composer.lane.count() == 5
    assert composer.library.count() == 4
    assert "不连接机器人" in composer.notice.text()
    assert composer.check_plan()
    assert "真机仍被阻止" in composer.validation.text()


def test_add_drag_drop_move_and_delete_blocks(composer, app):
    before = [s["id"] for s in composer.plan["steps"]]
    data = QMimeData()
    data.setData(MIME, b"scene_ready")
    event = QDropEvent(QPointF(10, 10), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier)
    composer.lane.dropEvent(event)
    assert composer.lane.count() == 6
    assert composer.plan["steps"][0]["id"] not in before
    composer.lane.setCurrentRow(0)
    moved = composer.plan["steps"][0]["id"]
    composer.move_step(1)
    assert composer.plan["steps"][1]["id"] == moved
    composer.delete_step()
    assert composer.lane.count() == 5


def test_internal_drag_reorders_actual_plan_not_only_icon_coordinates(composer, app):
    before = composer.plan["steps"][0]["id"]
    data = QMimeData()
    data.setData(STEP_MIME, before.encode())
    target = composer.lane.visualItemRect(composer.lane.item(2)).center()
    event = QDropEvent(QPointF(target), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier)
    composer.lane.dropEvent(event)
    assert composer.plan["steps"][2]["id"] == before
    assert composer.lane.item(2).data(Qt.UserRole) == before


def test_unapplied_parameters_block_save_and_selection(composer, tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: messages.append(args))
    composer.timeout_spin.setValue(45)
    composer.lane.setCurrentRow(1)
    assert composer.lane.currentRow() == 0 and messages
    with pytest.raises(ValueError, match="更新技能块"):
        composer.save_plan(tmp_path/"plan.json")
    composer.apply_step()
    composer.save_plan(tmp_path/"plan.json")
    assert json.loads((tmp_path/"plan.json").read_text())["steps"][0]["timeout_s"] == 45
    with pytest.raises(ValueError, match="新文件"):
        composer.save_plan(tmp_path/"plan.json")


def test_preview_waits_for_confirmation_is_frozen_and_can_cancel(composer):
    composer.start_preview()
    assert composer.last_snapshot["status"] == "awaiting_verification"
    assert not composer.lane.isEnabled() and not composer.name_edit.isEnabled()
    composer.confirm_preview(True)
    assert composer.run.status == "executing"
    composer.run.deadline = time.monotonic()+composer.run.step["timeout_s"]-.9
    composer.poll_execution()
    assert composer.run.status == "awaiting_verification"
    assert composer.run.index == 1 and len(composer.run.results) == 1
    composer.cancel_preview()
    assert composer.run.status == "cancelled" and composer.last_snapshot["physical_success"] is None
    assert composer.lane.isEnabled()


def test_unverified_handoff_never_launches_a_process(composer, monkeypatch):
    import skill_composer
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: messages.append(a))
    monkeypatch.setattr(skill_composer.QProcess, "startDetached", lambda *a: pytest.fail("started a child"))
    composer.handoff()
    assert messages and "验收" in str(messages)


def test_preview_journal_failure_does_not_crash_qt_or_claim_success(composer, monkeypatch):
    composer.start_preview()
    monkeypatch.setattr(composer.run, "event", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    composer.confirm_preview(True)
    assert composer.run is None and composer.last_snapshot["status"] == "cancelled"
    assert "日志异常" in composer.run_status.text() and composer.last_snapshot["physical_success"] is None


def test_plan_save_load_round_trip(composer, tmp_path):
    composer.name_edit.setText("可重复双臂操作计划")
    composer.cycles_spin.setValue(2)
    path = composer.save_plan(tmp_path/"plan.json")
    original = json.loads(path.read_text())
    composer.load_plan(path)
    assert composer.plan == original and composer.lane.count() == 5
    assert composer.cycles_spin.value() == 2


def test_composer_screenshot(composer, app):
    composer.start_preview()
    composer.confirm_preview(True)
    composer.run.deadline = time.monotonic()+composer.run.step["timeout_s"]-.9
    composer.poll_execution()
    app.processEvents()
    output = os.environ.get("SKILL_COMPOSER_SCREENSHOT")
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        assert composer.window().grab().save(output)
