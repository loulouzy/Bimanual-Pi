"""Native Qt skill composition. Preview is synthetic, physical work stays in Harness."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import time

from PyQt5.QtCore import Qt, QSize, QMimeData, QProcess, QTimer, pyqtSignal
from PyQt5.QtGui import QDrag
from PyQt5.QtWidgets import (QAbstractItemView, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem,
    QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QSplitter, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget)

from pi05_piper.skills import (TaskRun, default_plan, find_skill, load_catalog,
    new_step, robot_issues, validate_plan, write_json)

MIME = "application/x-bimanual-skill"
STEP_MIME = "application/x-bimanual-step"
STATUS = {"idle": "未开始", "executing": "执行中", "awaiting_verification": "等待结果确认",
    "failed": "失败／已暂停", "timed_out": "超时停止", "cancelled": "已取消",
    "succeeded": "已完成", "correcting": "人工纠正中"}
TERMINAL = {"succeeded", "cancelled", "timed_out", "failed"}


class SkillLibrary(QListWidget):
    def mimeData(self, items):
        data = QMimeData()
        if items:
            data.setData(MIME, items[0].data(Qt.UserRole).encode())
        return data


class SkillLane(QListWidget):
    add_requested = pyqtSignal(str, int)
    move_requested = pyqtSignal(str, int)
    order_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setViewMode(QListView.IconMode)
        self.setFlow(QListView.LeftToRight)
        self.setWrapping(False)
        self.setMovement(QListView.Snap)
        self.setGridSize(QSize(218, 112))
        self.setFixedHeight(142)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDefaultDropAction(Qt.CopyAction)
        self.setDropIndicatorShown(True)
        self.setAcceptDrops(True)
        self.setStyleSheet("QListWidget::item {padding:8px;border:1px solid #374357;border-radius:6px;}")

    def mimeData(self, items):
        data = QMimeData()
        if items:
            data.setData(STEP_MIME, items[0].data(Qt.UserRole).encode())
        return data

    def startDrag(self, _actions):
        # Reorder the PLAN explicitly. IconMode's native movement only changes
        # icon coordinates, not model row order. Copy transport avoids Qt doing
        # a second source-row deletion after our authoritative move.
        drag = QDrag(self)
        drag.setMimeData(self.mimeData(self.selectedItems()))
        drag.exec_(Qt.CopyAction)

    def dragEnterEvent(self, event):
        if (event.mimeData().hasFormat(MIME) or event.mimeData().hasFormat(STEP_MIME)) and self.isEnabled():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if (event.mimeData().hasFormat(MIME) or event.mimeData().hasFormat(STEP_MIME)) and self.isEnabled():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasFormat(MIME):
            position = self.indexAt(event.pos()).row()
            self.add_requested.emit(bytes(event.mimeData().data(MIME)).decode(),
                                    position if position >= 0 else self.count())
            event.acceptProposedAction()
        elif event.mimeData().hasFormat(STEP_MIME):
            position = self.indexAt(event.pos()).row()
            self.move_requested.emit(bytes(event.mimeData().data(STEP_MIME)).decode(),
                position if position >= 0 else self.count()-1)
            event.setDropAction(Qt.CopyAction)
            event.accept()
        else:
            event.ignore()


class SkillComposer(QWidget):
    open_recording = pyqtSignal(str)

    def __init__(self, workspace, project_root):
        super().__init__()
        self.workspace, self.project_root = Path(workspace), Path(project_root)
        self.catalog = load_catalog(project_root)
        self.plan = default_plan(self.catalog)
        self.dirty, self.loading, self.inspector_dirty = False, False, False
        self.run, self.watched_root, self.last_snapshot = None, None, None
        self.build_ui()
        self.render_plan()
        self.timer = QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self.poll_execution)
        self.timer.start()

    def build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 8)
        title = QHBoxLayout()
        heading = QLabel("技能编排  /  串行初号机")
        heading.setObjectName("brand")
        title.addWidget(heading)
        title.addStretch()
        for text, callback in (("打开计划", self.load_dialog), ("保存计划", self.save_dialog),
                               ("载入双臂模板", self.load_template), ("检查计划", self.check_plan)):
            button = QPushButton(text)
            button.clicked.connect(callback)
            title.addWidget(button)
        outer.addLayout(title)
        self.notice = QLabel("编排不等于执行 · 演练不连接机器人 · 真机只能交给 Harness 明确启动 · 尚不自动评价或训练")
        self.notice.setObjectName("banner")
        self.notice.setWordWrap(True)
        outer.addWidget(self.notice)
        meta = QHBoxLayout()
        meta.addWidget(QLabel("任务名"))
        self.name_edit = QLineEdit(self.plan["name"])
        meta.addWidget(self.name_edit, 1)
        meta.addWidget(QLabel("有限轮次"))
        self.cycles_spin = QSpinBox()
        self.cycles_spin.setRange(1, 20)
        self.cycles_spin.setToolTip("每轮重新进行现场检查；不会自动清理液体或恢复物体")
        meta.addWidget(self.cycles_spin)
        outer.addLayout(meta)

        body = QSplitter(Qt.Horizontal)
        library_panel = QWidget()
        library_layout = QVBoxLayout(library_panel)
        library_layout.setContentsMargins(0, 0, 8, 0)
        library_layout.addWidget(QLabel("技能库 · 拖入下方或双击添加"))
        self.library = SkillLibrary()
        self.library.setDragEnabled(True)
        self.library.setDragDropMode(QAbstractItemView.DragOnly)
        for skill in self.catalog["skills"]:
            state = "人工检查" if skill["kind"] == "operator_check" else (
                "已登记验收" if skill.get("verification", {}).get("status") == "verified" else "待实机验收")
            item = QListWidgetItem(f"{skill['name']}\nv{skill['version']} · {state}")
            item.setData(Qt.UserRole, skill["id"])
            item.setToolTip(skill["description"])
            self.library.addItem(item)
        library_layout.addWidget(self.library)
        hint = QLabel("策略技能当前输出14维双臂动作，统一占用双臂。\n首版只支持串行，不支持任意脚本或并行。")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        library_layout.addWidget(hint)
        body.addWidget(library_panel)

        inspector = QWidget()
        form_box = QVBoxLayout(inspector)
        form_box.setContentsMargins(8, 0, 8, 0)
        self.skill_title = QLabel("技能检查器")
        form_box.addWidget(self.skill_title)
        self.skill_details = QLabel()
        self.skill_details.setWordWrap(True)
        self.skill_details.setTextFormat(Qt.PlainText)
        form_box.addWidget(self.skill_details)
        form = QFormLayout()
        self.timeout_spin = QDoubleSpinBox()
        self.timeout_spin.setRange(1, 600)
        self.timeout_spin.setSuffix(" 秒")
        self.chunk_spin = QSpinBox()
        self.chunk_spin.setRange(1, 50)
        self.retry_spin = QSpinBox()
        self.retry_spin.setRange(0, 2)
        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText("此步骤的目标与验收注意事项")
        form.addRow("步骤超时（含等待确认）", self.timeout_spin)
        form.addRow("动作块预算（非成功条件）", self.chunk_spin)
        form.addRow("人工调整后最多重试", self.retry_spin)
        form.addRow("步骤备注", self.note_edit)
        form_box.addLayout(form)
        self.apply_btn = QPushButton("更新技能块")
        self.apply_btn.setObjectName("primary")
        self.apply_btn.clicked.connect(self.apply_step)
        form_box.addWidget(self.apply_btn)
        ordering = QHBoxLayout()
        self.before_btn, self.after_btn, self.delete_btn = QPushButton("← 前移"), QPushButton("后移 →"), QPushButton("删除技能块")
        self.before_btn.clicked.connect(lambda: self.move_step(-1))
        self.after_btn.clicked.connect(lambda: self.move_step(1))
        self.delete_btn.clicked.connect(self.delete_step)
        for button in (self.before_btn, self.after_btn, self.delete_btn):
            ordering.addWidget(button)
        form_box.addLayout(ordering)
        self.validation = QLabel("修改后检查计划；只有结果确认才能推进下一步。")
        self.validation.setWordWrap(True)
        self.validation.setTextFormat(Qt.PlainText)
        self.validation.setObjectName("muted")
        form_box.addWidget(self.validation)
        form_box.addStretch()
        body.addWidget(inspector)

        execution = QWidget()
        execution_layout = QVBoxLayout(execution)
        execution_layout.setContentsMargins(8, 0, 0, 0)
        self.run_status = QLabel("执行观察 · 尚未启动")
        self.run_status.setWordWrap(True)
        self.run_status.setTextFormat(Qt.PlainText)
        execution_layout.addWidget(self.run_status)
        self.steps_tree = QTreeWidget()
        self.steps_tree.setHeaderLabels(["步骤", "状态"])
        self.steps_tree.setMinimumWidth(250)
        execution_layout.addWidget(self.steps_tree, 1)
        self.event_log = QPlainTextEdit()
        self.event_log.setReadOnly(True)
        self.event_log.setPlaceholderText("运行后显示追加式事件日志；每次执行保存独立计划快照。")
        self.event_log.setMaximumBlockCount(200)
        execution_layout.addWidget(self.event_log, 1)
        body.addWidget(execution)
        body.setSizes([230, 600, 540])
        outer.addWidget(body, 1)

        actions = QHBoxLayout()
        self.preview_btn = QPushButton("▶ 演练计划（无机械臂）")
        self.preview_btn.setObjectName("primary")
        self.cancel_btn = QPushButton("取消演练")
        self.confirm_btn = QPushButton("确认本步（仅演练）")
        self.fail_btn = QPushButton("标记失败（仅演练）")
        self.harness_btn = QPushButton("交给 Harness（不启动运动）")
        for button, callback in ((self.preview_btn, self.start_preview), (self.cancel_btn, self.cancel_preview),
            (self.confirm_btn, lambda: self.confirm_preview(True)), (self.fail_btn, lambda: self.confirm_preview(False)),
            (self.harness_btn, self.handoff)):
            button.clicked.connect(callback)
            actions.addWidget(button)
        outer.addLayout(actions)
        watchers = QHBoxLayout()
        self.follow_btn = QPushButton("跟随最近一次 Harness 技能执行")
        self.follow_btn.clicked.connect(self.follow_robot)
        self.recording_btn = QPushButton("打开本次真实录制 → 回放评价")
        self.recording_btn.clicked.connect(self.open_run_recording)
        watchers.addWidget(self.follow_btn)
        watchers.addWidget(self.recording_btn)
        watchers.addStretch()
        outer.addLayout(watchers)
        outer.addWidget(QLabel("技能顺序轨 · 拖动块调整顺序 · 宽度不代表执行时长 · 完成条件决定切换"))
        self.lane = SkillLane()
        outer.addWidget(self.lane)
        self.library.itemDoubleClicked.connect(lambda item: self.add_skill(item.data(Qt.UserRole)))
        self.lane.add_requested.connect(self.add_skill)
        self.lane.move_requested.connect(self.move_step_to)
        self.lane.order_changed.connect(self.sync_order)
        self.lane.currentRowChanged.connect(self.select_step)
        self.name_edit.textChanged.connect(self.meta_changed)
        self.cycles_spin.valueChanged.connect(self.meta_changed)
        for signal in (self.timeout_spin.valueChanged, self.chunk_spin.valueChanged,
                       self.retry_spin.valueChanged, self.note_edit.textChanged):
            signal.connect(self.form_changed)
        self.update_execution_controls()

    def active(self):
        if not self.last_snapshot:
            return False
        if self.last_snapshot["mode"] == "robot" and self.last_snapshot["status"] == "failed":
            return True  # Still a live HOLD session: operator may correct/retry.
        return self.last_snapshot["status"] not in TERMINAL | {"idle"}

    def editable(self, allow_form=False):
        if self.active():
            QMessageBox.information(self, "执行计划已冻结", "执行中不能修改计划。真机请在 Harness 窗口停止；演练可在本页取消。")
            return False
        if self.inspector_dirty and not allow_form:
            QMessageBox.information(self, "先更新技能块", "检查器里有未应用修改，请先点击“更新技能块”。")
            return False
        return True

    def form_changed(self, *_args):
        if not self.loading:
            self.inspector_dirty = True

    def meta_changed(self, *_args):
        if not self.loading:
            self.plan.update(name=self.name_edit.text(), cycles=self.cycles_spin.value())
            self.dirty = True

    def render_plan(self, selected=0):
        self.loading = True
        self.lane.blockSignals(True)
        self.name_edit.setText(self.plan["name"])
        self.cycles_spin.setValue(self.plan["cycles"])
        self.lane.clear()
        for number, step in enumerate(self.plan["steps"], 1):
            skill = find_skill(self.catalog, step["skill_id"], step["skill_version"])
            item = QListWidgetItem(f"{number:02d}  {skill['name']}\nv{skill['version']} · {step['timeout_s']:g}s 超时\n"
                +(f"最多 {step['chunk_budget']} 个动作块，后验收" if skill["kind"] == "policy" else "人工证据确认后继续"))
            item.setData(Qt.UserRole, step["id"])
            item.setSizeHint(QSize(204, 100))
            self.lane.addItem(item)
        self.loading = False
        self.lane.setCurrentRow(min(selected, len(self.plan["steps"])-1))
        self.lane.blockSignals(False)
        self.inspector_dirty = False
        self.select_step(self.lane.currentRow())
        self.render_steps()

    def select_step(self, row):
        if self.loading:
            return
        if not 0 <= row < len(self.plan["steps"]):
            return
        if self.inspector_dirty:
            self.lane.blockSignals(True)
            self.lane.setCurrentRow(self._inspected_row)
            self.lane.blockSignals(False)
            QMessageBox.information(self, "先更新技能块", "请先更新当前技能块，再选择另一个步骤。")
            return
        self._inspected_row = row
        self.loading = True
        step = self.plan["steps"][row]
        skill = find_skill(self.catalog, step["skill_id"], step["skill_version"])
        self.skill_title.setText(f"技能检查器 · {row+1}. {skill['name']} @ v{skill['version']}")
        self.skill_details.setText(skill["description"]+"\n\n"+
            ("固定提示词："+skill["prompt"]+"\n占用：左臂 + 右臂\n前置：现场确认、观测新鲜、控制权独占\n完成：暂停后人工验收"
             if skill["kind"] == "policy" else "不发布运动指令。暂停等待操作员提供证据。"))
        self.timeout_spin.setValue(step["timeout_s"])
        self.chunk_spin.setValue(step["chunk_budget"])
        self.retry_spin.setValue(step["max_retries"])
        self.note_edit.setText(step["note"])
        self.chunk_spin.setEnabled(skill["kind"] == "policy" and not self.active())
        self.inspector_dirty, self.loading = False, False

    def apply_step(self):
        row = self.lane.currentRow()
        if not self.editable(allow_form=True) or row < 0:
            return
        self.plan["steps"][row].update(timeout_s=self.timeout_spin.value(), chunk_budget=self.chunk_spin.value(),
            max_retries=self.retry_spin.value(), note=self.note_edit.text())
        self.dirty, self.inspector_dirty = True, False
        self.render_plan(row)

    def add_skill(self, skill_id, position=-1):
        if not self.editable():
            return
        skill = next((s for s in self.catalog["skills"] if s["id"] == skill_id), None)
        if skill is None:
            return
        position = position if position >= 0 else len(self.plan["steps"])
        self.plan["steps"].insert(position, new_step(skill))
        self.dirty = True
        self.render_plan(position)

    def move_step(self, offset):
        row = self.lane.currentRow()
        if not self.editable() or not 0 <= row+offset < len(self.plan["steps"]):
            return
        self.plan["steps"].insert(row+offset, self.plan["steps"].pop(row))
        self.dirty = True
        self.render_plan(row+offset)

    def move_step_to(self, step_id, position):
        if not self.editable():
            return
        row = next((i for i, step in enumerate(self.plan["steps"]) if step["id"] == step_id), None)
        if row is None or not 0 <= position < len(self.plan["steps"]):
            return
        self.plan["steps"].insert(position, self.plan["steps"].pop(row))
        self.dirty = True
        self.render_plan(position)

    def delete_step(self):
        row = self.lane.currentRow()
        if self.editable() and row >= 0:
            self.plan["steps"].pop(row)
            self.dirty = True
            self.render_plan(row)

    def sync_order(self):
        if self.loading:
            return
        if self.active():
            self.render_plan()
            return
        by_id = {s["id"]: s for s in self.plan["steps"]}
        self.plan["steps"] = [by_id[self.lane.item(i).data(Qt.UserRole)] for i in range(self.lane.count())]
        self.dirty = True
        self.render_plan(self.lane.currentRow())

    def checked_plan(self):
        if self.inspector_dirty:
            raise ValueError("请先点击“更新技能块”，避免遗漏尚未应用的参数")
        return validate_plan(self.plan, self.catalog)

    def check_plan(self):
        try:
            self.checked_plan()
            issues = robot_issues(self.plan, self.catalog, self.project_root)
            self.validation.setText("串行结构检查通过，可以无机械臂演练。\n"+
                ("真机仍被阻止：\n"+"\n".join(issues) if issues else "实机验收记录检查通过；仍须在 Harness 确认启动和逐步验收。"))
            return True
        except Exception as exc:
            self.validation.setText("计划未通过："+str(exc))
            return False

    def save_plan(self, path):
        plan = self.checked_plan()
        path = Path(path)
        if path.exists():
            raise ValueError("请保存到新文件，保留旧计划版本")
        write_json(path, plan)
        self.dirty = False
        return path

    def save_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "保存新版本计划（不覆盖旧版本）",
            str(self.workspace/"plans"/f"bimanual_{time.time_ns()}.json"), "JSON (*.json)")
        if path:
            try:
                self.save_plan(path)
                self.validation.setText("计划已保存："+path)
            except Exception as exc:
                QMessageBox.warning(self, "未保存", str(exc))

    def confirm_discard(self):
        return not (self.dirty or self.inspector_dirty) or QMessageBox.question(self, "未保存的技能计划",
            "是否放弃尚未保存的编排修改？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def load_plan(self, path):
        plan = validate_plan(json.loads(Path(path).read_text()), self.catalog)
        self.plan = plan
        self.dirty = self.inspector_dirty = False
        self.render_plan()

    def load_dialog(self):
        if not self.editable() or not self.confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "打开技能计划", str(self.workspace/"plans"), "JSON (*.json)")
        if path:
            try:
                self.load_plan(path)
            except Exception as exc:
                QMessageBox.warning(self, "无法打开计划", str(exc))

    def load_template(self):
        if self.editable() and self.confirm_discard():
            self.plan = default_plan(self.catalog)
            self.dirty, self.inspector_dirty = False, False
            self.render_plan()

    def start_preview(self):
        if not self.editable():
            return
        try:
            self.run = TaskRun(self.checked_plan(), self.catalog, self.workspace/"skill_runs")
            self.watched_root = self.run.root
            self.run.start()
            self.poll_execution()
        except Exception as exc:
            QMessageBox.warning(self, "演练未启动", str(exc))

    def confirm_preview(self, success):
        if not self.run or self.watched_root != self.run.root:
            return
        snapshot = self.run.snapshot()
        if snapshot["status"] == "awaiting_verification":
            try:
                self.run.confirm(success, "演练按钮模拟的结果；不是机器人成功/失败证据", snapshot["invocation_id"])
            except Exception as exc:
                self.preview_error(exc)
                return
            self.poll_execution()

    def cancel_preview(self):
        if self.run and self.watched_root == self.run.root:
            try:
                self.run.cancel()
            except Exception as exc:
                self.preview_error(exc)
                return
            self.poll_execution()

    def preview_error(self, exc):
        snapshot = self.run.snapshot()
        snapshot.update(status="cancelled", reason="演练日志异常，已停止推进："+str(exc))
        self.last_snapshot, self.run, self.watched_root = snapshot, None, None
        self.run_status.setText(snapshot["reason"]+"\n未连接机械臂。日志可能不完整，不能当作成功执行。")
        self.render_steps()
        self.update_execution_controls()

    def poll_execution(self):
        if self.run and self.watched_root == self.run.root:
            try:
                self.run.check_timeout()
                snapshot = self.run.snapshot()
                if snapshot["status"] == "executing" and snapshot["deadline_remaining_s"] <= self.run.step["timeout_s"]-.7:
                    for _ in range(self.run.step["chunk_budget"]):
                        self.run.chunk_done()
                    self.run.request_verification("synthetic_preview_budget")
            except Exception as exc:
                self.preview_error(exc)
                return
        if self.watched_root:
            try:
                s = json.loads((self.watched_root/"run.json").read_text())
                required = {"status", "mode", "cycle", "cycles", "step_index", "step_id", "skill_name",
                            "reason", "chunks", "results", "plan_sha256"}
                if not isinstance(s, dict) or not required <= s.keys() or s["mode"] not in ("preview", "robot") or s["status"] not in STATUS:
                    raise ValueError("Invalid execution snapshot")
                self.last_snapshot = s
                if s["plan_sha256"] == self.run_digest() and self.lane.currentRow() != s["step_index"] and not self.inspector_dirty:
                    self.lane.setCurrentRow(s["step_index"])
                prefix = "演练（非真机）" if s["mode"] == "preview" else "真机 · 在 Harness 控制"
                self.run_status.setText(f"{prefix}\n第 {s['cycle']}/{s['cycles']} 轮 · 步骤 {s['step_index']+1} · {s['skill_name']}\n"
                    f"{STATUS.get(s['status'], s['status'])} · 已执行 {s['chunks']} 个动作块\n{s['reason']}\n记录：{self.watched_root}")
                with (self.watched_root/"events.jsonl").open() as handle:
                    lines = deque(handle, maxlen=80)
                events = [json.loads(line) for line in lines]
                self.event_log.setPlainText("\n".join(f"{e['elapsed_s']:7.2f}s  轮{e['cycle']} / 步{e['step_index']+1}  "
                    f"{e['event']}  {e.get('evidence', e.get('reason', ''))}" for e in events))
                self.event_log.verticalScrollBar().setValue(self.event_log.verticalScrollBar().maximum())
            except (OSError, ValueError, KeyError, TypeError):
                pass  # A partially appended journal line is retried on the next poll.
        self.render_steps()
        self.update_execution_controls()

    def render_steps(self):
        self.steps_tree.clear()
        s = self.last_snapshot
        if s and s["plan_sha256"] != self.run_digest():
            s = None
        for i, step in enumerate(self.plan["steps"]):
            skill = find_skill(self.catalog, step["skill_id"], step["skill_version"])
            state = "待执行"
            if s:
                results = [r for r in s["results"] if r["cycle"] == s["cycle"] and r["step_id"] == step["id"]]
                if results:
                    state = "已验收" if results[-1]["success"] else "失败"
                if step["id"] == s["step_id"]:
                    state = STATUS.get(s["status"], s["status"])
            self.steps_tree.addTopLevelItem(QTreeWidgetItem([f"{i+1}. {skill['name']}", state]))
        self.steps_tree.resizeColumnToContents(0)

    def run_digest(self):
        from pi05_piper.skills import digest
        return digest(self.plan)

    def update_execution_controls(self):
        active = self.active()
        local = bool(self.run and self.watched_root == self.run.root)
        waiting = bool(local and self.last_snapshot and self.last_snapshot["status"] == "awaiting_verification")
        self.preview_btn.setEnabled(not active)
        self.cancel_btn.setEnabled(local and active)
        self.confirm_btn.setEnabled(waiting)
        self.fail_btn.setEnabled(waiting)
        self.harness_btn.setEnabled(not active)
        for widget in (self.lane, self.library, self.name_edit, self.cycles_spin, self.timeout_spin,
            self.retry_spin, self.note_edit, self.apply_btn, self.before_btn, self.after_btn, self.delete_btn):
            widget.setEnabled(not active)
        self.chunk_spin.setEnabled(not active)
        path = self.last_snapshot.get("feedback_path") if self.last_snapshot else None
        self.recording_btn.setEnabled(bool(path and (Path(path)/"live.json").is_file()))

    def handoff(self):
        if not self.editable():
            return
        try:
            self.checked_plan()
            issues = robot_issues(self.plan, self.catalog, self.project_root)
            if issues:
                raise ValueError("\n".join(issues)+"\n\n未验证的技能只允许演练，不能通过修改计划绕过。")
            path = self.workspace/"plans"/f"handoff_{time.time_ns()}.json"
            self.save_plan(path)
            if not QProcess.startDetached("/usr/bin/env", ["BIMANUAL_SKILL_PLAN="+str(path),
                    "/bin/bash", str(self.project_root/"gui/run_harness_inference_gui.sh")])[0]:
                raise RuntimeError("Harness 窗口未启动")
            self.validation.setText("计划已交给 Harness。尚未发布动作；请勿同时启动另一个真机控制窗口。")
        except Exception as exc:
            QMessageBox.warning(self, "真机执行未启动", str(exc))

    def follow_robot(self):
        if not self.editable() or not self.confirm_discard():
            return
        runs = list((self.workspace/"skill_runs").glob("robot_*/run.json"))
        if not runs:
            QMessageBox.information(self, "尚无真机技能执行", "先在 Harness 加载、确认并启动已验收的技能计划。")
            return
        root = max(runs, key=lambda path: path.stat().st_mtime_ns).parent
        try:
            self.load_plan(root/"plan.json")
            self.watched_root = root
            self.poll_execution()
        except Exception as exc:
            QMessageBox.warning(self, "无法跟随", str(exc))

    def open_run_recording(self):
        if self.last_snapshot and self.last_snapshot.get("feedback_path"):
            self.open_recording.emit(self.last_snapshot["feedback_path"])

    def confirm_close(self):
        if self.run and self.watched_root == self.run.root and self.active():
            if QMessageBox.question(self, "演练仍在进行", "取消演练并退出？", QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No) != QMessageBox.Yes:
                return False
            self.cancel_preview()
        return self.confirm_discard()
