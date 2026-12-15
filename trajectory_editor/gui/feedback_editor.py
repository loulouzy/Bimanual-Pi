#!/usr/bin/env python3
"""剪映式机器人片段评价初号机。Offline only: no ROS or robot imports."""
from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

import numpy as np
from PyQt5.QtCore import Qt, QProcess, QRectF, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QKeySequence, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (QApplication, QComboBox, QFileDialog, QGridLayout, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QScrollArea,
    QShortcut, QSlider, QSplitter, QTextEdit, QVBoxLayout, QWidget, QDoubleSpinBox,
    QLineEdit, QAbstractSpinBox, QLayout, QCheckBox, QTabWidget)

from pi05_piper.feedback.bundle import (AnnotationStore, CAMERAS, QUALITIES, ReplayBundle,
    export_feedback, new_segment)
from pi05_piper.feedback.editing import (clips, empty_edit, presentation, split_at, split_range,
    remove_range, trim_clip)

QUALITY_COLORS = {"excellent": "#39cbb3", "good": "#6b96ec", "bad": "#f27572", "uncertain": "#a49ab5"}
QUALITY_COLORS.update(success="#39cbb3", suboptimal="#e6b75a", failure="#f27572")
SOURCE_COLORS = {"model": "#5779b5", "human": "#b28ce0", "reset": "#916454",
                 "demonstration": "#598e86", "observation": "#525c6b"}
SOURCE_TITLES = {"model": "模型", "human": "人工", "reset": "复位", "demonstration": "采集示教", "observation": "仅观测"}


class TrajectoryView(QWidget):
    def __init__(self):
        super().__init__()
        self.bundle, self.frame, self.joint, self.selection = None, 0, 0, None
        self.kept_mask = None
        self.setMinimumHeight(110)

    def plotted_values(self):
        contract = self.bundle.manifest.get("signal_contract", {})
        if contract.get("kind") == "x1_joint_rad_gripper_ratio_v1":
            column = self.joint % len(contract["state_names"])
            return np.column_stack((self.bundle.data["state"][:, column], self.bundle.data["action"][:, column]))
        if contract.get("kind") == "explicit_joint_deg_cartesian_mm_xyzw_v1":
            key, column = ("state", self.joint) if self.joint < 16 else ("action", self.joint-16)
            return self.bundle.data[key][:, [column]]
        return np.concatenate([self.bundle.data[k][:, [self.joint, self.joint+7]] for k in ("state", "action")], axis=1)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#151a23"))
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QColor("#9aabc0"))
        contract = self.bundle.manifest.get("signal_contract", {}) if self.bundle else {}
        explicit_16d = contract.get("kind") == "explicit_joint_deg_cartesian_mm_xyzw_v1"
        x1 = contract.get("kind") == "x1_joint_rad_gripper_ratio_v1"
        if x1:
            column = self.joint % len(contract["state_names"])
            unit = "0–1 开度" if contract["state_names"][column].endswith("gripper") else "rad"
            painter.drawText(15, 20, f"{contract['state_names'][column]} [{unit}] · 目标与实测共用坐标轴")
        elif explicit_16d:
            width = len(contract["state_names"])
            key, column = ("state", self.joint) if self.joint < width else ("action", self.joint-width)
            painter.drawText(15, 20, f"{contract[key+'_names'][column]} [{contract[key+'_units'][column]}] · "
                             +( "实测关节反馈" if key == "state" else "目标指令"))
        else:
            painter.drawText(15, 20, "双臂轨迹   青：左臂  紫：右臂   实线：反馈  虚线：实际目标")
        if self.bundle is None:
            return
        area = QRectF(50 if x1 else 15, 34, max(1, self.width()-(65 if x1 else 30)), max(1, self.height()-44))
        times = self.bundle.seconds
        values = self.plotted_values()
        finite = values[np.isfinite(values)]
        low, high = float(finite.min()), float(finite.max())
        margin = max(.01, (high-low)*.12)
        low, high = low-margin, high+margin
        if x1 and contract["state_names"][self.joint % len(contract["state_names"])].endswith("gripper"):
            low, high = 0., 1.
        if x1:
            for value, y in ((high, area.top()+4), (low, area.bottom())):
                text = f"{value*100:.0f}%" if unit == "0–1 开度" else f"{value:.2f}"
                painter.drawText(QRectF(0,y-10,44,18),Qt.AlignRight,text)
        for factor in (.25, .5, .75):
            painter.setPen(QColor("#27303c"))
            y = area.top()+factor*area.height()
            painter.drawLine(int(area.left()), int(y), int(area.right()), int(y))
        if self.selection:
            a, b = self.selection
            painter.fillRect(QRectF(area.left()+times[a]/self.bundle.duration*area.width(), area.top(),
                max(2, (times[b]-times[a])/self.bundle.duration*area.width()), area.height()), QColor(53, 194, 175, 25))
        stride = max(1, len(times)//1600)
        for column in range(values.shape[1]):
            path = QPainterPath()
            moved = False
            for position, i in enumerate(range(0, len(times), stride)):
                if not np.isfinite(values[i, column]) or (self.kept_mask is not None and not self.kept_mask[i]):
                    moved = False
                    continue
                x = area.left()+times[i]/self.bundle.duration*area.width()
                y = area.bottom()-(float(values[i, column])-low)/(high-low)*area.height()
                path.lineTo(x, y) if moved else path.moveTo(x, y)
                moved = True
            pen = QPen(QColor(("#42caba" if column == 0 else "#ffbb66") if x1 else
                             ("#42caba" if column%2 == 0 else "#bd93ef")), 1.8 if x1 else 1.5)
            if (x1 and column == 1) or (not x1 and column >= 2):
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            painter.drawPath(path)
        painter.setPen(QPen(QColor("#edf3ff"), 1))
        x = area.left()+times[self.frame]/self.bundle.duration*area.width()
        painter.drawLine(int(x), int(area.top()), int(x), int(area.bottom()))


class Timeline(QWidget):
    seek = pyqtSignal(int)
    range_changed = pyqtSignal(int, int)
    segment_selected = pyqtSignal(str)
    clip_selected = pyqtSignal(object, int)

    def __init__(self):
        super().__init__()
        self.bundle, self.frame, self.selection = None, 0, None
        self.segments, self.selected_id = [], None
        self.clips, self.deleted, self.selected_clip_start, self.kept_mask = [], [], None, None
        self.scale, self.drag = 90, None
        self.setMinimumHeight(222)
        self.setMouseTracking(True)

    def resize_for_bundle(self):
        self.setMinimumWidth(int(100+(self.bundle.duration if self.bundle else 10)*self.scale))
        self.update()

    def x(self, seconds):
        return 98+seconds*self.scale

    def index(self, x):
        return self.bundle.frame_at(max(0, (x-98)/self.scale))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#131821"))
        painter.setRenderHint(QPainter.Antialiasing)
        for title, y in (("画面", 40), ("左 / 右臂", 83), ("控制来源", 126), ("片段评价", 169)):
            painter.fillRect(QRectF(0, y, self.width(), 39), QColor("#1d2430"))
            painter.setPen(QColor("#b1bdce"))
            painter.drawText(12, y+24, title)
        if self.bundle is None:
            painter.setPen(QColor("#758398"))
            painter.drawText(115, 194, "打开录制素材后，在此拖拽圈选片段")
            return
        duration = self.bundle.duration
        tick = next((value for value in (.25, .5, 1, 2, 5, 10, 30, 60, 120, 300, 600) if value*self.scale >= 65), 600)
        for i in range(math.ceil(duration/tick)+1):
            x = self.x(i*tick)
            painter.setPen(QColor("#374352"))
            painter.drawLine(int(x), 25, int(x), 209)
            painter.setPen(QColor("#8c9aaf"))
            painter.drawText(int(x)+4, 20, f"{i*tick:g}s")
        for start, end in self.deleted:
            for y in (44, 87):
                painter.fillRect(QRectF(self.x((start-self.bundle.origin)/1e9), y,
                    (end-start)/1e9*self.scale, 30), QColor("#3c2429"))
        for number, clip in enumerate(self.clips):
            start, end = [(clip[key]-self.bundle.origin)/1e9 for key in ("start_ns", "end_ns")]
            for y, color in ((44, "#2b6579"), (87, "#24483f")):
                rect = QRectF(self.x(start), y, max(2, (end-start)*self.scale-2), 30)
                painter.fillRect(rect, QColor(color))
                if clip["start_ns"] == self.selected_clip_start:
                    painter.setPen(QPen(QColor("#f3fafb"), 2))
                    painter.drawRect(rect)
                if y == 44 and rect.width() > 42:
                    painter.setPen(QColor("#d8f4f5"))
                    painter.drawText(rect.adjusted(6, 0, -2, 0), Qt.AlignVCenter, f"块 {number+1} · 视频＋动作")
        # Two thin normalized state traces provide visual navigation cues.
        sides = ((8, "#42caba"), (0, "#bd93ef")) if self.bundle.manifest.get("signal_contract", {}).get("kind") == "explicit_joint_deg_cartesian_mm_xyzw_v1" else ((0, "#42caba"), (7, "#bd93ef"))
        if self.bundle.manifest.get("signal_contract", {}).get("kind") == "x1_joint_rad_gripper_ratio_v1":
            sides = [(7*i, "#42caba" if side == "left" else "#bd93ef")
                     for i, side in enumerate(self.bundle.manifest["signal_contract"]["arm_order"])]
        for side, color in sides:
            values = self.bundle.data["state"][:, side]
            span = max(.01, float(np.ptp(values)))
            minimum = float(values.min())
            path = QPainterPath()
            moved = False
            for position, index in enumerate(range(0, len(values), max(1, len(values)//2000))):
                if self.kept_mask is not None and not self.kept_mask[index]:
                    moved = False
                    continue
                x = self.x(self.bundle.seconds[index])
                y = 111-(float(values[index])-minimum)/span*20
                path.lineTo(x, y) if moved else path.moveTo(x, y)
                moved = True
            painter.setPen(QPen(QColor(color), 1.5))
            painter.drawPath(path)
        start = 0
        sources = self.bundle.data["source"]
        for i in range(1, len(sources)+1):
            if i == len(sources) or sources[i] != sources[start]:
                end = self.bundle.seconds[i] if i < len(sources) else duration
                x = self.x(self.bundle.seconds[start])
                width = max(1, (end-self.bundle.seconds[start])*self.scale)
                painter.fillRect(QRectF(x, 132, width-1, 26), QColor(SOURCE_COLORS[str(sources[start])]))
                if width > 65:
                    painter.setPen(QColor("#ffffff"))
                    title = SOURCE_TITLES[str(sources[start])]
                    painter.drawText(int(x)+8, 150, title)
                start = i
        for segment in self.segments:
            start = (segment["start_ns"]-self.bundle.origin)/1e9
            end = (segment["end_ns"]-self.bundle.origin)/1e9
            rect = QRectF(self.x(start), 174, max(3, (end-start)*self.scale), 29)
            painter.fillRect(rect, QColor(QUALITY_COLORS[segment["quality"]]))
            painter.setPen(QColor("#111720"))
            if rect.width() > 40:
                painter.drawText(rect.adjusted(7, 0, -3, 0), Qt.AlignVCenter, QUALITIES[segment["quality"]])
        if self.selection:
            first, last = self.selection
            start, end = self.bundle.interval(first, last)
            a, b = self.x((start-self.bundle.origin)/1e9), self.x((end-self.bundle.origin)/1e9)
            painter.setPen(QPen(QColor("#f3fafb"), 2))
            painter.drawRect(QRectF(a, 171, max(2, b-a), 35))
            for x in (a, b):
                painter.fillRect(QRectF(x-3, 168, 6, 42), QColor("#f3fafb"))
        painter.setPen(QPen(QColor("#f1f7ff"), 1.5))
        x = self.x(self.bundle.seconds[self.frame])
        painter.drawLine(int(x), 26, int(x), 215)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QRectF(x-4, 23, 8, 8))

    def mousePressEvent(self, event):
        if not self.bundle or event.button() != Qt.LeftButton:
            return
        index = self.index(event.x())
        if 40 <= event.y() <= 123:
            if event.modifiers() & Qt.ShiftModifier:
                self.drag = ("new", index)
                self.range_changed.emit(index, index)
            else:
                stamp = int(self.bundle.times[index])
                clip = next((c for c in self.clips if c["start_ns"] <= stamp < c["end_ns"]), None)
                self.clip_selected.emit(clip["start_ns"] if clip else None, index)
                self.drag = ("seek", index)
            return
        if event.y() >= 166:
            if self.selection:
                start, end = self.bundle.interval(*self.selection)
                if abs(event.x()-self.x((start-self.bundle.origin)/1e9)) < 9:
                    self.drag = ("start", self.selection[1])
                    return
                if abs(event.x()-self.x((end-self.bundle.origin)/1e9)) < 9:
                    self.drag = ("end", self.selection[0])
                    return
            stamp = int(self.bundle.times[index])
            for segment in self.segments:
                if segment["start_ns"] <= stamp < segment["end_ns"] and not event.modifiers() & Qt.ShiftModifier:
                    self.segment_selected.emit(segment["id"])
                    return
            self.drag = ("new", index)
            self.range_changed.emit(index, index)
        else:
            self.drag = ("seek", index)
            self.seek.emit(index)

    def mouseMoveEvent(self, event):
        if not self.bundle or self.drag is None:
            return
        mode, anchor = self.drag
        index = self.index(event.x())
        if mode == "seek":
            self.seek.emit(index)
        else:
            self.range_changed.emit(min(index, anchor), max(index, anchor))

    def mouseReleaseEvent(self, event):
        self.drag = None


class FeedbackEditor(QMainWindow):
    def __init__(self, workspace=None, follow_latest=False):
        super().__init__()
        self.workspace = Path(workspace or ROOT/"data/feedback_editor")
        self.bundle, self.store, self.annotations = None, None, None
        self.frame, self.selection, self.selected_id = 0, None, None
        self.dirty, self.loading, self.playing, self.form_dirty = False, False, False, False
        self.process = None
        self.pixmap_cache = {}
        self.undo_stack, self.redo_stack = [], []
        self.follow_latest = follow_latest
        self.pending_live = None
        self.selected_clip_start, self.cut_clips, self.cut_mapping = None, [], None
        self.extra_source_roots = []
        self.setWindowTitle("轨迹剪辑台 · 技能编排 / 回放评价")
        self.resize(1480, 1020)
        self.setMinimumSize(1050, 760)
        self.build_ui()
        # The stacked inspector/timeline must not overlap the video on resize.
        self.setMinimumSize(self.minimumSize().expandedTo(self.minimumSizeHint()))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.play_tick)
        self.timer.setInterval(25)
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(500)
        self.live_timer.timeout.connect(self.poll_live)
        self.live_timer.start()
        for key, callback in (("Ctrl+S", self.save_current_mode),):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(callback)
        self.refresh_library()
        self.update_frame()

    def keyPressEvent(self, event):
        if self.mode_tabs.currentIndex() != 0:
            return super().keyPressEvent(event)
        # Text fields retain normal typing/space/arrow/undo behavior.
        if isinstance(QApplication.focusWidget(), (QTextEdit, QLineEdit, QAbstractSpinBox, QComboBox)):
            return super().keyPressEvent(event)
        callbacks = {Qt.Key_Space: self.toggle_play, Qt.Key_Left: lambda: self.seek_frame(self.frame-1),
            Qt.Key_Right: lambda: self.step_frame(1), Qt.Key_I: self.mark_in, Qt.Key_O: self.mark_out,
            Qt.Key_B: self.split_rollout, Qt.Key_Delete: self.delete_rollout_clip}
        callbacks[Qt.Key_Left] = lambda: self.step_frame(-1)
        if event.modifiers() & Qt.ControlModifier and event.key() == Qt.Key_Z:
            self.redo_edit() if event.modifiers() & Qt.ShiftModifier else self.undo_edit()
        elif event.key() in callbacks and not event.modifiers():
            callbacks[event.key()]()
        else:
            super().keyPressEvent(event)

    def build_ui(self):
        self.setStyleSheet("""
            QMainWindow,QWidget {background:#11161e;color:#dbe5f2;font-family:'Noto Sans CJK SC','DejaVu Sans';font-size:12px;}
            QLabel#brand {font-size:19px;font-weight:700;color:#f0f7ff;}
            QLabel#muted {color:#8f9eb2;}
            QLabel#banner {background:#22313d;color:#83ddcd;padding:9px;border-radius:6px;}
            QPushButton {background:#26303f;border:1px solid #384456;border-radius:6px;padding:7px 11px;}
            QPushButton:hover {background:#34435a;} QPushButton:disabled {color:#627083;background:#1a222d;}
            QPushButton#primary {background:#36c5ad;color:#102420;border:0;font-weight:bold;}
            QPushButton#primary:disabled {color:#627083;background:#1a222d;}
            QComboBox,QDoubleSpinBox,QTextEdit {background:#1c2531;border:1px solid #374357;border-radius:4px;padding:5px;}
            QListWidget {background:#18212c;border:1px solid #2b3747;border-radius:6px;padding:4px;}
            QListWidget::item {padding:9px;border-bottom:1px solid #263241;}
            QListWidget::item:selected {background:#2b4552;color:#a5f4e7;}
            QWidget#inspectorPanel {border:1px solid #2d3849;border-radius:6px;}
            QScrollArea {border:1px solid #2d3849;} QSplitter::handle {background:#263140;}
            QSlider::groove:horizontal {height:4px;background:#354458;}
            QSlider::handle:horizontal {width:12px;margin:-4px 0;background:#5fd9c5;border-radius:6px;}
            QStatusBar {background:#19212c;color:#99a9bc;}
        """)
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(14, 12, 14, 8)
        outer.setSizeConstraint(QLayout.SetMinimumSize)
        top = QHBoxLayout()
        brand = QLabel("轨迹剪辑台  /  初号机")
        brand.setObjectName("brand")
        top.addWidget(brand)
        top.addStretch()
        self.import_btn = QPushButton("打开采集／录制目录")
        self.live_btn = QPushButton("连接推理 · 边录边标")
        self.open_btn = QPushButton("打开回放包")
        self.demo_btn = QPushButton("体验演示")
        self.save_btn = QPushButton("保存工程  Ctrl+S")
        self.export_btn = QPushButton("导出片段数据")
        self.export_btn.setObjectName("primary")
        for button in (self.import_btn, self.live_btn, self.open_btn, self.demo_btn, self.save_btn, self.export_btn):
            top.addWidget(button)
        outer.addLayout(top)
        self.banner = QLabel("推理边录边标 / 历史采集回放 · 本平台不连接机械臂 · 不自动训练")
        self.banner.setObjectName("banner")
        outer.addWidget(self.banner)
        upper = QSplitter(Qt.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 5, 8, 0)
        left_layout.addWidget(QLabel("素材库 / 采集与推理录制"))
        self.library = QListWidget()
        left_layout.addWidget(self.library)
        refresh = QPushButton("刷新素材库")
        left_layout.addWidget(refresh)
        hint = QLabel("支持旧 episode_*、Harness 和推理中录制。\n双击旧采集会自动准备回放。\n缺动作的数据仍可看，不能冒充示教。")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        left_layout.addWidget(hint)
        upper.addWidget(left)
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(8, 5, 8, 0)
        header = QHBoxLayout()
        self.title_label = QLabel("选择录制素材，开始标注")
        header.addWidget(self.title_label, 1)
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(["主视角", "左腕视角", "右腕视角"])
        header.addWidget(self.camera_combo)
        center_layout.addLayout(header)
        self.viewer = QLabel("视频回放区\n\n导入录制  /  体验演示")
        self.viewer.setAlignment(Qt.AlignCenter)
        self.viewer.setMinimumSize(420, 180)
        self.viewer.setStyleSheet("background:#080c12;border:1px solid #303d50;border-radius:8px;color:#6e839b;font-size:18px;")
        center_layout.addWidget(self.viewer, 1)
        playback = QHBoxLayout()
        self.play_btn = QPushButton("▶ 播放")
        self.back_btn = QPushButton("◀ 帧")
        self.next_btn = QPushButton("帧 ▶")
        self.clock_label = QLabel("00:00.000 / 00:00.000")
        self.speed_combo = QComboBox()
        for speed in (.25, .5, 1, 2):
            self.speed_combo.addItem(f"{speed:g}×", speed)
        self.speed_combo.setCurrentIndex(2)
        self.follow_check = QCheckBox("跟随直播")
        self.follow_check.setChecked(True)
        for widget in (self.play_btn, self.back_btn, self.next_btn, self.clock_label):
            playback.addWidget(widget)
        playback.addStretch()
        playback.addWidget(self.follow_check)
        playback.addWidget(self.speed_combo)
        center_layout.addLayout(playback)
        self.seek_slider = QSlider(Qt.Horizontal)
        center_layout.addWidget(self.seek_slider)
        self.frame_info = QLabel("时间戳、控制来源、同步质量将在此显示")
        self.frame_info.setObjectName("muted")
        trajectory_header = QHBoxLayout()
        trajectory_header.addWidget(self.frame_info, 1)
        trajectory_header.addWidget(QLabel("轨迹联动"))
        self.joint_combo = QComboBox()
        self.joint_combo.addItems([f"关节 {i+1}" for i in range(6)]+["夹爪"])
        trajectory_header.addWidget(self.joint_combo)
        center_layout.addLayout(trajectory_header)
        self.trajectory = TrajectoryView()
        center_layout.addWidget(self.trajectory)
        upper.addWidget(center)
        upper.setSizes([220, 1230])
        upper.setStretchFactor(0, 0)
        upper.setStretchFactor(1, 1)
        outer.addWidget(upper, 1)

        # Keep range editing next to the timeline rather than beside the video.
        self.inspector_panel = QWidget()
        self.inspector_panel.setObjectName("inspectorPanel")
        inspector_layout = QVBoxLayout(self.inspector_panel)
        inspector_layout.setContentsMargins(10, 7, 10, 7)
        inspector_header = QHBoxLayout()
        inspector_header.addWidget(QLabel("片段检查器"))
        self.state_label = QLabel("无片段")
        self.state_label.setObjectName("muted")
        inspector_header.addWidget(self.state_label, 1)
        inspector_layout.addLayout(inspector_header)
        inspector_body = QHBoxLayout()
        inspector_body.setSpacing(12)

        range_form = QGridLayout()
        self.start_spin, self.end_spin = QDoubleSpinBox(), QDoubleSpinBox()
        for spin in (self.start_spin, self.end_spin):
            spin.setMinimumHeight(30)
            spin.setDecimals(3)
            spin.setSingleStep(.05)
            spin.setSuffix(" s")
        range_form.addWidget(QLabel("起点"), 0, 0)
        range_form.addWidget(QLabel("终点（不含）"), 1, 0)
        range_form.addWidget(self.start_spin, 0, 1)
        range_form.addWidget(self.end_spin, 1, 1)
        self.in_btn, self.out_btn = QPushButton("设入点  I"), QPushButton("设出点  O")
        range_form.addWidget(self.in_btn, 0, 2)
        range_form.addWidget(self.out_btn, 1, 2)
        inspector_body.addLayout(range_form)

        tags_form = QGridLayout()
        self.quality_combo = QComboBox()
        for key, title in QUALITIES.items():
            self.quality_combo.addItem(title, key)
        self.quality_combo.setCurrentIndex(3)
        tags_form.addWidget(QLabel("质量"), 0, 0)
        tags_form.addWidget(self.quality_combo, 0, 1)
        self.stage_combo = QComboBox()
        self.stage_combo.setEditable(True)
        self.stage_combo.addItems(["", "抓取", "移动", "倾倒", "放置", "等待", "恢复"])
        self.stage_combo.setMinimumContentsLength(5)
        self.stage_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.stage_combo.setToolTip("任务阶段（可选，可自行输入）")
        tags_form.addWidget(QLabel("阶段"), 1, 0)
        tags_form.addWidget(self.stage_combo, 1, 1)
        inspector_body.addLayout(tags_form)

        self.note_edit = QTextEdit()
        self.note_edit.setPlaceholderText("记录动作表现或问题\n例：动作平稳；未抓住目标物体。")
        self.note_edit.setMinimumSize(150, 80)
        self.note_edit.setMaximumHeight(80)
        inspector_body.addWidget(self.note_edit, 2)

        self.apply_btn = QPushButton("＋ 添加片段")
        self.apply_btn.setObjectName("primary")
        self.new_btn = QPushButton("新建选择")
        self.new_btn.setToolTip("新建选择 / 取消选中")
        self.split_btn = QPushButton("播放头分割")
        self.split_btn.setToolTip("按播放头分割所选片段")
        self.delete_btn = QPushButton("删除标注")
        self.delete_btn.setToolTip("删除所选标注，不删除源录像")
        tools_grid = QGridLayout()
        tools_grid.addWidget(self.apply_btn, 0, 0)
        tools_grid.addWidget(self.new_btn, 0, 1)
        tools_grid.addWidget(self.split_btn, 1, 0)
        tools_grid.addWidget(self.delete_btn, 1, 1)
        inspector_body.addLayout(tools_grid)

        segments_layout = QVBoxLayout()
        segments_layout.setSpacing(3)
        segments_layout.addWidget(QLabel("已标注片段 · 点击定位编辑"))
        self.segment_list = QListWidget()
        self.segment_list.setMinimumSize(210, 58)
        self.segment_list.setMaximumHeight(58)
        self.segment_list.setStyleSheet("QListWidget::item {padding:3px 5px;}")
        segments_layout.addWidget(self.segment_list)
        inspector_body.addLayout(segments_layout, 3)
        inspector_layout.addLayout(inspector_body)
        outer.addWidget(self.inspector_panel)
        cut_tools = QHBoxLayout()
        cut_tools.addWidget(QLabel("联动剪辑"))
        self.cut_split_btn = QPushButton("分割 B")
        self.cut_range_btn = QPushButton("选区分块")
        self.cut_delete_btn = QPushButton("删块 Del")
        self.cut_remove_btn = QPushButton("删选区")
        self.cut_trim_btn = QPushButton("裁边")
        self.cut_export_btn = QPushButton("导出视频＋动作")
        self.cut_export_btn.setObjectName("primary")
        self.cut_preview_check = QCheckBox("剪后预览")
        self.cut_preview_check.setChecked(True)
        self.cut_status = QLabel("点画面/动作轨选块；Shift 拖拽或 I/O 选区")
        self.cut_status.setObjectName("muted")
        self.cut_status.setWordWrap(True)
        self.cut_split_btn.setToolTip("不需要先打标签；视频、三相机引用与动作在同一 ROS 时间切开")
        self.cut_delete_btn.setToolTip("只从剪辑结果移除所选块，可撤销；绝不删除源视频/动作/MCAP")
        self.cut_trim_btn.setToolTip("仅保留所选块与入点/出点选区相交的部分")
        for widget in (self.cut_split_btn, self.cut_range_btn, self.cut_delete_btn, self.cut_remove_btn,
                       self.cut_trim_btn, self.cut_preview_check, self.cut_export_btn):
            cut_tools.addWidget(widget)
        cut_tools.addWidget(self.cut_status, 1)
        controls = cut_tools
        controls.setSpacing(5)
        self.cut_status.setToolTip("点画面/动作轨选块；Shift 拖拽或 I/O 选区。删除不改源文件，可撤销。")
        self.undo_btn, self.redo_btn = QPushButton("撤销"), QPushButton("重做")
        controls.addWidget(self.undo_btn)
        controls.addWidget(self.redo_btn)
        controls.addWidget(QLabel("缩放"))
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(2, 240)
        self.zoom_slider.setValue(90)
        self.zoom_slider.setMaximumWidth(70)
        controls.addWidget(self.zoom_slider)
        outer.addLayout(controls)
        self.timeline = Timeline()
        self.timeline.setToolTip("画面/动作轨点击选块，B 分割，Delete 删块；Shift 拖拽选区。\n评价轨仍用于标签圈选，点击色块编辑、拖白边调范围后点更新片段。")
        self.timeline_scroll = QScrollArea()
        self.timeline_scroll.setWidget(self.timeline)
        self.timeline_scroll.setWidgetResizable(True)
        self.timeline_scroll.setFixedHeight(240)
        outer.addWidget(self.timeline_scroll)
        from skill_composer import SkillComposer
        self.mode_tabs = QTabWidget()
        self.mode_tabs.addTab(container, "回放评价")
        self.composer = SkillComposer(self.workspace, ROOT)
        self.mode_tabs.addTab(self.composer, "技能编排")
        self.composer.open_recording.connect(self.open_skill_recording)
        self.mode_tabs.currentChanged.connect(lambda index: self.set_playing(False) if index else None)
        self.setCentralWidget(self.mode_tabs)
        self.import_btn.clicked.connect(self.import_recording)
        self.live_btn.clicked.connect(self.connect_latest)
        self.open_btn.clicked.connect(self.choose_bundle)
        self.demo_btn.clicked.connect(self.make_demo)
        self.save_btn.clicked.connect(self.save_annotations)
        self.export_btn.clicked.connect(self.export_dialog)
        self.library.itemDoubleClicked.connect(lambda item: self.open_asset(item.data(Qt.UserRole)))
        refresh.clicked.connect(self.refresh_library)
        self.camera_combo.currentIndexChanged.connect(self.update_frame)
        self.joint_combo.currentIndexChanged.connect(self.change_joint)
        self.speed_combo.currentIndexChanged.connect(lambda: self.set_playing(False))
        self.play_btn.clicked.connect(self.toggle_play)
        self.back_btn.clicked.connect(lambda: self.step_frame(-1))
        self.next_btn.clicked.connect(lambda: self.step_frame(1))
        self.seek_slider.valueChanged.connect(self.seek_frame)
        self.in_btn.clicked.connect(self.mark_in)
        self.out_btn.clicked.connect(self.mark_out)
        self.apply_btn.clicked.connect(self.apply_segment)
        self.new_btn.clicked.connect(self.new_selection)
        self.delete_btn.clicked.connect(self.delete_segment)
        self.split_btn.clicked.connect(self.split_segment)
        self.undo_btn.clicked.connect(self.undo_edit)
        self.redo_btn.clicked.connect(self.redo_edit)
        self.segment_list.itemClicked.connect(lambda item: self.select_segment(item.data(Qt.UserRole)))
        self.timeline.seek.connect(self.seek_frame)
        self.timeline.range_changed.connect(self.drag_selection)
        self.timeline.segment_selected.connect(self.select_segment)
        self.timeline.clip_selected.connect(self.select_rollout_clip)
        self.cut_split_btn.clicked.connect(self.split_rollout)
        self.cut_range_btn.clicked.connect(self.split_rollout_range)
        self.cut_delete_btn.clicked.connect(self.delete_rollout_clip)
        self.cut_remove_btn.clicked.connect(self.delete_rollout_range)
        self.cut_trim_btn.clicked.connect(self.trim_rollout_clip)
        self.cut_export_btn.clicked.connect(self.export_rollout_dialog)
        self.cut_preview_check.toggled.connect(self.preview_mode_changed)
        self.zoom_slider.valueChanged.connect(self.zoom_changed)
        self.start_spin.valueChanged.connect(self.spin_selection)
        self.end_spin.valueChanged.connect(self.spin_selection)
        self.quality_combo.currentIndexChanged.connect(self.form_changed)
        self.stage_combo.currentTextChanged.connect(self.form_changed)
        self.note_edit.textChanged.connect(self.form_changed)
        self.statusBar().showMessage("就绪 · 本平台不发送机器人指令")

    def save_current_mode(self):
        return self.composer.save_dialog() if self.mode_tabs.currentIndex() else self.save_annotations()

    def open_skill_recording(self, path):
        self.open_bundle(path)
        if self.bundle and self.bundle.root == Path(path):
            self.mode_tabs.setCurrentIndex(0)

    def refresh_library(self):
        self.library.clear()
        for path in sorted(self.workspace.glob("replays/*/bundle.json"), reverse=True):
            item = QListWidgetItem(path.parent.name)
            item.setData(Qt.UserRole, str(path.parent))
            item.setToolTip(str(path.parent))
            self.library.addItem(item)
        for path in sorted(self.workspace.glob("live/*/live.json"), reverse=True):
            item = QListWidgetItem("推理录制 · "+path.parent.name)
            item.setData(Qt.UserRole, str(path.parent))
            item.setToolTip(str(path.parent))
            self.library.addItem(item)
        roots = {ROOT/"data/recordings", ROOT/"data/corrections", *self.extra_source_roots}
        for source_root in sorted(roots):
            for path in sorted([*source_root.glob("episode_*"), *source_root.glob("session_*")], reverse=True):
                has_bag = any((path/"bag").glob("*.mcap"))
                item = QListWidgetItem(("采集 · " if path.name.startswith("episode_") else "Harness · ")+path.name)
                item.setData(Qt.UserRole, str(path))
                item.setToolTip(str(path)+( "" if has_bag else "\n没有 MCAP：该次录制未产生数据"))
                if not has_bag:
                    item.setForeground(QColor("#b58383"))
                self.library.addItem(item)

    def open_asset(self, path):
        path = Path(path)
        if (path/"live.json").exists():
            self.follow_latest = False
            self.open_bundle(path)
        elif (path/"bundle.json").exists():
            self.follow_latest = False
            self.open_bundle(path)
        else:
            self.import_recording(str(path))

    def confirm_unsaved(self):
        return not (self.dirty or self.form_dirty) or QMessageBox.question(self, "未保存的剪辑/标注", "存在未保存的剪辑或标注、未应用的检查器修改，是否放弃这些修改？") == QMessageBox.Yes

    def choose_bundle(self):
        path = QFileDialog.getExistingDirectory(self, "选择含 bundle.json 的回放目录", str(self.workspace))
        if path:
            self.follow_latest = False
            self.open_bundle(path)

    def open_bundle(self, path):
        if not self.confirm_unsaved():
            return
        try:
            if (Path(path)/"live.json").exists():
                from pi05_piper.feedback.live import LiveReplay
                bundle = LiveReplay(path)
            else:
                bundle = ReplayBundle(path)
            store = AnnotationStore(bundle)
            annotations = store.load()
        except Exception as exc:
            QMessageBox.warning(self, "无法打开素材", str(exc))
            return
        self.set_playing(False)
        self.bundle, self.store, self.annotations = bundle, store, annotations
        contract = bundle.manifest.get("signal_contract", {})
        explicit_16d = contract.get("kind") == "explicit_joint_deg_cartesian_mm_xyzw_v1"
        explicit = explicit_16d or contract.get("kind") == "x1_joint_rad_gripper_ratio_v1"
        self.joint_combo.blockSignals(True)
        self.joint_combo.clear()
        if contract.get("kind") == "x1_joint_rad_gripper_ratio_v1":
            for name,unit in zip(contract['state_names'],contract['state_units']):
                label = ("左" if name.startswith("left_") else "右")+("夹爪" if name.endswith("gripper") else "臂 "+name.split("_")[1].upper())
                self.joint_combo.addItem(f"{label} [{'0–1' if unit.startswith('ratio_') else unit}] · 目标＋实测")
        elif explicit:
            self.joint_combo.addItems([f"{title} · {name} [{unit}]" for key, title in (("state", "实测"), ("action", "目标"))
                for name, unit in zip(contract[key+"_names"], contract[key+"_units"])])
        else:
            self.joint_combo.addItems([f"关节 {i+1}" for i in range(6)]+["夹爪"])
        self.joint_combo.setCurrentIndex(0)
        self.trajectory.joint = 0
        self.joint_combo.blockSignals(False)
        self.quality_combo.blockSignals(True)
        self.quality_combo.clear()
        for quality in (("success", "suboptimal", "failure", "uncertain") if explicit else
                        ("excellent", "good", "bad", "uncertain")):
            self.quality_combo.addItem(QUALITIES[quality], quality)
        self.quality_combo.setCurrentIndex(3)
        self.quality_combo.blockSignals(False)
        self.frame, self.selected_id, self.dirty, self.form_dirty = 0, None, False, False
        self.selection = (0, min(len(bundle.times)-1, 20))
        self.pixmap_cache.clear()
        self.undo_stack, self.redo_stack = [], []
        self.selected_clip_start = None
        self.timeline.bundle, self.trajectory.bundle = bundle, bundle
        self.seek_slider.setRange(0, len(bundle.times)-1)
        for spin in (self.start_spin, self.end_spin):
            spin.setMaximum(bundle.duration)
        self.title_label.setText(bundle.manifest["prompt"])
        self.title_label.setToolTip(f"{bundle.manifest['checkpoint']}\n{bundle.root}")
        self.banner.setText("演示素材 · 合成画面与轨迹 · 仅体验界面，不得用于机器人训练" if bundle.manifest.get("demo_only") else
            "真实录制回放 · 修改标注不改变源录制 · 本版只导出反馈数据，不自动微调或强化学习")
        if bundle.manifest.get("action_warning"):
            self.banner.setText(bundle.manifest["action_warning"])
        self.follow_check.setEnabled(hasattr(bundle, "refresh"))
        # Fit long recordings on first open; slider can zoom into short errors.
        fit = max(2, min(90, int(max(400, self.timeline_scroll.width()-120)/bundle.duration)))
        self.zoom_slider.setValue(fit)
        self.timeline.scale = fit
        self.timeline.resize_for_bundle()
        self.refresh_segments()
        self.refresh_cuts()
        self.set_selection(*self.selection)
        self.update_frame()

    def make_demo(self):
        if self.process is not None or not self.confirm_unsaved():
            return
        from pi05_piper.feedback.demo import create_demo
        output = self.workspace/"replays"/("demo_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        try:
            create_demo(output)
            self.dirty = False
            self.refresh_library()
            self.open_bundle(output)
        except Exception as exc:
            QMessageBox.warning(self, "演示素材创建失败", str(exc))

    def import_recording(self, session=None):
        if self.process is not None or not self.confirm_unsaved():
            return
        if not isinstance(session, str):
            session = QFileDialog.getExistingDirectory(self, "选择采集根目录、episode_* 或 Harness 会话", str(ROOT/"data/recordings"))
        if not session:
            return
        self.follow_latest = False
        source = Path(session)
        if not (source/"episode.json").exists() and not (source/"session.json").exists():
            if (source/"bundle.json").exists() or (source/"live.json").exists():
                self.open_asset(source)
                return
            if any(source.glob("episode_*")) or any(source.glob("session_*")):
                self.extra_source_roots.append(source)
                self.refresh_library()
                self.statusBar().showMessage("已载入采集目录，请双击左侧具体 episode 打开")
                return
            QMessageBox.warning(self, "无法识别目录", "请选择采集目录、具体 episode 或推理录制目录。")
            return
        if not any((source/"bag").glob("*.mcap")):
            QMessageBox.warning(self, "这次录制没有数据", "该目录没有 MCAP，无法恢复不存在的图像；原目录未修改。")
            return
        output = self.workspace/"replays"/(Path(session).name+"_"+datetime.now().strftime("%H%M%S_%f"))
        process = QProcess(self)
        self.process = process
        self.job_log = ""
        process.setProcessChannelMode(QProcess.MergedChannels)
        def output_ready():
            text = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
            self.job_log = (self.job_log+text)[-20000:]
            lines = self.job_log.splitlines()
            if lines:
                self.statusBar().showMessage(lines[-1])
        def finished(code, status):
            output_ready()
            self.process = None
            self.import_btn.setEnabled(True)
            self.demo_btn.setEnabled(True)
            self.open_btn.setEnabled(True)
            if code == 0 and status == QProcess.NormalExit:
                self.dirty = False
                self.refresh_library()
                self.open_bundle(output)
            else:
                QMessageBox.warning(self, "导入未完成", self.job_log[-3500:] or process.errorString())
        def failed(error):
            if error == QProcess.FailedToStart:
                finished(-1, QProcess.CrashExit)
        process.readyReadStandardOutput.connect(output_ready)
        process.finished.connect(finished)
        process.errorOccurred.connect(failed)
        self.import_btn.setEnabled(False)
        self.demo_btn.setEnabled(False)
        self.open_btn.setEnabled(False)
        process.start("/usr/bin/python3", [str(ROOT/"scripts/workflow.py"), "feedback-data", "prepare",
            "--session", session, "--output", str(output)])
        self.statusBar().showMessage("正在读取录制，不会连接 ROS 或机械臂……")

    @staticmethod
    def clock(seconds):
        return f"{int(seconds)//60:02d}:{seconds%60:06.3f}"

    def refresh_cuts(self):
        if not self.bundle:
            return
        self.cut_clips = clips(self.bundle, self.annotations["edit"])
        self.cut_mapping = presentation(self.bundle, self.annotations["edit"])
        if not any(c["start_ns"] == self.selected_clip_start for c in self.cut_clips):
            self.selected_clip_start = None
        self.timeline.clips = self.cut_clips
        self.timeline.deleted = self.annotations["edit"]["deleted"]
        self.timeline.selected_clip_start = self.selected_clip_start
        mask = np.zeros(len(self.bundle.times), bool)
        mask[self.cut_mapping["indices"]] = True
        self.timeline.kept_mask = self.trajectory.kept_mask = mask
        if self.cut_preview_check.isChecked() and len(self.cut_mapping["indices"]):
            indices = self.cut_mapping["indices"]
            self.frame = int(indices[min(int(np.searchsorted(indices, self.frame)), len(indices)-1)])
        self.cut_status.setText(f"{len(self.cut_clips)} 块 · {self.cut_mapping['end_ns']/1e9:.2f}s")
        self.timeline.update()
        self.trajectory.update()
        self.update_frame()

    def select_rollout_clip(self, start, frame):
        if self.form_dirty and (self.note_edit.toPlainText().strip() or self.stage_combo.currentText().strip()
                               or self.quality_combo.currentData() != "uncertain"):
            QMessageBox.warning(self, "先处理评价修改", "检查器有未应用的评价内容，请先添加/更新标注，或明确点击“新建选择”放弃。")
            return
        self.new_selection()
        self.selected_clip_start = start
        self.timeline.selected_clip_start = start
        self.seek_frame(frame)
        self.update_frame()

    def _cut_operation(self, operation, selected_start=None):
        if not self.bundle:
            return
        try:
            edit = operation()
        except Exception as exc:
            QMessageBox.warning(self, "联动剪辑未应用", str(exc))
            return
        self.set_playing(False)
        self.follow_check.setChecked(False)
        self.record_edit()
        self.annotations["edit"] = edit
        self.selected_clip_start = selected_start
        self.dirty = True
        # A bare range is also a valid cut-tool input, not an unapplied label.
        # Never clear real, uncommitted quality/notes just to save a cut.
        if (self.selected_id is None and self.quality_combo.currentData() == "uncertain"
                and not self.note_edit.toPlainText().strip() and not self.stage_combo.currentText().strip()):
            self.form_dirty = False
        self.refresh_cuts()
        self.statusBar().showMessage("视频＋动作联动剪辑已应用，请保存工程；Ctrl+Z 可恢复，不改源录制")

    def split_rollout(self):
        if self.bundle:
            stamp = int(self.bundle.times[self.frame])
            self._cut_operation(lambda: split_at(self.bundle, self.annotations["edit"], stamp), stamp)

    def split_rollout_range(self):
        if self.bundle and self.selection:
            start, end = self.bundle.interval(*self.selection)
            self._cut_operation(lambda: split_range(self.bundle, self.annotations["edit"], start, end), start)

    def delete_rollout_clip(self):
        clip = next((c for c in self.cut_clips if c["start_ns"] == self.selected_clip_start), None)
        if clip:
            self._cut_operation(lambda: remove_range(self.bundle, self.annotations["edit"], clip["start_ns"], clip["end_ns"]))

    def delete_rollout_range(self):
        if self.bundle and self.selection:
            start, end = self.bundle.interval(*self.selection)
            self._cut_operation(lambda: remove_range(self.bundle, self.annotations["edit"], start, end))

    def trim_rollout_clip(self):
        if self.bundle and self.selection and self.selected_clip_start is not None:
            start, end = self.bundle.interval(*self.selection)
            self._cut_operation(lambda: trim_clip(self.bundle, self.annotations["edit"], self.selected_clip_start, start, end))

    def preview_mode_changed(self, checked):
        self.set_playing(False)
        if self.bundle:
            self.refresh_cuts()

    def step_frame(self, delta):
        if not self.bundle:
            return
        if self.cut_preview_check.isChecked() and self.cut_mapping is not None:
            indices = self.cut_mapping["indices"]
            if not len(indices):
                return
            position = int(np.searchsorted(indices, self.frame))
            self.seek_frame(int(indices[max(0, min(position+delta, len(indices)-1))]))
        else:
            self.seek_frame(self.frame+delta)

    def export_rollout_dialog(self):
        if not self.bundle or self.process is not None:
            return
        if getattr(self.bundle, "metadata", {}).get("status") == "recording":
            answer = QMessageBox.question(self, "导出正在录制的快照",
                f"只导出截至源时间 {self.bundle.duration:.3f}s 的已保存部分。\n"
                "后台机器人推理和录制不会暂停；之后追加的数据不包含在本次导出中。\n继续？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        if not self.save_annotations():
            return
        parent = QFileDialog.getExistingDirectory(self, "导出剪后视频＋动作（创建全新目录，不覆盖源文件）", str(self.workspace))
        if not parent:
            return
        output = Path(parent)/("cut_rollout_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        process = QProcess(self)
        self.process, self.job_log = process, ""
        process.setProcessChannelMode(QProcess.MergedChannels)
        def output_ready():
            self.job_log = (self.job_log+bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace"))[-12000:]
            if self.job_log.splitlines():
                self.statusBar().showMessage(self.job_log.splitlines()[-1])
        def finished(code, status):
            output_ready()
            if self.process is not process:
                return
            self.process = None
            for button in (self.import_btn, self.open_btn, self.demo_btn):
                button.setEnabled(True)
            self.update_frame()
            if code == 0 and status == QProcess.NormalExit:
                QMessageBox.information(self, "剪辑结果已导出", f"{output}\n\n包含剪后 MP4、同步动作/反馈、分块 NPZ、三相机图像和时间映射。\n原始录制未修改；拼接动作不可直接执行或冒充连续训练轨迹。")
            else:
                QMessageBox.warning(self, "剪辑导出未完成", self.job_log[-3500:] or process.errorString())
        process.readyReadStandardOutput.connect(output_ready)
        process.finished.connect(finished)
        process.errorOccurred.connect(lambda error: finished(-1, QProcess.CrashExit) if error == QProcess.FailedToStart else None)
        for button in (self.import_btn, self.open_btn, self.demo_btn, self.cut_export_btn):
            button.setEnabled(False)
        process.start(sys.executable, [str(ROOT/"scripts/export_edited_rollout.py"), "--bundle", str(self.bundle.root),
            "--output", str(output), "--camera", CAMERAS[self.camera_combo.currentIndex()],
            "--revision", str(self.annotations["revision"]), "--last-ns", str(int(self.bundle.times[-1])),
            "--end-ns", str(self.bundle.end)])
        self.statusBar().showMessage("正在后台导出联动剪辑，不连接机器人；请等待完成后关闭窗口")

    def update_frame(self, *args):
        active = self.bundle is not None
        for button in (self.play_btn, self.back_btn, self.next_btn, self.in_btn, self.out_btn,
                       self.apply_btn, self.new_btn, self.save_btn, self.export_btn):
            button.setEnabled(active)
        self.delete_btn.setEnabled(active and self.selected_id is not None)
        self.split_btn.setEnabled(active and self.selected_id is not None)
        self.undo_btn.setEnabled(bool(self.undo_stack))
        self.redo_btn.setEnabled(bool(self.redo_stack))
        has_clips = active and bool(self.cut_clips)
        self.cut_split_btn.setEnabled(has_clips)
        self.cut_range_btn.setEnabled(has_clips and bool(self.selection))
        self.cut_remove_btn.setEnabled(has_clips and bool(self.selection))
        self.cut_delete_btn.setEnabled(has_clips and self.selected_clip_start is not None)
        self.cut_trim_btn.setEnabled(has_clips and self.selected_clip_start is not None)
        self.cut_export_btn.setEnabled(has_clips and self.process is None)
        if not active:
            return
        bundle, frame = self.bundle, self.frame
        if self.cut_preview_check.isChecked() and not has_clips:
            self.viewer.clear()
            self.viewer.setText("全部块已从剪辑结果移除\n撤销可恢复；原始录制仍在")
            self.frame_info.setText("剪后 0 个采样 · 未删除任何源文件")
            self.clock_label.setText("00:00.000 / 00:00.000")
            self.timeline.update()
            self.trajectory.update()
            return
        camera = CAMERAS[self.camera_combo.currentIndex()]
        path = bundle.image_path(frame, camera)
        if path:
            if path not in self.pixmap_cache:
                if len(self.pixmap_cache) > 20:
                    self.pixmap_cache.clear()
                self.pixmap_cache[path] = QPixmap(str(path))
            self.viewer.setPixmap(self.pixmap_cache[path].scaled(self.viewer.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            self.viewer.setText("此时刻尚无相机画面；不可导出训练片段")
        self.seek_slider.blockSignals(True)
        self.seek_slider.setValue(frame)
        self.seek_slider.blockSignals(False)
        self.clock_label.setText(f"{self.clock(bundle.seconds[frame])} / {self.clock(bundle.duration)}")
        if self.cut_preview_check.isChecked() and self.cut_mapping is not None:
            position = int(np.searchsorted(self.cut_mapping["indices"], frame))
            if position < len(self.cut_mapping["indices"]):
                self.clock_label.setText(f"剪后 {self.clock(self.cut_mapping['time_ns'][position]/1e9)} / "
                    f"{self.clock(self.cut_mapping['end_ns']/1e9)} · 原始 {self.clock(bundle.seconds[frame])}")
        age = (int(bundle.times[frame])-int(bundle.data["image_time_ns"][frame, self.camera_combo.currentIndex()]))/1e6
        source = SOURCE_TITLES[str(bundle.data["source"][frame])]
        valid = "同步有效" if bundle.data["valid"][frame] else "画面缺失/过旧：导出将排除"
        action_status = "有实际动作" if bundle.data["action_available"][frame] else "动作缺失：只可评价画面"
        self.frame_info.setText(f"采样 {frame+1}/{len(bundle.times)} · {source} · {action_status} · 画面年龄 {age:.0f}ms · {valid}")
        if bundle.manifest.get("time_basis") == "lerobot_nominal_timestamp":
            self.frame_info.setText(f"采样 {frame+1}/{len(bundle.times)} · 数据集帧序回放 · 原录制缺少接收时间记录，同步未核验")
        self.timeline.frame, self.trajectory.frame = frame, frame
        self.timeline.update()
        self.trajectory.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "viewer"):
            self.update_frame()

    def seek_frame(self, frame):
        if not self.bundle:
            return
        self.set_playing(False)
        self.follow_check.setChecked(False)
        self.frame = min(max(0, frame), len(self.bundle.times)-1)
        if self.cut_preview_check.isChecked() and self.cut_mapping is not None and len(self.cut_mapping["indices"]):
            indices = self.cut_mapping["indices"]
            self.frame = int(indices[min(int(np.searchsorted(indices, self.frame)), len(indices)-1)])
        self.update_frame()

    def set_playing(self, enabled):
        self.playing = bool(enabled and self.bundle)
        if self.cut_preview_check.isChecked() and not self.cut_clips:
            self.playing = False
        self.play_btn.setText("Ⅱ 暂停" if self.playing else "▶ 播放")
        if self.playing:
            self.play_origin = time.monotonic()
            self.play_seconds = self.bundle.seconds[self.frame]
            if self.cut_preview_check.isChecked() and self.cut_mapping is not None:
                position = min(int(np.searchsorted(self.cut_mapping["indices"], self.frame)), len(self.cut_mapping["indices"])-1)
                self.frame = int(self.cut_mapping["indices"][position])
                self.play_seconds = self.cut_mapping["time_ns"][position]/1e9
            self.timer.start()
        else:
            self.timer.stop()

    def toggle_play(self):
        self.follow_check.setChecked(False)
        if self.bundle and not self.playing:
            indices = (self.cut_mapping["indices"] if self.cut_preview_check.isChecked() and self.cut_mapping is not None
                       else np.arange(len(self.bundle.times)))
            if len(indices) and self.frame == int(indices[-1]):
                self.frame = int(indices[0])
        self.set_playing(not self.playing)

    def play_tick(self):
        seconds = self.play_seconds+(time.monotonic()-self.play_origin)*self.speed_combo.currentData()
        duration = self.bundle.duration
        if self.cut_preview_check.isChecked() and self.cut_mapping is not None:
            if not len(self.cut_mapping["indices"]):
                self.set_playing(False)
                return
            position = int(np.searchsorted(self.cut_mapping["time_ns"], round(seconds*1e9), side="right")-1)
            self.frame = int(self.cut_mapping["indices"][max(0, min(position, len(self.cut_mapping["indices"])-1))])
            duration = self.cut_mapping["end_ns"]/1e9
        else:
            self.frame = self.bundle.frame_at(seconds)
        self.update_frame()
        if seconds >= duration:
            self.set_playing(False)

    def change_joint(self, index):
        self.trajectory.joint = index
        self.trajectory.update()

    def set_selection(self, first, last):
        if not self.bundle:
            return
        self.selection = tuple(sorted((first, last)))
        self.timeline.selection = self.trajectory.selection = self.selection
        start, end = self.bundle.interval(*self.selection)
        self.loading = True
        self.start_spin.setValue((start-self.bundle.origin)/1e9)
        self.end_spin.setValue((end-self.bundle.origin)/1e9)
        self.loading = False
        count = last-first+1
        self.state_label.setText(f"选择 {count} 个动作 · {(end-start)/1e9:.3f}s · 修改后点击添加/更新，再保存标注。")
        self.timeline.update()
        self.trajectory.update()

    def spin_selection(self):
        if self.loading or not self.bundle or self.start_spin.value() >= self.end_spin.value():
            return
        # Inspector displays milliseconds; snap to nearest command boundary so
        # rounding 30Hz timestamps does not silently eat an endpoint frame.
        boundaries = np.append(self.bundle.seconds, self.bundle.duration)
        def nearest(seconds):
            index = int(np.searchsorted(boundaries, seconds))
            candidates = [max(0, min(len(boundaries)-1, index+d)) for d in (-1, 0)]
            return min(candidates, key=lambda i: abs(float(boundaries[i])-seconds))
        first = min(len(self.bundle.times)-1, nearest(self.start_spin.value()))
        last = nearest(self.end_spin.value())-1
        self.set_selection(min(len(self.bundle.times)-1, first), max(first, min(len(self.bundle.times)-1, last)))
        self.form_changed()

    def drag_selection(self, first, last):
        self.follow_check.setChecked(False)
        self.set_selection(first, last)
        self.form_changed()

    def form_changed(self, *args):
        if self.bundle and not self.loading:
            self.form_dirty = True
            self.statusBar().showMessage("检查器有未应用修改：请点击“添加片段/更新片段”，再保存")

    def mark_in(self):
        if self.bundle:
            self.set_selection(self.frame, max(self.frame, self.selection[1] if self.selection else self.frame))
            self.form_changed()

    def mark_out(self):
        if self.bundle:
            self.set_selection(min(self.frame, self.selection[0] if self.selection else self.frame), self.frame)
            self.form_changed()

    def zoom_changed(self, value):
        self.timeline.scale = value
        self.timeline.resize_for_bundle()

    def new_selection(self):
        self.selected_id = None
        self.segment_list.clearSelection()
        self.apply_btn.setText("＋ 添加片段")
        self.loading = True
        self.quality_combo.setCurrentIndex(3)
        self.note_edit.clear()
        self.stage_combo.setCurrentIndex(0)
        self.loading = False
        self.form_dirty = False
        self.timeline.selected_id = None
        self.update_frame()

    def select_segment(self, segment_id):
        self.selected_clip_start = None
        self.timeline.selected_clip_start = None
        segment = next(row for row in self.annotations["segments"] if row["id"] == segment_id)
        self.selected_id = segment_id
        first = int(np.searchsorted(self.bundle.times, segment["start_ns"]))
        last = int(np.searchsorted(self.bundle.times, segment["end_ns"]))-1
        self.set_selection(first, last)
        self.loading = True
        self.quality_combo.setCurrentIndex(self.quality_combo.findData(segment["quality"]))
        self.stage_combo.setCurrentText(segment.get("stage", ""))
        self.note_edit.setPlainText(segment.get("note", ""))
        self.loading = False
        self.form_dirty = False
        self.apply_btn.setText("更新片段")
        for i in range(self.segment_list.count()):
            item = self.segment_list.item(i)
            if item.data(Qt.UserRole) == segment_id:
                self.segment_list.setCurrentItem(item)
        self.timeline.selected_id = segment_id
        self.update_frame()

    def refresh_segments(self):
        self.segment_list.clear()
        for segment in sorted(self.annotations["segments"], key=lambda row: row["start_ns"]):
            start, end = [(segment[key]-self.bundle.origin)/1e9 for key in ("start_ns", "end_ns")]
            note = segment.get("note", "")
            item = QListWidgetItem(f"{QUALITIES[segment['quality']]}  {start:.2f}—{end:.2f}s  ·  {note[:32]}")
            item.setToolTip(note)
            item.setData(Qt.UserRole, segment["id"])
            item.setForeground(QColor(QUALITY_COLORS[segment["quality"]]))
            self.segment_list.addItem(item)
        self.timeline.segments = self.annotations["segments"]
        self.timeline.update()

    def apply_segment(self):
        if not self.bundle or not self.selection:
            return
        from pi05_piper.feedback.bundle import validate_segments
        start, end = self.bundle.interval(*self.selection)
        row = new_segment(start, end, self.quality_combo.currentData(), self.note_edit.toPlainText().strip(),
                          self.stage_combo.currentText().strip())
        if self.selected_id:
            row["id"] = self.selected_id
        segments = [s for s in self.annotations["segments"] if s["id"] != row["id"]]+[row]
        try:
            validate_segments(self.bundle, segments)
        except Exception as exc:
            QMessageBox.warning(self, "片段未添加", str(exc))
            return
        self.record_edit()
        self.annotations["segments"] = segments
        self.dirty = True
        self.refresh_segments()
        self.select_segment(row["id"])
        self.statusBar().showMessage("片段已更新到编辑区，请保存标注 · 不会改变源录制")

    def delete_segment(self):
        if self.selected_id:
            self.record_edit()
            self.annotations["segments"] = [s for s in self.annotations["segments"] if s["id"] != self.selected_id]
            self.dirty = True
            self.new_selection()
            self.refresh_segments()

    def record_edit(self):
        self.undo_stack.append(copy.deepcopy({"segments": self.annotations["segments"], "edit": self.annotations["edit"]}))
        self.redo_stack.clear()

    def split_segment(self):
        if not self.selected_id:
            return
        if self.form_dirty:
            QMessageBox.warning(self, "先应用修改", "请先更新片段，再进行分割。")
            return
        segment = next(row for row in self.annotations["segments"] if row["id"] == self.selected_id)
        stamp = int(self.bundle.times[self.frame])
        if not segment["start_ns"] < stamp < segment["end_ns"]:
            QMessageBox.information(self, "无法分割", "请把播放头移动到所选片段内部。")
            return
        self.record_edit()
        left = {**segment, "end_ns": stamp}
        right = new_segment(stamp, segment["end_ns"], segment["quality"], segment.get("note", ""), segment.get("stage", ""))
        self.annotations["segments"] = [s for s in self.annotations["segments"] if s["id"] != self.selected_id]+[left, right]
        self.dirty = True
        self.refresh_segments()
        self.select_segment(right["id"])

    def undo_edit(self):
        if not self.bundle or not self.undo_stack:
            return
        self.redo_stack.append(copy.deepcopy({"segments": self.annotations["segments"], "edit": self.annotations["edit"]}))
        self.annotations.update(self.undo_stack.pop())
        self.dirty = True
        self.new_selection()
        self.refresh_segments()
        self.refresh_cuts()

    def redo_edit(self):
        if not self.bundle or not self.redo_stack:
            return
        self.undo_stack.append(copy.deepcopy({"segments": self.annotations["segments"], "edit": self.annotations["edit"]}))
        self.annotations.update(self.redo_stack.pop())
        self.dirty = True
        self.new_selection()
        self.refresh_segments()
        self.refresh_cuts()

    def save_annotations(self):
        if not self.bundle:
            return False
        if self.form_dirty:
            QMessageBox.warning(self, "请先应用片段修改", "检查器里有未应用修改，请先点击“添加片段”或“更新片段”，再保存。")
            return False
        try:
            if self.dirty or not self.store.path.exists():
                self.annotations = self.store.save(self.annotations["segments"], self.annotations["revision"], edit=self.annotations["edit"])
            self.dirty = False
            self.statusBar().showMessage(f"已保存剪辑＋标注 v{self.annotations['revision']} · 源录制未改动，历史版本可恢复")
            return True
        except Exception as exc:
            QMessageBox.warning(self, "标注未保存", str(exc))
            return False

    def export_dialog(self):
        if not self.bundle or not self.save_annotations():
            return
        parent = QFileDialog.getExistingDirectory(self, "选择导出位置（将创建新子目录）", str(self.workspace))
        if not parent:
            return
        output = Path(parent)/("feedback_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            result = export_feedback(self.bundle, self.annotations, output)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "导出未完成", str(exc))
            return
        QApplication.restoreOverrideCursor()
        QMessageBox.information(self, "片段数据已导出", f"{output}\n\n片段：{len(result['fragments'])}；排除动作：{len(result['excluded'])}\n"
            "包含图像、状态、实际动作和质量标签。\n这是反馈数据包，不是已完成强化学习，也不会自动训练。")

    def closeEvent(self, event):
        if self.process is not None:
            QMessageBox.information(self, "正在处理素材", "请等待导入/导出完成；本平台没有连接机器人。")
            event.ignore()
        elif self.confirm_unsaved() and self.composer.confirm_close():
            event.accept()
        else:
            event.ignore()

    def connect_latest(self):
        self.follow_latest = True
        self.follow_check.setChecked(True)
        self.poll_live()

    def poll_live(self):
        from pi05_piper.feedback.live import LiveReplay
        if self.follow_latest:
            pointer = self.workspace/"latest_live.json"
            if pointer.exists():
                try:
                    path = Path(json.loads(pointer.read_text())["path"])
                    if not self.bundle or self.bundle.root != path:
                        try:
                            pending = LiveReplay(path)
                        except ValueError:
                            self.statusBar().showMessage("等待推理录制：摄像头/指令数据尚未保存")
                            return
                        self.open_bundle(path)
                        if not self.bundle or self.bundle.root != path:
                            self.follow_latest = False
                            return
                        self.follow_check.setChecked(True)
                except (OSError, ValueError, KeyError):
                    self.statusBar().showMessage("等待推理录制目录准备完成")
            else:
                self.statusBar().showMessage("等待推理开始：请在推理窗口勾选‘推理时录制’，按原流程启动任务")
        if not isinstance(self.bundle, LiveReplay):
            return
        bundle = self.bundle
        current_time = int(bundle.times[self.frame])
        selected_times = bundle.interval(*self.selection) if self.selection else None
        try:
            changed = bundle.refresh()
        except (OSError, ValueError) as exc:
            self.statusBar().showMessage(f"直播读取暂停，机器人控制不受影响：{exc}")
            return
        status = bundle.metadata["status"]
        stale = time.time()-bundle.metadata.get("heartbeat", 0) > 5
        self.banner.setText(f"推理录制：{status}{' · 心跳超时，请检查录制进程' if stale else ''} · "
            f"已保存 {len(bundle.times)} 个采样 · 丢弃 {bundle.metadata.get('dropped_commands', 0)} 条 · "
            "可回看/剪辑，推理录制不会因暂停播放器而停止")
        if not changed:
            return
        self.seek_slider.setMaximum(len(bundle.times)-1)
        for spin in (self.start_spin, self.end_spin):
            spin.setMaximum(bundle.duration)
        if selected_times:
            first = min(len(bundle.times)-1, int(np.searchsorted(bundle.times, selected_times[0])))
            last = max(first, int(np.searchsorted(bundle.times, selected_times[1]))-1)
            self.set_selection(first, min(last, len(bundle.times)-1))
        if self.follow_check.isChecked():
            self.frame = len(bundle.times)-1
        else:
            self.frame = bundle.frame_at((current_time-bundle.origin)/1e9)
        self.timeline.resize_for_bundle()
        self.refresh_cuts()
        self.update_frame()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--workspace", type=Path, default=ROOT/"data/feedback_editor")
    parser.add_argument("--follow-latest", action="store_true", help="Read current inference capture; never start robot")
    parser.add_argument("--compose", action="store_true", help="Open skill composition; no robot startup")
    parser.add_argument("--plan", type=Path, help="Load a skill plan for editing, never execute it")
    args = parser.parse_args()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = FeedbackEditor(args.workspace, follow_latest=args.follow_latest)
    window.show()
    if args.bundle:
        window.open_bundle(args.bundle)
    if args.plan:
        window.composer.load_plan(args.plan)
    if args.compose or args.plan:
        window.mode_tabs.setCurrentIndex(1)
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
