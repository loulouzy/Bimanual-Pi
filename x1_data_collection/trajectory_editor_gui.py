"""X1 library and native exports on the existing offline trajectory editor."""
from __future__ import annotations

from datetime import datetime
import math
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets as W
from PyQt5.QtNetwork import QLocalServer, QLocalSocket

from .trajectory_editor import (
    setup_editor, PROJECT_ROOT, CONTRACT, configured_rollout_root, has_timeline_edits, launch_editor,
)
from .rollout_editor import EXPORT_FILE as ROLLOUT_EXPORT_FILE, SOURCE as ROLLOUT_SOURCE, project_preview_stats
from x1_inference.rollout import (
    QUALITIES as ROLLOUT_QUALITIES, list_rollouts, read_rollout, rollout_finalized, trash_rollout,
)
from .core import atomic_json, load_config
from .tasks import SODA_WATER_TASKS, is_soda_water, normalized_task, recording_root
from .storage import is_mcap, MCAP_FILE
from .stage_prompts import STAGE_NAMES, autofill_segments, load_index, parse_label
from .auto_segment import segment_action_entry

setup_editor()
from feedback_editor import FeedbackEditor, SOURCE_COLORS, SOURCE_TITLES, Timeline
from pi05_piper.feedback.editing import effective_segments
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtCore import QRectF, Qt

STAGE_COLORS = dict(
    grasp_soda_and_cup='#8ecae6',
    pour_soda_water='#52b788',
    place_soda_and_cup='#cdb4db',
)


def _current_soda_water_auto(entry):
    """Return ``entry`` if it matches the 3-stage soda-water schema (or failed with no stages)."""
    if not isinstance(entry, dict) or entry.get('task', 'soda_water') != 'soda_water':
        return None
    stages = entry.get('stages') or []
    if stages and [s.get('name') for s in stages] != list(STAGE_NAMES):
        return None
    return entry


class X1Timeline(Timeline):
    """Stage and source tracks shown on the same source clock as the picture track."""

    batch_selection = frozenset()
    multi_select_callback = None
    select_all_callback = None
    boundary_callback = None      # called with (id of the right-hand segment, new frame index); a plain callback,
    #                               because a signal added after the __class__ swap would not exist on the instance
    stage_task = 'soda_water'
    ROW_TOP, ROW_HEIGHT, GRAB = 83, 39, 6
    QUALITY_TOP = 169

    def _in_stage_row(self, y):
        return self.ROW_TOP <= y < self.ROW_TOP+self.ROW_HEIGHT

    def _ordered(self):
        return sorted(self.segments, key=lambda row: row['start_ns'])

    def _seconds(self, ns):
        return (ns-self.bundle.origin)/1e9

    def source_intervals(self):
        sources = self.bundle.data['source']
        times = self.bundle.times
        for clip in self.clips:
            first, stop = clip['first'], clip['stop']
            position = first
            for source, rows in groupby(sources[first:stop]):
                end = position + sum(1 for _ in rows)
                yield int(times[position]), int(times[end]) if end < stop else clip['end_ns'], str(source)
                position = end

    def paint_source_track(self, painter):
        painter.fillRect(QRectF(0, 126, self.width(), 39), QColor('#1d2430'))
        painter.setPen(QColor('#b1bdce'))
        painter.drawText(12, 150, '控制来源')
        for start, end in self.deleted:
            painter.fillRect(QRectF(self.x(self._seconds(start)), 132, (end-start)/1e9*self.scale, 26),
                             QColor('#3c2429'))
        for start, end, source in self.source_intervals():
            rect = QRectF(self.x(self._seconds(start)), 132, (end-start)/1e9*self.scale, 26)
            painter.fillRect(rect, QColor(SOURCE_COLORS[source]))
            if rect.width() > 65:
                painter.setPen(QColor('#ffffff'))
                painter.drawText(rect.adjusted(8, 0, -2, 0), Qt.AlignVCenter, SOURCE_TITLES[source])

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.bundle:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        top = self.ROW_TOP
        painter.fillRect(QRectF(0, top, self.width(), self.ROW_HEIGHT), QColor('#1d2430'))
        painter.setPen(QColor('#b1bdce'))
        painter.drawText(12, top+24, '阶段')
        tick = next((v for v in (.25, .5, 1, 2, 5, 10, 30, 60, 120, 300, 600) if v*self.scale >= 65), 600)
        for i in range(math.ceil(self.bundle.duration/tick)+1):
            painter.setPen(QColor('#374352'))
            painter.drawLine(int(self.x(i*tick)), top, int(self.x(i*tick)), top+self.ROW_HEIGHT)
        if self.deleted:
            self.paint_source_track(painter)
            for start, end in self.deleted:
                for y, height in ((top+4, 30), (174, 29)):
                    painter.fillRect(QRectF(self.x(self._seconds(start)), y, (end-start)/1e9*self.scale, height),
                                     QColor('#3c2429'))
        for segment in self._ordered():
            start, end = self._seconds(segment['start_ns']), self._seconds(segment['end_ns'])
            x, width = self.x(start), max(3, (end-start)*self.scale)
            rect = QRectF(x, top+4, max(2, width-1), 30)
            label = parse_label(segment.get('stage', ''), task=self.stage_task)
            painter.fillRect(rect, QColor(STAGE_COLORS[label[0]]) if label else QColor('#4a5360'))
            if segment['id'] == self.selected_id or segment['id'] in self.batch_selection:
                painter.setPen(QPen(QColor('#f3fafb'), 2))
                painter.drawRect(rect)
                if segment['id'] in self.batch_selection:
                    painter.drawRect(QRectF(x, self.QUALITY_TOP+5, rect.width(), 29))
            painter.setPen(QColor('#10151d') if label else QColor('#c9d2de'))
            font = painter.font()
            font.setPointSizeF(max(7., font.pointSizeF()-1))
            painter.setFont(font)
            text = segment.get('stage') or '（无阶段）'
            if width > 150:
                text += f'  {end-start:.1f}s'
            if width > 28:
                painter.drawText(rect.adjusted(5, 0, -2, 0), Qt.AlignVCenter, text)
        if isinstance(self.drag, tuple) and self.drag[0] == 'bound':
            index = self.drag[2]
            x = self.x(self.bundle.seconds[index])
            painter.setPen(QPen(QColor('#ffffff'), 2, Qt.DashLine))
            painter.drawLine(int(x), top, int(x), top+self.ROW_HEIGHT)
            painter.drawText(int(x)+5, top+13, f'{self.bundle.seconds[index]:.2f}s')
        painter.setPen(QPen(QColor('#f1f7ff'), 1.5))
        x = self.x(self.bundle.seconds[self.frame])
        painter.drawLine(int(x), 26, int(x), 215)

    def _boundary_near(self, x):
        ordered = self._ordered()
        for left, right in zip(ordered[:-1], ordered[1:]):
            if left['end_ns'] == right['start_ns'] and abs(x-self.x(self._seconds(right['start_ns']))) <= self.GRAB:
                return left, right
        return None

    def segment_at(self, index):
        stamp = int(self.bundle.times[index])
        return next((row for row in self.segments if row['start_ns'] <= stamp < row['end_ns']), None)

    def keyPressEvent(self, event):
        if self.bundle and self.select_all_callback and event.matches(QtGui.QKeySequence.SelectAll):
            self.select_all_callback()
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event):
        if self.bundle and event.button() == Qt.LeftButton:
            self.setFocus(Qt.MouseFocusReason)
            stage_row = self._in_stage_row(event.y())
            modifiers = event.modifiers()
            if stage_row or self.QUALITY_TOP <= event.y() < self.QUALITY_TOP+self.ROW_HEIGHT:
                index = self.index(event.x())
                segment = self.segment_at(index)
                inside_track = self.x(0) <= event.x() < self.x(self.bundle.duration)
                if segment and inside_track and self.multi_select_callback:
                    if modifiers & Qt.ShiftModifier:
                        self.drag = ('select_or_range', index, event.pos(), segment['id'], modifiers)
                        return
                    if modifiers & Qt.ControlModifier:
                        self.multi_select_callback(segment['id'], modifiers)
                        return
                if stage_row and not modifiers & Qt.ShiftModifier:
                    pair = self._boundary_near(event.x())
                    if pair:
                        self.drag = ('bound', pair[1]['id'], index)
                        self.segment_selected.emit(pair[1]['id'])
                        self.update()
                        return
                    self.seek.emit(index)
                    if segment:
                        self.segment_selected.emit(segment['id'])
                    self.drag = ('seek', index)
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.bundle and self.drag and self.drag[0] == 'select_or_range':
            _, index, start, _, _ = self.drag
            if (event.pos()-start).manhattanLength() < W.QApplication.startDragDistance():
                return
            self.drag = ('new', index)
        if self.bundle and isinstance(self.drag, tuple) and self.drag[0] == 'bound':
            self.drag = ('bound', self.drag[1], self.index(event.x()))
            self.update()
            return
        if self.bundle and self.drag is None:
            near = self._in_stage_row(event.y()) and self._boundary_near(event.x())
            self.setCursor(Qt.SplitHCursor if near else Qt.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.bundle and self.drag and self.drag[0] == 'select_or_range':
            _, index, start, segment_id, modifiers = self.drag
            self.drag = None
            if (event.pos()-start).manhattanLength() >= W.QApplication.startDragDistance():
                end = self.index(event.x())
                self.range_changed.emit(min(index,end), max(index,end))
            else:
                self.multi_select_callback(segment_id, modifiers)
            return
        if isinstance(self.drag, tuple) and self.drag[0] == 'bound':
            _, segment_id, index = self.drag
            self.drag = None
            if self.boundary_callback:
                self.boundary_callback(segment_id, index)
            self.update()
            return
        super().mouseReleaseEvent(event)


AUTO_MARK = dict(ok='切分正常', hint='切分正常(有提示)', count='放回待确认(仍用阶段提示词)', check='⚠ 切分需检查', exclude='⛔ 建议剔除')


def auto_mark_text(auto):
    return AUTO_MARK[auto['verdict']]


class X1Editor(FeedbackEditor):
    stage_pending = False   # auto stages shown but not yet saved; saved with the next save / “标记已审阅”

    def __init__(self, data_root, workspace, *, rollout=False):
        self.rollout = rollout
        self.batch_changes = None
        self.timeline_anchor = None
        self.data_root = Path(data_root).expanduser().resolve()
        if not rollout:
            config = load_config()
            self.demo_root = recording_root(config, SODA_WATER_TASKS['both']).resolve()
        super().__init__(workspace)
        self.setWindowTitle('Bimanual-π 轨迹剪辑台')
        self.mode_tabs.setTabVisible(1,False)
        self.live_timer.stop()
        self.live_btn.hide()
        self.demo_btn.hide()
        self.follow_check.hide()
        self.timeline_scroll.setFixedHeight(200)
        self.trajectory.setMinimumHeight(76)
        self.viewer.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.setMinimumSize(1080,900)
        self.import_btn.setText('打开 X1 数据目录')
        self.save_btn.setText('保存剪后数据  Ctrl+S')
        self.save_btn.setToolTip('保存工程并标记已审阅；有时间轴剪辑时，将相机、状态、动作写入 saved_data 并覆盖上次结果；未剪辑不生成副本')
        self.save_btn.clicked.disconnect()
        self.save_btn.clicked.connect(self.save_current_mode)
        self.export_btn.setText('另存 X1 采集片段')
        self.export_btn.setToolTip('每个保留块导出为独立的 X1 片段，保持三相机、动作、状态及原始来源；导出后需要评审')
        self.prompt_btn = W.QPushButton('修改提示词')
        self.prompt_btn.setToolTip('修改当前剪辑工程的任务提示词，保存后导出的片段会使用新提示词')
        self.prompt_btn.clicked.connect(self.edit_prompt)
        self.title_label.parentWidget().layout().itemAt(0).layout().addWidget(self.prompt_btn)
        self.review_btn = W.QPushButton('标记已审阅')
        self.review_btn.setToolTip('确认当前剪辑和提示词已检查，没有问题；修改后需重新审阅')
        self.review_btn.clicked.connect(self.toggle_review)
        self.title_label.parentWidget().layout().itemAt(0).layout().addWidget(self.review_btn)
        for label in self.findChildren(W.QLabel):
            if label.text() == '轨迹剪辑台  /  初号机':
                label.setText('Bimanual-π 轨迹剪辑台')
            if label.text() == '已标注片段 · 点击定位编辑':
                label.setText('已标注片段 · 支持多选')
            if label.text().startswith('支持旧 episode_'):
                label.setText('双击 X1 片段导入并剪辑。\n支持双臂 14 维与单臂 7 维。\n三相机、动作和状态按同一时间轴剪辑。')
        self.timeline.__class__ = X1Timeline
        self.timeline.boundary_callback = self.drag_boundary
        self.build_stage_tools()
        self.setup_segment_selection()
        self.three_views = W.QCheckBox('三相机同步预览')
        self.three_views.setChecked(True)
        self.camera_combo.parentWidget().layout().itemAt(0).layout().addWidget(self.three_views)
        self.three_views.toggled.connect(self.update_frame)
        self.viewer.installEventFilter(self)
        self.comparison_label = W.QLabel('青实线：实测　橙虚线：目标')
        self.comparison_label.setTextFormat(QtCore.Qt.RichText)
        self.comparison_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.comparison_label.setToolTip('同一关节的独立目标与实测值；差值 = 实测 − 目标。夹爪显示为开度百分比。')
        legend = W.QHBoxLayout(self.trajectory)
        legend.setContentsMargins(0,0,12,0)
        legend.addStretch()
        legend.addWidget(self.comparison_label,0,QtCore.Qt.AlignTop)
        self.joint_combo.setMinimumContentsLength(24)
        self.joint_combo.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.banner.setText('X1 / Piper 示教 · 双击素材开始剪辑 · 空格播放，I/O 选区，B 分割，Delete 删块，Ctrl+S 保存')
        self.delete_asset_btn = W.QPushButton('删除素材')
        self.delete_asset_btn.setToolTip('将选中的素材移到系统回收站；右键素材也可删除')
        self.delete_asset_btn.clicked.connect(self.delete_asset)
        trash_btn = W.QPushButton('打开回收站')
        trash_btn.clicked.connect(self.open_trash)
        asset_buttons = W.QHBoxLayout()
        asset_buttons.addWidget(self.delete_asset_btn)
        asset_buttons.addWidget(trash_btn)
        library_layout = self.library.parentWidget().layout()
        library_layout.insertLayout(library_layout.indexOf(self.library)+2,asset_buttons)
        self.suspect_only = W.QCheckBox('只看自动切分需检查/放回待确认的')
        self.suspect_only.setToolTip('判定来自自动切分结果（auto_segment_index.json）；\n'
                                     '剔除请对该素材把保留区间标为失败，或不要标为已审阅。')
        self.suspect_only.toggled.connect(lambda _=False: self.refresh_library())
        library_layout.insertWidget(library_layout.indexOf(self.library)+2,self.suspect_only)
        self.training_sop_btn = W.QPushButton('打开训练 SOP 工作台')
        self.training_sop_btn.setToolTip('读取已审阅成功/次优素材，转换、上传、训练、监控并同步推理权重')
        self.training_sop_btn.clicked.connect(self.open_training_sop)
        self.training_sop_btn.hide()   # 训练工作台不再从剪辑台打开；按钮保留在代码里，去掉这一行即可恢复
        library_layout.insertWidget(library_layout.indexOf(self.library)+3,self.training_sop_btn)
        self.library.currentItemChanged.connect(self.update_delete_asset)
        self.library.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.library.customContextMenuRequested.connect(self.asset_context_menu)
        self.library.installEventFilter(self)
        self.auto_process = None
        self.auto_source = None
        self.auto_attempted = set()
        self.auto_timer = QtCore.QTimer(self)
        self.auto_timer.setInterval(10000)
        self.auto_timer.timeout.connect(self.auto_import_next)
        self.refresh_library()
        self.update_review_button()
        self.auto_timer.start()
        if self.rollout:
            self.setWindowTitle('Bimanual-π 轨迹剪辑台 · Rollout')
            self.import_btn.setText('打开 Rollout 数据目录')
            self.export_btn.setText('另存 Rollout 剪辑')
            self.export_btn.setToolTip('导出到独立 Rollout 工作区，保留剪后观测、原始载荷、事件和阶段标注')
            self.cut_export_btn.setToolTip('在 Rollout 导出中附加播放头所选视角的 MP4')
            self.save_btn.setToolTip('保存 Rollout 工程并标记已审阅。已剪辑时将保留块写入当前工程的 saved_data。')
            self.suspect_only.hide()
            self.banner.setText(f'Rollout 素材库 · 双击素材开始剪辑 · 工程与导出：{self.workspace}')
            for label in self.findChildren(W.QLabel):
                if label.text().startswith('双击 X1 片段'):
                    label.setText('双击已保存的实机 Rollout 导入。\n图像、实测和 SDK 回执按时间轴剪辑。')
        else:
            self.library_selector = W.QComboBox()
            self.library_selector.setAccessibleName('任务素材库')
            self.library_selector.addItem('倒苏打水示教素材库',str(self.demo_root))
            self.update_library_selector()
            self.library_selector.currentIndexChanged.connect(self.select_library)
            rollout_btn = W.QPushButton('打开 Rollout 素材库')
            rollout_btn.clicked.connect(self.open_rollout_library)
            library_layout.insertWidget(0,rollout_btn)
            library_layout.insertWidget(0,self.library_selector)
            QtCore.QTimer.singleShot(1000,self.auto_import_next)

    def update_library_selector(self):
        with QtCore.QSignalBlocker(self.library_selector):
            if self.library_selector.count() > 1:
                self.library_selector.removeItem(1)
            index = self.library_selector.findData(str(self.data_root))
            if index < 0:
                self.library_selector.addItem(self.data_root.name or str(self.data_root),str(self.data_root))
                index = 1
            self.library_selector.setCurrentIndex(index)
        self.library_selector.setToolTip(str(self.data_root))
        self.setWindowTitle('Bimanual-π 轨迹剪辑台 · '+self.library_selector.currentText())
        self.update_stage_controls()

    def current_task_kind(self):
        return 'soda_water'

    def update_stage_controls(self, task_kind=None):
        kind = task_kind or self.current_task_kind()
        if hasattr(self, 'timeline'):
            self.timeline.stage_task = kind
            self.timeline.update()
        if hasattr(self, 'stage_combo'):
            names = [''] + list(STAGE_NAMES)
            tip = ('任务阶段：训练提示词会按它逐帧生成。\n'
                   '可选 grasp_soda_and_cup / pour_soda_water / place_soda_and_cup。\n'
                   '空白 = 该段沿用整段提示词。')
            current = self.stage_combo.currentText()
            existing = [self.stage_combo.itemText(i) for i in range(self.stage_combo.count())]
            if existing != names:
                with QtCore.QSignalBlocker(self.stage_combo):
                    self.stage_combo.clear()
                    self.stage_combo.addItems(names)
                    idx = self.stage_combo.findText(current)
                    if idx >= 0:
                        self.stage_combo.setCurrentIndex(idx)
                    elif current:
                        self.stage_combo.setEditText(current)
            self.stage_combo.setToolTip(tip)
        if not self.rollout:
            if hasattr(self, 'suspect_only'):
                self.suspect_only.setVisible(True)
                self.suspect_only.setToolTip(
                    '判定来自自动切分结果（auto_segment_index.json）；\n'
                    '剔除请对该素材把保留区间标为失败，或不要标为已审阅。'
                )
            if hasattr(self, 'autofill_btn'):
                self.autofill_btn.setVisible(True)

    def select_library(self, index):
        if not self.change_data_root(self.library_selector.itemData(index)):
            self.update_library_selector()

    def change_data_root(self, path):
        root = Path(path).expanduser().resolve()
        if root == self.data_root:
            self.refresh_library()
            return True
        if self.process is not None or not self.confirm_unsaved():
            return False
        if self.bundle is not None:
            self.clear_current_bundle()
        self.data_root = root
        self.statusBar().clearMessage()
        if not self.rollout:
            self.update_library_selector()
        self.refresh_library()
        return True

    def source_in_library(self, source):
        return source == self.data_root or source.parent == self.data_root

    def open_rollout_library(self):
        try:
            launch_editor(configured_rollout_root(),rollout=True,demo_workspace=self.workspace)
        except (OSError,ValueError) as exc:
            W.QMessageBox.warning(self,'Rollout 素材库未打开',str(exc))

    def build_stage_tools(self):
        self.stage_combo.clear()
        self.stage_combo.addItems([''] + list(STAGE_NAMES))
        self.stage_combo.setToolTip('任务阶段：训练提示词会按它逐帧生成。\n'
                                    '可选 grasp_soda_and_cup / pour_soda_water / place_soda_and_cup。\n'
                                    '空白 = 该段沿用整段提示词。')
        self.autofill_btn = W.QPushButton('自动填充阶段')
        self.autofill_btn.setToolTip('把当前素材按自动切分结果拆成 3 个阶段片段（保留质量和备注）；填充后在轨道上检查、调整，再保存')
        self.autofill_btn.clicked.connect(self.autofill_stages)
        self.start_here_btn = W.QPushButton('起点→播放头')
        self.start_here_btn.setToolTip('把所选阶段的起点（和前一相邻阶段的终点）移到播放头')
        self.start_here_btn.clicked.connect(lambda: self.move_boundary('start'))
        self.end_here_btn = W.QPushButton('终点→播放头')
        self.end_here_btn.setToolTip('把所选阶段的终点（和后一相邻阶段的起点）移到播放头')
        self.end_here_btn.clicked.connect(lambda: self.move_boundary('end'))
        stage_tools = W.QHBoxLayout()
        for control in (self.autofill_btn,self.start_here_btn,self.end_here_btn):
            stage_tools.addWidget(control)
        stage_tools.addStretch()
        self.inspector_panel.layout().addLayout(stage_tools)

    def setup_segment_selection(self):
        self.segment_list.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.segment_list.setToolTip('Ctrl+A 全选，Shift 连选，Ctrl 点选。批量更新仅应用已修改的字段。')
        self.segment_list.itemClicked.disconnect()
        self.segment_list.itemSelectionChanged.connect(self.segment_selection_changed)
        self.timeline.setFocusPolicy(Qt.StrongFocus)
        self.timeline.multi_select_callback = self.select_timeline_segment
        self.timeline.select_all_callback = self.segment_list.selectAll
        self.timeline.setToolTip(self.timeline.toolTip()
            + '\n阶段和片段评价轨：Ctrl+A 全选，Shift 点击连选，Ctrl 点击点选。')
        self.quality_combo.setPlaceholderText('保留各自质量')
        self.quality_combo.currentIndexChanged.connect(lambda _: self.batch_field_changed('quality'))
        self.stage_combo.currentTextChanged.connect(lambda _: self.batch_field_changed('stage'))
        self.stage_combo.activated.connect(lambda _: self.batch_field_changed('stage'))
        self.note_edit.textChanged.connect(lambda: self.batch_field_changed('note'))
        self.note_placeholder = self.note_edit.placeholderText()

    def segment_selection_changed(self):
        if not self.bundle:
            return
        ids = {item.data(Qt.UserRole) for item in self.segment_list.selectedItems()}
        if len(ids) > 1:
            self.load_batch_selection(ids)
        elif ids:
            self.select_segment(next(iter(ids)))
        else:
            self.new_selection()

    def select_timeline_segment(self, segment_id, modifiers):
        items = [self.segment_list.item(index) for index in range(self.segment_list.count())]
        ids = [item.data(Qt.UserRole) for item in items]
        if segment_id not in ids:
            return
        clicked = ids.index(segment_id)
        selected = {item.data(Qt.UserRole) for item in self.segment_list.selectedItems()}
        if modifiers & Qt.ShiftModifier:
            anchor = self.timeline_anchor
            if anchor not in ids:
                current = self.segment_list.currentItem()
                anchor = current.data(Qt.UserRole) if current and current.isSelected() else segment_id
            first, last = sorted((ids.index(anchor), clicked))
            interval = set(ids[first:last+1])
            chosen = selected | interval if modifiers & Qt.ControlModifier else interval
        else:
            anchor = segment_id
            chosen = selected ^ {segment_id}

        with QtCore.QSignalBlocker(self.segment_list):
            for item in items:
                item.setSelected(item.data(Qt.UserRole) in chosen)
            self.segment_list.setCurrentRow(clicked, QtCore.QItemSelectionModel.NoUpdate)
        self.segment_selection_changed()
        self.timeline_anchor = anchor

    def load_batch_selection(self, ids):
        rows = [row for row in self.annotations['segments'] if row['id'] in ids]
        qualities = {row['quality'] for row in rows}
        stages = {row.get('stage','') for row in rows}
        notes = {row.get('note','') for row in rows}
        self.batch_changes = {}
        self.timeline.batch_selection = ids
        self.timeline.selected_id = self.selected_id = None
        self.timeline.selected_clip_start = self.selected_clip_start = None
        self.selection = self.timeline.selection = self.trajectory.selection = None

        self.loading = True
        self.quality_combo.setCurrentIndex(self.quality_combo.findData(next(iter(qualities))) if len(qualities) == 1 else -1)
        self.stage_combo.lineEdit().setPlaceholderText('保留各自阶段')
        self.stage_combo.setCurrentIndex(-1)
        self.stage_combo.setEditText(next(iter(stages)) if len(stages) == 1 else '')
        self.note_edit.setPlaceholderText('保留各自备注')
        self.note_edit.setPlainText(next(iter(notes)) if len(notes) == 1 else '')
        self.start_spin.clear()
        self.end_spin.clear()
        self.loading = self.form_dirty = False
        self.apply_btn.setText(f'更新 {len(rows)} 个片段')
        self.state_label.setText(f'已选 {len(rows)} 个片段 · Ctrl+A 全选 · Shift 连选 · Ctrl 点选')
        self.update_frame()

    def clear_batch_selection(self):
        if self.batch_changes is not None:
            self.batch_changes = None
            self.timeline.batch_selection = frozenset()
            self.stage_combo.lineEdit().setPlaceholderText('')
            self.note_edit.setPlaceholderText(self.note_placeholder)

    def form_changed(self, *args):
        if self.batch_changes is None:
            super().form_changed(*args)

    def batch_field_changed(self, field):
        if self.batch_changes is None or self.loading:
            return
        if field == 'quality':
            value = self.quality_combo.currentData()
        elif field == 'stage':
            value = self.stage_combo.currentText().strip()
        else:
            value = self.note_edit.toPlainText().strip()
        if value is not None:
            self.batch_changes[field] = value
            self.form_dirty = True
            self.statusBar().showMessage('点击更新所选片段，再按 Ctrl+S 保存。')

    def new_selection(self):
        self.timeline_anchor = None
        self.clear_batch_selection()
        with QtCore.QSignalBlocker(self.segment_list):
            super().new_selection()

    def drag_selection(self, first, last):
        if self.batch_changes is not None:
            self.new_selection()
        super().drag_selection(first,last)

    def set_selection(self, first, last):
        if self.batch_changes is None:
            super().set_selection(first,last)

    def apply_batch_segments(self):
        if not self.batch_changes:
            self.statusBar().showMessage('请先修改要批量更新的质量、阶段或备注。')
            return
        ids = self.timeline.batch_selection
        anchor = self.timeline_anchor
        previous = self.annotations['segments']
        updated = [{**row, **self.batch_changes} if row['id'] in ids else row for row in previous]
        if updated != previous:
            self.record_edit()
            self.annotations['segments'] = updated
            self.dirty = True
        self.refresh_segments()
        with QtCore.QSignalBlocker(self.segment_list):
            for index in range(self.segment_list.count()):
                item = self.segment_list.item(index)
                item.setSelected(item.data(Qt.UserRole) in ids)
        self.load_batch_selection(ids)
        self.timeline_anchor = anchor if anchor in ids else None
        self.statusBar().showMessage(f'已更新 {len(ids)} 个片段。按 Ctrl+S 保存。')

    def restrict_annotations_to_kept_frames(self):
        if not self.annotations['edit']['deleted']:
            return
        # Keep adjacent pieces of a label together across a split-only boundary.
        visible = []
        for row in effective_segments(self.bundle,self.annotations):
            if visible and visible[-1]['id'] == row['id'] and visible[-1]['end_ns'] == row['start_ns']:
                visible[-1]['end_ns'] = row['end_ns']
            else:
                visible.append(row)
        seen = set()
        for row in visible:
            if row['id'] in seen:
                row['id'] = uuid4().hex
            seen.add(row['id'])
        self.annotations['segments'] = visible

    def refresh_segments(self):
        if self.batch_changes is not None:
            self.new_selection()
        self.restrict_annotations_to_kept_frames()
        with QtCore.QSignalBlocker(self.segment_list):
            super().refresh_segments()
        for i in range(self.segment_list.count()):
            item = self.segment_list.item(i)
            segment = next((s for s in self.annotations['segments'] if s['id'] == item.data(QtCore.Qt.UserRole)),None)
            if segment and segment.get('stage'):
                item.setText(item.text()+f'  [{segment["stage"]}]')

    def _cut_operation(self, operation, selected_start=None):
        if not self.bundle:
            return
        previous = self.annotations['edit']
        if self.form_dirty:
            selected = next((row for row in self.annotations['segments'] if row['id'] == self.selected_id),{})
            before = (selected.get('quality','uncertain'),selected.get('stage',''),selected.get('note','').strip())
            current = (self.quality_combo.currentData(),self.stage_combo.currentText().strip(),
                       self.note_edit.toPlainText().strip())
            if self.batch_changes or before != current:
                W.QMessageBox.warning(self,'先处理评价修改','请先更新或放弃检查器里的评价修改，再剪辑。')
                return
        super()._cut_operation(operation,selected_start)
        if previous['deleted'] == self.annotations['edit']['deleted']:
            return
        self.refresh_segments()
        if self.selected_id and any(row['id'] == self.selected_id for row in self.annotations['segments']):
            self.select_segment(self.selected_id)
        else:
            self.new_selection()
            if self.cut_clips:
                self.set_selection(self.frame,self.frame)
            else:
                self.selection = self.timeline.selection = self.trajectory.selection = None
                self.update_frame()

    def select_segment(self, segment_id):
        if self.annotations and any(row['id'] == segment_id for row in self.annotations['segments']):
            self.timeline_anchor = segment_id
            self.clear_batch_selection()
            with QtCore.QSignalBlocker(self.segment_list):
                self.segment_list.clearSelection()
                super().select_segment(segment_id)
        else:
            self.new_selection()

    def apply_segment(self):
        if self.batch_changes is not None:
            self.apply_batch_segments()
            return
        if self.bundle and self.selection:
            first, last = self.selection
            if not any(clip['first'] <= last and first < clip['stop'] for clip in self.cut_clips):
                self.statusBar().showMessage('所选范围没有保留帧，请重新选择评价范围。')
                return
        super().apply_segment()

    def _load_auto_index(self):
        merged = {}
        for index_path in (self.workspace/'auto_segment_index.json', self.data_root/'auto_segment_index.json'):
            try:
                loaded = load_index(index_path)
            except (ValueError, OSError):
                continue
            for name, row in loaded.items():
                valid = _current_soda_water_auto(row)
                if valid is not None:
                    merged[name] = valid
        return merged

    def current_auto_entry(self):
        if self.rollout:
            return self.bundle.manifest.get('rollout_auto_stages')
        if not self.bundle:
            return None
        manifest = self.bundle.manifest
        if not manifest.get('source_usable'):
            return None
        cached = _current_soda_water_auto(manifest.get('soda_water_auto_stages'))
        if cached is not None:
            return cached
        source_root = manifest.get('source_root')
        if source_root:
            entry = self._load_auto_index().get(Path(source_root).name)
            if entry is not None:
                return entry
        arm_order = manifest.get('signal_contract', {}).get('arm_order')
        prompt = self.annotations.get('task_prompt', manifest.get('prompt', '')) if self.annotations else manifest.get('prompt', '')
        if arm_order == ['left', 'right'] and is_soda_water(prompt):
            try:
                fps = 30
                times = self.bundle.times
                if len(times) >= 2:
                    dt = float(np.median(np.diff(times))) / 1e9
                    if dt > 0:
                        fps = max(1, int(round(1.0 / dt)))
                return segment_action_entry(self.bundle.data['action'], fps=fps, source=str(source_root or ''))
            except Exception:
                return None
        return None

    def autofill_stages(self):
        if not self.bundle or self.annotations is None:
            return
        entry = self.current_auto_entry()
        if not entry or not entry['stages']:
            W.QMessageBox.information(self,'没有自动切分','这段素材没有可用的自动切分结果（不可用、切分失败或不在索引里），请手动用“播放头分割”并选择阶段。')
            return
        if any(s.get('stage') for s in self.annotations['segments']):
            if W.QMessageBox.question(self,'覆盖阶段','当前片段已有阶段标签，自动填充会重新拆分并覆盖。继续？') != W.QMessageBox.Yes:
                return
        if self.form_dirty:
            W.QMessageBox.warning(self,'先应用修改','检查器里有未应用修改，请先更新片段。')
            return
        if not self.apply_auto_stages(entry):
            return
        self.stage_pending = False
        flags = '；'.join(f for f in entry['flags'] if not f.startswith('提示：')) or '无'
        self.statusBar().showMessage(f'已按自动切分重新填充阶段片段（自动切分提示：{flags}）。核对后按 Ctrl+S 保存并标记已审阅。')

    def apply_auto_stages(self, entry):
        from pi05_piper.feedback.bundle import validate_segments
        try:
            segments = autofill_segments(self.annotations['segments'],entry,self.bundle.times,False)
            validate_segments(self.bundle,segments)
        except Exception as exc:
            W.QMessageBox.warning(self,'自动填充失败',str(exc))
            return False
        self.record_edit()
        self.annotations['segments'] = segments
        self.dirty = True
        self.new_selection()
        self.refresh_segments()
        return True

    def show_auto_stages(self):
        """On opening a clip without stage labels, show the automatic stages (not saved until you save)."""
        if self.annotations is None or (self.rollout and self.annotations['revision'] > 1):
            return
        task_kind = self.current_task_kind()
        labelled = any((s.get('stage') if self.rollout else parse_label(s.get('stage',''), task=task_kind))
                       for s in self.annotations['segments'])
        if labelled:
            return
        entry = self.current_auto_entry()
        if not entry or not entry['stages']:
            if entry:
                detail = entry.get('error') or '；'.join(f for f in entry.get('flags', []) if not f.startswith('提示：'))
                suffix = f'（{detail}）' if detail else ''
                self.statusBar().showMessage(f'这段素材自动切分失败{suffix}：请用“播放头分割”手动标阶段，或沿用整段提示词。',10000)
            return
        from pi05_piper.feedback.bundle import validate_segments
        try:
            segments = autofill_segments(self.annotations['segments'],entry,self.bundle.times,False)
            validate_segments(self.bundle,segments)
        except Exception as exc:
            self.statusBar().showMessage('自动阶段无法显示：'+str(exc),10000)
            return
        self.annotations['segments'] = segments
        self.new_selection()
        self.refresh_segments()
        self.stage_pending = True
        flags = '；'.join(f for f in entry['flags'] if not f.startswith('提示：'))
        prefix = ('Rollout' if self.rollout else
                  f'#{entry["number"]:03d}' if entry.get('number') is not None else '自动切分')
        self.statusBar().showMessage(f'{prefix} 已显示自动切分的阶段（尚未保存）'
                                     +(f' · ⚠ {flags}' if flags else '')+' · 核对/微调后按 Ctrl+S 保存并标记已审阅',20000)

    def move_boundary(self, side):
        if not self.bundle or not self.selected_id:
            self.statusBar().showMessage('先在轨道上点选一个阶段片段。')
            return
        self.apply_boundary(self.selected_id, side, int(self.bundle.times[self.frame]))

    def drag_boundary(self, segment_id, frame):
        """Boundary between a segment and its predecessor dragged to ``frame`` on the stage track."""
        if self.bundle:
            self.apply_boundary(segment_id, 'start', int(self.bundle.times[frame]))

    def apply_boundary(self, segment_id, side, stamp):
        from pi05_piper.feedback.bundle import validate_segments
        rows = [dict(s) for s in sorted(self.annotations['segments'],key=lambda r: r['start_ns'])]
        position = next(i for i,s in enumerate(rows) if s['id'] == segment_id)
        selected = rows[position]
        if side == 'start':
            neighbour = rows[position-1] if position > 0 and rows[position-1]['end_ns'] == selected['start_ns'] else None
            selected['start_ns'] = stamp
            if neighbour is not None:
                neighbour['end_ns'] = stamp
        else:
            neighbour = rows[position+1] if position+1 < len(rows) and rows[position+1]['start_ns'] == selected['end_ns'] else None
            selected['end_ns'] = stamp
            if neighbour is not None:
                neighbour['start_ns'] = stamp
        try:
            validate_segments(self.bundle,rows)
        except Exception as exc:
            W.QMessageBox.warning(self,'边界未移动','这个位置不合适（会让阶段为空、重叠或越界）：'+str(exc))
            return
        self.record_edit()
        self.annotations['segments'] = rows
        self.dirty = True
        self.refresh_segments()
        self.select_segment(segment_id)
        self.statusBar().showMessage('边界已移动，请保存标注（Ctrl+S）。')

    def open_training_sop(self):
        import subprocess
        environment = os.environ.copy()
        for key in ('QT_QPA_PLATFORM_PLUGIN_PATH','QT_QPA_FONTDIR'):
            if 'cv2' in environment.get(key,''):
                environment.pop(key)
        subprocess.Popen([str(PROJECT_ROOT/'x1_training/launch.sh'),'--source-root',str(self.data_root),
                          '--replay-root',str(self.workspace/'replays')],cwd=PROJECT_ROOT,
                         env=environment,start_new_session=True)

    def auto_import_next(self):
        """Import completed usable sources in the background without opening them."""
        if self.auto_process is not None or self.process is not None:
            return
        if self.rollout:
            self.refresh_library()
            return
        imported = set()
        for manifest_path in (self.workspace/'replays').glob('*/bundle.json'):
            try:
                manifest = json.loads(manifest_path.read_text())
                if manifest.get('signal_contract',{}).get('kind') == CONTRACT and manifest.get('source_root'):
                    imported.add(Path(manifest['source_root']).resolve())
            except (OSError,ValueError,TypeError):
                continue
        paths = ([self.data_root/'episode.json'] if (self.data_root/'episode.json').is_file()
                 else sorted(self.data_root.glob('episode_*/episode.json')))
        for meta_path in paths:
            try:
                source = meta_path.parent.resolve()
                data = meta_path.read_bytes()
                meta = json.loads(data)
                key = (str(source),hashlib.sha256(data).hexdigest())
                if (source in imported or key in self.auto_attempted or
                    meta.get('schema') != 'x1_bimanual_v1' or
                    meta.get('status') != 'complete' or meta.get('usable') is not True):
                    continue
                output = self.workspace/'replays'/('X1_'+source.name+'_'+key[1][:12])
                if output.exists():
                    self.auto_attempted.add(key)
                    continue
                self.auto_attempted.add(key)
                self.auto_source = source
                process = QtCore.QProcess(self)
                self.auto_process = process
                process.setWorkingDirectory(str(PROJECT_ROOT))
                process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
                self.auto_log = ''
                def read():
                    self.auto_log = (self.auto_log+bytes(process.readAllStandardOutput()).decode('utf-8',errors='replace'))[-4000:]
                def finished(code,status):
                    if self.auto_process is not process:
                        return
                    read()
                    self.auto_process = self.auto_source = None
                    if code == 0 and status == QtCore.QProcess.NormalExit:
                        self.refresh_library()
                        if self.source_in_library(source):
                            self.statusBar().showMessage('已自动导入：'+source.name,5000)
                    elif self.source_in_library(source):
                        self.statusBar().showMessage('自动导入失败：'+source.name+'；可双击重试。'+self.auto_log[-300:],15000)
                    process.deleteLater()
                    QtCore.QTimer.singleShot(0,self.auto_import_next)
                process.readyReadStandardOutput.connect(read)
                process.finished.connect(finished)
                process.errorOccurred.connect(lambda error: finished(-1,QtCore.QProcess.CrashExit)
                    if error == QtCore.QProcess.FailedToStart else None)
                process.start('/usr/bin/python3',['-m','x1_data_collection.trajectory_editor',
                    '--import-episode',str(source),'--output',str(output)])
                self.statusBar().showMessage('正在后台自动导入：'+source.name)
                return
            except (OSError,ValueError,TypeError):
                continue

    def eventFilter(self, watched, event):
        if watched is self.library and event.type() == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Delete:
            # Delete in the library must never remove a timeline block.
            if not event.isAutoRepeat():
                self.delete_asset()
            return True
        if watched is self.viewer and event.type() == QtCore.QEvent.Resize:
            # Window resize arrives before the child layout has its final size.
            QtCore.QTimer.singleShot(0,self.update_frame)
        return super().eventFilter(watched,event)

    def closeEvent(self, event):
        if self.auto_process is not None:
            W.QMessageBox.information(self,'正在导入素材','请等待当前后台导入完成后关闭。')
            event.ignore()
            return
        super().closeEvent(event)

    def open_trash(self):
        # Minimal desktops may have a file manager but no trash URI association.
        for name in ('nautilus','thunar','dolphin','pcmanfm'):
            executable = shutil.which(name)
            if executable:
                started,_ = QtCore.QProcess.startDetached(executable,['trash:///'])
                if started:
                    return
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl('trash:///')):
            W.QMessageBox.warning(self,'无法打开回收站','请在系统文件管理器中打开回收站以恢复素材。')

    def asset_for_deletion(self, item):
        """Only a direct library entry can be trashed, never its parent/root."""
        if item is None:
            raise ValueError('请先选择要删除的素材。')
        path = Path(item.data(QtCore.Qt.UserRole))
        if path.is_symlink():
            raise ValueError('不能通过符号链接删除素材。')
        path = path.resolve(strict=True)
        if getattr(self,'auto_source',None) == path:
            raise ValueError('该片段正在后台导入，请稍后再删除。')
        kind = item.data(QtCore.Qt.UserRole+1)
        if kind == 'replay':
            if path.parent != (self.workspace/'replays').resolve():
                raise ValueError('只能删除素材库中的独立回放包。')
            meta = json.loads((path/'bundle.json').read_text())
            if not self.bundle_matches_mode(meta):
                raise ValueError('回放素材与当前工作区类型不符。')
        elif kind == 'episode':
            if not (path.parent == self.data_root or
                    (path == self.data_root and (path/'episode.json').is_file())):
                raise ValueError('只能删除当前数据目录中的 X1 片段。')
            meta = json.loads((path/'episode.json').read_text())
            if meta.get('schema') != 'x1_bimanual_v1':
                raise ValueError('不是 X1 原始片段。')
            if meta.get('status') != 'complete':
                raise ValueError('该片段正在录制或保存，请结束后再删除。')
        elif kind == 'rollout':
            if not self.rollout or not (path.parent == self.data_root or path == self.data_root):
                raise ValueError('只能删除当前素材库中的原始 Rollout。')
            meta = read_rollout(path)
            if meta['recording_active']:
                raise ValueError('该记录正在录制或保存，请结束后再删除。')
        else:
            raise ValueError('无法识别所选素材。')
        return path,kind

    def update_delete_asset(self, *args):
        if not hasattr(self,'delete_asset_btn'):
            return
        try:
            self.asset_for_deletion(self.library.currentItem())
            allowed = self.process is None
        except (OSError,ValueError,TypeError):
            allowed = False
        self.delete_asset_btn.setEnabled(allowed)

    def asset_context_menu(self, point):
        item = self.library.itemAt(point)
        if item is None:
            return
        self.library.setCurrentItem(item)
        menu = W.QMenu(self)
        original = self.original_asset_item(item)
        action = menu.addAction('删除剪辑副本（保留原始录制）' if original else '删除素材（移到回收站）')
        action.setEnabled(self.delete_asset_btn.isEnabled())
        original_action = None
        if original:
            original_action = menu.addAction('删除原始录制（保留剪辑副本）')
            try:
                self.asset_for_deletion(original)
                original_action.setEnabled(self.process is None)
            except (OSError,ValueError,TypeError):
                original_action.setEnabled(False)
        selected = menu.exec_(self.library.viewport().mapToGlobal(point))
        if selected is action:
            self.delete_asset()
        elif original_action is not None and selected is original_action:
            self.delete_asset(original)

    def original_asset_item(self, item):
        source = item.data(QtCore.Qt.UserRole+2) if item is not None else None
        if not source:
            return None
        original = W.QListWidgetItem()
        original.setData(QtCore.Qt.UserRole,source)
        original.setData(QtCore.Qt.UserRole+1,'episode')
        return original

    def delete_asset(self, item=None):
        if self.process is not None:
            return
        if not isinstance(item,W.QListWidgetItem):
            item = self.library.currentItem()
        try:
            if item is not None:
                item = W.QListWidgetItem(item)
            path,kind = self.asset_for_deletion(item)
            identity = (path.stat().st_dev, path.stat().st_ino)
            current = self.bundle is not None and self.bundle.root.resolve() == path
            if current:
                self.set_playing(False)
                if not self.confirm_unsaved():
                    return
            detail = ('将移走这个回放包、导入副本和剪辑标注。原始 X1 录制保留。'
                      if kind == 'replay' else
                      '将移走这个原始片段的全部图像、动作、状态和来源数据。已导入的独立回放包保留。')
            if W.QMessageBox.question(self,'删除素材',f'{path.name}\n\n{path}\n\n{detail}\n'
                    '素材会移到系统回收站，可从回收站恢复。是否删除？',
                    W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No) != W.QMessageBox.Yes:
                return
            # Recheck completion and membership after the confirmation dialog.
            if self.process is not None or self.asset_for_deletion(item) != (path,kind):
                raise ValueError('所选素材已改变，请重新选择。')
            if current and (self.bundle is None or self.bundle.root.resolve() != path):
                raise ValueError('当前回放已改变，请重新选择要删除的素材。')
            if kind == 'rollout':
                trash_rollout(path.parent, path, QtCore.QFile.moveToTrash, expected_identity=identity)
                success = True
            else:
                success,_ = QtCore.QFile.moveToTrash(str(path))
            if not success:
                raise OSError('无法移到系统回收站，素材未删除。请检查目录权限或回收站支持。')
        except (OSError,ValueError,TypeError) as exc:
            W.QMessageBox.warning(self,'无法删除素材',str(exc))
            self.update_delete_asset()
            return
        if current:
            self.clear_current_bundle()
            self.banner.setText('素材已移到系统回收站，可从回收站恢复')
        if kind == 'replay':
            source_item = self.original_asset_item(item)
            if source_item:
                source = Path(source_item.data(QtCore.Qt.UserRole))
                try:
                    self.auto_attempted.add((str(source.resolve()),hashlib.sha256((source/'episode.json').read_bytes()).hexdigest()))
                except OSError:
                    pass
        self.refresh_library()
        self.statusBar().showMessage('已移到系统回收站：'+path.name)

    def clear_current_bundle(self):
        self.clear_batch_selection()
        self.set_playing(False)
        self.bundle = self.store = self.annotations = None
        self.timeline_anchor = None
        self.stage_pending = False
        self.frame,self.selection,self.selected_id = 0,None,None
        self.selected_clip_start,self.cut_clips,self.cut_mapping = None,[],None
        self.dirty = self.form_dirty = False
        self.undo_stack,self.redo_stack = [],[]
        self.pixmap_cache.clear()
        for view in (self.timeline,self.trajectory):
            view.bundle,view.frame,view.selection,view.kept_mask = None,0,None,None
            view.update()
        self.timeline.segments,self.timeline.clips,self.timeline.deleted = [],[],[]
        self.timeline.selected_id = self.timeline.selected_clip_start = self.timeline.drag = None
        self.timeline.resize_for_bundle()
        self.segment_list.clear()
        self.joint_combo.clear()
        self.note_edit.clear()
        self.stage_combo.setCurrentIndex(0)
        self.quality_combo.setCurrentIndex(3)
        self.apply_btn.setText('＋ 添加片段')
        self.state_label.setText('无片段')
        self.seek_slider.setRange(0,0)
        for spin in (self.start_spin,self.end_spin):
            spin.setValue(0)
        self.viewer.clear()
        self.viewer.setText('请从左侧素材库选择片段')
        self.title_label.setText('选择录制素材，开始剪辑')
        self.title_label.setToolTip('')
        self.banner.setText('双击素材开始剪辑')
        self.clock_label.setText('00:00.000 / 00:00.000')
        self.frame_info.clear()
        self.comparison_label.setText('青实线：实测　橙虚线：目标')
        self.cut_status.setText('0 块')
        self.dirty = self.form_dirty = False
        self.update_review_button()
        self.update_frame()

    def bundle_matches_mode(self, manifest):
        return (manifest.get('signal_contract', {}).get('kind') == CONTRACT
                and (manifest.get('source') == ROLLOUT_SOURCE) == self.rollout
                and (self.rollout or not manifest.get('source_rollout_id')))

    def refresh_library(self):
        if not hasattr(self,'library'):
            return
        if self.rollout:
            self.refresh_rollout_library()
            return
        selected = self.library.currentItem()
        selected_path = selected.data(QtCore.Qt.UserRole) if selected else None
        self.library.clear()
        imported_sources = set()
        auto_index = self._load_auto_index()
        suspect_only = getattr(self,'suspect_only',None) is not None and self.suspect_only.isChecked()
        for path in sorted(self.workspace.glob('replays/*/bundle.json'),reverse=True):
            try:
                manifest = json.loads(path.read_text())
                if not self.bundle_matches_mode(manifest):
                    continue
                source_name = manifest.get('source_root')
                if not source_name:
                    continue
                source = Path(source_name).expanduser().resolve()
                if not self.source_in_library(source):
                    continue
                imported_sources.add(source)
                try:
                    source_meta = json.loads((source/'episode.json').read_text())
                except (ValueError,OSError):
                    source_meta = None
                meta = source_meta or {}
                usable = bool(meta.get('usable')) if source_meta is not None else bool(manifest.get('source_usable'))
                status = ('可用' if meta.get('usable') else '待评审 / 不可用') if meta else '原始录制不在当前目录'
                annotations = {}
                try:
                    annotations = json.loads((path.parent/'annotations.json').read_text())
                    reviewed = annotations.get('reviewed') is True
                except (ValueError,OSError,AttributeError):
                    reviewed = False
                review_label = '已审阅' if reviewed else '未审阅'
                saved_label = ''
                saved_path = path.parent/'saved_data'
                try:
                    saved = json.loads((saved_path/'x1_edit_export.json').read_text())
                    saved_label = (' · 剪后数据已保存' if saved.get('annotation_revision') == annotations['revision']
                                   else ' · 剪后数据待更新')
                except (ValueError,OSError,KeyError):
                    pass
                auto = (_current_soda_water_auto(manifest.get('soda_water_auto_stages'))
                        or auto_index.get(source.name)) if usable else None
                if suspect_only and (auto is None or auto['verdict'] not in ('check','exclude','count')):
                    continue
                title = f'X1 · {status} · {review_label} · {manifest.get("total_commands",0)} 帧 · 已导入剪辑\n{source.name}'
                title += saved_label
                if auto is not None:
                    mark = auto_mark_text(auto)
                    num_prefix = f'#{auto["number"]:03d} · ' if auto.get('number') is not None else ''
                    title = f'{num_prefix}{"单臂" if auto["arm"] == "one" else "双臂"} · {mark}\n'+title
                item = W.QListWidgetItem(title)
                item.setData(QtCore.Qt.UserRole,str(path.parent))
                item.setData(QtCore.Qt.UserRole+1,'replay')
                linked = meta.get('schema') == 'x1_bimanual_v1'
                if linked:
                    item.setData(QtCore.Qt.UserRole+2,str(source))
                detail = ''
                if auto is not None:
                    detail = ('自动切分：'+auto_mark_text(auto)+''.join('\n  · '+f for f in auto['flags'])+
                              ('\n  阶段(秒)：'+'，'.join(f'{st["name"]} {st["start"]/30:.0f}-{st["end"]/30:.0f}'
                                                          for st in auto['stages']) if auto['stages'] else '')+'\n')
                item.setToolTip(detail+'双击打开已有剪辑；同一原始录制不重复列出。\n剪辑副本：'+str(path.parent)+
                    ('\n剪后数据：'+str(saved_path) if saved_label else '')+
                    '\n原始录制：'+str(source)+
                    ('\n右键可分别删除剪辑副本或原始录制。' if linked else ''))
                self.library.addItem(item)
            except (ValueError,OSError):
                continue
        paths = ([self.data_root/'episode.json'] if (self.data_root/'episode.json').is_file()
                 else sorted(self.data_root.glob('episode_*/episode.json'),reverse=True))
        for path in paths:
            try:
                meta = json.loads(path.read_text())
                if meta.get('schema') != 'x1_bimanual_v1':
                    continue
                if meta.get('status') == 'complete' and path.parent.resolve() in imported_sources:
                    continue
                status = ('录制中' if meta.get('status') != 'complete' else
                          '可用' if meta.get('usable') else '待评审 / 不可用')
                auto = auto_index.get(path.parent.name) if (meta.get('status') == 'complete' and meta.get('usable')) else None
                if suspect_only and (auto is None or auto['verdict'] not in ('check','exclude','count')):
                    continue
                title = f'X1 · {status} · 未审阅 · {meta.get("frames",0)} 帧\n{path.parent.name}'
                detail = ''
                if auto is not None:
                    mark = auto_mark_text(auto)
                    num_prefix = f'#{auto["number"]:03d} · ' if auto.get('number') is not None else ''
                    title = f'{num_prefix}双臂 · {mark}\n'+title
                    detail = ('自动切分：'+mark+''.join('\n  · '+f for f in auto['flags'])+
                              ('\n  阶段(秒)：'+'，'.join(f'{st["name"]} {st["start"]/30:.0f}-{st["end"]/30:.0f}'
                                                          for st in auto['stages']) if auto['stages'] else '')+'\n')
                item = W.QListWidgetItem(title)
                item.setData(QtCore.Qt.UserRole,str(path.parent))
                item.setData(QtCore.Qt.UserRole+1,'episode')
                item.setToolTip(detail+str(path.parent)+'\n'+meta.get('task',''))
                self.library.addItem(item)
            except (ValueError,OSError):
                continue
        for i in range(self.library.count()):
            item = self.library.item(i)
            if selected_path and selected_path in (item.data(QtCore.Qt.UserRole),item.data(QtCore.Qt.UserRole+2)):
                self.library.setCurrentItem(item)
                break
        self.update_delete_asset()

    def refresh_rollout_library(self):
        current = self.library.currentItem()
        selected = current.data(QtCore.Qt.UserRole) if current else None
        if (self.data_root/'rollout.json').is_file():
            try:
                originals = [read_rollout(self.data_root)]
            except (OSError, ValueError, KeyError):
                originals = []
        else:
            originals = list_rollouts(self.data_root)
        self.library.clear()
        projects = {}
        for path in (self.workspace/'replays').glob('*/bundle.json'):
            try:
                raw = path.read_bytes()
                manifest = json.loads(raw)
                if self.bundle_matches_mode(manifest):
                    projects[Path(manifest['source_root']).resolve()] = (path.parent, manifest, hashlib.sha256(raw).hexdigest())
            except (OSError, ValueError, KeyError):
                continue
        for meta in originals:
            source = Path(meta['path'])
            project = projects.pop(source, None)
            status = {'complete':'已保存','incomplete':'保存不完整','interrupted':'异常中断',
                      'recording':'记录中'}.get(meta['status'],meta['status'])
            if meta['recording_active']:
                status = '记录或保存中'
            self.add_rollout_item(source, project, status, meta, selected)
        for source, project in sorted(projects.items(), reverse=True):
            manifest = project[1]
            status = '保存不完整' if manifest.get('source_status') == 'incomplete' else '已导入'
            self.add_rollout_item(source, project, status, dict(quality=manifest.get('source_quality')), selected)
        self.update_delete_asset()

    def add_rollout_item(self, source, project_info, status, meta, selected):
        start = meta.get('started_ns')
        end = meta.get('ended_ns')
        if end is None and meta.get('recording_active'):
            end = time.time_ns()
        duration = end-start if type(start) is int and type(end) is int and end >= start else None
        duration_label = '时长'
        quality = ROLLOUT_QUALITIES.get(meta.get('quality'), '待标注')
        detail = f'原始录制：{source}\n整条 Rollout 评价：{quality}'
        label = [f'Rollout · {status}']
        project = project_badge = None
        if project_info:
            project, manifest, fingerprint = project_info
            detail += f'\n剪辑工程：{project}'
            project_badge = '剪辑工程'
            try:
                annotations = json.loads((project/'annotations.json').read_text())
                if annotations['bundle_sha256'] != fingerprint:
                    raise ValueError('Rollout 标注与剪辑素材版本不一致')
                duration, original, counts = project_preview_stats(project, manifest, annotations)
                if duration != original:
                    duration_label = '剪后'
                    detail += f'\n剪前回放时长：{self.clock(original/1e9)}'
                known = [name for key,name in ROLLOUT_QUALITIES.items() if counts[key]]
                if not counts:
                    quality = '无保留片段'
                elif not known:
                    quality = '待标注'
                elif sum(counts[key] for key in ROLLOUT_QUALITIES) < counts.total():
                    quality = '部分标注'
                elif len(known) == 1:
                    quality = known[0]
                else:
                    quality = '混合评价'
                detail += f'\n保留片段评价：{quality}'
                if known:
                    detail += '（'+' / '.join(known)+'）' if len(known) > 1 or quality == '部分标注' else ''
                label.append(quality)
                label.append('已审阅' if annotations.get('reviewed') is True else '未审阅')
                try:
                    saved = json.loads((project/'saved_data'/ROLLOUT_EXPORT_FILE).read_text())
                    project_badge = ('剪后数据已保存' if saved['annotation_revision'] == annotations['revision']
                                     else '剪后数据待更新')
                except (OSError, ValueError, KeyError):
                    pass
            except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile):
                label.append(quality)
        else:
            label.append(quality)
        if duration is not None:
            length = self.clock(duration/1e9)
            label.append(f'{duration_label} {length}')
        if project_badge:
            label.append(project_badge)
        item = W.QListWidgetItem(' · '.join(label)+'\n'+source.name)
        path = str(project or source)
        item.setData(QtCore.Qt.UserRole,path)
        item.setData(QtCore.Qt.UserRole+1,'replay' if project else 'rollout')
        item.setToolTip(detail)
        self.library.addItem(item)
        if selected in (path,str(source)):
            self.library.setCurrentItem(item)

    def import_recording(self, session=None):
        if self.process is not None:
            return
        if not isinstance(session,str):
            title = '选择 Rollout 数据根目录或 rollout_*' if self.rollout else '选择 X1 数据根目录或 episode_*'
            session = W.QFileDialog.getExistingDirectory(self,title,str(self.data_root))
        if not session:
            return
        path = Path(session).expanduser().resolve()
        if self.rollout:
            if (path/'rollout.json').is_file():
                self.open_asset(path)
            elif not (path/'episode.json').is_file() and self.change_data_root(path):
                self.statusBar().showMessage('已打开 Rollout 数据目录。双击左侧素材导入。')
            return
        if (path/'rollout.json').is_file():
            W.QMessageBox.information(self,'Rollout 素材','请在独立 Rollout 素材库中打开此目录。')
            return
        if not (path/'episode.json').is_file():
            if self.change_data_root(path):
                self.statusBar().showMessage('已打开 X1 数据目录，双击左侧片段导入。')
            return
        self.open_asset(path)

    def open_asset(self, path):
        if self.process is not None:
            return
        path = Path(path)
        if self.rollout and (path/'rollout.json').is_file():
            if self.confirm_unsaved():
                self.import_rollout(path)
        elif not self.rollout and (path/'episode.json').is_file():
            if self.confirm_unsaved():
                self.import_x1(path)
        else:
            self.open_bundle(path)

    def import_rollout(self, path):
        try:
            source = path.resolve()
            meta = read_rollout(source)
            if not rollout_finalized(meta):
                raise ValueError('请选择已结束录制和写盘的 Rollout。')
            cache_key = [str(source),meta.get('index_sha256', {})]
            if meta['status'] == 'incomplete':
                cache_key += [meta['status'],meta['ended_ns']]
            digest = hashlib.sha256(json.dumps(cache_key,sort_keys=True).encode()).hexdigest()
            output = self.workspace/'replays'/f'Rollout_{source.name}_{digest[:12]}'
            if (output/'bundle.json').is_file():
                self.open_bundle(output)
                return
        except (OSError,ValueError,KeyError) as exc:
            W.QMessageBox.warning(self,'无法导入 Rollout',str(exc))
            return
        self.start_job(['--import-rollout',str(source),'--output',str(output)],
            lambda:self.import_finished(output),'正在导入 Rollout 观测与 SDK 回执…')

    def import_x1(self, path):
        if self.auto_source == path.resolve():
            self.statusBar().showMessage('该片段正在后台导入，请稍候。',5000)
            return
        try:
            meta_bytes = (path/'episode.json').read_bytes()
            meta = json.loads(meta_bytes)
            if meta.get('status') != 'complete':
                raise ValueError('请先结束该片段的录制和保存，再导入剪辑台。其他片段可继续剪辑。')
            digest = hashlib.sha256(meta_bytes).hexdigest()
            output = self.workspace/'replays'/('X1_'+path.name+'_'+digest[:12])
            if (output/'bundle.json').is_file():
                manifest = json.loads((output/'bundle.json').read_text())
                source_name = MCAP_FILE if is_mcap(path) else 'frames.jsonl'
                snapshot_digest = manifest.get('source_snapshot_sha256',{}).get(source_name)
                # A rewritten recording must never reuse a stale import cache.
                from pi05_piper.hgdagger import file_sha256
                if snapshot_digest != file_sha256(path/source_name):
                    raise ValueError('源片段内容已改变，已有剪辑素材不能复用。请移走旧导入目录后重新导入。')
                self.open_bundle(output)
                return
        except (OSError,ValueError) as exc:
            W.QMessageBox.warning(self,'无法导入 X1',str(exc))
            return
        self.start_job(['--import-episode',str(path),'--output',str(output)],
            lambda:self.import_finished(output),'正在导入 X1 三相机与原始动作 / 状态…')

    def import_finished(self, output):
        self.dirty = self.form_dirty = False
        self.refresh_library()
        self.open_bundle(output)

    def open_bundle(self, path):
        # X1 mode never interprets another robot's numeric layout as X1.
        try:
            meta = json.loads((Path(path)/'bundle.json').read_text())
            if not self.bundle_matches_mode(meta):
                raise ValueError('回放素材与当前工作区类型不符，请打开对应素材库。')
            if self.rollout and Path(path).resolve().parent != (self.workspace/'replays').resolve():
                raise ValueError('请从 Rollout 素材库打开原剪辑工程。')
        except (OSError,ValueError) as exc:
            W.QMessageBox.warning(self,'无法打开 X1 素材',str(exc))
            return
        remembered_joint = self.joint_combo.currentText()
        super().open_bundle(path)
        if self.bundle is not None and self.bundle.root.resolve() == Path(path).resolve():
            if not self.rollout and meta.get('source_root'):
                source = Path(meta['source_root']).expanduser().resolve()
                if not self.source_in_library(source):
                    self.data_root = source.parent
                    self.update_library_selector()
                    self.refresh_library()
            index = self.joint_combo.findText(remembered_joint) if remembered_joint else -1
            if index > 0:                       # the stock editor resets to the first joint on every open
                self.joint_combo.setCurrentIndex(index)
            prompt = self.annotations.get('task_prompt',self.bundle.manifest['prompt'])
            self.title_label.setText(prompt)
            self.bundle.manifest['prompt'] = prompt
            self.update_stage_controls()
            self.update_review_button()
            self.stage_pending = False
            self.show_auto_stages()

    def update_review_button(self):
        if hasattr(self,'review_btn'):
            reviewed = bool(self.bundle and self.annotations.get('reviewed') is True)
            self.review_btn.setText('取消已审阅' if reviewed else '标记已审阅')
            self.review_btn.setEnabled(self.bundle is not None)

    def toggle_review(self):
        if not self.bundle or self.process is not None:
            return
        if not self.save_annotations():
            return
        reviewed = self.annotations.get('reviewed') is not True
        if self.save_annotations(reviewed=reviewed):
            self.statusBar().showMessage('已标记审阅通过' if reviewed else '已取消审阅标记',5000)

    def edit_prompt(self):
        if not self.bundle:
            self.statusBar().showMessage('请先打开一个素材。',5000)
            return
        prompt,ok = W.QInputDialog.getMultiLineText(self,'修改任务提示词','任务提示词：',
            self.annotations.get('task_prompt',self.bundle.manifest['prompt']))
        if not ok:
            return
        prompt = prompt.strip()
        if not prompt:
            W.QMessageBox.warning(self,'提示词为空','请输入非空的任务提示词。')
            return
        if prompt != self.annotations.get('task_prompt',self.bundle.manifest['prompt']):
            self.annotations['task_prompt'] = prompt
            self.bundle.manifest['prompt'] = prompt
            self.title_label.setText(prompt)
            self.update_stage_controls()
            self.dirty = True
            self.statusBar().showMessage('提示词已修改，请保存工程。',5000)

    def save_annotations(self, *, reviewed=None):
        if not self.bundle:
            return False
        if self.form_dirty:
            W.QMessageBox.warning(self,'请先应用片段修改','检查器里有未应用修改，请先点击“添加片段”或“更新片段”，再保存。')
            return False
        if self.stage_pending:
            self.dirty = True
        try:
            review_changed = reviewed is not None and self.annotations.get('reviewed') is not reviewed
            if self.dirty or review_changed or not self.store.path.exists():
                from pi05_piper.feedback.bundle import validate_segments
                from pi05_piper.feedback.editing import validate_edit
                validate_segments(self.bundle,self.annotations['segments'])
                validate_edit(self.bundle,self.annotations['edit'])
                with self.store._lock():
                    previous = self.store.load()
                    if previous['revision'] != self.annotations['revision']:
                        raise ValueError('另一窗口已修改标注，请重新打开素材后再编辑')
                    history = self.bundle.root/'annotation_history'
                    history.mkdir(exist_ok=True)
                    if self.store.path.exists():
                        backup = history/f"revision_{previous['revision']:06d}.json"
                        with backup.open('x',encoding='utf-8') as handle:
                            json.dump(previous,handle,ensure_ascii=False,indent=2)
                    data = {**previous,'revision':previous['revision']+1,
                        'segments':sorted(self.annotations['segments'],key=lambda row:row['start_ns']),
                        'edit':self.annotations['edit']}
                    if 'task_prompt' in self.annotations:
                        data['task_prompt'] = self.annotations['task_prompt']
                    if reviewed is not None:
                        data['reviewed'] = reviewed
                    elif previous.get('reviewed') is True:
                        data['reviewed'] = False
                    atomic_json(self.store.path,data)
                    self.annotations = data
            self.dirty = False
            self.stage_pending = False
            self.update_review_button()
            self.refresh_library()
            self.statusBar().showMessage(f"已保存剪辑、标注和提示词 v{self.annotations['revision']} · 源录制未改动")
            return True
        except Exception as exc:
            W.QMessageBox.warning(self,'工程未保存',str(exc))
            return False

    def save_current_mode(self):
        """Ctrl+S and the save button persist the actual edited X1 data and mark the project reviewed."""
        if self.process is not None or not self.bundle:
            return False
        if not self.save_annotations(reviewed=True):
            return False
        root = self.bundle.root
        revision = self.annotations['revision']
        if (not has_timeline_edits(self.bundle,self.annotations) and
                not os.path.lexists(root/'saved_data') and not (root/'.saved_data.lock').exists()):
            self.statusBar().showMessage('工程已保存并标记已审阅。')
            return True
        self.set_playing(False)
        def finished():
            self.refresh_library()
            if (root/'saved_data').is_dir():
                self.statusBar().showMessage('已保存并标记已审阅，剪后相机、状态、动作已写入：'+str(root/'saved_data'))
            else:
                self.statusBar().showMessage('未剪辑：工程已保存并标记已审阅，已清理旧的剪后数据副本。')
        self.start_job(['--save-edited',str(root),'--revision',str(revision)],finished,
            '正在保存剪后相机、状态和动作，请等待完成…',
            on_failure=lambda:self.statusBar().showMessage('剪后数据保存失败；上次保存的数据保留，请修复问题后重试 Ctrl+S。'))
        return True

    def start_job(self, arguments, on_success, message, on_failure=None):
        process = QtCore.QProcess(self)
        self.process, self.job_log = process,''
        process.setWorkingDirectory(str(PROJECT_ROOT))
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        def read():
            self.job_log = (self.job_log+bytes(process.readAllStandardOutput()).decode('utf-8',errors='replace'))[-16000:]
            if self.job_log.splitlines():
                self.statusBar().showMessage(self.job_log.splitlines()[-1])
        def finished(code,status):
            if self.process is not process:
                return
            read()
            self.process = None
            self.import_btn.setEnabled(True)
            self.open_btn.setEnabled(True)
            self.library.setEnabled(True)
            self.save_btn.setEnabled(True)
            if code == 0 and status == QtCore.QProcess.NormalExit:
                on_success()
            else:
                if on_failure:
                    on_failure()
                W.QMessageBox.warning(self,'X1 数据处理未完成',self.job_log[-3500:] or process.errorString())
            self.update_frame()
            process.deleteLater()
        process.readyReadStandardOutput.connect(read)
        process.finished.connect(finished)
        process.errorOccurred.connect(lambda error:finished(-1,QtCore.QProcess.CrashExit)
            if error == QtCore.QProcess.FailedToStart else None)
        self.import_btn.setEnabled(False)
        self.open_btn.setEnabled(False)
        self.library.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.update_frame()
        process.start('/usr/bin/python3',['-m','x1_data_collection.trajectory_editor']+arguments)
        self.statusBar().showMessage(message)

    def export_rollout_dialog(self):
        if self.rollout:
            self.export_rollout_project(video=True)
        else:
            super().export_rollout_dialog()

    def export_rollout_project(self, *, video=False):
        if not self.bundle or self.process is not None or not self.save_annotations():
            return
        output = self.workspace/'exports'/datetime.now().strftime('rollout_cut_%Y%m%d_%H%M%S_%f')
        arguments = ['--export-rollout',str(self.bundle.root),'--output',str(output),
                     '--revision',str(self.annotations['revision'])]
        if video:
            arguments += ['--video','--camera',('front','left','right')[self.camera_combo.currentIndex()]]
        def finished():
            self.statusBar().showMessage('Rollout 剪辑已导出：'+str(output))
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(output)))
        self.start_job(arguments,finished,'正在导出 Rollout 剪辑…')

    def export_dialog(self):
        if self.rollout:
            self.export_rollout_project()
            return
        if not self.bundle or self.process is not None or not self.save_annotations():
            return
        parent = W.QFileDialog.getExistingDirectory(self,'选择 X1 剪后数据保存位置（创建新子目录）',str(self.workspace))
        if not parent:
            return
        output = Path(parent)/datetime.now().strftime('x1_cut_%Y%m%d_%H%M%S_%f')
        def finished():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(output)))
            W.QMessageBox.information(self,'X1 剪辑片段已导出',str(output)+'\n\n'
                '每个保留块为独立 X1 片段，包含三相机、动作、状态及来源事件。\n'
                '导出片段标记为待评审；确认任务结果并标记可用后，再转换为训练数据。')
        self.start_job(['--export-bundle',str(self.bundle.root),'--output',str(output),
            '--revision',str(self.annotations['revision'])],finished,'正在后台导出独立 X1 片段…')

    def update_frame(self, *args):
        super().update_frame(*args)
        self.update_delete_asset()
        if hasattr(self,'start_here_btn'):
            time_controls = (self.start_spin,self.end_spin,self.in_btn,self.out_btn,
                             self.start_here_btn,self.end_here_btn)
            for control in time_controls:
                control.setEnabled(self.bundle is not None and self.batch_changes is None)
        self.seek_slider.setEnabled(self.bundle is not None)
        if self.process is not None:
            self.export_btn.setEnabled(False)
            self.cut_export_btn.setEnabled(False)
        if not self.bundle:
            return
        self.update_comparison()
        if self.rollout:
            data = self.bundle.data
            target = '有完整 SDK 确认目标' if data['action_available'][self.frame] else 'SDK 确认目标未齐'
            stamp = int(data['camera_source_time_ns'][self.frame,self.camera_combo.currentIndex()])
            age = f'画面年龄 {(int(self.bundle.times[self.frame])-stamp)/1e6:.0f} ms' if stamp else '缺少相机源时间'
            self.frame_info.setText(f'观测 {self.frame+1}/{len(self.bundle.times)} · {target} · {age}')
        held = self.bundle.data.get('leader_waiting')
        if held is not None:
            waiting = [side for side,value in zip(self.bundle.manifest['signal_contract']['arm_order'],held[self.frame]) if value]
            self.frame_info.setText(self.frame_info.text()+(' · 等待保持：'+', '.join(waiting) if waiting else ''))
        if not hasattr(self,'three_views') or not self.three_views.isChecked():
            return
        if self.cut_preview_check.isChecked() and not self.cut_clips:
            return
        canvas = QtGui.QPixmap(self.viewer.contentsRect().size())
        canvas.fill(QtGui.QColor('#080c12'))
        painter = QtGui.QPainter(canvas)
        width = canvas.width()/3
        for column,(camera,title) in enumerate((('left','左腕'),('front','头部正前方'),('right','右腕'))):
            rect = QtCore.QRectF(column*width+4,24,width-8,max(1,canvas.height()-28))
            path = self.bundle.image_path(self.frame,camera)
            if path:
                if path not in self.pixmap_cache:
                    self.pixmap_cache[path] = QtGui.QPixmap(str(path))
                pixmap = self.pixmap_cache[path].scaled(rect.size().toSize(),QtCore.Qt.KeepAspectRatio,QtCore.Qt.SmoothTransformation)
                painter.drawPixmap(round(rect.center().x()-pixmap.width()/2),round(rect.center().y()-pixmap.height()/2),pixmap)
            painter.setPen(QtGui.QColor('#dbe5f2'))
            painter.drawText(QtCore.QRectF(column*width,0,width,24),QtCore.Qt.AlignCenter,title)
        painter.end()
        self.viewer.setPixmap(canvas)

    def change_joint(self, index):
        super().change_joint(index)
        self.update_comparison()

    def update_comparison(self):
        if not self.bundle or not hasattr(self,'comparison_label'):
            return
        column = self.trajectory.joint % self.bundle.data['state'].shape[1]
        measured = float(self.bundle.data['state'][self.frame,column])
        target = float(self.bundle.data['action'][self.frame,column])
        gripper = self.bundle.manifest['signal_contract']['state_names'][column].endswith('gripper')
        if gripper:
            state_text,target_text,delta = f'{measured*100:.1f}%',f'{target*100:.1f}%',f'{(measured-target)*100:+.1f} 个百分点'
        else:
            state_text,target_text,delta = f'{measured:+.4f} rad',f'{target:+.4f} rad',f'{measured-target:+.4f} rad'
        if self.rollout and not math.isfinite(target):
            target_text, delta = '未记录', '—'
        target_label = 'SDK 确认目标' if self.rollout else '目标'
        self.comparison_label.setText(f'<span style="color:#42caba">━ 实测 {state_text}</span>　'
            f'<span style="color:#ffbb66">┄ {target_label} {target_text}</span>　差值 {delta}')


def run(data_root,workspace,episode=None,*,rollout=False):
    app = W.QApplication.instance() or W.QApplication(sys.argv[:1])
    app.setApplicationName('Bimanual-π 轨迹剪辑台')
    name = 'x1-trajectory-editor-'+str(os.getuid())
    if rollout:
        workspace_id = hashlib.sha256(str(Path(workspace).resolve()).encode()).hexdigest()[:12]
        name += '-rollout-'+workspace_id
    client = QLocalSocket()
    client.connectToServer(name)
    if client.waitForConnected(400):
        client.write(json.dumps(dict(root=str(data_root),episode=str(episode) if episode else None)).encode()+b'\n')
        client.waitForBytesWritten(1000)
        client.disconnectFromServer()
        return 0
    QLocalServer.removeServer(name)
    server = QLocalServer()
    if not server.listen(name):
        raise RuntimeError(server.errorString())
    window = X1Editor(data_root,workspace,rollout=rollout)
    def connected():
        connection = server.nextPendingConnection()
        buffer = bytearray()
        def read():
            buffer.extend(bytes(connection.readAll()))
            if b'\n' not in buffer:
                return
            try:
                request = json.loads(buffer.split(b'\n',1)[0])
                if window.process is None and window.change_data_root(request['root']):
                    if request.get('episode'):
                        window.open_asset(request['episode'])
                window.showMaximized()
                window.raise_()
                window.activateWindow()
            except (ValueError,KeyError) as exc:
                window.statusBar().showMessage('打开请求失败：'+str(exc))
            connection.disconnectFromServer()
        connection.readyRead.connect(read)
        connection.disconnected.connect(connection.deleteLater)
        if connection.bytesAvailable():
            read()
    server.newConnection.connect(connected)
    window.showMaximized()
    if episode:
        QtCore.QTimer.singleShot(0,lambda:window.open_asset(episode))
    return app.exec_()
