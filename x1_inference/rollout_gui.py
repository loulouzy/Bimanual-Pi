"""Offline rollout review, outcome annotation and dataset manifest export."""
from datetime import datetime
from collections import Counter
import os
import time
from pathlib import Path
import threading

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets as W

from x1_data_collection.gui import CameraPane
from x1_data_collection.trajectory_editor import launch_editor
from .rollout import QUALITIES, annotate, export_manifest, iter_events, list_rollouts, load_observation, read_rollout, rollout_finalized, trash_rollout

STATUS = {'recording': '记录中', 'complete': '已保存', 'incomplete': '保存不完整', 'interrupted': '异常中断'}


class ReviewBridge(QtCore.QObject):
    loaded = QtCore.pyqtSignal(str, int, object, str)
    trashed = QtCore.pyqtSignal(str, str)


class RolloutDialog(W.QDialog):
    def __init__(self, root, parent=None, selected=None):
        super().__init__(parent)
        self.root = str(Path(root).expanduser().resolve())
        self.selected_path = None
        self.rows = []
        self.observations = []
        self.meta = None
        self.deleting = False
        self.load_generation = 0
        self.setWindowTitle('Rollout 记录管理 · 回看、标注与删除')
        self.resize(1150, 850)
        self.bridge = ReviewBridge()
        self.bridge.loaded.connect(self.loaded)
        self.bridge.trashed.connect(self.delete_finished)
        layout = W.QVBoxLayout(self)
        header = W.QHBoxLayout()
        self.summary = W.QLabel()
        header.addWidget(self.summary, 1)
        self.filter = W.QComboBox()
        for label, value in [('全部', None), ('待标注', 'unlabelled'), *[(v, k) for k, v in QUALITIES.items()]]:
            self.filter.addItem(label, value)
        self.filter.currentIndexChanged.connect(self.refresh_list)
        header.addWidget(self.filter)
        refresh = W.QPushButton('刷新')
        refresh.clicked.connect(self.refresh_list)
        header.addWidget(refresh)
        directory = W.QPushButton('打开数据目录')
        directory.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.root)))
        header.addWidget(directory)
        editor = W.QPushButton('在剪辑台中打开')
        editor.setToolTip('打开独立 Rollout 素材库，剪辑和自动切分阶段')
        editor.clicked.connect(self.open_editor)
        header.addWidget(editor)
        export = W.QPushButton('导出已标注清单')
        export.setToolTip('成功、次优、失败均保留；仅导出保存完整的实机 rollout，不生成奖励或训练动作')
        export.clicked.connect(self.export)
        header.addWidget(export)
        layout.addLayout(header)
        self.table = W.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(['开始时间', '任务', '权重步数', '时长', '保存状态', '质量'])
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self.select)
        layout.addWidget(self.table, 2)
        actions = W.QHBoxLayout()
        self.open_selected = W.QPushButton('打开所选记录目录')
        self.open_selected.clicked.connect(self.open_selected_folder)
        actions.addWidget(self.open_selected)
        self.delete_btn = W.QPushButton('删除所选记录')
        self.delete_btn.setToolTip('将整条记录移入系统回收站，包含图像、状态、动作和标签；录制/保存中不可删除')
        self.delete_btn.clicked.connect(self.delete_selected)
        actions.addWidget(self.delete_btn)
        actions.addStretch()
        self.data_summary = W.QLabel('')
        actions.addWidget(self.data_summary)
        layout.addLayout(actions)
        self.details = W.QLabel('选择一条 rollout 回看并标注。失败数据也会保留；质量标签不会修复不完整记录。')
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.details)
        cameras = W.QHBoxLayout()
        self.cameras = {}
        for key, label in [('front', '头部'), ('left', '左腕'), ('right', '右腕')]:
            pane = CameraPane(label)
            pane.image.setMinimumSize(180, 100)
            pane.health.setText('推理观测回放')
            self.cameras[key] = pane
            cameras.addWidget(pane)
        layout.addLayout(cameras, 2)
        timeline = W.QHBoxLayout()
        self.play = W.QPushButton('播放观测')
        self.play.clicked.connect(self.toggle_play)
        timeline.addWidget(self.play)
        self.slider = W.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(self.show_frame)
        timeline.addWidget(self.slider, 1)
        self.frame_info = W.QLabel('无观测')
        timeline.addWidget(self.frame_info)
        layout.addLayout(timeline)
        annotation = W.QHBoxLayout()
        annotation.addWidget(W.QLabel('人工质量'))
        self.quality = W.QComboBox()
        self.quality.addItem('请选择', None)
        for key, label in QUALITIES.items():
            self.quality.addItem(label, key)
        annotation.addWidget(self.quality)
        self.notes = W.QLineEdit()
        self.notes.setPlaceholderText('备注：失败原因、次优表现或其他说明')
        annotation.addWidget(self.notes, 1)
        self.save = W.QPushButton('保存标签')
        self.save.clicked.connect(self.save_label)
        annotation.addWidget(self.save)
        layout.addLayout(annotation)
        self.feedback = W.QLabel('回放显示实际记录的推理观测和结束观测；完整原始三相机、反馈及执行事件仍保存在目录中。')
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.refresh_list(selected)

    def refresh_list(self, selected=None):
        if self.deleting:
            return
        if not isinstance(selected, str):
            selected = self.selected_path
        all_rows = list_rollouts(self.root)
        counts = {key: sum(row['quality'] == key for row in all_rows) for key in QUALITIES}
        pending = sum(row['quality'] is None for row in all_rows)
        self.summary.setText(f'共 {len(all_rows)} 条 · 成功 {counts["success"]} · 次优 {counts["suboptimal"]} · 失败 {counts["failure"]} · 待标 {pending}')
        quality = self.filter.currentData()
        self.rows = [row for row in all_rows if quality is None or
                     (row['quality'] is None if quality == 'unlabelled' else row['quality'] == quality)]
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.rows))
        selected_row = None
        for index, meta in enumerate(self.rows):
            duration = (meta.get('ended_ns', time.time_ns() if meta['recording_active'] else meta['started_ns']) - meta['started_ns']) / 1e9
            values = [datetime.fromtimestamp(meta['started_ns']/1e9).strftime('%m-%d %H:%M:%S'), meta['prompt'],
                      str(meta['policy'].get('step', '—')), f'{duration:.1f} 秒',
                      '记录 / 保存中' if meta['recording_active'] else STATUS.get(meta['status'], meta['status']),
                      QUALITIES.get(meta['quality'], '待标注')]
            for column, value in enumerate(values):
                self.table.setItem(index, column, W.QTableWidgetItem(value))
                self.table.item(index, column).setToolTip(meta['rollout_id'] + '\n' + meta['path'])
            color = {'success': '#39cbb3', 'suboptimal': '#e6b75a', 'failure': '#f27572'}.get(meta['quality'])
            if color:
                self.table.item(index, 5).setBackground(QtGui.QColor(color))
            if meta['path'] == selected:
                selected_row = index
        self.table.blockSignals(False)
        if self.rows:
            self.table.selectRow(selected_row if selected_row is not None else 0)
            self.select()
        else:
            self.selected_path = None
            self.load_generation += 1
            self.meta = None
            self.observations = []
            self.show_frame(0)
            self.details.setText(('当前筛选没有 Rollout。' if all_rows else
                '还没有实机 Rollout 记录。勾选“保存实机 Rollout”并运行实机后，这里会显示记录；预览不生成记录。')
                + '\n数据目录：' + self.root)
            self.data_summary.clear()
            self.notes.clear()
            self.quality.setCurrentIndex(0)
            self.save.setEnabled(False)
            self.slider.setEnabled(False)
            self.play.setEnabled(False)
            self.open_selected.setEnabled(False)
            self.delete_btn.setEnabled(False)
            self.timer.stop()

    def select(self):
        if self.deleting:
            return
        row = self.table.currentRow()
        if row < 0 or row >= len(self.rows):
            return
        self.timer.stop(); self.play.setText('播放观测')
        try:
            self.meta = read_rollout(self.rows[row]['path'])
        except (OSError, ValueError) as exc:
            self.feedback.setText('记录读取失败，请刷新：' + str(exc))
            self.delete_btn.setEnabled(False)
            return
        self.selected_path = self.meta['path']
        meta = self.meta
        self.quality.setCurrentIndex(max(0, self.quality.findData(meta['quality'])))
        self.notes.setText(meta['annotation']['notes'])
        self.save.setEnabled(not meta['recording_active'])
        self.open_selected.setEnabled(True)
        self.delete_btn.setEnabled(not meta['recording_active'])
        self.data_summary.setText('正在统计数据…')
        self.details.setText(f'记录：{meta["rollout_id"]}\n{self.selected_path}\n结束：{meta.get("stop_reason", "尚未结束")}  '
            f'运行错误：{meta.get("run_error") or "无"}  保存错误：{meta.get("recording_error") or "无"}  '
            f'标签版本：{meta["annotation"]["revision"]}')
        self.observations = []
        self.show_frame(0)
        self.slider.setEnabled(False); self.play.setEnabled(False)
        self.frame_info.setText('正在读取观测索引…')
        path = self.selected_path
        self.load_generation += 1
        generation = self.load_generation
        def load():
            try:
                records, counts = [], Counter()
                for event in iter_events(path):
                    if event['kind'] in ('policy_observation', 'final_observation'):
                        records.append(event)
                    if event['kind'] == 'sdk_event':
                        counts[event.get('event')] += 1
                    if event['kind'] == 'prediction_rejected':
                        counts['prediction_rejected'] += 1
                size = 0
                raw_images = 0
                for folder, _, names in os.walk(path, followlinks=False):
                    for name in names:
                        file = Path(folder) / name
                        if not file.is_symlink():
                            try:
                                size += file.stat().st_size
                                if Path(folder).relative_to(path).parts[:1] == ('images',):
                                    raw_images += 1
                            except FileNotFoundError:
                                pass
                if meta.get('sensor_payload_layout') == 'chunked_v1':
                    raw_images = meta.get('counts', {}).get('payload')
                    if raw_images is None:
                        raw_images = 0
                        with (Path(path)/'samples.jsonl').open() as stream:
                            for line in stream:
                                try:
                                    raw_images += 'path' in json.loads(line)
                                except ValueError:
                                    continue
                summary, error = dict(records=records, bytes=size, raw_images=raw_images, counts=dict(counts)), ''
            except Exception as exc:
                summary, error = dict(records=[], bytes=0, counts={}), str(exc)
            try:
                self.bridge.loaded.emit(path, generation, summary, error)
            except RuntimeError:
                pass  # The review window/application has already been destroyed.
        threading.Thread(target=load, daemon=True, name='rollout-review-index').start()

    def loaded(self, path, generation, summary, error):
        if path != self.selected_path or generation != self.load_generation or self.deleting:
            return
        records = summary['records']
        self.observations = records
        counts = summary['counts']
        native = summary.get('raw_images', self.meta.get('counts', {}).get('payload', 0))
        size = summary['bytes']
        size_text = f'{size / 1024**3:.2f} GiB' if size >= 1024**3 else f'{size / 1024**2:.1f} MiB'
        self.data_summary.setText(f'{size_text} · 观测 {len(records)} · 原图 {native} · 关节回执 {counts.get("joint_ack", 0)} · 拒绝 {counts.get("prediction_rejected", 0)}')
        writer = self.meta.get('writer_metrics')
        if writer:
            self.data_summary.setToolTip(
                f'写盘队列峰值 {writer["queue_peak"]}/{writer["queue_capacity"]} · 溢出 {writer["queue_full"]} 次\n'
                '逐秒入队、出队速率及写盘耗时见 writer_metrics.jsonl')
        else:
            self.data_summary.setToolTip('')
        self.slider.setRange(0, max(0, len(records) - 1))
        self.slider.setEnabled(bool(records)); self.play.setEnabled(bool(records))
        self.slider.setValue(0)
        self.show_frame(0)
        if error:
            self.feedback.setText('观测读取失败：' + error)

    def open_editor(self):
        try:
            selected = self.selected_path if self.meta and rollout_finalized(self.meta) else None
            launch_editor(self.root, selected, rollout=True)
        except (OSError, ValueError) as exc:
            W.QMessageBox.warning(self, '无法打开剪辑台', str(exc))

    def open_selected_folder(self):
        if self.selected_path:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.selected_path))

    def delete_selected(self):
        if not self.selected_path or self.deleting:
            return
        path = self.selected_path
        try:
            meta = read_rollout(path)
            if meta['recording_active']:
                raise ValueError('该记录正在录制或保存，请结束后再删除')
            stat = Path(path).stat()
            identity = (stat.st_dev, stat.st_ino)
            text = (f'{meta["rollout_id"]}\n任务：{meta["prompt"]}\n质量：{QUALITIES.get(meta["quality"], "待标注")}\n\n'
                    f'{path}\n\n将整条记录的图像、状态、动作、回执和标签移到系统回收站，可从回收站恢复。是否删除？')
            if W.QMessageBox.question(self, '删除 Rollout 记录', text,
                    W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No) != W.QMessageBox.Yes:
                return
            if self.selected_path != path:
                raise ValueError('所选记录已改变，请重新选择')
        except Exception as exc:
            W.QMessageBox.warning(self, '无法删除 Rollout', str(exc))
            return
        self.deleting = True
        self.load_generation += 1
        self.timer.stop(); self.play.setText('播放观测')
        self.table.setEnabled(False); self.save.setEnabled(False); self.delete_btn.setEnabled(False)
        self.play.setEnabled(False); self.slider.setEnabled(False)
        self.feedback.setText('正在将记录移入回收站…')
        def remove():
            error = ''
            try:
                trash_rollout(self.root, path, QtCore.QFile.moveToTrash, expected_identity=identity)
            except Exception as exc:
                error = str(exc)
            try:
                self.bridge.trashed.emit(path, error)
            except RuntimeError:
                pass  # Filesystem work completed after the window closed.
        threading.Thread(target=remove, daemon=True, name='rollout-trash').start()

    def delete_finished(self, path, error):
        self.deleting = False
        self.table.setEnabled(True)
        if not error and self.selected_path == path:
            self.selected_path = None
            self.observations = []
            self.show_frame(0)
        self.refresh_list()
        if error:
            self.feedback.setText('删除失败，记录保留：' + error)
            W.QMessageBox.warning(self, '无法删除 Rollout', error)
        else:
            self.feedback.setText('记录已移入系统回收站，可从回收站恢复。已导出的清单可重新导出以更新。')

    def show_frame(self, index):
        if not self.observations or index >= len(self.observations):
            self.frame_info.setText('无观测')
            for pane in self.cameras.values():
                pane.image.clear(); pane.image.setText('无观测')
            return
        try:
            event = self.observations[index]
            arrays = load_observation(self.selected_path, event)
            for name, pane in self.cameras.items():
                pixels = np.ascontiguousarray(arrays['image_' + name])
                height, width, _ = pixels.shape
                image = QtGui.QImage(pixels.data, width, height, pixels.strides[0], QtGui.QImage.Format_RGB888).copy()
                pixmap = QtGui.QPixmap.fromImage(image)
                pane.image.setPixmap(pixmap.scaled(pane.image.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
                pane.health.setText('结束观测' if event['kind'] == 'final_observation' else f'推理请求 {event["request_id"]}')
            elapsed = (event['time_ns'] - self.meta['started_ns']) / 1e9
            self.frame_info.setText(f'{index+1} / {len(self.observations)} · {elapsed:.1f}s')
        except Exception as exc:
            self.timer.stop(); self.play.setText('播放观测')
            self.feedback.setText('观测回放失败：' + str(exc))

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop(); self.play.setText('播放观测')
        elif self.observations:
            if self.slider.value() == self.slider.maximum():
                self.slider.setValue(0)
            self.play.setText('暂停回放'); self.schedule()

    def schedule(self):
        index = self.slider.value()
        if index >= len(self.observations) - 1:
            self.timer.stop(); self.play.setText('播放观测')
            return
        delay = (self.observations[index + 1]['time_ns'] - self.observations[index]['time_ns']) / 1e6
        self.timer.start(max(30, min(3000, int(delay))))

    def advance(self):
        self.slider.setValue(min(self.slider.maximum(), self.slider.value() + 1))
        self.schedule()

    def save_label(self):
        if not self.meta:
            return
        try:
            annotation = annotate(self.selected_path, self.quality.currentData(), self.notes.text(),
                                  expected_revision=self.meta['annotation']['revision'])
            self.feedback.setText('标签已保存：' + QUALITIES[annotation['quality']])
            self.refresh_list(self.selected_path)
        except Exception as exc:
            W.QMessageBox.warning(self, 'Rollout 标签', str(exc))

    def export(self):
        path, _ = W.QFileDialog.getSaveFileName(self, '导出强化学习数据清单', self.root + '/dataset_manifest.jsonl', 'JSONL (*.jsonl)')
        if path:
            try:
                count = export_manifest(self.root, path)
                self.feedback.setText(f'已导出 {count} 条已标注的完整实机 Rollout（包含三类质量）：{path}')
            except Exception as exc:
                W.QMessageBox.warning(self, '导出清单', str(exc))
