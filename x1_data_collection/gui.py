"""Desktop collection, live preview and collection statistics."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import threading
import time

from PyQt5 import QtCore, QtGui, QtWidgets as W

from .collector import Collector
from .can_setup import enable_can
from .core import atomic_json, load_config, DEFAULT_TASK_EN, TASK_INSTRUCTIONS_EN, english_task
from .follow import FollowController
from .home import CollectionHome, HOME_HEIGHT_M
from .statistics import collection_statistics
from .tasks import recording_root
from piper_x1_teleop.teleop.arm_pairing import (ARM_PAIRINGS, leader_side_for, pairing_label,
    MOTION_DIRECTIONS, motion_direction_label)

TITLE = 'Bimanual-π 双臂数据采集台'


class Bridge(QtCore.QObject):
    done = QtCore.pyqtSignal(str, object)
    failed = QtCore.pyqtSignal(str, str)


class CameraPane(W.QFrame):
    def __init__(self, title):
        super().__init__()
        layout = W.QVBoxLayout(self)
        self.title = W.QLabel(title)
        self.title.setObjectName('cameraTitle')
        self.image = W.QLabel('等待连接相机')
        self.image.setAlignment(QtCore.Qt.AlignCenter)
        self.image.setMinimumSize(240, 135)
        self.image.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.setMaximumHeight(300)
        self.image.setStyleSheet('background:#0b1220;color:#8296af;border-radius:8px')
        self.health = W.QLabel('未连接')
        self.pixmap = None
        layout.addWidget(self.title)
        layout.addWidget(self.image, 1)
        layout.addWidget(self.health)

    def show_data(self, data):
        pixmap = QtGui.QPixmap()
        if not pixmap.loadFromData(data):
            raise ValueError('图像解码失败')
        self.pixmap = pixmap
        self.rescale()

    def rescale(self):
        if self.pixmap is not None:
            self.image.setPixmap(self.pixmap.scaled(self.image.size(), QtCore.Qt.KeepAspectRatio,
                                                    QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.rescale()


class SettingsDialog(W.QDialog):
    def __init__(self, config, parent):
        super().__init__(parent)
        self.setWindowTitle('采集设置')
        self.setMinimumWidth(720)
        self.edits = {}
        layout = W.QFormLayout(self)
        for key, title in (('ssh_host','机器人 SSH 主机'), ('container','SDK 容器'), ('output_root','数据目录'),
                           ('teleop_config','示教配置文件')):
            edit = W.QLineEdit(str(config.get(key,'../piper_x1_teleop/config.dual-live.json')))
            self.edits[key] = edit
            layout.addRow(title, edit)
        self.fps = W.QSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setValue(config['fps'])
        layout.addRow('采样频率（Hz）', self.fps)
        self.encoding = W.QComboBox()
        self.encoding.addItem('JPEG 95 · 有损，保留原分辨率', 'jpeg')
        self.encoding.addItem('PNG · 无损，保存体积较大', 'png')
        self.encoding.setCurrentIndex(self.encoding.findData(config['raw_image_format']))
        layout.addRow('头部图像编码', self.encoding)
        layout.addRow('录制存储',W.QLabel('MCAP＋Zstd · 无损分块压缩、消息索引、CRC 与字节回读校验'
            if config.get('storage_format')=='mcap_zstd' else 'JSON＋图像文件 · 采集结束后可单独压缩为 MCAP＋Zstd'))
        for key, spec in config['cameras'].items():
            line = W.QWidget()
            row = W.QHBoxLayout(line)
            row.setContentsMargins(0,0,0,0)
            topic = W.QLineEdit(spec['topic'])
            typ = W.QComboBox()
            typ.addItems(['raw', 'compressed'])
            typ.setCurrentText(spec['type'])
            row.addWidget(topic,1)
            row.addWidget(typ)
            self.edits[key] = (topic, typ)
            layout.addRow(spec['title'], line)
        layout.addRow(W.QLabel('左右腕预览如相反，可交换上面两路话题。CAN 接口和序列号保存在 config.json。'))
        layout.addRow(W.QLabel('压缩相机话题保留原始字节；PNG 设置只作用于 raw 话题，不恢复已有 JPEG 的细节。'))
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.Save | W.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def result_config(self, original):
        cfg = deepcopy(original)
        for key in ('ssh_host','container','output_root','teleop_config'):
            cfg[key] = self.edits[key].text().strip()
            if not cfg[key]:
                raise ValueError(key + ' 不能为空')
        cfg['fps'] = self.fps.value()
        cfg['raw_image_format'] = self.encoding.currentData()
        cfg['jpeg_quality'] = 95
        for key in cfg['cameras']:
            cfg['cameras'][key]['topic'] = self.edits[key][0].text().strip()
            cfg['cameras'][key]['type'] = self.edits[key][1].currentText()
        if len({s['topic'] for s in cfg['cameras'].values()}) != 3:
            raise ValueError('三路相机话题不能重复')
        if any(not s['topic'].startswith('/') for s in cfg['cameras'].values()):
            raise ValueError('相机话题必须以 / 开头')
        return cfg


class Window(W.QMainWindow):
    def __init__(self, config_path):
        super().__init__()
        self.config_path = Path(config_path)
        self.config = load_config(config_path)
        self.collector = Collector(self.config,config_path=self.config_path)
        self.follow = FollowController(self.config,self.config_path,on_action=self.follow_action)
        self.bridge = Bridge()
        self.bridge.done.connect(self.worker_done)
        self.bridge.failed.connect(self.worker_failed)
        self.busy = False
        self.exiting = False
        self.resources_closed = False
        self.last_preview = {}
        self.last_list = 0
        self.home = None
        self.setWindowTitle(TITLE)
        self.resize(1440, 950)
        self.setMinimumSize(1080, 780)
        base = W.QWidget()
        self.setCentralWidget(base)
        layout = W.QVBoxLayout(base)
        layout.setContentsMargins(20,16,20,16)
        heading = W.QHBoxLayout()
        title = W.QLabel(TITLE)
        title.setObjectName('heading')
        heading.addWidget(title)
        heading.addStretch()
        self.editor_btn = W.QPushButton('打开剪辑台')
        self.editor_btn.setObjectName('openTrajectoryEditor')
        self.editor_btn.setToolTip('打开 X1 轨迹剪辑台，剪辑已保存的三相机、动作和状态数据')
        self.editor_btn.clicked.connect(self.open_editor)
        heading.addWidget(self.editor_btn)
        self.inference_btn = W.QPushButton('打开推理台')
        self.inference_btn.setObjectName('openInferenceGUI')
        self.inference_btn.clicked.connect(self.open_inference)
        heading.addWidget(self.inference_btn)
        self.connection = W.QLabel('● 未连接')
        heading.addWidget(self.connection)
        layout.addLayout(heading)
        subtitle = W.QLabel('Quanta X1  ·  三视角图像  ·  动作 / 状态独立记录  ·  pi0.5 示教数据')
        if self.config.get('storage_format')=='mcap_zstd':
            subtitle.setText(subtitle.text()+'  ·  MCAP＋Zstd 无损存储')
        else:
            subtitle.setText(subtitle.text()+'  ·  图像＋JSON 保存，采集后离线压缩')
        subtitle.setObjectName('subtitle')
        layout.addWidget(subtitle)
        controls = W.QHBoxLayout()
        self.can_enable_btn = W.QPushButton('启用 CAN')
        self.can_enable_btn.setObjectName('enableCAN')
        self.can_enable_btn.setToolTip('以 1 Mbps 启用两路 Piper CAN。可保持三相机预览，请先结束录制并断开示教。')
        self.can_enable_btn.clicked.connect(self.enable_can_interfaces)
        self.connect_btn = W.QPushButton('连接并打开三相机')
        self.disconnect_btn = W.QPushButton('断开采集连接')
        self.settings_btn = W.QPushButton('采集设置')
        self.folder_btn = W.QPushButton('打开数据目录')
        self.connect_btn.clicked.connect(self.connect_sources)
        self.disconnect_btn.clicked.connect(lambda: self.worker('disconnect', self.collector.disconnect))
        self.settings_btn.clicked.connect(self.settings)
        self.folder_btn.clicked.connect(self.open_root)
        for button in (self.can_enable_btn,self.connect_btn,self.disconnect_btn,self.settings_btn,self.folder_btn):
            controls.addWidget(button)
        self.pause_all_btn = W.QPushButton('暂停双臂／取消等待')
        self.pause_all_btn.clicked.connect(lambda:self.pause_follow())
        controls.addWidget(self.pause_all_btn)
        controls.addStretch()
        layout.addLayout(controls)
        camera_row = W.QHBoxLayout()
        self.cameras = {}
        for key in ('left_wrist','head','right_wrist'):
            spec = self.config['cameras'][key]
            pane = CameraPane('中间 · '+spec['title'] if key == 'head' else spec['title'])
            self.cameras[key] = pane
            camera_row.addWidget(pane, 1)
        layout.addLayout(camera_row, 3)
        arms = W.QHBoxLayout()
        self.arm_labels = {}
        self.arm_boxes = {}
        self.arm_follow_labels = {}
        for side, name in (('left','左臂'),('right','右臂')):
            box = W.QGroupBox(name + ' · 关节 rad / 夹爪 %')
            self.arm_boxes[side] = box
            col = W.QVBoxLayout(box)
            label = W.QLabel('等待 X1 状态和 Piper 输入')
            label.setToolTip('夹爪百分比由机器人关节位置反馈换算，不是独立的指尖间距测量。'
                             '标零失败或机械传动异常时，反馈接近零也不代表实际已闭合。')
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            label.setFont(QtGui.QFont('DejaVu Sans Mono',9))
            self.arm_labels[side] = label
            col.addWidget(label)
            control_label = W.QLabel('示教未启动')
            control_label.setWordWrap(True)
            self.arm_follow_labels[side] = control_label
            col.addWidget(control_label)
            arms.addWidget(box, 1)
        layout.addLayout(arms)
        splitter = W.QSplitter(QtCore.Qt.Horizontal)
        left = W.QWidget()
        left_layout = W.QVBoxLayout(left)
        left_layout.setContentsMargins(0,0,10,0)
        form = W.QFormLayout()
        self.task = W.QComboBox()
        self.task.addItems(TASK_INSTRUCTIONS_EN)
        default_task = self.config.get('default_task')
        self.task.setCurrentText(default_task if default_task in TASK_INSTRUCTIONS_EN else DEFAULT_TASK_EN)
        self.task.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.task.setMinimumContentsLength(32)
        self.sides = W.QComboBox()
        self.sides.addItem('双臂 · 14 维', ('left','right'))
        self.sides.addItem('仅左臂 · 7 维', ('left',))
        self.sides.addItem('仅右臂 · 7 维', ('right',))
        form.addRow('采集手臂', self.sides)
        self.follow_pairing = W.QComboBox()
        for label, value in ARM_PAIRINGS.items():
            self.follow_pairing.addItem(label,value)
        self.follow_pairing.setCurrentIndex(self.follow_pairing.findData(self.config['arm_pairing']))
        self.follow_pairing.currentIndexChanged.connect(self.change_pairing)
        form.addRow('主从对应', self.follow_pairing)
        self.follow_direction=W.QComboBox()
        for label,value in MOTION_DIRECTIONS.items():self.follow_direction.addItem(label,value)
        self.follow_direction.setCurrentIndex(self.follow_direction.findData(self.config['motion_direction']))
        self.follow_direction.currentIndexChanged.connect(self.change_direction)
        form.addRow('运动方向',self.follow_direction)
        self.sync_control_btn = W.QPushButton('同步控制台配置（主从对应 / 运动方向）')
        self.sync_control_btn.clicked.connect(self.sync_control_settings)
        form.addRow('',self.sync_control_btn)
        hint = W.QLabel('必须完全断开采集连接和示教后才能切换或同步。\n主从对应决定控制哪只臂；方向补偿处理左右反向，夹爪开合不反转。')
        hint.setWordWrap(True)
        form.addRow('',hint)
        self._update_pairing_labels()
        left_layout.addLayout(form)
        follow_row = W.QHBoxLayout()
        self.follow_mode = W.QComboBox()
        self.follow_mode.addItem('Ruckig（在线平滑）','ruckig')
        self.follow_mode.addItem('原模式（直接跟随）','legacy')
        self.follow_start_btn = W.QPushButton('开始示教跟随')
        self.follow_pause_btn = W.QPushButton('暂停示教跟随')
        self.follow_close_btn = W.QPushButton('断开示教')
        self.follow_start_btn.clicked.connect(lambda:self.start_follow())
        self.follow_pause_btn.clicked.connect(lambda:self.pause_follow())
        self.follow_close_btn.clicked.connect(self.close_follow)
        for widget in (self.follow_mode,self.follow_start_btn,self.follow_pause_btn,self.follow_close_btn):
            follow_row.addWidget(widget)
        left_layout.addLayout(follow_row)
        self.follow_status = W.QLabel('未启动示教；连接相机不会启动跟随')
        self.follow_status.setWordWrap(True)
        left_layout.addWidget(self.follow_status)
        self.home_backend = W.QComboBox()
        self.home_backend.addItem('采集姿态归零 · 夹爪全开 / 高度 0.304 m（SDK）','sdk')
        self.home_backend.addItem('厂家 ROS 归位 · 夹爪按厂家配置闭合（待真机验收）','native_ros')
        self.home_backend.currentIndexChanged.connect(self.update_home_hint)
        left_layout.addWidget(self.home_backend)
        home_row = W.QHBoxLayout()
        self.home_btn = W.QPushButton('双臂归零')
        self.home_stop_btn = W.QPushButton('中断归零')
        self.recover_sdk_btn = W.QPushButton('恢复SDK（必要时重启）')
        self.recover_sdk_btn.setToolTip('先断开示教并结束异常SDK任务；仅在SDK仍报错时重启SDK服务。完成后保持停止。')
        self.recover_sdk_btn.clicked.connect(self.recover_sdk)
        self.home_btn.clicked.connect(self.factory_home)
        self.home_stop_btn.clicked.connect(self.stop_home)
        home_row.addWidget(self.home_btn);home_row.addWidget(self.home_stop_btn);home_row.addWidget(self.recover_sdk_btn)
        left_layout.addLayout(home_row)
        self.home_status = W.QLabel(f'归位：夹爪全开 · 升降至 {HOME_HEIGHT_M:.3f} m · 双臂零位；完成后保持停止。')
        self.home_status.setWordWrap(True)
        left_layout.addWidget(self.home_status)
        self.home_log = W.QPlainTextEdit()
        self.home_log.setReadOnly(True)
        self.home_log.setMaximumHeight(100)
        self.home_log.setVisible(False)
        left_layout.addWidget(self.home_log)
        self.readiness = W.QLabel('等待连接')
        self.readiness.setWordWrap(True)
        self.record_status = W.QLabel('准备录制')
        self.record_status.setObjectName('recordStatus')
        recording = W.QHBoxLayout()
        self.start_btn = W.QPushButton('开始采集  W')
        self.start_btn.setObjectName('primary')
        self.keep_btn = W.QPushButton('停止并保存为成功  A')
        self.suboptimal_btn = W.QPushButton('停止并保存次优  S')
        self.suboptimal_btn.setToolTip('停止并保存，质量标记为次优；检查通过后计入次优，检查不通过则计入不可用')
        self.reject_btn = W.QPushButton('停止并标记不可用  D')
        self.start_btn.clicked.connect(self.start_episode)
        self.keep_btn.clicked.connect(lambda: self.stop_episode('keep'))
        self.suboptimal_btn.clicked.connect(lambda: self.stop_episode('suboptimal'))
        self.reject_btn.clicked.connect(lambda: self.stop_episode('unusable'))
        for button in (self.start_btn,self.keep_btn,self.suboptimal_btn,self.reject_btn):
            recording.addWidget(button)
        self.idle_hint = W.QLabel('主臂停更时继续采集，保持上次有效动作并记录数据年龄。\n停止录制后示教继续；手动暂停示教会中止当前片段。')
        self.idle_hint.setToolTip(self.idle_hint.text())
        self.idle_hint.setText('主臂停更仍持续采集；手动暂停示教会中止当前片段。')
        self.idle_hint.setWordWrap(True)
        self.message = W.QLabel()
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        left_layout.addStretch()
        right = W.QWidget()
        right_layout = W.QVBoxLayout(right)
        right_layout.setContentsMargins(10,0,0,0)
        self.record_panel = W.QFrame()
        self.record_panel.setObjectName('recordPanel')
        record_layout = W.QVBoxLayout(self.record_panel)
        record_layout.setSizeConstraint(W.QLayout.SetMinimumSize)
        self.record_panel.setSizePolicy(W.QSizePolicy.Preferred,W.QSizePolicy.Fixed)
        record_layout.setContentsMargins(10,6,10,8)
        record_layout.setSpacing(4)
        record_layout.addWidget(self.record_status)
        record_form = W.QFormLayout()
        record_form.addRow('任务指令（英文）',self.task)
        record_layout.addLayout(record_form)
        record_layout.addWidget(self.readiness)
        record_layout.addLayout(recording)
        record_layout.addWidget(self.idle_hint)
        record_layout.addWidget(self.message)
        self.last_stop_label=W.QLabel()
        self.last_stop_label.setWordWrap(True)
        self.last_stop_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        record_layout.addWidget(self.last_stop_label)
        right_layout.addWidget(self.record_panel)
        self.statistics_panel = W.QGroupBox('采集统计')
        statistics_layout = W.QGridLayout(self.statistics_panel)
        self.statistics_labels = {}
        for index,(key,title) in enumerate((('total','累计录制'),('success','成功'),('suboptimal','次优'),
                                             ('unusable','不可用'),('both','双臂'),('single','单臂'))):
            label = W.QLabel(f'{title}\n0 条')
            label.setObjectName('collectionStatistic')
            label.setAlignment(QtCore.Qt.AlignCenter)
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            statistics_layout.addWidget(label,index//3,index%3)
            self.statistics_labels[key] = (title,label)
        right_layout.addWidget(self.statistics_panel)
        right_layout.addStretch()
        left_scroll = W.QScrollArea()
        self.control_scroll = left_scroll
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(W.QFrame.NoFrame)
        left_scroll.setWidget(left)
        splitter.addWidget(left_scroll)
        splitter.addWidget(right)
        splitter.setSizes([760,640])
        layout.addWidget(splitter,2)
        self.setStyleSheet('''
            QMainWindow,QWidget {background:#f3f6fa;color:#19304a;font-size:13px;}
            QLabel#heading {font-size:25px;font-weight:700;}
            QLabel#subtitle {color:#61758c;margin-bottom:8px;}
            QLabel#cameraTitle {font-size:15px;font-weight:600;}
            QLabel#recordStatus {font-size:19px;font-weight:600;padding:4px 0;}
            QLabel#collectionStatistic {background:white;border:1px solid #d2dce8;border-radius:6px;padding:10px;font-size:16px;}
            QFrame#recordPanel {border:1px solid #d2dce8;border-radius:7px;}
            QPushButton {background:white;border:1px solid #cbd6e3;border-radius:6px;padding:9px 12px;}
            QPushButton:hover {background:#e4edf8;}
            QPushButton:disabled {color:#9aa9b9;background:#edf1f5;}
            QPushButton#primary {background:#176b59;color:white;border:0;}
            QPushButton#primary:disabled {background:#a9beb7;}
            QLineEdit,QComboBox,QListWidget {background:white;border:1px solid #cbd6e3;border-radius:5px;padding:5px;}
            QGroupBox {border:1px solid #d2dce8;border-radius:7px;margin-top:14px;padding:12px 8px 5px;}
            QGroupBox::title {subcontrol-origin:margin;left:12px;padding:0 5px;}
        ''')
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(150)
        self.task.currentTextChanged.connect(self.refresh_statistics)
        self.refresh_statistics()
        self.refresh()

    def worker(self, name, function):
        if self.busy:
            return
        self.busy = True
        self.message.setText({'connect':'正在连接相机、状态和 Piper，测量跨机时钟…',
                              'enable_can':'正在检查并启用 CAN，请完成系统管理员认证…',
                              'disconnect':'正在断开…','stop':'正在写盘并验证片段…'}.get(name,'正在处理…'))
        self.refresh()
        def run():
            try:
                self.bridge.done.emit(name, function())
            except Exception as exc:
                self.bridge.failed.emit(name, str(exc))
        threading.Thread(target=run, daemon=True).start()

    def worker_done(self, name, result):
        self.busy = False
        if name == 'close':
            self.resources_closed = True
        if name == 'enable_can':
            self.collector.message = str(result)
        if name in ('sync_control','control_options'):
            self._sync_control_selectors()
        if name == 'home':
            self.collector.message = str(result)
            self.home.message = str(result)
        self.message.setText(self.collector.message)
        self.refresh_statistics()
        if self.exiting:
            self.close()

    def worker_failed(self, name, error):
        self.busy = False
        self.collector.message = error
        self.message.setText(error)
        if name in ('sync_control','control_options'):self._sync_control_selectors()
        if name == 'home' and self.home is not None:self.home.message = error
        if self.exiting:
            self.exiting = False
        W.QMessageBox.warning(self, TITLE, error)

    def connect_sources(self):
        self.worker('connect', self.collector.connect)

    def can_enable_available(self, follow):
        c = self.collector
        return (not self.busy and not self.exiting and c.writer is None and not c.starting
                and not c.saving and not follow['running'] and not follow['closing'])

    def enable_can_interfaces(self):
        if not self.can_enable_available(self.follow.snapshot()):
            return
        arms = deepcopy(self.config['arms'])
        def enable():
            result = enable_can(arms)
            if self.collector.connected:
                errors = self.collector.start_piper_readers()
                if errors:
                    raise RuntimeError(result + '。Piper 读取失败：' + '；'.join(errors))
            return result
        self.worker('enable_can', enable)

    def settings(self):
        if self.collector.connected or self.busy or self.follow.snapshot()['running']:
            return
        dialog = SettingsDialog(self.config,self)
        if dialog.exec_() == W.QDialog.Accepted:
            try:
                cfg = dialog.result_config(self.config)
                atomic_json(self.config_path, cfg)
                self.collector.close()
                self.config = load_config(self.config_path)
                self.collector = Collector(self.config,config_path=self.config_path)
                self.follow = FollowController(self.config,self.config_path,on_action=self.follow_action)
                self.follow_pairing.blockSignals(True)
                self.follow_pairing.setCurrentIndex(self.follow_pairing.findData(self.config['arm_pairing']))
                self.follow_pairing.blockSignals(False)
                self.follow_direction.blockSignals(True)
                self.follow_direction.setCurrentIndex(self.follow_direction.findData(self.config['motion_direction']))
                self.follow_direction.blockSignals(False)
                self._update_pairing_labels()
                self.last_preview.clear()
                self.refresh_statistics()
            except Exception as exc:
                W.QMessageBox.warning(self,TITLE,str(exc))

    def _update_pairing_labels(self):
        mode = self.config['arm_pairing']
        for side, box in self.arm_boxes.items():
            leader = leader_side_for(side,mode)
            box.setTitle(f'机器人{"左" if side=="left" else "右"}臂 ← Piper '
                         f'{"左" if leader=="left" else "右"}主臂 · rad / %')

    def _sync_control_selectors(self):
        for control,key in ((self.follow_pairing,'arm_pairing'),(self.follow_direction,'motion_direction')):
            control.blockSignals(True)
            control.setCurrentIndex(control.findData(self.config[key]))
            control.blockSignals(False)
        self._update_pairing_labels()

    def sync_control_settings(self):
        c = self.collector
        if self.busy or self.exiting or c.connected or c.remote is not None or c.writer is not None or c.saving or self.follow.snapshot()['running']:
            return
        def sync():
            path,_ = self.follow.options()
            data = json.loads(path.read_text())
            pairing = data.get('arm_pairing','same_side')
            direction = data.get('motion_direction','native')
            if pairing not in ARM_PAIRINGS.values() or direction not in MOTION_DIRECTIONS.values():
                raise ValueError('控制台对应关系或运动方向配置无效')
            with c.lock:
                atomic_json(self.config_path,dict(self.config,arm_pairing=pairing,motion_direction=direction))
                c.set_arm_pairing(pairing)
                c.set_motion_direction(direction)
            c.message = '已同步 '+pairing_label(pairing)+' / '+motion_direction_label(direction)+'；仅预览，手动开始才跟随'
        self.worker('sync_control',sync)

    def _change_control_options(self, pairing, direction):
        c = self.collector
        if (self.busy or self.exiting or c.connected or c.remote is not None or c.writer is not None
                or c.saving or self.follow.snapshot()['running']):
            raise RuntimeError('必须完全断开采集连接和示教后才能切换')
        with c.lock:
            atomic_json(self.config_path,dict(self.config,arm_pairing=pairing,motion_direction=direction))
            c.set_arm_pairing(pairing)
            c.set_motion_direction(direction)
        c.message = '已切换 '+pairing_label(pairing)+' / '+motion_direction_label(direction)+'；未发送模式或运动指令'
        self._sync_control_selectors()

    def change_pairing(self):
        mode = self.follow_pairing.currentData()
        if mode == self.config['arm_pairing']:
            return
        try:
            self._change_control_options(mode,self.config['motion_direction'])
        except Exception as exc:
            self.follow_pairing.blockSignals(True)
            self.follow_pairing.setCurrentIndex(self.follow_pairing.findData(self.config['arm_pairing']))
            self.follow_pairing.blockSignals(False)
            self.collector.message = str(exc)

    def change_direction(self):
        mode=self.follow_direction.currentData()
        if mode==self.config['motion_direction']:return
        try:
            self._change_control_options(self.config['arm_pairing'],mode)
        except Exception as exc:
            self.follow_direction.blockSignals(True)
            self.follow_direction.setCurrentIndex(self.follow_direction.findData(self.config['motion_direction']))
            self.follow_direction.blockSignals(False)
            self.collector.message=str(exc)

    def start_episode(self):
        try:
            task = english_task(self.task.currentText())
        except ValueError as exc:
            self.collector.message = str(exc)
            self.task.setFocus()
            return
        sides = self.sides.currentData()
        mode = self.follow_mode.currentData()
        follow = self.follow.snapshot()
        def record():
            self.collector.start_episode(task,sides)
            with self.collector.lock:
                if self.collector.writer:
                    self.collector.writer.meta['demonstration'] = dict(
                        managed_by_collection=follow['running'],trajectory_mode=mode if follow['running'] else None,
                        arm_pairing=self.config['arm_pairing'],
                        motion_direction=self.config['motion_direction'],
                        config=self.config.get('teleop_config'),sides=list(sides))
        self.worker('start',record)

    def stop_episode(self, disposition):
        self.worker('stop',lambda: self.collector.stop_episode(disposition))

    def start_follow(self, sides=None):
        if self.busy or self.exiting or self.collector.writer is not None or self.collector.saving:return
        try:
            self.follow.start(self.sides.currentData() if sides is None else sides,self.follow_mode.currentData())
            self.collector.set_sdk_actions(True)
        except Exception as exc:
            self.collector.message = str(exc)
            W.QMessageBox.warning(self,TITLE,str(exc))

    def follow_action(self, meta):
        self.collector.ingest(meta,b'')

    def pause_follow(self, sides=None):
        try:
            if sides is None:self.follow.pause()
            else:self.follow.pause(sides)
            with self.collector.lock:
                writer = self.collector.writer
                affected = writer is not None and (sides is None or bool(set(sides) & set(writer.meta['sides'])))
            if affected:self.abort_recording('示教跟随已暂停，片段中止')
        except Exception as exc:
            self.collector.message = str(exc)

    def abort_recording(self,reason):
        with self.collector.lock:
            if self.collector.writer:
                self.collector.failure = reason

    def close_follow(self):
        # Pause is sent immediately, even while recording/export workers run.
        self.pause_follow()
        if not self.busy:
            self.worker('follow_close',self.follow.close)

    def close_resources(self):
        self.follow.pause()
        self.abort_recording('窗口关闭，示教已请求暂停')
        self.follow.close()
        self.collector.close()

    def update_home_hint(self):
        if self.home is not None and self.home.busy:return
        text = ('厂家 ROS 归位：双臂零位，夹爪按厂家配置闭合；不保证升降为 0.304 m。待真机验收。'
                if self.home_backend.currentData()=='native_ros' else
                f'归位：夹爪全开 · 升降至 {HOME_HEIGHT_M:.3f} m · 双臂零位；完成后保持停止。')
        self.home_status.setText(text)

    def factory_home(self):
        if self.busy or self.exiting or self.collector.writer is not None or self.collector.saving:return
        native = self.home_backend.currentData()=='native_ros'
        detail = ('将完全断开本窗口示教，通过厂家 ROS 服务执行归位，不调用 SDK。\n'
                  '注意：厂家配置会闭合夹爪，升降／腰部行为由厂家流程决定，不保证高度为 0.304 m。\n'
                  '请先取下夹持物并确认整机运动空间。该路径尚未完成真机运动验收。\n' if native else
                  f'将完全断开本窗口示教，夹爪全开、升降至 {HOME_HEIGHT_M:.3f} m，再让双臂归零。\n')
        if W.QMessageBox.question(self,TITLE,detail+
                '请确认路径清空且其他控制程序已停止。完成后保持停止，不自动恢复示教。',
                W.QMessageBox.Ok | W.QMessageBox.Cancel,W.QMessageBox.Cancel) != W.QMessageBox.Ok:return
        self.home = CollectionHome(**({"backend":"native_ros"} if native else {}))
        self.home_log.clear();self.home_log.setVisible(True)
        self.worker('home',lambda:self.home.run(self.follow))

    def recover_sdk(self):
        if self.busy or self.exiting or self.collector.writer is not None or self.collector.saving:return
        if W.QMessageBox.question(self,TITLE,
                '将暂停并断开本窗口示教，检查保护与真实反馈，再结束异常 SDK 任务。\n'
                '只有 SDK 仍处于 ERROR 时，才重启一次 SDK 服务；健康时不会重启。\n'
                '请先停止其他控制程序。完成后保持停止，不自动归零或恢复示教。',
                W.QMessageBox.Ok | W.QMessageBox.Cancel,W.QMessageBox.Cancel) != W.QMessageBox.Ok:return
        self.home=CollectionHome(backend='recover_sdk')
        self.home_log.clear();self.home_log.setVisible(True)
        self.worker('home',lambda:self.home.run(self.follow))

    def stop_home(self):
        if self.home is not None and self.home.busy:self.home.stop()

    def refresh(self):
        c = self.collector
        recording = c.writer is not None or c.saving
        follow = self.follow.snapshot()
        if not follow['running'] and c.sdk_actions_active:
            c.set_sdk_actions(False)
        follow_arms = follow['status'].get('arms',{})
        if self.home is not None:
            home = self.home.snapshot()
            self.home_status.setText(home['message'])
            text = '\n'.join(home['lines'])
            if text != self.home_log.toPlainText():
                self.home_log.setPlainText(text)
                self.home_log.verticalScrollBar().setValue(self.home_log.verticalScrollBar().maximum())
        following = bool(follow['requested']) or any(s.get('state') in ('跟随','准备跟随','等待通信') or
            s.get('pending_follow') or s.get('resume_follow') for s in follow_arms.values())
        lines = []
        for side,name in (('left','左'),('right','右')):
            snap = follow_arms.get(side)
            if snap:
                text = name+'：'+snap['state']
                if snap.get('pending_follow'):
                    text += '（等待 Piper 输入）'
                elif snap.get('acquiring'):
                    text += '（平滑接合）'
                lines.append(text)
        reason = follow['error'] or follow['status'].get('wait_reason')
        self.follow_status.setText('  ·  '.join(lines)+(('\n'+reason) if reason else '') if lines else (reason or follow['message']))
        if follow['error'] and follow['running']:
            self.abort_recording('示教异常：'+follow['error'])
        self.follow_mode.setEnabled(not follow['running'] and not recording and not self.busy)
        self.follow_pairing.setEnabled(not c.connected and c.remote is None and not follow['running'] and not recording and not self.busy and not self.exiting)
        self.follow_direction.setEnabled(self.follow_pairing.isEnabled())
        self.sync_control_btn.setEnabled(self.follow_pairing.isEnabled())
        self.home_btn.setEnabled(not recording and not self.busy and not self.exiting)
        self.home_backend.setEnabled(self.home_btn.isEnabled())
        self.recover_sdk_btn.setEnabled(self.home_btn.isEnabled())
        self.home_stop_btn.setEnabled(self.home is not None and self.home.busy)
        self.home_stop_btn.setText('中断SDK恢复' if self.home is not None and self.home.busy and
                                  getattr(self.home,'backend','')=='recover_sdk' else '中断归零')
        for side in self.arm_follow_labels:
            snap = follow_arms.get(side,{})
            self.arm_follow_labels[side].setText('示教：'+snap.get('state','未启动')+
                (f' · 主臂 {snap.get("leader_hz",0):.1f} Hz · 反馈 {snap.get("feedback_hz",0):.1f} Hz'
                 f' · 下发 {snap.get("command_hz",0):.1f} Hz' if snap else ''))
        self.follow_start_btn.setEnabled(c.connected and not self.busy and not follow['closing'] and not following and
                                        not (follow['running'] and follow['error']))
        self.follow_pause_btn.setEnabled(follow['running'] and not follow['closing'])
        self.pause_all_btn.setEnabled(self.follow_pause_btn.isEnabled())
        self.follow_close_btn.setEnabled(follow['running'] and not follow['closing'] and not self.busy)
        self.connection.setText('● 正在保存' if c.saving else '● 录制中' if c.writer is not None else
                                ('● 已连接' if c.connected else '● 未连接'))
        self.connect_btn.setEnabled(not c.connected and not self.busy)
        self.can_enable_btn.setEnabled(self.can_enable_available(follow))
        self.disconnect_btn.setEnabled(c.connected and not recording and not self.busy)
        self.settings_btn.setEnabled(not c.connected and not self.busy and not follow['running'])
        self.sides.setEnabled(not recording and not self.busy and not following)
        self.task.setEnabled(not recording and not self.busy)
        self.keep_btn.setEnabled(c.writer is not None and not self.busy)
        self.suboptimal_btn.setEnabled(c.writer is not None and not self.busy)
        self.reject_btn.setEnabled(c.writer is not None and not self.busy)
        held_sources = {}
        try:
            frame = c.ready(self.sides.currentData())
            held_sources = frame.get('held_sources',{})
            ready, reason = True, '数据齐全'
        except Exception as exc:
            ready, reason = False, str(exc)
        with c.lock:
            writer = c.writer
            camera_wait = dict(c.camera_wait) if c.camera_wait is not None else None
            camera_skips = getattr(writer,'camera_skipped_frames',0) if writer is not None else 0
        if writer is not None:
            if camera_wait is not None:
                ready = False
                reason = (f'录制中，等待相机恢复（{camera_wait.get("duration_s",0):.1f}s），'
                          f'已跳过 {camera_skips} 次采样：{camera_wait["reason"]}')
            elif ready:
                reason = '正在录制：保持上次有效动作' if held_sources else '正在录制：图像与状态正常'
            else:
                reason = '录制中，数据检查：' + reason
        elif c.saving:
            reason = '正在保存，当前未录制'
        elif c.starting:
            ready = False
            reason = '正在准备录制：初始化写盘与缓存，尚未开始采样'
        elif ready:
            reason = ('未录制：保持上次有效动作，可点击“开始采集”' if held_sources else
                      '未录制：数据已就绪，可点击“开始采集”')
        else:
            reason = '未录制：' + reason
        self.start_btn.setEnabled(ready and not c.starting and not recording and not self.busy)
        self.readiness.setText(reason)
        self.readiness.setStyleSheet('color:#177257' if ready else 'color:#a56023')
        if writer is not None:
            elapsed = (time.time_ns()-writer.meta['started_ns'])/1e9
            waiting = ' · 等待相机' if camera_wait else ' · 保持目标' if held_sources else ''
            skipped = f' · 相机跳过 {camera_skips} 次' if camera_skips else ''
            self.record_status.setText(f'● 录制中{waiting}  {elapsed:.1f} s  ·  {writer.frame_count} 帧{skipped}')
        elif c.saving:
            self.record_status.setText('正在保存，当前未录制')
        elif c.starting:
            self.record_status.setText('正在准备录制')
        elif not self.busy:
            self.record_status.setText('录制已停止' if c.last_episode is not None else '准备录制')
        if not self.busy:
            self.message.setText(c.message)
        self.last_stop_label.setText('上一段停止原因：'+c.last_stop_reason if c.last_stop_reason else '')
        self.last_stop_label.setVisible(bool(c.last_stop_reason))
        health = c.store.health()
        for key, pane in self.cameras.items():
            name = 'camera/' + key
            item = health.get(name)
            if item:
                age = item['age_s']
                pane.health.setText(f'{"在线" if age < .5 and c.connected else "过期"} · {item["hz"]:.1f} Hz · 年龄 {age*1000:.0f} ms')
                stamp = item['sample']['aligned_timestamp_ns']
                if self.last_preview.get(key) != stamp:
                    with c.store.lock:
                        payload = c.store.history[name][-1][1]
                    if payload:
                        try:
                            pane.show_data(payload)
                            self.last_preview[key] = stamp
                        except ValueError as exc:
                            c.error(name, str(exc))
        for side, label in self.arm_labels.items():
            lines = []
            for prefix, title in (('arm_state','X1 状态'),('arm_command','X1 动作')):
                item = health.get(prefix+'/'+side)
                text = ' / '.join(f'{x:+.3f}' for x in item['sample']['position']) if item else '等待数据'
                lines.append(title + ': ' + text)
            gs = health.get('gripper_state/'+side)
            pg = health.get('piper_gripper/'+side)
            obs = (f'{gs["sample"]["position"][0]/self.config["x1_gripper_full_open"]*100:.1f}%'
                   f' ({gs["sample"]["position"][0]:+.3f} rad)'
                   + (' [过期]' if not c.connected or gs['age_s'] > self.config['max_age_s'] else '')) if gs else '—'
            act = f'{min(1.,max(0.,pg["sample"]["opening_m"]/self.config["gripper_full_open_m"]))*100:.1f}%' if pg else '—'
            if pg and pg['sample'].get('normalization_saturated'):
                raw_mm=pg['sample']['target_opening_um']/1000
                act+=f'（原始目标 {raw_mm:.1f} mm，已限幅）'
            lines.append('夹爪 X1 反馈: ' + obs + '    Piper 目标: ' + act)
            ages = []
            for prefix,title in (('arm_state','状态'),('arm_command','动作'),('piper_joints','Piper')):
                item = health.get(prefix+'/'+side)
                ages.append(title+': '+(f'{item["age_s"]*1000:.0f}ms' if item else '无数据'))
            lines.append('  '.join(ages))
            label.setText('\n'.join(lines))
        if time.monotonic()-self.last_list>3 and not self.busy:
            self.refresh_statistics()

    def refresh_statistics(self):
        self.last_list = time.monotonic()
        task = self.task.currentText()
        root = recording_root(self.config, task)
        counts = collection_statistics(root)
        self.collection_counts = counts
        self.statistics_panel.setTitle('采集统计')
        self.folder_btn.setToolTip(str(root))
        for key,(title,label) in self.statistics_labels.items():
            label.setText(f'{title}\n{counts[key]} 条')
        self.statistics_panel.setToolTip(
            '统计当前数据目录的全部已完成录制；录制中和保存未完成的片段暂不计入。\n'
            '成功与次优分开统计；数据质量检查不通过的片段计入不可用。\n'
            '优先采用剪辑台已保存的保留区间质量；混合质量按较低等级计数。\n'
            '双臂/单臂按任务提示词区分，优先采用剪辑台已保存的提示词。\n'
            f'无法识别单双臂的旧提示词：{counts["unknown"]} 条。\n'
            +str(root))

    def open_root(self):
        path = recording_root(self.config, self.task.currentText())
        path.mkdir(parents=True,exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

    def open_editor(self):
        try:
            from .trajectory_editor import launch_editor
            launch_editor(str(recording_root(self.config, self.task.currentText())))
            self.message.setText('已打开 X1 剪辑台，可剪辑已结束的片段')
        except Exception as exc:
            W.QMessageBox.warning(self,'剪辑台启动失败',str(exc))

    def open_inference(self):
        try:
            import subprocess
            launcher = Path(__file__).resolve().parents[1] / 'x1_inference/launch.sh'
            subprocess.Popen(['bash', str(launcher)], start_new_session=True)
            self.message.setText('已打开 X1 推理台，默认只读预览；实机推理前请先断开示教')
        except Exception as exc:
            W.QMessageBox.warning(self, '推理台启动失败', str(exc))

    def keyPressEvent(self, event):
        if event.isAutoRepeat() or event.modifiers() != QtCore.Qt.NoModifier:
            return super().keyPressEvent(event)
        if isinstance(self.focusWidget(),(W.QLineEdit,W.QTextEdit,W.QPlainTextEdit,W.QComboBox,W.QSpinBox)):
            return super().keyPressEvent(event)
        buttons = {QtCore.Qt.Key_W:self.start_btn,QtCore.Qt.Key_A:self.keep_btn,
                   QtCore.Qt.Key_S:self.suboptimal_btn,QtCore.Qt.Key_D:self.reject_btn}
        button = buttons.get(event.key())
        if button is not None and button.isEnabled():
            button.click()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.home is not None and self.home.busy:self.home.stop()
        if self.busy:
            event.ignore()
            self.exiting = True
            return
        if not self.resources_closed:
            event.ignore()
            self.exiting = True
            self.worker('close',self.close_resources)
            return
        event.accept()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',default=str(Path(__file__).with_name('config.json')))
    args = parser.parse_args()
    app = W.QApplication(sys.argv)
    app.setApplicationName(TITLE)
    window = Window(args.config)
    window.showMaximized()
    QtCore.QTimer.singleShot(0,lambda:window.control_scroll.ensureWidgetVisible(window.sides))
    QtCore.QTimer.singleShot(250,window.connect_sources)
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
