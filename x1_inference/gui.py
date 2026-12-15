"""Native inference workstation following the collection GUI's layout and controls."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import subprocess
import threading
import time
from PyQt5 import QtCore, QtGui, QtWidgets as W

from x1_data_collection.gui import CameraPane
from x1_data_collection.core import atomic_json
from x1_data_collection.tasks import SODA_WATER_TASKS
from .checkpoint import LEGACY_RUN, PROFILES, checkpoint_available, is_known_profile, model_profile
from .core import ROOT, NAMES, defaults, checkpoints, contract, joint_inset_safety, base_robot_config, ObservationSource
from .controller import Controller
from .server import ModelService, local_endpoint, listening, managed_service_units, stop_managed_service
from .startup import prepare
from .rollout import SETTINGS_PATH as SETTINGS
from .rollout_gui import RolloutDialog
from .height import LiftConfirmationRequired
from .initial_pose import profile_for_task, SPEED_RAD_S, ACCEL_RAD_S2, J3_RECOVERY_MAX_EXCESS_RAD

TITLE = 'Bimanual-π 推理控制台'
STYLE = '''
    QMainWindow,QWidget {background:#f3f6fa;color:#19304a;font-size:13px;}
    QLabel#heading {font-size:25px;font-weight:700;}
    QLabel#subtitle {color:#61758c;margin-bottom:6px;}
    QLabel#cameraTitle {font-size:15px;font-weight:600;}
    QLabel#runStatus {font-size:18px;font-weight:600;padding:8px;}
    QLabel#metric {background:white;border:1px solid #d2dce8;border-radius:6px;padding:7px;font-size:14px;}
    QTabWidget::pane {border:1px solid #d2dce8;border-radius:6px;}
    QTabBar::tab {background:#e4ecf5;padding:8px 16px;}
    QTabBar::tab:selected {background:white;color:#176b59;}
    QPushButton {background:white;border:1px solid #cbd6e3;border-radius:6px;padding:9px 12px;}
    QPushButton:hover {background:#e4edf8;}
    QPushButton:disabled {color:#9aa9b9;background:#edf1f5;}
    QPushButton#primary {background:#176b59;color:white;border:0;}
    QPushButton#stop {background:#b53c43;color:white;border:0;font-weight:600;}
    QPushButton#primary:disabled {background:#a9beb7;color:#f3f6fa;}
    QPushButton#stop:disabled {background:#d7b4b6;color:#f3f6fa;}
    QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QPlainTextEdit,QTableWidget {background:white;border:1px solid #cbd6e3;border-radius:5px;padding:5px;}
    QGroupBox {border:1px solid #d2dce8;border-radius:7px;margin-top:14px;padding:12px 8px 5px;}
    QGroupBox::title {subcontrol-origin:margin;left:12px;padding:0 5px;}
    QHeaderView::section {background:#e4ecf5;padding:5px;border:0;}
'''


class Bridge(QtCore.QObject):
    done = QtCore.pyqtSignal(str, object)
    failed = QtCore.pyqtSignal(str, str)
    progress = QtCore.pyqtSignal(str)


class OverlayCameraPane(CameraPane):
    """CameraPane subclass supporting BKFS target crosshair overlay and click-to-select cup."""

    clicked_uv = QtCore.pyqtSignal(float, float)

    def __init__(self, title):
        super().__init__(title)
        self._overlay = None
        self._scaled_size = None
        self.image.installEventFilter(self)

    def eventFilter(self, obj, event):
        if (obj is self.image and event.type() == QtCore.QEvent.MouseButtonPress
                and event.button() == QtCore.Qt.LeftButton and self._scaled_size is not None):
            sw, sh = self._scaled_size
            if sw > 8 and sh > 8:
                ox = (self.image.width() - sw) * 0.5
                oy = (self.image.height() - sh) * 0.5
                u = (event.pos().x() - ox) / float(sw)
                v = (event.pos().y() - oy) / float(sh)
                if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                    self.clicked_uv.emit(float(u), float(v))
        return super().eventFilter(obj, event)

    def set_target_overlay(self, u_norm, v_norm, label=''):
        next_val = (round(float(u_norm), 4), round(float(v_norm), 4), str(label)) if (
            u_norm is not None and v_norm is not None
        ) else None
        if next_val == self._overlay:
            return
        self._overlay = next_val
        self.rescale()

    def rescale(self):
        if self.pixmap is None:
            return
        scaled = self.pixmap.scaled(self.image.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self._scaled_size = (scaled.width(), scaled.height())
        if self._overlay is not None and scaled.width() > 8 and scaled.height() > 8:
            u_n, v_n, label = self._overlay
            canvas = QtGui.QPixmap(scaled)
            painter = QtGui.QPainter(canvas)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            cx = int(round(u_n * canvas.width()))
            cy = int(round(v_n * canvas.height()))
            # Outer dark halo + crisp emerald crosshair so it stays visible over clear plastic or bright backgrounds.
            for color, width in ((QtGui.QColor(0, 0, 0, 200), 4), (QtGui.QColor('#22c55e'), 2)):
                painter.setPen(QtGui.QPen(color, width))
                painter.drawLine(cx - 14, cy, cx + 14, cy)
                painter.drawLine(cx, cy - 14, cx, cy + 14)
                painter.drawEllipse(QtCore.QPoint(cx, cy), 8, 8)
            if label:
                font = painter.font()
                font.setPointSize(max(8, font.pointSize() - 1))
                font.setBold(True)
                painter.setFont(font)
                metrics = painter.fontMetrics()
                tw = metrics.horizontalAdvance(label) + 10
                th = metrics.height() + 4
                bx = min(max(4, cx + 12), max(4, canvas.width() - tw - 4))
                by = min(max(4, cy - th - 6), max(4, canvas.height() - th - 4))
                painter.fillRect(bx, by, tw, th, QtGui.QColor(15, 23, 42, 205))
                painter.setPen(QtGui.QColor('#4ade80'))
                painter.drawText(bx + 5, by + metrics.ascent() + 2, label)
            painter.end()
            scaled = canvas
        self.image.setPixmap(scaled)


class SettingsDialog(W.QDialog):
    def __init__(self, settings, parent):
        super().__init__(parent)
        self.setWindowTitle('推理设置')
        self.resize(840, 720)
        outer = W.QVBoxLayout(self)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        content = W.QWidget()
        layout = W.QFormLayout(content)
        scroll.setWidget(content)
        outer.addWidget(scroll,1)
        self.edits = {}
        for key, label in [('collection_config', '数采配置文件'), ('weights_root', '检查点目录'),
                           ('rollout_root', 'Rollout 数据目录'),
                           ('policy_python', 'OpenPI Python'), ('openpi_root', 'OpenPI 源码目录'),
                           ('device', '模型设备（cuda/cpu）')]:
            edit = W.QLineEdit(str(settings[key]))
            self.edits[key] = edit
            layout.addRow(label, edit)
        for key, label in [('inference_max_speed_rad_s', '推理速度上限 J1–J6 rad/s（双臂共用）'),
                           ('inference_max_accel_rad_s2', '推理加速度上限 J1–J6 rad/s²（双臂共用）'),
                           ('inference_max_jerk_rad_s3', '推理加加速度 J1–J6 rad/s³（最大 75）')]:
            edit = W.QLineEdit(', '.join(str(v) for v in settings.get(key, defaults()[key])))
            self.edits[key] = edit
            layout.addRow(label, edit)
        for key, label, low, high, step in [
            ('lift_reference_m', '采集参考升降高度 m', 0, .78, .001),
            ('lift_warning_tolerance_m', '升降偏差警告阈值 m', .001, .05, .001),
            ('fps', '动作序列频率 Hz', 10, 50, 1),
            ('command_fps', '关节发令频率 Hz', 0, 50, 1),
            ('execute_steps', '每次执行前 N 个动作', 1, 10, 1),
            ('response_timeout_s', '推理响应超时（秒）', 1, 30, 1),
            ('observation_ttl_s', '动作观测最长年龄（秒）', .2, 2, .1),
            ('arm_feedback_ttl_s', '机器人反馈最长年龄（秒）', .1, .75, .05),
            ('max_target_delta_rad', '策略目标相对实测限幅 rad', .01, .4, .01),
            ('max_raw_jump_rad', '原始策略目标跳变上限 rad', .01, .35, .01),
            ('max_step_rad', '实际下发关节步长上限 rad', .001, .08, .001),
            ('gripper_step_ratio', '夹爪下发步长上限（开度比例）', .001, .1875, .001),
            ('gripper_tolerance', '预测夹爪超限容差（开度比例）', 0, .1, .005),
            ('joint_limit_tolerance', '预测关节超限容差 rad', 0, .1, .005),
            ('joint_limit_inset', '预测关节限位内缩 rad', .001, .15, .001),
            ('max_consecutive_rejections', '最大连续拒绝次数（动作回执清零）', 1, 1000, 1)]:
            spin = W.QDoubleSpinBox()
            spin.setDecimals(0 if key in ('fps', 'command_fps', 'execute_steps', 'max_consecutive_rejections') else
                             4 if key == 'gripper_step_ratio' else
                             3 if key in ('lift_reference_m','lift_warning_tolerance_m','max_step_rad','gripper_tolerance','joint_limit_tolerance','joint_limit_inset') else 2)
            spin.setRange(low, high)
            spin.setSingleStep(step)
            if key == 'command_fps':
                spin.setSpecialValueText('跟随动作序列')
            spin.setValue(settings.get('command_fps', 0) if key == 'command_fps' else settings[key])
            self.edits[key] = spin
            layout.addRow(label, spin)
        trajectory=W.QComboBox()
        trajectory.addItem('Ruckig（与采集一致，推荐）','ruckig')
        trajectory.addItem('RateLimiter（对照）','rate_limiter')
        trajectory.setCurrentIndex(max(0,trajectory.findData(settings.get('inference_trajectory','ruckig'))))
        self.edits['inference_trajectory']=trajectory
        layout.addRow('推理轨迹',trajectory)
        for key, label in [('condition_chunks', '剔除跳变并平滑动作块'),
                           ('blend_chunks', '按观测时间融合相邻动作块'),
                           ('pipeline_sync', '无参考推理流水线及 RTC 自动恢复'),
                           ('track_velocity', 'Ruckig 跟踪目标速度和加速度'),
                           ('p0_field_revision', 'P0 软掩码 RTC 与阶段平滑续接（推荐）')]:
            checkbox = W.QCheckBox(label)
            checkbox.setChecked(settings.get(key, True))
            self.edits[key] = checkbox
            layout.addRow(checkbox)
        method = W.QComboBox()
        method.addItem('自动（inpaint）', 'auto')
        method.addItem('inpaint（无额外耗时，推荐）', 'inpaint')
        method.addItem('guided（引导，耗时约 ×2.6，需要更长动作窗）', 'guided')
        method.setCurrentIndex(max(0, method.findData(settings.get('rtc_method', 'inpaint'))))
        self.edits['rtc_method'] = method
        layout.addRow('RTC 方法', method)
        immediate = W.QCheckBox('H=50：上一请求返回后立即发起下一次推理')
        immediate.setChecked(settings.get('rtc_reinfer_immediate', False))
        self.edits['rtc_reinfer_immediate'] = immediate
        layout.addRow('RTC 重规划', immediate)
        for key, label, low, high, step in [('rtc_execute_steps', 'RTC 目标最小重规划间隔（步）', 1, 50, 1),
                                            ('rtc_blend_ms', 'RTC 混合窗口含冻结前缀（毫秒，0 为自动）', 0, 1500, 20),
                                            ('rtc_delay_margin', 'RTC 延迟余量（步）', 0, 3, 1),
                                            ('rtc_beta', 'RTC 引导强度 β（仅 guided）', .5, 50, .5),
                                            ('denoise_steps', '去噪步数（模型服务启动时生效，默认 10）', 3, 10, 1)]:
            spin = W.QDoubleSpinBox()
            spin.setDecimals(1 if key == 'rtc_beta' else 0)
            spin.setRange(low, high)
            spin.setSingleStep(step)
            spin.setValue(settings.get(key, defaults()[key]))
            self.edits[key] = spin
            layout.addRow(label, spin)
        preload = W.QCheckBox('打开窗口后自动在后台加载模型（仅占用 GPU，不连接机器人）')
        preload.setChecked(bool(settings.get('preload_model', True)))
        self.edits['preload_model'] = preload
        layout.addRow('模型预加载', preload)
        hint = W.QLabel('参考翻快递预设；当前模型每次输出 10 步。Piper 70% 速度无 X1 对应项。\n'
                        '推理专用限速不改变数采；速度/加速度上限 1.5 / 7.5，修改时须重新核算内缩。\n'
                        '本地加载需要已有可运行的 OpenPI 环境；也可以连接另一台机器上的服务。')
        hint.setWordWrap(True)
        layout.addRow(hint)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.Save | W.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def value(self, original):
        result = deepcopy(original)
        for key, edit in self.edits.items():
            if isinstance(edit, W.QCheckBox):
                result[key] = edit.isChecked()
            elif isinstance(edit, W.QComboBox):
                result[key] = edit.currentData()
            elif isinstance(edit, W.QLineEdit):
                if key in ('inference_max_speed_rad_s','inference_max_accel_rad_s2','inference_max_jerk_rad_s3'):
                    try:
                        result[key] = [float(v.strip()) for v in edit.text().split(',')]
                    except ValueError as exc:
                        raise ValueError('推理限速请填写六个逗号分隔的数字（J1–J6）') from exc
                else:
                    result[key] = edit.text().strip()
            else:
                result[key] = (int(edit.value()) if key in ('fps', 'command_fps', 'execute_steps', 'rtc_execute_steps', 'rtc_delay_margin',
                                                           'rtc_blend_ms', 'denoise_steps','max_consecutive_rejections') else edit.value())
        if not Path(result['collection_config']).is_file():
            raise ValueError('数采配置文件不存在')
        joint_inset_safety(base_robot_config(ObservationSource(result['collection_config'])),result)
        return result


class Window(W.QMainWindow):
    def __init__(self, settings=None, *, settings_path=None):
        super().__init__()
        self.settings_path = Path(settings_path) if settings_path is not None else SETTINGS
        self.settings = defaults()
        if settings is None and self.settings_path.exists():
            self.settings.update(json.loads(self.settings_path.read_text()))
            if Path(self.settings['weights_root']) == Path(defaults()['weights_root']) / LEGACY_RUN:
                self.settings['weights_root'] = defaults()['weights_root']
            legacy = str(ROOT / 'pi05_train_code/openpi')
            if self.settings.get('openpi_root') == legacy and (ROOT / 'third_party/openpi/src/openpi').is_dir():
                # Migrate legacy openpi_root path to canonical third_party/openpi.
                self.settings['openpi_root'] = defaults()['openpi_root']
        elif settings:
            self.settings.update(settings)
        self.controller = Controller(self.settings)
        self.bridge = Bridge()
        self.bridge.done.connect(self.worker_done)
        self.bridge.failed.connect(self.worker_failed)
        self.bridge.progress.connect(self.preparation_progress)
        self.busy = False
        self.exiting = False
        self.closed = False
        self.service = ModelService()
        self.preparation_cancel = threading.Event()
        self.preparing = False
        self.auto_connect = False
        self.auto_connect_deadline = None
        self.last_preview = {}
        self.last_logs = None
        self.bkfs_t_color_lift = None
        self.bkfs_detect_info = None
        self.setWindowTitle(TITLE)
        self.resize(1450, 980)
        self.setMinimumSize(1080, 780)
        base = W.QWidget()
        self.setCentralWidget(base)
        layout = W.QVBoxLayout(base)
        layout.setContentsMargins(20, 16, 20, 16)
        heading = W.QHBoxLayout()
        title = W.QLabel(TITLE)
        title.setObjectName('heading')
        heading.addWidget(title)
        heading.addStretch()
        self.settings_btn = W.QPushButton('推理设置')
        self.settings_btn.clicked.connect(self.edit_settings)
        heading.addWidget(self.settings_btn)
        self.editor_btn = W.QPushButton('打开剪辑台')
        self.editor_btn.setObjectName('openTrajectoryEditor')
        self.editor_btn.setToolTip('打开 X1 轨迹剪辑台，剪辑示教与 Rollout 的三相机、动作和状态数据')
        self.editor_btn.clicked.connect(self.open_editor)
        heading.addWidget(self.editor_btn)
        self.rollout_btn = W.QPushButton('Rollout 记录 / 管理')
        self.rollout_btn.clicked.connect(self.open_rollouts)
        heading.addWidget(self.rollout_btn)
        self.rollout_dialog = None
        logs = W.QPushButton('打开日志目录')
        logs.clicked.connect(lambda: self.open_folder(ROOT / 'x1_inference/logs'))
        heading.addWidget(logs)
        layout.addLayout(heading)
        connections = W.QHBoxLayout()
        self.connect_btn = W.QPushButton('连接三相机与 X1 状态')
        self.connect_btn.clicked.connect(lambda: self.worker('cameras', self.controller.source.connect))
        self.disconnect_btn = W.QPushButton('断开相机')
        self.disconnect_btn.clicked.connect(lambda: self.worker('disconnect', self.controller.source.close))
        self.connection = W.QLabel('● 相机未连接  /  策略未连接')
        connections.addWidget(self.connect_btn)
        connections.addWidget(self.disconnect_btn)
        connections.addWidget(self.connection, 1)
        layout.addLayout(connections)
        self.main_splitter = W.QSplitter(QtCore.Qt.Vertical)
        self.main_splitter.setChildrenCollapsible(False)
        camera_widget = W.QWidget()
        cameras = W.QHBoxLayout(camera_widget)
        cameras.setContentsMargins(0, 0, 0, 0)
        self.cameras = {}
        for key in ('left_wrist', 'head', 'right_wrist'):
            pane_cls = OverlayCameraPane if key == 'head' else CameraPane
            pane = pane_cls(self.controller.source.config['cameras'][key]['title'])
            pane.image.setMinimumSize(200, 90)
            if key == 'head':
                pane.clicked_uv.connect(self.on_head_camera_clicked)
                pane.image.setToolTip('深度目标定位后，可直接左键点击画面中的杯子以快速对齐 BKFS 目标绿十字')
            self.cameras[key] = pane
            cameras.addWidget(pane, 1)
        self.main_splitter.addWidget(camera_widget)
        splitter = W.QSplitter(QtCore.Qt.Horizontal)
        left = W.QWidget()
        controls = W.QVBoxLayout(left)
        controls.setContentsMargins(0, 0, 8, 0)
        model_box = W.QGroupBox('策略服务与检查点')
        model_layout = W.QVBoxLayout(model_box)
        self.service_mode = W.QComboBox()
        self.service_mode.addItem('本机加载所选权重', 'local')
        self.service_mode.addItem('连接外部模型（含 SSH 隧道）', 'external')
        self.service_mode.setCurrentIndex(max(0, self.service_mode.findData(self.settings['service_mode'])))
        self.service_mode.setToolTip('本机模式核对所选检查点和本窗口的进程；外部模式以服务返回的模型信息为准')
        model_layout.addWidget(self.service_mode)
        form = W.QGridLayout()
        model_layout.addLayout(form)
        self.endpoint = W.QLineEdit(self.settings['endpoint'])
        self.endpoint.setObjectName('policyEndpoint')
        self.policy_btn = W.QPushButton('连接策略服务')
        self.policy_btn.clicked.connect(self.connect_policy)
        form.addWidget(self.endpoint, 0, 0, 1, 2)
        form.addWidget(self.policy_btn, 0, 2)
        self.checkpoint = W.QComboBox()
        self.checkpoint.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.checkpoint.setMinimumContentsLength(18)
        self.checkpoint.setObjectName('checkpointSelector')
        self.refresh_btn = W.QPushButton('刷新')
        self.refresh_btn.clicked.connect(self.refresh_checkpoints)
        self.browse_btn = W.QPushButton('浏览…')
        self.browse_btn.clicked.connect(self.browse_checkpoint)
        form.addWidget(self.checkpoint, 1, 0, 1, 2)
        checkpoint_buttons = W.QHBoxLayout()
        checkpoint_buttons.addWidget(self.refresh_btn)
        checkpoint_buttons.addWidget(self.browse_btn)
        form.addLayout(checkpoint_buttons, 1, 2)
        self.serve_btn = W.QPushButton('加载所选权重并启动本地服务')
        self.serve_btn.clicked.connect(self.start_server)
        self.stop_server_btn = W.QPushButton('停止本地服务')
        self.stop_server_btn.clicked.connect(self.stop_server)
        form.addWidget(self.serve_btn, 2, 0, 1, 2)
        form.addWidget(self.stop_server_btn, 2, 2)
        self.model_info = W.QLabel('等待策略连接；本地服务启动后点击“连接策略服务”')
        self.model_info.setWordWrap(True)
        self.model_info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        form.addWidget(self.model_info, 3, 0, 1, 3)
        self.server_state = W.QLabel('本地服务未启动')
        self.server_state.setWordWrap(True)
        form.addWidget(self.server_state, 4, 0, 1, 3)
        self.control_tabs = W.QTabWidget()
        self.control_tabs.addTab(model_box, '模型 / 连接')
        controls.addWidget(self.control_tabs)
        task_box = W.QGroupBox('推理任务与执行')
        task = W.QVBoxLayout(task_box)
        self.prepare_btn = W.QPushButton('一键准备并预览')
        self.prepare_btn.setToolTip('连接三相机、加载/核对策略、等待反馈稳定，然后干推理；不会自动进入实机执行')
        self.prepare_btn.clicked.connect(self.prepare_preview)
        task.addWidget(self.prepare_btn)
        self.initial_pose_btn = W.QPushButton('移至训练初始姿态（双臂）')
        self.initial_pose_btn.setToolTip('根据所选任务移动到真实训练示教的代表性起始关节姿态，到位后自动缓慢关闭左右夹爪；升降保持原样，完成后保持停止')
        self.initial_pose_btn.clicked.connect(self.move_initial_pose)
        task.addWidget(self.initial_pose_btn)
        helpers=W.QHBoxLayout()
        self.lift_move_btn=W.QPushButton('升降至采集高度')
        self.lift_move_btn.clicked.connect(self.move_lift)
        self.scene_btn=W.QPushButton('对比示教 / 场景对齐')
        self.scene_btn.clicked.connect(self.compare_demonstration)
        helpers.addWidget(self.lift_move_btn);helpers.addWidget(self.scene_btn)
        task.addLayout(helpers)
        self.lift_status=W.QLabel('升降高度：尚未检查；一键准备和实机开始前只读检查')
        self.lift_status.setWordWrap(True)
        task.addWidget(self.lift_status)
        self.prompt = W.QComboBox()
        self.prompt.addItems(SODA_WATER_TASKS.values())
        self.prompt.setEditable(True)
        self.prompt.setObjectName('taskInstruction')
        task.addWidget(self.prompt)
        self.live_prompt_label = W.QLabel('实时发送提示词：待运行')
        self.live_prompt_label.setObjectName('livePromptDisplay')
        self.live_prompt_label.setWordWrap(True)
        self.live_prompt_label.setTextFormat(QtCore.Qt.RichText)
        self.live_prompt_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.live_prompt_label.setStyleSheet(
            'QLabel { background:#f4f6f9; border-left:3px solid #7a8fa6; border-radius:4px; '
            'padding:5px 8px; color:#334155; }'
        )
        task.addWidget(self.live_prompt_label)
        options = W.QHBoxLayout()
        self.sides = W.QComboBox()
        self.sides.addItem('双臂', ('left', 'right'))
        self.sides.addItem('仅左臂', ('left',))
        self.sides.addItem('仅右臂', ('right',))
        self.live = W.QCheckBox('实机执行（取消勾选为预览）')
        self.live.setObjectName('enableRobotExecution')
        self.live.setChecked(True)
        self.rtc = W.QCheckBox('RTC 流水线执行')
        self.rtc.setObjectName('enableRtc')
        self.rtc.setChecked(bool(self.settings.get('rtc_default_enabled',True)))  # never starts execution itself
        self.rtc.setToolTip('推理与执行并行：按时间轴执行上一块动作的剩余部分，新动作块到达后无缝接上；\n'
                            '启用 BKFS 或左臂独立 RTC 时，双臂抓取阶段也可保持流水线执行。')
        options.addWidget(self.sides)
        options.addWidget(self.live)
        options.addWidget(self.rtc)
        options.addStretch()
        task.addLayout(options)
        self.build_harness_panel(task)
        parameters = W.QGridLayout()
        self.duration_spin = W.QSpinBox()
        self.duration_spin.setRange(5, 300)
        self.duration_spin.setValue(round(self.settings['duration_s']))
        self.duration_spin.setSuffix(' 秒')
        parameters.addWidget(W.QLabel('任务时限'), 0, 0)
        parameters.addWidget(self.duration_spin, 0, 1)
        parameters.setColumnStretch(2, 1)
        task.addLayout(parameters)
        self.record_rollouts = W.QCheckBox('保存实机 Rollout（含失败数据）')
        self.record_rollouts.setChecked(self.settings['record_rollouts'])
        self.record_rollouts.setToolTip('每次实机运行独立保存；暂停、到时、故障也保留。预览不录制。')
        task.addWidget(self.record_rollouts)
        self.rollout_status = W.QLabel('在“Rollout 记录 / 管理”中查看、回放、标注或删除记录。')
        self.rollout_status.setWordWrap(True)
        task.addWidget(self.rollout_status)
        buttons = W.QHBoxLayout()
        self.once_btn = W.QPushButton('单次推理预览')
        self.once_btn.clicked.connect(lambda: self.start_inference(once=True))
        self.run_btn = W.QPushButton('开始连续推理')
        self.run_btn.setObjectName('primary')
        self.run_btn.clicked.connect(self.start_inference)
        self.pause_btn = W.QPushButton('暂停 / 停止执行  Esc')
        self.pause_btn.setObjectName('stop')
        self.pause_btn.clicked.connect(self.pause)
        buttons.addWidget(self.once_btn)
        buttons.addWidget(self.run_btn)
        buttons.addWidget(self.pause_btn)
        self.status = W.QLabel(self.controller.message)
        self.status.setObjectName('runStatus')
        self.status.setWordWrap(True)
        hint = W.QLabel('单次预览始终只计算动作。暂停会结束本次连接，重新连接策略后可继续；暂停不是硬件急停。')
        hint.setWordWrap(True)
        task.addWidget(hint)
        self.control_tabs.addTab(task_box, '任务 / 运行')
        self.control_tabs.setCurrentIndex(1)
        metric_row = W.QGridLayout()
        self.metrics = {}
        for index, (key, name) in enumerate([('requests', '推理次数'), ('latency', '推理耗时'), ('elapsed', '任务耗时'), ('rtc', 'RTC 流水线')]):
            label = W.QLabel(name + '\n—')
            label.setObjectName('metric')
            label.setMinimumHeight(48)
            label.setAlignment(QtCore.Qt.AlignCenter)
            self.metrics[key] = label
            if key == 'rtc':
                metric_row.addWidget(label, 1, 0, 1, 3)
            else:
                metric_row.addWidget(label, index // 3, index % 3)
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(110)
        self.log.setPlaceholderText('连接、推理和执行日志将显示在这里')
        controls.addStretch()
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.NoFrame)
        scroll.setWidget(left)
        splitter.addWidget(scroll)
        right = W.QGroupBox('实测状态与策略动作')
        detail = W.QVBoxLayout(right)
        detail.addLayout(metric_row)
        self.tabs = W.QTabWidget()
        self.tabs.setMinimumHeight(130)
        self.table = W.QTableWidget(14, 5)
        self.table.setHorizontalHeaderLabels(['关节', 'X1 实测', '策略目标', '差值', '已发送'])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(W.QAbstractItemView.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        for row, name in enumerate(NAMES):
            for column in range(5):
                self.table.setItem(row, column, W.QTableWidgetItem(name if column == 0 else '—'))
        self.tabs.addTab(self.table, '动作对照')
        self.tabs.addTab(self.log, '运行日志')
        detail.addWidget(self.tabs, 1)
        self.chunk_info = W.QLabel('等待策略动作；关节单位 rad，夹爪为 0–1 比例')
        self.chunk_info.setWordWrap(True)
        detail.addWidget(self.chunk_info)
        splitter.addWidget(right)
        splitter.setSizes([780, 600])
        self.main_splitter.addWidget(splitter)
        self.main_splitter.setSizes([260, 500])
        layout.addWidget(self.main_splitter, 1)
        # Essential actions stay outside scroll areas at every supported window size.
        layout.addLayout(buttons)
        layout.addWidget(self.status)
        self.setStyleSheet(STYLE)
        self.timer = QtCore.QTimer(self)
        self.service_mode.currentIndexChanged.connect(self.refresh)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(150)
        escape = W.QShortcut(QtGui.QKeySequence('Esc'), self)
        escape.activated.connect(self.pause)
        self.refresh_checkpoints()
        self.refresh()

    @property
    def server(self):
        return self.service.process

    def worker(self, name, function):
        if self.busy:
            return
        self.busy = True
        def run():
            try:
                self.bridge.done.emit(name, function())
            except Exception as exc:
                self.bridge.failed.emit(name, str(exc))
        threading.Thread(target=run, daemon=True, name='inference-ui-' + name).start()
        self.refresh()

    def worker_done(self, name, result):
        self.busy = False
        if isinstance(result,LiftConfirmationRequired):
            self.preparing=False
            if self.exiting or self.preparation_cancel.is_set():
                if self.exiting:self.exiting=False;self.close()
                else:self.refresh()
                return
            self.controller.lift_report=result.report
            self.lift_status.setStyleSheet('color:#a56800')
            self.lift_status.setText(str(result))
            answer=W.QMessageBox.question(self,'升降高度需确认',str(result)+
                '\n建议先将升降与桌面场景对齐。继续仅确认本次操作，不会自动升降。是否仍继续？',
                W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)
            if answer==W.QMessageBox.Yes:
                operation=self.height_retry
                self.worker(name,lambda:operation(result.report))
            else:self.refresh()
            return
        if name == 'expo_replay':
            decision = result['decision']
            method = 'EXPO' if result['expo'] else '原策略'
            text = (f"离线窗口 {result['window']} · {method} · 第 {decision['first_row']} 行起 · "
                    f"评估 {result['rows']} 行 · 最小夹爪开度 {result['min_opening']:.3f}")
            self.controller.log(text, expo_result=result)
            self.controller.message = text
        elif name == 'expo_online_update':
            outcome = '成功(r=1)' if result.get('success') else '失败(r=0)'
            text = (f"EXPO 在线更新完成 · {result.get('episode')} · {outcome} · "
                    f"在线 {result.get('online_episodes', 0)} 回合（失败 {result.get('failure_episodes', 0)}）· "
                    f"模式 {result.get('regime')} · 用时 {result.get('update_seconds', 0):.1f}s（下回合自动热加载）")
            self.controller.log(text, expo_online=result)
            self.controller.message = text
        elif name == 'pour_reset':
            idx = self.harness_start.findData('pour_soda_water')
            if idx >= 0:
                self.harness_start.setCurrentIndex(idx)
        elif name == 'enable_can':
            with self.controller.lock:
                self.controller.message = str(result)
            self.controller.log(str(result))
        elif name == 'bkfs_detect':
            cup = result['cup_xyz_m']
            self.bkfs_detect_info = result
            self.bkfs_t_color_lift = result.get('t_color_lift')
            for spin, val in zip((self.bkfs_cup_x, self.bkfs_cup_y, self.bkfs_cup_z), cup):
                spin.blockSignals(True)
                spin.setValue(float(val))
                spin.blockSignals(False)
            self.capture_options()
            self._update_bkfs_head_overlay()
            from .bkfs_depth import format_perception_tag
            backend_str = format_perception_tag(
                str(result.get('depth_backend', 'raw_dabai')),
                result.get('lingbot_ms'),
                loc_mode=str(result.get('loc_mode', '')),
                yolo_ms=result.get('yolo_ms'),
                yolo_conf=result.get('yolo_conf'),
            )
            text = (
                f"BKFS 深度目标定位成功 [{backend_str}]：({cup[0]:.3f}, {cup[1]:.3f}, {cup[2]:.3f}) m · "
                f"桌面 Z={result['table_z_m']:.3f} m · 半径 {result['radius_cm']:.1f} cm · "
                f"高 {result['height_cm']:.1f} cm · {result['point_count']} 点"
            )
            with self.controller.lock:
                self.controller.message = text
            self.controller.log(text, bkfs_detect=result)
        if name == 'prepare':
            self.preparing = False
        elif name == 'server':
            if not self.preparation_cancel.is_set():
                self.auto_connect = True
                self.auto_connect_deadline = time.monotonic() + self.settings['preparation_timeout_s']
        elif name == 'server_stop':
            self.controller.message = '本地模型服务已停止'
        if name == 'close':
            try:
                from .bkfs_depth import shutdown_lingbot_depth_client
                shutdown_lingbot_depth_client()
            except Exception:
                pass
            self.closed = True
            self.close()
            return
        if self.exiting:
            self.exiting = False
            self.close()
            return
        self.controller.log({'cameras': '三相机只读连接已启动', 'disconnect': '相机已断开',
                             'pause': '已请求暂停，等待执行进程清理',
                             'pour_reset': '已回到倒水起点姿态，起始阶段已自动切换为“抬升倒苏打水”',
                             'right_gripper_open': '右夹爪已松开（左夹爪与双臂关节保持原样）',
                             'preload': '模型服务进程已在后台启动，加载完成后点“一键准备”即可'}.get(name, name + ' 完成'))
        self.refresh()

    def worker_failed(self, name, error):
        self.busy = False
        self.preparing = False
        self.auto_connect = False
        if name == 'close':
            self.exiting = False
        elif self.exiting:
            self.exiting = False
            self.close()
            return
        self.controller.log(name + '：' + error)
        if name == 'preload':
            self.refresh()
            return  # background warm-up is best effort; the one-click flow reports real errors
        with self.controller.lock:
            self.controller.message = error
            self.controller.error = error
        self.status.setText(error)
        if not (self.preparation_cancel.is_set() and name in (
                'prepare', 'server', 'policy', 'policy_auto', 'initial_pose',
                'pour_reset', 'right_gripper_open', 'inference_start', 'lift_move')):
            W.QMessageBox.warning(self, '推理控制台', error)
        self.refresh()

    def connect_policy(self):
        if self.controller.client is not None:
            self.worker('policy_disconnect', self.controller.disconnect_policy)
            return
        self.capture_options()
        self.bind_expected_checkpoint()
        self.preparation_cancel = threading.Event()
        token = self.preparation_cancel
        self.worker('policy', lambda: self.controller.connect_policy(cancelled=token))

    def connect_started_server(self):
        deadline = time.monotonic() + 5
        while True:
            if self.preparation_cancel.is_set():
                raise RuntimeError('已取消模型服务连接')
            try:
                return self.controller.connect_policy(cancelled=self.preparation_cancel)
            except (OSError, TimeoutError):
                if time.monotonic() >= deadline or not self.service.snapshot()['alive']:
                    raise
                self.preparation_cancel.wait(.1)

    def capture_options(self):
        self.settings.update(endpoint=self.endpoint.text().strip(), duration_s=self.duration_spin.value(),
                             service_mode=self.service_mode.currentData(),
                             record_rollouts=self.record_rollouts.isChecked(),
                             cup_grasp_assist=self.cup_grasp.isChecked(),
                             grasp_right_teleop=self.grasp_teleop_check.isChecked(),
                             pour_relaxed_timeout=self.pour_relaxed_check.isChecked(),
                             bkfs_mode=self.bkfs_mode_combo.currentData() or 'off',
                             bkfs_vision_mode=self.bkfs_vision_combo.currentData() or 'lingbot_yolo26',
                             bkfs_cup_xyz=[round(self.bkfs_cup_x.value(), 4),
                                           round(self.bkfs_cup_y.value(), 4),
                                           round(self.bkfs_cup_z.value(), 4)],
                             bkfs_pour_rel_xyz=[round(self.bkfs_pour_dx.value(), 4),
                                                round(self.bkfs_pour_dy.value(), 4),
                                                round(self.bkfs_pour_dz.value(), 4)],
                             bkfs_bimanual_pour=self.bkfs_bimanual_pour.isChecked(),
                             bkfs_standoff=self.bkfs_standoff.isChecked(),
                             bkfs_handoff=self.bkfs_handoff.isChecked(),
                             bkfs_live_track=self.bkfs_live_track.isChecked(),
                             expo_preview=self.expo_preview.isChecked(),
                             expo_live=self.expo_live.isChecked(),
                             expo_explore=self.expo_explore.isChecked(),
                             expo_beta_scale=round(self.expo_beta.value(), 2),
                             harness_default_enabled=self.harness_check.isChecked(),
                             harness_single_stage=self.harness_single.isChecked(),
                             harness_alarm_pause=self.harness_pause.isChecked())
        selected = self.checkpoint.currentData()
        if selected:
            self.settings['checkpoint'] = selected
        self.controller.settings.update(self.settings)
        self.controller.source.configure_freshness(self.settings)
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(self.settings_path, self.settings)

    def bind_expected_checkpoint(self):
        if (local_endpoint(self.settings['endpoint']) and self.settings.get('service_mode', 'local') == 'local'
                and self.checkpoint.currentData()):
            self.controller.settings['expected_checkpoint'] = self.checkpoint.currentData()
            snapshot = self.service.snapshot()
            if snapshot['alive']:
                self.controller.settings['expected_server_instance'] = snapshot['instance']
            else:
                self.controller.settings.pop('expected_server_instance', None)
        else:
            self.controller.settings.pop('expected_checkpoint', None)
            self.controller.settings.pop('expected_server_instance', None)

    def preparation_progress(self, message):
        with self.controller.lock:
            self.controller.message = message
        self.controller.log(message)

    def prepare_preview(self):
        if self.busy or self.controller.running or self.auto_connect:
            return
        self.capture_options()
        self.bind_expected_checkpoint()
        self.preparation_cancel = threading.Event()
        self.preparing = True
        checkpoint, prompt, sides = self.checkpoint.currentData(), self.prompt.currentText(), self.sides.currentData()
        self.height_operation('prepare',lambda approval:prepare(self.controller,self.service,checkpoint,prompt,sides,
                    self.preparation_cancel,self.bridge.progress.emit,**({'lift_approval':approval} if approval else {})))

    def height_operation(self,name,operation):
        def attempt(approval=None):
            try:return operation(approval)
            except LiftConfirmationRequired as exc:return exc
        self.height_retry=attempt
        self.worker(name,attempt)

    def start_inference(self, checked=False, once=False):
        try:
            self.capture_options()
            self.bind_expected_checkpoint()
            prompt,sides=self.prompt.currentText(),self.sides.currentData()
            rtc=self.rtc.isChecked() and not once
            harness=dict(harness=self.harness_check.isChecked(),
                         harness_stage=self.harness_start.currentData(),
                         single_stage=self.harness_single.isChecked() and not once)
            self.controller.settings['harness_alarm_pause']=self.harness_pause.isChecked()
            if self.live.isChecked() and not once:
                self.preparation_cancel=threading.Event()
                token=self.preparation_cancel
                need_can = self.grasp_teleop_check.isChecked() and 'right' in sides and 'left' in sides
                def launch_live(approval):
                    if need_can:
                        from x1_data_collection.can_setup import enable_can, inspect_can
                        arms = self.controller.source.config['arms']
                        state = inspect_can(arms)
                        if not all(s['up'] for s in state.values()):
                            self.bridge.progress.emit('正在启用主臂 CAN（1 Mbps）…')
                            enable_can(arms)
                    return self.controller.start(prompt,sides,
                        live=True,once=False,rtc=rtc,lift_approval=approval,preflight_cancel=token,**harness)
                self.height_operation('inference_start', launch_live)
            else:self.controller.start(prompt,sides,live=False,once=once,rtc=rtc,**harness)
        except Exception as exc:
            W.QMessageBox.warning(self, '无法开始推理', str(exc))
        self.refresh()

    # ------------------------------------------------------------------ stage harness panel
    STAGE_TITLES = dict(
        grasp_soda_and_cup='双臂抓取（左苏打水+右杯）',
        pour_soda_water='抬升倒苏打水',
        place_soda_and_cup='放杯与归位',
    )

    def build_harness_panel(self, layout):
        from .stage_tracker import STAGES
        box = W.QGroupBox('阶段状态机（harness）')
        grid = W.QGridLayout(box)
        self.harness_check = W.QCheckBox('启用：每次推理前按当前阶段生成提示词')
        self.harness_check.setChecked(bool(self.settings.get('harness_default_enabled', True)))
        self.harness_check.setToolTip('用于按倒苏打水 3 阶段提示词训练的模型。状态机只看实测 14D 关节：\n'
                                      '左右夹爪双锁存抓稳、左腕 J6 倾倒峰值与回正、双臂放回松爪。')
        self.harness_start = W.QComboBox()
        for name in STAGES:
            self.harness_start.addItem('起始：' + self.STAGE_TITLES[name], name)
        self.harness_start.setToolTip('从中途接着做时选择当前所处的阶段；默认从双臂抓取开始')
        self.harness_pause = W.QCheckBox('报警时暂停实机')
        self.harness_pause.setChecked(bool(self.settings.get('harness_alarm_pause', False)))
        self.harness_pause.setToolTip('右臂抓杯等待、姿态越界和抓握超时始终只提示。此选项适用于其他阶段报警。')
        self.harness_single = W.QCheckBox('只执行当前阶段')
        self.harness_single.setChecked(bool(self.settings.get('harness_single_stage', False)))
        self.harness_single.setToolTip('从所选起始阶段开始，检测到该阶段完成即停止。预览只读取实测反馈。')
        self.harness_label = W.QLabel('未启用')
        self.harness_label.setWordWrap(True)
        self.harness_label.setTextFormat(QtCore.Qt.RichText)
        self.harness_prev = W.QPushButton('◀ 上一阶段')
        self.harness_next = W.QPushButton('下一阶段 ▶')
        self.harness_ack = W.QPushButton('确认报警')
        self.harness_prev.clicked.connect(lambda: self.harness_action(lambda: self.controller.harness_step(-1)))
        self.harness_next.clicked.connect(lambda: self.harness_action(lambda: self.controller.harness_step(1)))
        self.harness_ack.clicked.connect(lambda: self.harness_action(self.controller.harness_acknowledge))
        grid.addWidget(self.harness_check, 0, 0, 1, 2)
        grid.addWidget(self.harness_start, 0, 2)
        grid.addWidget(self.harness_pause, 0, 3)
        self.cup_grasp = W.QCheckBox('右臂抓杯承诺和报警（实验组）')
        self.cup_grasp.setToolTip('双臂抓取阶段提前执行连续预测的右爪闭合；抓杯报警只提示。取消勾选即使用原策略。')
        self.cup_grasp.setChecked(bool(self.settings.get('cup_grasp_assist', False)))
        self.expo_toggle_btn = W.QToolButton()
        self.expo_toggle_btn.setCheckable(True)
        self.expo_toggle_btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.expo_toggle_btn.setStyleSheet('QToolButton { border: none; font-weight: 600; padding: 2px 2px; }')
        self.expo_section = W.QWidget()
        expo_grid = W.QGridLayout(self.expo_section)
        expo_grid.setContentsMargins(8, 4, 0, 4)
        expo_grid.setSpacing(6)

        self.expo_preview = W.QCheckBox('EXPO 右臂候选评分（仅预览）')
        self.expo_preview.setChecked(bool(self.settings.get('expo_preview', False)))
        self.expo_preview.toggled.connect(self.toggle_expo_preview)
        self.expo_preview.setToolTip('双臂协同阶段仅在预览模式对右臂多行候选动作评分。')
        self.expo_live = W.QCheckBox('EXPO 实机修正')
        self.expo_live.setChecked(bool(self.settings.get('expo_live', False)))
        self.expo_live.toggled.connect(self.toggle_expo_live)
        self.expo_live.setToolTip('允许在实机执行 EXPO 右臂修正（保留全部限位、接缝、Ruckig 与跟踪保护）。运行中取消勾选可立刻切回原策略。')
        self.expo_beta = W.QDoubleSpinBox()
        self.expo_beta.setRange(0.10, 1.00)
        self.expo_beta.setSingleStep(0.10)
        self.expo_beta.setDecimals(2)
        self.expo_beta.setPrefix('β×')
        self.expo_beta.setValue(float(self.settings.get('expo_beta_scale', 0.6)))
        self.expo_beta.setToolTip('缩放编辑器修正幅度（当前满额上限 ±0.05 rad / 夹爪 ±0.30）；新放宽后建议先 0.60 试跑，稳了再调 1.00。')
        self.expo_explore = W.QCheckBox('在线探索')
        self.expo_explore.setChecked(bool(self.settings.get('expo_explore', True)))
        self.expo_explore.toggled.connect(self.toggle_expo_explore)
        self.expo_explore.setToolTip('在线训练时，由编辑器生成带平滑试探的候选并经 Q 网络筛选（保留确定性候选 0 兜底）；最终纯测评时可取消勾选。')
        beta_row = W.QHBoxLayout()
        beta_row.setContentsMargins(0, 0, 0, 0)
        beta_row.addWidget(self.expo_beta)
        beta_row.addWidget(self.expo_explore)
        expo_grid.addWidget(self.expo_preview, 0, 0)
        expo_grid.addWidget(self.expo_live, 0, 1)
        expo_grid.addLayout(beta_row, 0, 2)
        self.expo_replay = W.QPushButton('回放抓取目标窗口')
        self.expo_replay.clicked.connect(self.replay_expo)
        expo_grid.addWidget(self.expo_replay, 0, 3)

        self.expo_update_auto = W.QPushButton('复位更新 EXPO（自动）')
        self.expo_update_auto.setToolTip('用最近一条完整 Rollout 自动判定成功/失败，并在复位期做 10×UTD10 在线更新（约 6 s，下回合自动热加载）')
        self.expo_update_auto.clicked.connect(lambda: self.update_expo_online('auto'))
        self.expo_update_ok = W.QPushButton('标成功并更新 (r=1)')
        self.expo_update_ok.clicked.connect(lambda: self.update_expo_online('success'))
        self.expo_update_fail = W.QPushButton('标失败并更新 (r=0)')
        self.expo_update_fail.clicked.connect(lambda: self.update_expo_online('fail'))
        expo_grid.addWidget(self.expo_update_auto, 1, 0, 1, 2)
        expo_grid.addWidget(self.expo_update_ok, 1, 2)
        expo_grid.addWidget(self.expo_update_fail, 1, 3)

        self.pour_reset_btn = W.QPushButton('回到倒水起点姿态（原路复原）')
        self.pour_reset_btn.setToolTip('优先沿最近一次轨迹原路安全退回到双臂抓稳后的倒水起点姿态；左夹爪保持握紧苏打水瓶/罐，右夹爪与升降不动，到位后自动切换起始阶段为“抬升倒苏打水”')
        self.pour_reset_btn.clicked.connect(self.return_to_pour_start)
        self.release_right_gripper_btn = W.QPushButton('松开右夹爪（手扶取杯）')
        self.release_right_gripper_btn.setToolTip('仅缓慢松开右夹爪方便取杯放回托盘；左夹爪保持夹紧苏打水瓶/罐，双臂关节与升降不动')
        self.release_right_gripper_btn.clicked.connect(self.release_right_gripper)
        expo_grid.addWidget(self.pour_reset_btn, 2, 0, 1, 2)
        expo_grid.addWidget(self.release_right_gripper_btn, 2, 2, 1, 2)

        expo_expanded = bool(self.settings.get('expo_live', False) or self.settings.get('expo_preview', False))
        self.expo_toggle_btn.toggled.connect(self._set_expo_section_expanded)
        self.expo_toggle_btn.setChecked(expo_expanded)
        self._set_expo_section_expanded(expo_expanded)
        grid.addWidget(self.expo_toggle_btn, 4, 0, 1, 4, QtCore.Qt.AlignLeft)
        grid.addWidget(self.expo_section, 5, 0, 1, 4)

        self.bkfs_toggle_btn = W.QToolButton()
        self.bkfs_toggle_btn.setCheckable(True)
        self.bkfs_toggle_btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.bkfs_toggle_btn.setStyleSheet('QToolButton { border: none; font-weight: 600; padding: 2px 2px; color: #0f5132; }')
        self.bkfs_section = W.QWidget()
        bkfs_grid = W.QGridLayout(self.bkfs_section)
        bkfs_grid.setContentsMargins(8, 4, 0, 4)
        bkfs_grid.setSpacing(6)

        self.bkfs_mode_combo = W.QComboBox()
        self.bkfs_mode_combo.setObjectName('bkfsModeSelector')
        self.bkfs_mode_combo.addItem('关闭 (Unsteered · 原策略)', 'off')
        self.bkfs_mode_combo.addItem('BKFS 中后期 (t≤0.5 · 推荐)', 'bkfs_t05')
        self.bkfs_mode_combo.addItem('BKFS 全程 (10步)', 'bkfs_full10')
        self.bkfs_mode_combo.addItem('Post-Hoc 满收敛 IK (N=20 · 对照)', 'posthoc_fullconv')
        bkfs_init_mode = str(self.settings.get('bkfs_mode', 'off') or 'off')
        bkfs_idx = self.bkfs_mode_combo.findData(bkfs_init_mode)
        self.bkfs_mode_combo.setCurrentIndex(bkfs_idx if bkfs_idx >= 0 else 0)
        self.bkfs_mode_combo.setToolTip(
            'BKFS 零重训流匹配运动学引导（纯 GPU Triton 融合内核，< 1 ms，完全兼容 RTC 软掩码）：\n'
            '· BKFS 中后期 (t≤0.5)：仅在后 5 步注入引导，保留前 5 步 VLA 多模态先验（综合最优，推荐）；\n'
            '· BKFS 全程 (10步)：全部 10 步去噪注入引导；\n'
            '· Post-Hoc 满收敛 IK (N=20)：去噪后 20 步高收敛 DGN 投影（对照组）。\n'
            '运行中可随时切回“关闭”立刻回退原策略。'
        )
        self.bkfs_mode_combo.currentIndexChanged.connect(self.on_bkfs_mode_changed)
        bkfs_grid.addWidget(W.QLabel('引导模式'), 0, 0)
        bkfs_grid.addWidget(self.bkfs_mode_combo, 0, 1, 1, 3)

        self.bkfs_vision_combo = W.QComboBox()
        self.bkfs_vision_combo.setObjectName('bkfsVisionSelector')
        self.bkfs_vision_combo.addItem('LingBot + YOLO26（语义掩码融合 · 推荐）', 'lingbot_yolo26')
        self.bkfs_vision_combo.addItem('单纯 LingBot（纯 3D 几何聚类）', 'lingbot')
        vision_init = str(self.settings.get('bkfs_vision_mode', 'lingbot_yolo26') or 'lingbot_yolo26')
        vision_idx = self.bkfs_vision_combo.findData(vision_init)
        self.bkfs_vision_combo.setCurrentIndex(vision_idx if vision_idx >= 0 else 0)
        self.bkfs_vision_combo.setToolTip(
            '选择 BKFS 3D 定位与运行中实时追踪的视觉后端（无需重启模型服务，下次定位/运行即生效）：\n'
            '· LingBot + YOLO26：先用语义分割提取目标掩码（~5 ms），再用 LingBot-Depth 计算 3D 中心，\n'
            '  抗桌面杂物能力更强；若单帧漏检会自动回退到纯 3D 几何聚类。\n'
            '· 单纯 LingBot：跳过分割模型，直接使用 LingBot-Depth 纯 3D 几何聚类。'
        )
        self.bkfs_vision_combo.currentIndexChanged.connect(self.on_bkfs_vision_changed)
        bkfs_grid.addWidget(W.QLabel('视觉定位'), 1, 0)
        bkfs_grid.addWidget(self.bkfs_vision_combo, 1, 1, 1, 3)

        self.bkfs_bimanual_pour = W.QCheckBox('双臂倒水相对位姿对齐')
        self.bkfs_bimanual_pour.setChecked(bool(self.settings.get('bkfs_bimanual_pour', True)))
        self.bkfs_bimanual_pour.setToolTip('在倒苏打水阶段施加 12-DoF 双臂相对位置对齐（保留左腕 J6 倾倒角）')
        self.bkfs_standoff = W.QCheckBox('防撞 Standoff')
        self.bkfs_standoff.setChecked(bool(self.settings.get('bkfs_standoff', True)))
        self.bkfs_standoff.setToolTip('在双臂抓取阶段先经塑料杯后 8 cm 预备点再平推接近，防止侧撞杯子')
        self.bkfs_handoff = W.QCheckBox('近场平滑交接')
        self.bkfs_handoff.setChecked(bool(self.settings.get('bkfs_handoff', False)))
        self.bkfs_handoff.setToolTip('末端距杯子 < 4 cm 时衰减几何引导交回腕部视觉（纯冻结策略建议默认关闭）')
        self.bkfs_live_track = W.QCheckBox('运行中实时追踪')
        self.bkfs_live_track.setChecked(bool(self.settings.get('bkfs_live_track', False)))
        self.bkfs_live_track.setToolTip(
            '勾选后：在无遮挡与伸手途中，以 ~4 Hz 后台只读深度流实时更新杯子 3D 坐标并驱动绿十字跟随\n'
            '（内置双臂自遮挡剔除与 2 帧防跳变确认）；\n'
            '一旦右臂进入近场或右爪闭合，自动锁存杯子位姿防止手部遮挡引起抖动。'
        )
        bkfs_opts = W.QHBoxLayout()
        bkfs_opts.setContentsMargins(0, 0, 0, 0)
        bkfs_opts.addWidget(self.bkfs_bimanual_pour)
        bkfs_opts.addWidget(self.bkfs_standoff)
        bkfs_opts.addWidget(self.bkfs_handoff)
        bkfs_opts.addWidget(self.bkfs_live_track)
        bkfs_opts.addStretch()
        bkfs_grid.addLayout(bkfs_opts, 2, 0, 1, 4)

        init_cup = self.settings.get('bkfs_cup_xyz', [0.733, -0.243, 0.194])
        if not isinstance(init_cup, (list, tuple)) or len(init_cup) != 3:
            init_cup = [0.733, -0.243, 0.194]
        self.bkfs_cup_x = W.QDoubleSpinBox()
        self.bkfs_cup_y = W.QDoubleSpinBox()
        self.bkfs_cup_z = W.QDoubleSpinBox()
        for spin, prefix, lo, hi, val in (
            (self.bkfs_cup_x, 'X=', 0.40, 0.96, float(init_cup[0])),
            (self.bkfs_cup_y, 'Y=', -0.42, 0.30, float(init_cup[1])),
            (self.bkfs_cup_z, 'Z=', 0.00, 0.50, float(init_cup[2])),
        ):
            spin.setDecimals(3)
            spin.setSingleStep(0.005)
            spin.setRange(lo, hi)
            spin.setPrefix(prefix)
            spin.setSuffix(' m')
            spin.setValue(val)
            spin.setToolTip('塑料杯中心在 lift_link 坐标系下的 3D 位置（可点“RGB-D 3D 定位”自动获取或手工微调）')
            spin.valueChanged.connect(self.on_bkfs_cup_changed)
        bkfs_grid.addWidget(W.QLabel('杯子位姿 (lift)'), 3, 0)
        bkfs_grid.addWidget(self.bkfs_cup_x, 3, 1)
        bkfs_grid.addWidget(self.bkfs_cup_y, 3, 2)
        bkfs_grid.addWidget(self.bkfs_cup_z, 3, 3)

        init_pour = self.settings.get('bkfs_pour_rel_xyz', [0.021, 0.076, 0.135])
        if not isinstance(init_pour, (list, tuple)) or len(init_pour) != 3:
            init_pour = [0.021, 0.076, 0.135]
        self.bkfs_pour_dx = W.QDoubleSpinBox()
        self.bkfs_pour_dy = W.QDoubleSpinBox()
        self.bkfs_pour_dz = W.QDoubleSpinBox()
        for spin, prefix, lo, hi, val in (
            (self.bkfs_pour_dx, 'dX=', -0.050, 0.150, float(init_pour[0])),
            (self.bkfs_pour_dy, 'dY=', 0.020, 0.250, float(init_pour[1])),
            (self.bkfs_pour_dz, 'dZ=', 0.030, 0.220, float(init_pour[2])),
        ):
            spin.setDecimals(3)
            spin.setSingleStep(0.002)
            spin.setRange(lo, hi)
            spin.setPrefix(prefix)
            spin.setSuffix(' m')
            spin.setValue(val)
            spin.setToolTip(
                '倒苏打水阶段左末端相对右末端的目标偏移 (lift_link, 单位 m)：\n'
                '· dX 增大=左末端更靠前，减小=更靠近基座\n'
                '· dY 增大=左末端更偏左，减小=更偏右\n'
                '· dZ 增大=左末端更高，减小=更低\n'
                '修改后自动保存并在下一次推理即时生效，无需重启模型服务。'
            )
            spin.valueChanged.connect(self.on_bkfs_pour_rel_changed)
        bkfs_grid.addWidget(W.QLabel('倒水偏移 (L−R)'), 4, 0)
        bkfs_grid.addWidget(self.bkfs_pour_dx, 4, 1)
        bkfs_grid.addWidget(self.bkfs_pour_dy, 4, 2)
        bkfs_grid.addWidget(self.bkfs_pour_dz, 4, 3)

        self.bkfs_detect_btn = W.QPushButton('RGB-D 3D 定位')
        self.bkfs_detect_btn.setToolTip('只读抓取头部深度图与实时 TF（不占控制锁、不发运动指令），自动定位杯子 3D 中心并叠加绿十字到头部画面')
        self.bkfs_detect_btn.clicked.connect(self.detect_bkfs_cup)
        self.bkfs_nominal_btn = W.QPushButton('恢复标称位')
        self.bkfs_nominal_btn.setToolTip('将杯子 3D 位置恢复为倒苏打水示教标称位置 (0.733, -0.243, 0.194) m')
        self.bkfs_nominal_btn.clicked.connect(self.reset_bkfs_nominal)
        self.bkfs_pour_reset_btn = W.QPushButton('默认倒水偏移')
        self.bkfs_pour_reset_btn.setToolTip('将双臂倒水相对偏移恢复为默认值 (0.021, 0.076, 0.135) m')
        self.bkfs_pour_reset_btn.clicked.connect(self.reset_bkfs_pour_rel)
        bkfs_btn_row = W.QHBoxLayout()
        bkfs_btn_row.setContentsMargins(0, 0, 0, 0)
        bkfs_btn_row.addWidget(self.bkfs_detect_btn, 2)
        bkfs_btn_row.addWidget(self.bkfs_nominal_btn, 1)
        bkfs_btn_row.addWidget(self.bkfs_pour_reset_btn, 1)
        bkfs_grid.addLayout(bkfs_btn_row, 5, 0, 1, 4)

        self.bkfs_status_label = W.QLabel('BKFS 未启用；开启并勾选「运行中实时追踪」即可自动实时定位杯子（仅手动点「RGB-D 3D 定位」时叠加绿十字）')
        self.bkfs_status_label.setWordWrap(True)
        self.bkfs_status_label.setStyleSheet('color:#475569; font-size:12px;')
        bkfs_grid.addWidget(self.bkfs_status_label, 6, 0, 1, 4)

        bkfs_expanded = bkfs_init_mode != 'off'
        self.bkfs_toggle_btn.toggled.connect(self._set_bkfs_section_expanded)
        self.bkfs_toggle_btn.setChecked(bkfs_expanded)
        self._set_bkfs_section_expanded(bkfs_expanded)
        grid.addWidget(self.bkfs_toggle_btn, 6, 0, 1, 4, QtCore.Qt.AlignLeft)
        grid.addWidget(self.bkfs_section, 7, 0, 1, 4)

        self.grasp_teleop_check = W.QCheckBox('抓取阶段局部右臂人工接管（Partial-State DAgger）')
        self.grasp_teleop_check.setChecked(bool(self.settings.get('grasp_right_teleop', False)))
        self.grasp_teleop_check.toggled.connect(self._on_legacy_right_mode_toggled)
        self.cup_grasp.toggled.connect(self._on_legacy_right_mode_toggled)
        self.grasp_teleop_check.setToolTip(
            '阶段局部状态接管：仅在双臂抓取阶段将右臂交由主臂遥操完成塑料杯抓握；\n'
            '左臂全程由策略自动抓取苏打水（7D 左臂 RTC）；进入倒苏打水阶段后自动无缝交还双臂策略执行。\n'
            '全程录制标准 Rollout，可用 x1_recap.export_rollouts 导出为带优势权重的 LeRobot v2.1 数据集。'
        )
        self.enable_can_btn = W.QPushButton('启用主臂 CAN')
        self.enable_can_btn.setToolTip('验证 USB 序列号并启用本地主臂 SocketCAN（1 Mbps），遥操右臂前需启用一次')
        self.enable_can_btn.clicked.connect(self.enable_leader_can)
        grid.addWidget(self.grasp_teleop_check, 8, 0, 1, 3)
        grid.addWidget(self.enable_can_btn, 8, 3)

        self.pour_relaxed_check = W.QCheckBox('倒苏打水高点放宽兜底（J6 ≥ 1.1 累计 6 s 切放杯归位）')
        self.pour_relaxed_check.setChecked(bool(self.settings.get('pour_relaxed_timeout', True)))
        self.pour_relaxed_check.toggled.connect(self.toggle_pour_relaxed_timeout)
        self.pour_relaxed_check.setToolTip(
            '勾选后：倒苏打水阶段左腕 J6 ≥ 1.1 rad 累计满 6 秒即自动切入“放杯与归位”，避免模型在高点来回小幅犹豫或空等；\n'
            '取消勾选则恢复原严格判据（要求连续 6 秒始终停在峰值 −0.10 rad 内）。运行中也可随时切换。'
        )
        grid.addWidget(self.pour_relaxed_check, 9, 0, 1, 4)

        grid.addWidget(self.harness_single, 1, 0)
        grid.addWidget(self.cup_grasp, 1, 1, 1, 3)
        grid.addWidget(self.harness_label, 2, 0, 1, 4)
        grid.addWidget(self.harness_prev, 3, 0)
        grid.addWidget(self.harness_next, 3, 1)
        grid.addWidget(self.harness_ack, 3, 2)
        layout.addWidget(box)

    def _set_expo_section_expanded(self, expanded):
        expanded = bool(expanded)
        self.expo_section.setVisible(expanded)
        self.expo_toggle_btn.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        active = self.expo_live.isChecked() or self.expo_preview.isChecked()
        if expanded:
            self.expo_toggle_btn.setText('EXPO 环节（点击收起）')
        elif active:
            self.expo_toggle_btn.setText('EXPO 环节（已启用 · 点击展开）')
        else:
            self.expo_toggle_btn.setText('EXPO 环节（点击展开）')

    def toggle_expo_preview(self, enabled):
        if enabled:
            if self.expo_live.isChecked():
                self.expo_live.setChecked(False)
            if self.bkfs_mode_combo.currentData() != 'off':
                self.bkfs_mode_combo.setCurrentIndex(0)
        if self.controller.running and not enabled:
            self.controller.settings['expo_preview'] = False
            self.controller.log('EXPO 预览已关闭，下一次选块使用原策略')
        self._set_expo_section_expanded(self.expo_toggle_btn.isChecked())

    def toggle_expo_live(self, enabled):
        if enabled:
            if self.expo_preview.isChecked():
                self.expo_preview.setChecked(False)
            if self.cup_grasp.isChecked():
                self.cup_grasp.setChecked(False)
            if self.bkfs_mode_combo.currentData() != 'off':
                self.bkfs_mode_combo.setCurrentIndex(0)
        if self.controller.running and not enabled:
            self.controller.settings['expo_live'] = False
            self.controller.log('EXPO 实机已关闭，下一次选块立刻回退原策略')
        self._set_expo_section_expanded(self.expo_toggle_btn.isChecked())

    def _on_legacy_right_mode_toggled(self, enabled):
        if enabled and self.bkfs_mode_combo.currentData() != 'off':
            self.bkfs_mode_combo.setCurrentIndex(0)

    def _set_bkfs_section_expanded(self, expanded):
        expanded = bool(expanded)
        self.bkfs_section.setVisible(expanded)
        self.bkfs_toggle_btn.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        mode = self.bkfs_mode_combo.currentData() or 'off'
        short = {'bkfs_t05': 't≤0.5', 'bkfs_full10': '10步', 'posthoc_fullconv': 'Post-Hoc N=20'}.get(mode, '')
        if expanded:
            self.bkfs_toggle_btn.setText('BKFS 空间引导（点击收起）')
        elif mode != 'off':
            self.bkfs_toggle_btn.setText(f'BKFS 空间引导（已启用：{short} · 点击展开）')
        else:
            self.bkfs_toggle_btn.setText('BKFS 空间引导（点击展开）')

    def on_bkfs_mode_changed(self, _index=0):
        mode = self.bkfs_mode_combo.currentData() or 'off'
        if mode != 'off':
            if self.controller.running:
                # Only allow turning BKFS off mid-run for real-robot safety.
                prev = self.controller.settings.get('bkfs_mode', 'off')
                idx = self.bkfs_mode_combo.findData(prev)
                if idx >= 0 and idx != self.bkfs_mode_combo.currentIndex():
                    self.bkfs_mode_combo.blockSignals(True)
                    self.bkfs_mode_combo.setCurrentIndex(idx)
                    self.bkfs_mode_combo.blockSignals(False)
                return
            for box in (self.cup_grasp, self.expo_live, self.expo_preview, self.grasp_teleop_check):
                if box.isChecked():
                    box.setChecked(False)
        elif self.controller.running:
            self.controller.settings['bkfs_mode'] = 'off'
            self.controller.log('BKFS 空间引导已在运行中关闭，下一次推理立即回退原策略')
        self._set_bkfs_section_expanded(self.bkfs_toggle_btn.isChecked())
        self._update_bkfs_head_overlay()

    def on_bkfs_cup_changed(self, _value=0.0):
        self._update_bkfs_head_overlay()

    def on_bkfs_pour_rel_changed(self, _value=0.0):
        if self.busy or self.exiting or not hasattr(self, 'pour_relaxed_check'):
            return
        self.capture_options()

    def reset_bkfs_pour_rel(self):
        if self.busy or self.controller.running:
            return
        for spin, val in zip((self.bkfs_pour_dx, self.bkfs_pour_dy, self.bkfs_pour_dz), (0.021, 0.076, 0.135)):
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)
        self.capture_options()
        self.refresh()

    def on_head_camera_clicked(self, u_norm, v_norm):
        if self.busy or self.controller.running or self.exiting or self.bkfs_detect_info is None:
            return
        from .bkfs_depth import select_cup_near_uv
        picked = select_cup_near_uv(self.bkfs_detect_info, u_norm, v_norm)
        if picked is None:
            self.controller.log('头部画面点击处未匹配到安全工作区内的桌面杯子深度点')
            return
        cup = picked['cup_xyz_m']
        self.bkfs_detect_info = dict(
            self.bkfs_detect_info,
            cup_xyz_m=cup,
            radius_cm=picked['radius_cm'],
            height_cm=picked['height_cm'],
            point_count=picked['point_count'],
        )
        for spin, val in zip((self.bkfs_cup_x, self.bkfs_cup_y, self.bkfs_cup_z), cup):
            spin.blockSignals(True)
            spin.setValue(float(val))
            spin.blockSignals(False)
        if (self.bkfs_mode_combo.currentData() or 'off') == 'off':
            idx = self.bkfs_mode_combo.findData('bkfs_t05')
            if idx >= 0:
                self.bkfs_mode_combo.setCurrentIndex(idx)
        self.capture_options()
        self._update_bkfs_head_overlay()
        self.controller.log(
            f"头部画面点选杯子：({cup[0]:.3f}, {cup[1]:+.3f}, {cup[2]:.3f}) m · "
            f"半径 {picked['radius_cm']:.1f} cm · 高 {picked['height_cm']:.1f} cm"
        )
        self.refresh()

    def reset_bkfs_nominal(self):
        if self.busy or self.controller.running:
            return
        for spin, val in zip((self.bkfs_cup_x, self.bkfs_cup_y, self.bkfs_cup_z), (0.733, -0.243, 0.194)):
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)
        self.bkfs_detect_info = None
        self.capture_options()
        self._update_bkfs_head_overlay()
        self.refresh()

    def on_bkfs_vision_changed(self):
        if self.busy or self.controller.running or self.exiting:
            return
        self.capture_options()
        self.refresh()

    def detect_bkfs_cup(self):
        if self.busy or self.controller.running or self.exiting:
            return
        from .bkfs_depth import detect_cup_from_robot
        cfg = deepcopy(self.controller.source.config)
        cfg_path = self.settings.get('collection_config')
        use_yolo_seg = (self.bkfs_vision_combo.currentData() or 'lingbot_yolo26') != 'lingbot'
        state_14 = None
        try:
            measured, _ = self.controller.source.state(('left', 'right'), dtype=float)
            state_14 = measured
        except Exception:
            state_14 = None
        self.worker(
            'bkfs_detect',
            lambda: detect_cup_from_robot(cfg, config_path=cfg_path, state_14=state_14, use_yolo_seg=use_yolo_seg),
        )

    def _update_bkfs_head_overlay(self):
        pane = self.cameras.get('head')
        if pane is None or not hasattr(pane, 'set_target_overlay'):
            return
        # Show the RGB green crosshair ONLY after an explicit manual「深度目标定位 (RGB-D)」while idle.
        # Live 4 Hz LingBot-Depth tracking updates cup coordinates in the background without cluttering RGB.
        if self.bkfs_detect_info is None or self.controller.running:
            pane.set_target_overlay(None, None)
            return
        cup_xyz = [self.bkfs_cup_x.value(), self.bkfs_cup_y.value(), self.bkfs_cup_z.value()]
        try:
            from .bkfs_depth import project_cup_uv_norm
            uv = project_cup_uv_norm(cup_xyz, self.bkfs_t_color_lift)
        except Exception:
            uv = None
        if uv is None:
            pane.set_target_overlay(None, None)
        else:
            label = f'BKFS ({cup_xyz[0]:.3f}, {cup_xyz[1]:+.3f}, {cup_xyz[2]:.3f})'
            pane.set_target_overlay(uv[0], uv[1], label)

    def toggle_expo_explore(self, enabled):
        if self.controller.running:
            self.controller.settings['expo_explore'] = bool(enabled)
            self.controller.log('EXPO 在线探索已' + ('开启' if enabled else '关闭（切换为纯确定性编辑）'))

    def toggle_pour_relaxed_timeout(self, enabled):
        self.settings['pour_relaxed_timeout'] = bool(enabled)
        self.controller.settings['pour_relaxed_timeout'] = bool(enabled)
        if self.controller.harness is not None:
            self.controller.harness.set_pour_relaxed_timeout(bool(enabled))
        if self.controller.running:
            self.controller.log('倒苏打水高点放宽兜底（J6 ≥ 1.1 累计 6 s）已' + ('开启' if enabled else '关闭（恢复原严格峰值判据）'))

    def enable_leader_can(self):
        if self.busy or self.controller.running or self.controller.motion is not None:
            return
        from x1_data_collection.can_setup import enable_can
        arms = self.controller.source.config['arms']
        self.worker('enable_can', lambda: enable_can(arms))

    def update_expo_online(self, outcome):
        rollout_path = self.controller.latest_rollout
        if not rollout_path or not Path(rollout_path).is_dir():
            W.QMessageBox.warning(self, 'EXPO 在线更新', '尚未找到最近完成的 Rollout 记录，请先勾选“记录 Rollout”并完成一次运行。')
            return
        expo_dir = ROOT / 'outputs/expo_ft_assessment'
        work_dir = Path(self.settings.get('expo_online_work_dir', str(expo_dir / 'online_run')))
        warmstart = work_dir / 'editor.pt' if (work_dir / 'editor.pt').is_file() else expo_dir / 'offline_model/editor.pt'
        args = [
            self.settings['policy_python'], '-m', 'x1_inference.expo.online',
            '--work-dir', str(work_dir),
            '--offline-replay', str(expo_dir / 'replay_v2'),
            '--encoder', str(expo_dir / 'offline_model/resnet18.pth'),
            '--warmstart', str(warmstart),
            '--publish-to', str(expo_dir / 'offline_model/editor.pt'),
            '--rollout-dir', str(rollout_path),
            '--manual-outcome', outcome,
            '--updates', '10',
            '--utd', '10',
        ]
        env = os.environ.copy()
        openpi_root = Path(self.settings.get('openpi_root', str(ROOT / 'third_party/openpi')))
        extra_paths = [str(ROOT), str(openpi_root / 'src'), str(openpi_root / 'packages/openpi-client/src')]
        env['PYTHONPATH'] = ':'.join(extra_paths + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))

        def run_update():
            result = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
            if result.returncode:
                tail = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else '在线更新失败'
                raise ValueError(tail)
            return json.loads(result.stdout)

        self.worker('expo_online_update', run_update)

    def replay_expo(self):
        directory = ROOT / 'outputs/expo_ft_assessment/candidates'
        filename, _ = W.QFileDialog.getOpenFileName(self, '选择离线抓取目标窗口', str(directory), '抓取目标窗口 (*.npz)')
        if not filename:
            return
        args = [self.settings['policy_python'], '-m', 'x1_inference.expo.preview', filename]
        if self.expo_preview.isChecked() or self.expo_live.isChecked():
            args.append('--expo')

        def replay():
            result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=90)
            if result.returncode:
                raise ValueError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else '离线回放失败')
            return json.loads(result.stdout)

        self.worker('expo_replay', replay)

    def harness_action(self, action):
        try:
            action()
        except Exception as exc:
            W.QMessageBox.warning(self, '阶段状态机', str(exc))
        self.refresh()

    def refresh_harness(self, state, required=False):
        from .stage_tracker import STAGES
        info = state.get('harness')
        active = bool(info) and state['running'] and not info.get('single_stage')
        for button in (self.harness_prev, self.harness_next):
            button.setEnabled(active)
        self.harness_ack.setEnabled(bool(info and info['alarms']))
        if not info:
            self.harness_label.setText('当前模型自动使用阶段提示词' if required else
                                       '已勾选，开始推理后生效' if self.harness_check.isChecked() else '未启用')
            self.harness_label.setStyleSheet('')
            return
        steps = ' → '.join(('<b>%s</b>' if name == info['stage'] else '%s') % self.STAGE_TITLES[name].split('（')[0]
                           for name in STAGES)
        shown_prompt = state.get('active_prompt') or info['prompt']
        if info['stage'] == 'grasp_soda_and_cup':
            latch = (
                f" · 左手{'已抓' if info.get('left_grasped') else '未抓'}"
                f" / 右手{'已抓' if info.get('right_grasped') else '未抓'}"
            )
        elif info['stage'] == 'place_soda_and_cup':
            latch = (
                f" · 左手{'已松' if info.get('left_released') else '持握'}"
                f" / 右手{'已松' if info.get('right_released') else '持握'}"
            )
        else:
            latch = ''
        text = (f"{steps}<br>当前：<b>{self.STAGE_TITLES[info['stage']]}</b> · 本阶段 {info['seconds_in_stage']:.1f} s"
                f"{latch}"
                f"{' · 已完成' if info['finished'] else ''}{'' if state['running'] else ' · 本次已结束'}"
                f"<br>提示词：<code>{shown_prompt}</code>")
        teleop = state.get('teleop_right')
        if self.grasp_teleop_check.isChecked() and state['running'] and state['mode'] == 'live':
            if info['stage'] == 'grasp_soda_and_cup':
                detail = ''
                if teleop:
                    detail = f" · {teleop.get('state', '')}" + (f"（{teleop['reason']}）" if teleop.get('reason') else '')
                text += (f"<br><span style='color:#16794b'><b>🎮 右臂人工接管中（左主臂抓取塑料杯并抬升）{detail}</b></span>")
            else:
                text += "<br><span style='color:#2c5aa0'><b>🤖 双臂策略自动执行中（进入“双臂抓取”阶段自动切换主臂控右臂）</b></span>"
        if info['alarms']:
            text += ''.join(f"<br><span style='color:#af343e'><b>⚠ {a['message']}</b></span>" for a in info['alarms'])
        self.harness_label.setText(text)

    def _format_prompt_html(self, text):
        from html import escape
        text = str(text or '')
        for prefix in ('Advantage: positive. ', 'Advantage: negative. '):
            if text.startswith(prefix):
                color = '#16794b' if 'positive' in prefix else '#b45309'
                return f"<span style='color:{color}'><b>{escape(prefix)}</b></span>{escape(text[len(prefix):])}"
        return escape(text)

    def refresh_live_prompt(self, state, stage_arms, selected, local_mode):
        info = state.get('harness')
        meta = state.get('metadata') if state.get('policy_connected') else {}
        if state['running']:
            prompt_text = state.get('active_prompt') or (info['prompt'] if info else self.prompt.currentText())
            if info:
                title = self.STAGE_TITLES.get(info['stage'], info['stage'])
                count = f" · 第 {info['detail'].replace(' of ', '/')} 次" if info.get('detail') else ''
                header = f"<b>实时发送提示词</b> · <span style='color:#1d6fe2'><b>{title}{count}</b></span>（{info['seconds_in_stage']:.1f} s）"
            else:
                header = "<b>实时发送提示词</b>"
            style = ('QLabel { background:#eaf4ff; border-left:3px solid #1d6fe2; border-radius:4px; '
                     'padding:5px 8px; color:#0f2942; }')
        else:
            use_stage = bool(stage_arms) or self.harness_check.isChecked()
            start_stage = self.harness_start.currentData() or 'grasp_soda_and_cup'
            if use_stage:
                from x1_data_collection.stage_prompts import arm_from_prompt, stage_prompt
                arm = arm_from_prompt(self.prompt.currentText())
                base = stage_prompt(arm, start_stage, None)
                title = self.STAGE_TITLES.get(start_stage, start_stage)
                header = f"<b>待发提示词（起始：{title}）</b> · 运行中会随阶段实时更新"
            else:
                base = self.prompt.currentText().strip()
                header = "<b>待发提示词</b>"
            is_recap = bool(meta.get('recap')) if state.get('policy_connected') else bool(
                local_mode and selected and model_profile(selected).recap
            )
            prefix = ((meta.get('advantage_prefix') or 'Advantage: positive. ') if state.get('policy_connected')
                      else (model_profile(selected).advantage_prefix if local_mode and selected else ''))
            prompt_text = (prefix + base) if (is_recap and prefix and not base.startswith(prefix)) else base
            style = ('QLabel { background:#f4f6f9; border-left:3px solid #7a8fa6; border-radius:4px; '
                     'padding:5px 8px; color:#334155; }')
        html = f"{header}<br><code>{self._format_prompt_html(prompt_text)}</code>"
        if html != getattr(self, '_last_live_prompt_html', None):
            self.live_prompt_label.setText(html)
            self._last_live_prompt_html = html
        if style != getattr(self, '_last_live_prompt_style', None):
            self.live_prompt_label.setStyleSheet(style)
            self._last_live_prompt_style = style

    def compare_demonstration(self):
        try:
            from .scene import SceneDialog
            dialog=SceneDialog(self.controller.source,self.prompt.currentText(),self)
            self.scene_dialog=dialog
            dialog.show()
        except Exception as exc:W.QMessageBox.warning(self,'对比示教',str(exc))

    def move_lift(self):
        if self.busy or self.controller.running or self.controller.motion is not None:return
        reference=self.settings.get('lift_reference_m',.304)
        text=(f'将升降移动至采集参考高度 {reference:.3f} m。\n'
              '会切换/复用 SDK 控制模式，仅发送升降目标；不归零双臂或操作夹爪。\n'
              '请确认升降行程与桌面、双臂之间无障碍。暂停可请求中止，完成后保持停止。是否执行？')
        if W.QMessageBox.question(self,'升降至采集高度',text,W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)!=W.QMessageBox.Yes:return
        self.capture_options();self.preparation_cancel=threading.Event()
        self.worker('lift_move',lambda:self.controller.move_lift_to_reference(self.preparation_cancel))

    def move_initial_pose(self):
        if self.busy or self.controller.running or self.controller.motion is not None or self.auto_connect:
            return
        try:
            name, profile = profile_for_task(self.prompt.currentText())
            left = ', '.join(f'{q:.4f}' for q in profile['joints']['left'])
            right = ', '.join(f'{q:.4f}' for q in profile['joints']['right'])
            text = (f'任务：{profile["prompt"]}\n来源：训练 episode_{profile["episode_index"]:06d} 第 0 帧\n\n'
                    f'左臂 J1–J6（rad）：[{left}]\n右臂 J1–J6（rad）：[{right}]\n\n'
                    f'将移动双臂关节，到位后自动缓慢关闭左右夹爪（升降保持原样；请确认双爪未握持物品）。关节速度上限 {SPEED_RAD_S:g} rad/s，'
                    f'加速度上限 {ACCEL_RAD_S2:g} rad/s²（更低的机器人配置限值仍生效）。\n'
                    f'若左臂 J3 实测超出零位上限不超过 {J3_RECOVERY_MAX_EXCESS_RAD:g} rad，'
                    '将先小步回退 J3，待反馈稳定后再移动双臂。\n'
                    '这是关节插值路径，请确认双臂运动范围内没有障碍物；暂停可中断。\n'
                    '到位后保持停止，再手动开始推理。是否执行？')
            if W.QMessageBox.question(self, '移至训练初始姿态', text,
                    W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No) != W.QMessageBox.Yes:
                return
            self.capture_options()
            self.preparation_cancel = threading.Event()
            token = self.preparation_cancel
            self.worker('initial_pose', lambda: self.controller.move_to_training_initial(profile, token))
        except Exception as exc:
            W.QMessageBox.warning(self, '训练初始姿态', str(exc))

    def return_to_pour_start(self):
        if self.busy or self.controller.running or self.controller.motion is not None or self.auto_connect:
            return
        try:
            plan_info = self.controller.preview_return_to_pour_start()
            if plan_info.get('already_at_target'):
                idx = self.harness_start.findData('pour_soda_water')
                if idx >= 0:
                    self.harness_start.setCurrentIndex(idx)
                with self.controller.lock:
                    self.controller.message = '双臂已在倒水起点姿态附近，已自动将起始阶段切到“抬升倒苏打水”'
                W.QMessageBox.information(
                    self,
                    '回到倒水起点姿态',
                    f'{plan_info["reason"]}\n\n无需移动双臂，已将起始阶段自动切换为“抬升倒苏打水”。',
                )
                self.refresh()
                return

            mode_title = ('原路反向回放（安全退回刚才路径）' if plan_info['mode'] == 'reverse_replay'
                          else '平滑关节插值（非原路回放，请确认路径无障碍）')
            left = ', '.join(f'{q:.4f}' for q in plan_info['target']['left'])
            right = ', '.join(f'{q:.4f}' for q in plan_info['target']['right'])
            warnings = []
            rg = plan_info.get('right_gripper')
            lg = plan_info.get('left_gripper')
            if rg is not None and 0.15 <= rg <= 0.65:
                warnings.append(
                    f'⚠ 检测到右夹爪开度 {rg:.2f}（可能仍抓着塑料杯），如需取杯请先点“松开右夹爪（手扶取杯）”！'
                )
            if lg is not None and lg > 0.70:
                warnings.append(f'提示：左夹爪当前较张开（{lg:.2f}），本操作不会控制左夹爪。')
            warning_block = ('\n\n' + '\n'.join(warnings)) if warnings else ''
            text = (
                f'模式：{mode_title}\n'
                f'说明：{plan_info["reason"]}\n'
                f'目标来源：{plan_info["source_rollout"]}\n'
                f'路径点数：{plan_info["waypoint_count"]} 个 · 预计用时：约 {plan_info["duration_s"]:.1f} 秒\n\n'
                f'目标左臂（rad）：[{left}]\n'
                f'目标右臂（rad）：[{right}]'
                f'{warning_block}\n\n'
                f'仅缓慢移动双臂关节（速度上限 {SPEED_RAD_S:g} rad/s，加速度上限 {ACCEL_RAD_S2:g} rad/s²）；\n'
                '左夹爪保持原样（继续握住苏打水瓶/罐），右夹爪与升降台不动。\n'
                '请确认桌面及双臂回退路径无障碍，按 Esc 或暂停可随时中断。\n'
                '到位后保持停止，并自动将起始阶段切换为“抬升倒苏打水”。是否执行？'
            )
            if W.QMessageBox.question(self, '回到倒水起点姿态（场景复原）', text,
                    W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No) != W.QMessageBox.Yes:
                return
            self.capture_options()
            self.preparation_cancel = threading.Event()
            token = self.preparation_cancel
            self.worker('pour_reset', lambda: self.controller.return_to_pour_start(plan_info, token))
        except Exception as exc:
            W.QMessageBox.warning(self, '回到倒水起点姿态', str(exc))

    def release_right_gripper(self):
        if self.busy or self.controller.running or self.controller.motion is not None or self.auto_connect:
            return
        try:
            text = (
                '请先用手扶住杯子！\n\n'
                '本操作仅缓慢松开右夹爪（目标开度 0.90），\n'
                '左夹爪保持夹紧苏打水瓶/罐，双臂关节与升降台完全不动。\n'
                '按 Esc 或暂停可随时中断。是否执行？'
            )
            if W.QMessageBox.question(self, '松开右夹爪（手扶取杯）', text,
                    W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No) != W.QMessageBox.Yes:
                return
            self.capture_options()
            self.preparation_cancel = threading.Event()
            token = self.preparation_cancel
            self.worker('right_gripper_open', lambda: self.controller.release_right_gripper(token))
        except Exception as exc:
            W.QMessageBox.warning(self, '松开右夹爪', str(exc))

    def pause(self):
        self.preparation_cancel.set()
        self.auto_connect = False
        self.controller.cancelled.set()  # Immediate even while a UI operation is running.
        # Closing a websocket and waiting for SDK cleanup must stay off the Qt thread.
        threading.Thread(target=self.controller.pause, daemon=True).start()
        self.refresh()

    def refresh_checkpoints(self):
        selected = self.checkpoint.currentData() or self.settings.get('checkpoint')
        self.checkpoint.clear()
        for path in checkpoints(self.settings['weights_root']):
            family = model_profile(path).label if is_known_profile(path) else path.parent.name
            self.checkpoint.addItem(f'{family} · {path.name} 步', str(path))
        if selected and self.checkpoint.findData(selected) >= 0:
            self.checkpoint.setCurrentIndex(self.checkpoint.findData(selected))
        if not self.checkpoint.count():
            self.checkpoint.addItem('暂无已完成同步的检查点', None)
        self.checkpoint.setToolTip(self.settings['weights_root'])

    def browse_checkpoint(self):
        folder = W.QFileDialog.getExistingDirectory(self, '选择 X1 检查点目录', self.settings['weights_root'])
        if not folder:
            return
        path = str(Path(folder).resolve())
        if not checkpoint_available(path):
            W.QMessageBox.warning(self, '检查点不完整', '需要 model.safetensors 与对应的校验清单')
            return
        index = self.checkpoint.findData(path)
        if index < 0:
            self.checkpoint.addItem(f'{Path(path).parent.name} · {Path(path).name} 步', path)
            index = self.checkpoint.count() - 1
        self.checkpoint.setCurrentIndex(index)

    def start_server(self):
        self.capture_options()
        self.preparation_cancel = threading.Event()
        checkpoint = self.checkpoint.currentData()
        settings = deepcopy(self.settings)
        self.worker('server', lambda: self.service.start(settings, checkpoint, self.preparation_cancel))

    def preload_model(self):
        """Warm the model service in the background; never connects the robot or the policy client."""
        if (self.busy or self.exiting or not self.settings.get('preload_model', True) or
                self.service_mode.currentData() != 'local' or not local_endpoint(self.settings['endpoint'])):
            return
        checkpoint = self.checkpoint.currentData()
        if not checkpoint or self.service.snapshot()['alive'] or listening(self.settings['endpoint']):
            return
        self.capture_options()
        self.preparation_cancel = threading.Event()
        settings = deepcopy(self.settings)
        token = self.preparation_cancel
        self.controller.log('后台预加载模型：' + Path(checkpoint).name)
        self.worker('preload', lambda: self.service.start(settings, checkpoint, token))

    def stop_server(self):
        if self.busy or self.controller.running or self.exiting:
            return
        self.auto_connect = False
        endpoint = self.endpoint.text().strip()
        owned = self.service.snapshot()['alive']

        def stop():
            self.controller.disconnect_policy()
            if owned:
                self.service.stop()
            else:
                stop_managed_service(endpoint)
        self.worker('server_stop', stop)

    def edit_settings(self):
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec_() != W.QDialog.Accepted:
            return
        try:
            value = dialog.value(self.settings)
            controller = Controller(value)
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(self.settings_path, value)
            self.controller = controller
            self.settings = value
            self.duration_spin.setValue(round(value['duration_s']))
            self.last_preview.clear()
            self.refresh_checkpoints()
            self.refresh()
        except Exception as exc:
            W.QMessageBox.warning(self, '推理设置', str(exc))

    def open_folder(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

    def open_editor(self):
        try:
            from x1_data_collection.core import load_config
            from x1_data_collection.tasks import DEFAULT_TASK_EN, recording_root
            from x1_data_collection.trajectory_editor import launch_editor

            cfg_path = self.settings.get('collection_config')
            cfg = load_config(cfg_path) if cfg_path and Path(cfg_path).is_file() else load_config()
            launch_editor(str(recording_root(cfg, cfg.get('default_task', DEFAULT_TASK_EN))))
        except Exception as exc:
            W.QMessageBox.warning(self, '剪辑台启动失败', str(exc))

    def open_rollouts(self):
        if self.rollout_dialog and self.rollout_dialog.isVisible():
            self.rollout_dialog.refresh_list(self.controller.latest_rollout)
            self.rollout_dialog.raise_()
            self.rollout_dialog.activateWindow()
            return
        self.rollout_dialog = RolloutDialog(self.settings['rollout_root'], self,
                                           self.controller.latest_rollout)
        self.rollout_dialog.show()

    def refresh(self):
        state = self.controller.snapshot()
        running = state['running']
        source = self.controller.source
        service = self.service.snapshot()
        local_mode = self.service_mode.currentData() == 'local'
        idle = not self.busy and not running and not self.exiting and not self.auto_connect
        self.connect_btn.setEnabled(idle and not source.connected)
        self.disconnect_btn.setEnabled(idle and source.connected)
        self.policy_btn.setEnabled(idle)
        self.policy_btn.setText('断开策略服务' if state['policy_connected'] else '连接策略服务')
        self.endpoint.setEnabled(idle and not state['policy_connected'] and not service['alive'])
        self.settings_btn.setEnabled(idle and not source.connected and not state['policy_connected'] and
                                     (not self.server or self.server.poll() is not None))
        self.serve_btn.setEnabled(idle and bool(self.checkpoint.currentData()) and
                                 not state['policy_connected'] and local_mode and
                                 (not self.server or self.server.poll() is not None))
        endpoint = self.endpoint.text().strip()
        managed_listener = local_mode and managed_service_units(endpoint) and listening(endpoint)
        self.stop_server_btn.setEnabled(not self.busy and not running and not self.exiting
                                        and bool(service['alive'] or managed_listener))
        for widget in (self.prompt, self.sides, self.live, self.rtc, self.duration_spin, self.record_rollouts,
                       self.harness_check, self.harness_start, self.harness_pause, self.cup_grasp,
                       self.grasp_teleop_check, self.enable_can_btn,
                       self.bkfs_mode_combo, self.bkfs_vision_combo, self.bkfs_bimanual_pour, self.bkfs_standoff, self.bkfs_handoff,
                       self.bkfs_live_track,
                       self.bkfs_cup_x, self.bkfs_cup_y, self.bkfs_cup_z, self.bkfs_detect_btn, self.bkfs_nominal_btn,
                       self.bkfs_pour_dx, self.bkfs_pour_dy, self.bkfs_pour_dz, self.bkfs_pour_reset_btn,
                       self.expo_preview, self.expo_live, self.expo_beta, self.expo_explore, self.expo_replay,
                       self.expo_update_auto, self.expo_update_ok, self.expo_update_fail):
            widget.setEnabled(idle)
        bkfs_mode = self.bkfs_mode_combo.currentData() or 'off'
        # Allow turning BKFS off mid-run safely (matches EXPO live fallback).
        self.bkfs_mode_combo.setEnabled(idle or (running and bkfs_mode != 'off'))
        bkfs_report = state.get('bkfs')
        bkfs_track = state.get('bkfs_track')
        if running and isinstance(bkfs_track, dict):
            tracked_cup = bkfs_track.get('cup_xyz_m')
            if isinstance(tracked_cup, (list, tuple)) and len(tracked_cup) == 3:
                for spin, val in zip((self.bkfs_cup_x, self.bkfs_cup_y, self.bkfs_cup_z), tracked_cup):
                    if abs(spin.value() - float(val)) > 5e-4:
                        spin.blockSignals(True)
                        spin.setValue(float(val))
                        spin.blockSignals(False)
            if bkfs_track.get('t_color_lift') is not None:
                self.bkfs_t_color_lift = bkfs_track['t_color_lift']
        track_suffix = (
            f" ｜ {bkfs_track.get('status_text')}"
            if running and isinstance(bkfs_track, dict) and bkfs_track.get('status_text')
            else ''
        )
        if running and isinstance(bkfs_report, dict):
            if bkfs_report.get('active'):
                rtc_tag = f" · RTC 冻结 {bkfs_report.get('rtc_frozen', 0)} 步" if bkfs_report.get('rtc_applied') else ' · 无参考'
                self.bkfs_status_label.setText(
                    f"运行中：{bkfs_report.get('mode')} · {bkfs_report.get('stage')}/{bkfs_report.get('phase')} · "
                    f"末帧误差 {bkfs_report.get('end_err_cm', 0.0):.2f} cm · DGN {bkfs_report.get('dgn_ms', 0.0):.2f} ms{rtc_tag}{track_suffix}"
                )
                self.bkfs_status_label.setStyleSheet('color:#0f5132; font-weight:600; font-size:12px;')
            else:
                self.bkfs_status_label.setText(
                    f"BKFS 待机（当前阶段 {bkfs_report.get('stage', '—')} 不注入引导 · 原策略直通）{track_suffix}"
                )
                self.bkfs_status_label.setStyleSheet('color:#475569; font-size:12px;')
        elif self.bkfs_detect_info is not None:
            d = self.bkfs_detect_info
            c = d['cup_xyz_m']
            from .bkfs_depth import format_perception_tag
            btag = format_perception_tag(
                str(d.get('depth_backend', 'raw_dabai')),
                d.get('lingbot_ms'),
                loc_mode=str(d.get('loc_mode', '')),
                yolo_ms=d.get('yolo_ms'),
                yolo_conf=d.get('yolo_conf'),
            )
            self.bkfs_status_label.setText(
                f"深度目标定位 [{btag}]：({c[0]:.3f}, {c[1]:+.3f}, {c[2]:.3f}) m · 桌面 Z={d['table_z_m']:.3f} m · "
                f"半径 {d['radius_cm']:.1f} cm · 高 {d['height_cm']:.1f} cm · {d['point_count']} 点"
            )
            self.bkfs_status_label.setStyleSheet('color:#0f5132; font-size:12px;')
        elif bkfs_mode != 'off':
            if self.bkfs_live_track.isChecked():
                v_label = 'LingBot+YOLO26' if (self.bkfs_vision_combo.currentData() or 'lingbot_yolo26') != 'lingbot' else '单纯 LingBot'
                self.bkfs_status_label.setText(
                    f"BKFS 已就绪（{bkfs_mode}）· 运行中将由 {v_label} 4 Hz 实时目标追踪（如需手动核对可点「深度目标定位」）"
                )
            else:
                self.bkfs_status_label.setText(
                    f"BKFS 已就绪（{bkfs_mode}）· 目标 ({self.bkfs_cup_x.value():.3f}, {self.bkfs_cup_y.value():+.3f}, "
                    f"{self.bkfs_cup_z.value():.3f}) m"
                )
            self.bkfs_status_label.setStyleSheet('color:#0f5132; font-size:12px;')
        else:
            self.bkfs_status_label.setText('BKFS 未启用；开启并勾选「运行中实时目标追踪」即可自动实时目标定位（仅手动点「深度目标定位」时叠加绿十字）')
            self.bkfs_status_label.setStyleSheet('color:#475569; font-size:12px;')
        self._update_bkfs_head_overlay()
        selected = self.checkpoint.currentData()
        stage_arms = (self.controller.metadata.get('stage_arms', ()) if state['policy_connected'] else
                      model_profile(selected).stage_arms if local_mode and selected else ())
        self.expo_preview.setEnabled(idle or (running and state['mode'] == 'preview' and self.expo_preview.isChecked()))
        self.expo_live.setEnabled(idle or (running and state['mode'] == 'live' and self.expo_live.isChecked()))
        self.expo_explore.setEnabled(idle or (running and state['mode'] == 'live' and self.expo_live.isChecked()))
        has_rollout = bool(state['rollout_path'] and not state['rollout_recording'])
        for btn in (self.expo_update_auto, self.expo_update_ok, self.expo_update_fail):
            btn.setEnabled(idle and has_rollout)
        self.harness_check.setEnabled(idle and not stage_arms)
        self.harness_single.setEnabled(idle and (bool(stage_arms) or self.harness_check.isChecked()))
        self.refresh_harness(state, required=bool(stage_arms))
        self.refresh_live_prompt(state, stage_arms, selected, local_mode)
        if state['rollout_path']:
            name = Path(state['rollout_path']).name
            label = '正在记录' if state['rollout_recording'] else '已结束，请回看标注'
            if state['rollout_error']:
                label = '保存异常：' + state['rollout_error']
            self.rollout_status.setText(f'{label}\n{name}')
        for widget in (self.checkpoint, self.browse_btn, self.refresh_btn):
            widget.setEnabled(idle and not state['policy_connected'] and not service['alive'] and local_mode)
        self.service_mode.setEnabled(idle and not state['policy_connected'] and not service['alive'])
        self.prepare_btn.setEnabled(idle)
        self.initial_pose_btn.setEnabled(idle and self.controller.motion is None)
        self.pour_reset_btn.setEnabled(idle and self.controller.motion is None)
        self.release_right_gripper_btn.setEnabled(idle and self.controller.motion is None)
        self.lift_move_btn.setEnabled(idle and self.controller.motion is None)
        self.scene_btn.setEnabled(not self.exiting)
        lift=self.controller.lift_report
        if lift:
            self.lift_status.setStyleSheet('color:#a56800' if lift.get('warning') else 'color:#207451')
            if lift.get('status')=='ok':
                self.lift_status.setText(f"升降 {lift['position_m']:.4f} m · 参考 {lift['reference_m']:.3f} m · 偏差 {lift['delta_m']*1000:+.1f} mm"+
                    (' · 已确认本次偏差' if lift.get('confirmed') else ' · 请对齐或确认' if lift.get('warning') else ''))
            else:self.lift_status.setText('升降高度未知：'+lift.get('error','读取失败'))
        ready = False
        try:
            dimension, side = contract(state['metadata']) if state['metadata'] else (14, None)
            measured, _ = source.state(('left', 'right') if dimension == 14 else (side,))
            with source.store.lock:
                source.store.camera_samples(time.time_ns())
            ready = True
            measured_values = dict(zip(range(14) if dimension == 14 else
                                       range(0 if side == 'left' else 7, 7 if side == 'left' else 14), measured))
        except Exception as exc:
            measured_values = {}
            health_hint = str(exc)
        self.once_btn.setEnabled(idle and ready and state['policy_connected'])
        self.run_btn.setEnabled(idle and ready and state['policy_connected'])
        self.pause_btn.setEnabled(running or self.busy or self.auto_connect or self.controller.motion is not None)
        self.connection.setText(('● 三相机已连接' if source.connected else '● 相机未连接') +
                               ('  /  策略已连接' if state['policy_connected'] else '  /  策略未连接'))
        self.status.setText('正在关闭并清理连接…' if self.exiting else state['message'] +
                            (f"\n已连续拒绝 {state['consecutive_rejections']}/{state['max_consecutive_rejections']}"
                             if running or state.get('consecutive_rejections',0) else '') +
                            ('' if ready or running or (self.busy and state['mode'] in ('initial_pose', 'pour_reset', 'right_gripper_open')) else '\n' + health_hint))
        self.status.setStyleSheet('color:#af343e' if state['error'] else
                                 'color:#99621d' if state['message'].startswith('等待合法解') or
                                 state.get('consecutive_rejections',0) else 'color:#176b59')
        self.server_state.setText(service['detail'])
        for key, pane in self.cameras.items():
            with source.store.lock:
                items = source.store.history.get('camera/' + key, ())
                meta, payload = items[-1] if items else ({}, None)
            if payload and meta.get('aligned_timestamp_ns') != self.last_preview.get(key):
                try:
                    pane.show_data(payload)
                    self.last_preview[key] = meta['aligned_timestamp_ns']
                except ValueError as exc:
                    pane.health.setText(str(exc))
            if meta:
                age = (time.time_ns() - meta['aligned_timestamp_ns']) / 1e6
                with source.store.lock:
                    stamps = [m['aligned_timestamp_ns'] for m, _ in source.store.history.get('camera/' + key, ())]
                hz = (len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0
                if age > source.config['camera_max_age_s'] * 1000 or not source.connected:
                    hz = 0
                pane.health.setText(f'{hz:.1f} FPS · {age:.0f} ms' + (' · 已断开' if not source.connected else ''))
            else:
                pane.health.setText('等待有效图像' if source.connected else '未连接')
        prediction = state['prediction']
        targets = {}
        if prediction:
            start = 0 if prediction['dimension'] == 14 or prediction['side'] == 'left' else 7
            targets = dict(zip(range(start, start + prediction['dimension']), prediction['actions'][0]))
            if state.get('rtc'):
                self.chunk_info.setText(f"当前块剩余 {len(prediction['actions'])} × {prediction['dimension']}；RTC 按时间轴执行，"
                                        '新块到达后接续，缓冲不足时保持当前目标。目标列显示当前块的首个可执行行。')
            else:
                self.chunk_info.setText(f"最近序列 {len(prediction['actions'])} × {prediction['dimension']}；"
                                        f"实机每次最多执行前 {self.settings['execute_steps']} 帧，再重新观测。目标列显示序列首帧。")
        else:
            self.chunk_info.setText('等待策略动作；关节单位 rad，夹爪为 0–1 比例')
        teleop_right = state.get('teleop_right') or {}
        for row in range(14):
            side = 'left' if row < 7 else 'right'
            applied = state['applied'].get(side, [])
            if side == 'right' and not applied and teleop_right.get('engaged') and teleop_right.get('last_command'):
                applied = teleop_right['last_command']
            values = [measured_values.get(row), targets.get(row),
                targets[row] - measured_values[row] if row in targets and row in measured_values else None,
                applied[row % 7] if row % 7 < len(applied) else None]
            for col, value in enumerate(values, 1):
                self.table.item(row, col).setText('—' if value is None else f'{value:.4f}')
        self.metrics['requests'].setText(f"推理次数\n{state['requests']}")
        self.metrics['latency'].setText('推理耗时\n' + ('—' if state['latency_ms'] is None else f"{state['latency_ms']:.0f} ms"))
        self.metrics['elapsed'].setText(f"任务耗时\n{state['elapsed_s']:.1f} / {state['duration_s']:.0f} 秒")
        rtc = state.get('rtc')
        if rtc:
            delay = '—' if rtc['delay_steps'] is None else f"{rtc['delay_steps']}"
            buffer = '—' if rtc['buffer_rows'] is None else f"{rtc['buffer_rows']}"
            schedule = '立即重规划' if rtc['immediate'] else f"间隔 {rtc['execute_steps']} 步"
            blend = f" · 混合 {rtc['blend_steps']} 步" if rtc['blend_steps'] is not None else ''
            mode = '无参考流水线' if rtc['method'] == 'none' else f"RTC {rtc['method']}"
            self.metrics['rtc'].setText(f"{mode} · H={rtc['horizon']} · 延迟 {delay} 步 · {schedule}{blend}\n"
                                        f"缓冲 {buffer} 行 · 欠载 {rtc['underruns']} 次 · 拒绝 {rtc['rejected']} · 丢弃 {rtc['dropped']}")
            self.metrics['rtc'].setToolTip(
                f"观测有效期内可用 {rtc['usable_horizon']}/{rtc['horizon']} 步。"
                + (rtc['window_message'] or '按当前延迟估计，新动作块可在旧块用完前到达。')
                + (state.get('rtc_fallback_reason') or ''))
            self.metrics['rtc'].setStyleSheet('' if rtc['window_ok'] else 'background:#fff3dc;color:#99621d;')
        elif self.rtc.isChecked() and state['running'] and (state.get('harness') or {}).get('stage') == 'grasp_soda_and_cup':
            self.metrics['rtc'].setText('RTC 流水线\n双臂抓取阶段 · 同步执行')
            self.metrics['rtc'].setToolTip('离开双臂抓取阶段后恢复全双臂 RTC。')
            self.metrics['rtc'].setStyleSheet('')
        elif state['running'] and state.get('rtc_fallback_reason'):
            self.metrics['rtc'].setText('RTC 无法续接 · 同步执行中')
            self.metrics['rtc'].setToolTip(state['rtc_fallback_reason'])
            self.metrics['rtc'].setStyleSheet('background:#fff3dc;color:#99621d;')
        else:
            capability = self.controller.metadata.get('rtc') if state['policy_connected'] else None
            horizon = capability.get('action_horizon') if isinstance(capability, dict) else None
            if horizon is None and local_mode and selected and is_known_profile(selected):
                horizon = model_profile(selected).horizon
            title = f'RTC 流水线 · H={horizon}' if horizon else 'RTC 流水线'
            self.metrics['rtc'].setText(title + '\n未运行')
            self.metrics['rtc'].setToolTip('')
            self.metrics['rtc'].setStyleSheet('')
        text = '\n'.join(state['logs'])
        if self.server and self.server.poll() is not None:
            text += f"\n{service['detail']}\n服务日志：{service.get('log_path') or '暂无'}"
            if service.get('tail'):
                text += '\n' + service['tail']
        if text != self.last_logs:
            self.log.setPlainText(text)
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
            self.last_logs = text
        if state['policy_connected']:
            meta = state['metadata']
            recap_tag = ' · RECAP (+Advantage)' if meta.get('recap') else ''
            bkfs_tag = ' · BKFS' if (meta.get('bkfs') or {}).get('supported') else ''
            self.model_info.setText(f"quanta_x1 · {meta.get('dimension', '—')} 维 · absolute{recap_tag}{bkfs_tag} · "
                                    f"step {meta.get('step', '—')}\n{meta.get('checkpoint', self.settings['endpoint'])}")
        if self.auto_connect and not self.busy and not self.exiting:
            if not service['alive'] or time.monotonic() > self.auto_connect_deadline:
                self.auto_connect = False
                self.controller.message = '模型加载未完成：' + service['detail']
                self.controller.log(self.controller.message)
            elif service['stage'] == 'ready':
                self.auto_connect = False
                self.bind_expected_checkpoint()
                self.worker('policy_auto', self.connect_started_server)

    def closeEvent(self, event):
        if self.closed:
            self.timer.stop()
            event.accept()
            return
        event.ignore()
        if self.exiting:
            return
        self.exiting = True
        self.preparation_cancel.set()
        self.auto_connect = False
        self.controller.cancelled.set()
        if self.busy:
            return  # worker_done/failed retries close after the pending operation.
        def close():
            self.controller.close()
            self.service.stop()
        self.worker('close', close)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--offline', action='store_true', help='仅打开窗口，不自动连接设备（默认行为）')
    parser.add_argument('--rollouts', action='store_true', help='打开 Rollout 记录管理窗口')
    parser.add_argument('--settings-file', type=Path, help='使用并保存到独立推理配置文件')
    args = parser.parse_args()
    if args.settings_file is not None and not args.settings_file.is_file():
        parser.error('所选推理配置文件不存在')
    app = W.QApplication(sys.argv[:1])
    app.setApplicationName(TITLE)
    window = Window(settings_path=args.settings_file)
    if args.settings_file is not None:
        window.setWindowTitle(f'{TITLE} · {args.settings_file.stem}')
    window.show()
    if args.rollouts:
        window.open_rollouts()
    else:
        QtCore.QTimer.singleShot(300, window.preload_model)
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
