"""Policy lifecycle, bounded chunk execution, cancellation and run audit."""
from collections import deque
from copy import deepcopy
from itertools import count
import json
import math
import queue
import threading
import time
from uuid import uuid4
import numpy as np

from .core import (ROOT, ObservationSource, models, contract, validate_actions, base_robot_config,
                   checkpoint_matches, PredictionRejected, validate_execution_chunk, joint_inset_safety,
                   validate_measured_joints, command_frequency, interpolate_action)
from x1_data_collection.core import diagnostic_data
from .chunk_trajectory import TrackingReference, condition_chunk, fuse_rows, stage_entry_bridge
from .expo.reward import GraspReward
from .expo.selection import select_window
from .cup_grasp import MAX_SAMPLE_GAP_S
from .motion import MotionProcess
from .policy import PolicyClient
from .rollout import RolloutRecorder
from .height import check_lift
from .rtc import (Chunk, EXECUTION_TTL_MARGIN_S, RtcPipeline, STAGE_TAIL_S, StageTail,
                  configured_method, handover_jump)
from .harness import RIGHT_GRASP_TIMEOUT_S, StageHarness, arm_from_prompt


class Controller:
    def __init__(self, settings):
        self.settings = deepcopy(settings)
        self.source = ObservationSource(settings['collection_config'])
        self.source.configure_freshness(settings)
        self.arm_models = models()
        self.client = None
        self.metadata = {}
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.thread = None
        self.lift_report = None
        self.motion = None
        self.running = False
        self.message = '先连接三相机与策略服务，进行单次推理预览'
        self.error = ''
        self.logs = deque(maxlen=200)
        self.prediction = None
        self.applied = {}
        self.last_gripper_targets = {}
        self.requests = 0
        self.commands = 0
        self.latency_ms = None
        self.log_file = None
        self.started_at = None
        self.ended_at = None
        self.stop_reason = ''
        self.mode = 'idle'
        self.deadline_timer = None
        self.rollout = None
        self.latest_rollout = None
        self.rtc = None
        self.rtc_tick = 0
        self.teleop_right_status = None
        self.rtc_fallback_reason = None
        self.consecutive_rejections = 0
        self.joint_limit_safety = None
        self.harness = None
        self.harness_thread = None
        self.harness_stop = threading.Event()
        self.active_prompt = ''
        self.bkfs_report = None
        self.bkfs_tracker = None
        self.bkfs_track_status = None

    def log(self, message, **data):
        with self.lock:
            self.logs.append(time.strftime('%H:%M:%S') + '  ' + message)
            if self.log_file:
                try:
                    with self.log_file.open('a') as out:
                        out.write(json.dumps(dict(time_ns=time.time_ns(), message=message, **data),
                                             ensure_ascii=False, allow_nan=False) + '\n')
                except OSError as exc:
                    self.error = '运行日志写盘失败：' + str(exc)
                    self.cancelled.set()
            if self.rollout and not self.rollout.closed:
                self.rollout.event('runtime_log', message=message, **data)

    def recording_failed(self, reason, expected_event):
        # Never block a sensor receiver or the disk writer on SDK/socket cleanup.
        with self.lock:
            if self.cancelled is not expected_event or not self.running:
                return
            self.error = str(reason)
        self.pause(str(reason), expected_event=expected_event)

    def connect_policy(self, cancelled=None):
        if self.running:
            raise RuntimeError('请先暂停推理')
        self.disconnect_policy()
        client = PolicyClient(self.settings['endpoint'], self.settings['response_timeout_s'])
        try:
            contract(client.metadata)
            if not checkpoint_matches(client.metadata, self.settings.get('expected_checkpoint')):
                raise ValueError('策略服务实际加载的权重与所选检查点不一致；请先停止旧服务')
            rtc_cap = client.metadata.get('rtc') or {}
            if (self.settings.get('p0_field_revision') and rtc_cap.get('supported')
                    and configured_method(self.settings, rtc_cap) == 'inpaint'
                    and not rtc_cap.get('soft_inpaint')):
                raise ValueError('当前策略服务未加载软掩码 inpaint，请重启新版策略服务')
            expected = self.settings.get('expected_server_instance')
            if expected and client.metadata.get('server_instance') != expected:
                raise ValueError('服务实例与本窗口启动的进程不一致；已拒绝连接')
            with self.lock:
                if cancelled is not None and cancelled.is_set():
                    raise RuntimeError('已取消策略连接')
                self.client = client
                self.metadata = client.metadata
                self.message = '策略服务已连接，可以单次预览'
                self.error = ''
        except Exception:
            client.close()
            raise
        self.log('策略服务已连接', metadata=self.metadata)

    def disconnect_policy(self):
        with self.lock:
            client, self.client = self.client, None
        if client:
            client.close()

    def move_to_training_initial(self, profile, cancelled):
        from .initial_pose import InitialPoseProcess, MAX_DURATION_S, validate_profile
        validate_profile(profile)
        with self.lock:
            if self.running or self.motion is not None or (self.thread and self.thread.is_alive()):
                raise RuntimeError('请先停止推理并等待实机进程清理')
            if self.rollout and self.rollout.thread.is_alive():
                raise RuntimeError('请等待 Rollout 完成保存')
            self.cancelled = cancelled
            self.error = ''
            self.mode = 'initial_pose'
            self.harness = None
            self.rtc = None
            self.prediction = None
            self.applied = {}
            self.requests = self.commands = self.consecutive_rejections = 0
            self.started_at = self.ended_at = self.latency_ms = None
            self.message = '正在准备训练初始姿态；双臂关节缓慢移动'
            self.log_file = ROOT / 'x1_inference/logs' / (time.strftime('initial-pose-%Y%m%d-%H%M%S-') + uuid4().hex[:6] + '.jsonl')
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            self.motion = InitialPoseProcess()
        def audit(event):
            name = event.get('event')
            if name == 'initial_pose_progress':
                with self.lock:
                    self.message = f'移动到训练初始姿态：{event["elapsed_s"]:.1f} / {event["duration_s"]:.1f} 秒轨迹'
            elif name == 'initial_pose_settling':
                with self.lock:
                    self.message = (f'轨迹已走完，等待双臂到位 {event["elapsed_s"]:.1f} / {event["timeout_s"]:.1f} 秒'
                                    f' · 最大误差 {event["max_error_rad"]:.4f} rad')
            elif name in ('initial_pose_j3_recovery_started', 'initial_pose_j3_recovered'):
                with self.lock:
                    self.message = ('左臂 J3 正在低速回退并确认反馈' if name == 'initial_pose_j3_recovery_started'
                                    else '左臂 J3 反馈已稳定，开始规划训练初始姿态')
            elif name == 'initial_pose_grippers_close_started':
                with self.lock:
                    self.message = '双臂已到位，正在缓慢关闭左右夹爪'
            self.log('初始姿态执行事件', **event)
        self.motion.on_event = audit
        try:
            self.log('开始移动到训练初始姿态', profile=profile)
            self.motion.start(base_robot_config(self.source), ('left','right'),
                              dict(task_deadline_mono=time.monotonic()+MAX_DURATION_S, close_grippers=True), cancelled)
            result = self.motion.move(profile, cancelled, allow_j3_recovery=True, close_grippers=True)
            self.log('初始姿态实测验收', result=result)
            if not result.get('initial_pose_complete') or cancelled.is_set():
                raise RuntimeError('初始姿态移动未完成，保持停止')
            with self.lock:
                self.message = '双臂已到训练初始姿态且双爪已关闭；保持停止，可以重新观测后手动开始推理'
            return result
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
                self.message = str(exc) + '；保持停止'
            raise
        finally:
            self.motion.close()
            self.motion = None

    def preview_return_to_pour_start(self):
        from .stage_reset import build_pour_return_plan
        with self.lock:
            if self.running or self.motion is not None or (self.thread and self.thread.is_alive()):
                raise RuntimeError('请先停止推理并等待实机进程清理')
            if self.rollout and self.rollout.thread.is_alive():
                raise RuntimeError('请等待 Rollout 完成保存')
            latest = self.latest_rollout
        if not self.source.connected:
            raise RuntimeError('请先点击“连接三相机与 X1 状态”，读取当前双臂位置后再复原')
        state, _ = self.source.state(('left', 'right'), dtype=np.float64)
        current_joints = {'left': state[:6], 'right': state[7:13]}
        plan_info = build_pour_return_plan(
            current_joints,
            base_robot_config(self.source),
            rollout_path=latest,
            rollout_root=self.settings.get('rollout_root'),
            arm_models=self.arm_models,
        )
        plan_info['left_gripper'] = float(state[6])
        plan_info['right_gripper'] = float(state[13])
        return plan_info

    def return_to_pour_start(self, plan_info, cancelled):
        from .initial_pose import InitialPoseProcess, MAX_DURATION_S
        from .stage_reset import validate_waypoints
        waypoints = plan_info['waypoints']
        validate_waypoints(waypoints, self.arm_models)
        with self.lock:
            if self.running or self.motion is not None or (self.thread and self.thread.is_alive()):
                raise RuntimeError('请先停止推理并等待实机进程清理')
            if self.rollout and self.rollout.thread.is_alive():
                raise RuntimeError('请等待 Rollout 完成保存')
            self.cancelled = cancelled
            self.error = ''
            self.mode = 'pour_reset'
            self.harness = None
            self.rtc = None
            self.prediction = None
            self.applied = {}
            self.requests = self.commands = self.consecutive_rejections = 0
            self.started_at = self.ended_at = self.latency_ms = None
            mode_label = '原路反向回放' if plan_info.get('mode') == 'reverse_replay' else '平滑插值复原'
            self.message = f'正在准备回到倒水起点姿态（{mode_label}）；双臂缓慢移动，左右夹爪保持原样'
            self.log_file = ROOT / 'x1_inference/logs' / (time.strftime('pour-reset-%Y%m%d-%H%M%S-') + uuid4().hex[:6] + '.jsonl')
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            self.motion = InitialPoseProcess()

        def audit(event):
            name = event.get('event')
            if name == 'initial_pose_progress':
                with self.lock:
                    self.message = f'回到倒水起点姿态（{mode_label}）：{event["elapsed_s"]:.1f} / {event["duration_s"]:.1f} 秒'
            elif name == 'initial_pose_settling':
                with self.lock:
                    self.message = (f'复原轨迹已走完，等待双臂到位 {event["elapsed_s"]:.1f} / {event["timeout_s"]:.1f} 秒'
                                    f' · 最大误差 {event["max_error_rad"]:.4f} rad')
            elif name in ('initial_pose_j3_recovery_started', 'initial_pose_j3_recovered'):
                with self.lock:
                    self.message = ('左臂 J3 正在低速回退并确认反馈' if name == 'initial_pose_j3_recovery_started'
                                    else '左臂 J3 反馈已稳定，开始复原到倒水起点姿态')
            self.log('场景复原执行事件', **event)

        self.motion.on_event = audit
        try:
            self.log('开始回到倒水起点姿态', mode=plan_info.get('mode'), source_rollout=plan_info.get('source_rollout'),
                     waypoint_count=len(waypoints), duration_s=plan_info.get('duration_s'))
            self.motion.start(base_robot_config(self.source), ('left', 'right'),
                              dict(task_deadline_mono=time.monotonic() + MAX_DURATION_S), cancelled)
            result = self.motion.replay_waypoints(
                waypoints,
                cancelled,
                allow_j3_recovery=True,
                metadata=dict(source_rollout=plan_info.get('source_rollout'), mode=plan_info.get('mode')),
            )
            self.log('场景复原实测验收', result=result)
            if not result.get('initial_pose_complete') or cancelled.is_set():
                raise RuntimeError('回到倒水起点姿态未完成，保持停止')
            with self.lock:
                self.message = '双臂已回到倒水起点姿态；保持停止，已将起始阶段切到“抬升倒苏打水”，确认杯子后可开始推理'
            return result
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
                self.message = str(exc) + '；保持停止'
            raise
        finally:
            self.motion.close()
            self.motion = None

    def release_right_gripper(self, cancelled, *, target_ratio=0.90):
        from .initial_pose import InitialPoseProcess
        with self.lock:
            if self.running or self.motion is not None or (self.thread and self.thread.is_alive()):
                raise RuntimeError('请先停止推理并等待实机进程清理')
            if self.rollout and self.rollout.thread.is_alive():
                raise RuntimeError('请等待 Rollout 完成保存')
            self.cancelled = cancelled
            self.error = ''
            self.mode = 'right_gripper_open'
            self.message = '正在缓慢松开右夹爪（左夹爪与双臂关节不动）…'
            self.log_file = ROOT / 'x1_inference/logs' / (time.strftime('right-gripper-%Y%m%d-%H%M%S-') + uuid4().hex[:6] + '.jsonl')
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            self.motion = InitialPoseProcess()
        self.motion.on_event = lambda event: self.log('右夹爪松开事件', **event)
        try:
            self.log('开始松开右夹爪', target_ratio=target_ratio)
            self.motion.start(base_robot_config(self.source), ('right',),
                              dict(task_deadline_mono=time.monotonic() + 25.0, gripper_side='right'), cancelled)
            result = self.motion.open_right_gripper(cancelled, target_ratio=target_ratio)
            self.log('右夹爪松开验收', result=result)
            if not result.get('right_gripper_open_complete') or cancelled.is_set():
                raise RuntimeError('右夹爪松开未完成，保持停止')
            with self.lock:
                if result.get('already_open'):
                    self.message = f'右夹爪已处于张开状态（实测开度 {result["measured_ratio"]:.2f}）'
                else:
                    self.message = f'右夹爪已松开（实测开度 {result["measured_ratio"]:.2f}）；左夹爪与双臂关节保持原样'
            return result
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
                self.message = str(exc) + '；保持停止'
            raise
        finally:
            self.motion.close()
            self.motion = None

    def move_lift_to_reference(self,cancelled):
        with self.lock:
            if self.running or self.motion is not None:raise RuntimeError('请先停止推理和其他移动')
            self.cancelled=cancelled
            self.mode='lift_move'
        class LiftProcess(MotionProcess):
            worker_module='x1_inference.lift_worker'
        motion=LiftProcess();self.motion=motion
        motion.on_event=lambda event:self.log('升降移动事件',**event)
        try:
            motion.start(base_robot_config(self.source),('left','right'),self.settings,cancelled)
            motion._write(dict(command='move_lift',sent_mono=time.monotonic()))
            result=motion._read(75,cancelled)
            self.lift_report=None  # Next preparation/start must read again.
            self.message='升降已到采集参考高度；请核对场景后手动开始推理'
            return result
        finally:
            motion.close()
            if self.motion is motion:self.motion=None

    def check_lift_height(self,approval=None):
        try:report=check_lift(base_robot_config(self.source),self.settings,approval)
        except Exception as exc:
            if hasattr(exc,'report'):self.lift_report=exc.report
            raise
        self.lift_report=report
        self.log('升降高度检查',**report)
        return report

    def start(self, prompt, sides, *, live=False, once=False, rtc=False, lift_approval=None, preflight_cancel=None,
              harness=False, harness_stage=None, single_stage=False):
        from x1_data_collection.core import english_task
        if self._bkfs_enabled() and (self.settings.get('expo_live') or self.settings.get('expo_preview')):
            raise ValueError('BKFS 空间引导与 EXPO 不可同时开启')
        if self.settings.get('expo_live'):
            if not self.metadata.get('expo_preview'):
                raise ValueError('策略服务未加载 Stage B/30000 EXPO 权重')
            scale = float(self.settings.get('expo_beta_scale', 0.5))
            if not (0.0 <= scale <= 1.0):
                raise ValueError('EXPO 修正比例 β 必须在 0–1 之间')
            if self.settings.get('cup_grasp_assist'):
                raise ValueError('EXPO 实机模式与“抓取目标承诺”不能同时开启')
        elif self.settings.get('expo_preview'):
            if live:
                raise ValueError('EXPO 当前仅供离线预览，请取消实机执行或关闭 EXPO')
            if not self.metadata.get('expo_preview'):
                raise ValueError('策略服务未加载 Stage B/30000 EXPO 预览权重')
        prompt = english_task(prompt)
        sides = tuple(sides)
        with self.lock:
            if self.running or self.motion is not None or (self.thread and self.thread.is_alive()):
                raise RuntimeError('请等待上次推理和实机连接完全结束')
            if self.rollout and self.rollout.thread.is_alive():
                raise RuntimeError('请等待上一条 Rollout 写盘结束')
            if self.client is None:
                raise ValueError('请先连接策略服务')
            if not checkpoint_matches(self.metadata, self.settings.get('expected_checkpoint')):
                raise ValueError('策略服务实际权重与当前选择不一致')
            expected = self.settings.get('expected_server_instance')
            if expected and self.metadata.get('server_instance') != expected:
                raise ValueError('策略服务实例已改变，请重新连接')
            dimension, policy_side = contract(self.metadata)
            if not sides or len(set(sides)) != len(sides) or any(s not in ('left', 'right') for s in sides):
                raise ValueError('请选择执行手臂')
            if not np.isfinite(self.settings.get('duration_s', 300)) or self.settings.get('duration_s', 300) <= 0:
                raise ValueError('任务时限必须是正数')
            if dimension == 7 and sides != (policy_side,):
                raise ValueError('所选执行侧必须与单臂策略 side 一致')
            rtc = bool(rtc) and not once
            if rtc:
                capability = self.metadata.get('rtc')
                if not (isinstance(capability, dict) and capability.get('supported')):
                    raise ValueError('策略服务不支持 RTC，请停止并重新启动本窗口的模型服务')
                method = configured_method(self.settings, capability)
                if method not in capability.get('methods', ()):
                    raise ValueError(f'策略服务不支持 RTC 方法 {method}')
                if method == 'guided' and self.settings.get('rtc_blend_ms', 0) and not capability.get('explicit_blend'):
                    raise ValueError('策略服务不支持指定 RTC 混合窗口，请重启策略服务')
                horizon = capability.get('action_horizon')
                if (type(horizon) is not int or not 2 <= horizon <= 100
                        or self.metadata.get('action_horizon', horizon) != horizon
                        or capability.get('action_dims') != dimension):
                    raise ValueError('策略服务的 RTC 动作窗或维度与当前策略不一致')
            max_delta = self.settings['max_target_delta_rad']
            if not np.isfinite(max_delta) or max_delta <= 0:
                raise ValueError('策略目标相对实测限幅必须为正有限值')
            arm = arm_from_prompt(prompt)
            stage_arms = self.metadata.get('stage_arms', ())
            if stage_arms and arm not in stage_arms:
                raise ValueError('当前模型仅支持双臂任务，请选择双臂任务提示词')
            if single_stage and not (harness or stage_arms):
                raise ValueError('只执行当前阶段需要启用阶段状态机')
            harness = harness or bool(stage_arms)
            if harness and dimension != 14:
                raise ValueError('阶段状态机需要 14 维双臂状态的策略')
            bkfs_active = self._bkfs_enabled()
            if bkfs_active:
                if dimension != 14:
                    raise ValueError('BKFS 空间引导仅支持 14 维双臂策略')
                if not (self.metadata.get('bkfs') or {}).get('supported'):
                    raise ValueError('当前策略服务未启用 BKFS 运行时，请停止旧服务并重启新版策略服务')
                if not ('left' in sides and 'right' in sides):
                    raise ValueError('BKFS 空间引导需要选择双臂模式')
                cup_xyz = self.settings.get('bkfs_cup_xyz')
                arr = np.asarray(cup_xyz if cup_xyz is not None else [], dtype=np.float64).reshape(-1)
                if arr.shape != (3,) or not np.isfinite(arr).all():
                    raise ValueError(f'BKFS 杯子 3D 坐标无效：{cup_xyz}')
                if not (0.40 <= arr[0] <= 0.96 and -0.42 <= arr[1] <= 0.30 and 0.00 <= arr[2] <= 0.50):
                    raise ValueError(
                        f'BKFS 杯子坐标 ({arr[0]:.3f}, {arr[1]:.3f}, {arr[2]:.3f}) m 超出 X1 安全桌面工作区'
                    )
                pour_rel = self.settings.get('bkfs_pour_rel_xyz', [0.021, 0.076, 0.135])
                rel_arr = np.asarray(pour_rel if pour_rel is not None else [], dtype=np.float64).reshape(-1)
                if rel_arr.shape != (3,) or not np.isfinite(rel_arr).all():
                    raise ValueError(f'BKFS 双臂倒水相对偏移无效：{pour_rel}')
                if not (-0.05 <= rel_arr[0] <= 0.15 and 0.02 <= rel_arr[1] <= 0.25 and 0.03 <= rel_arr[2] <= 0.22):
                    raise ValueError(
                        f'BKFS 双臂倒水相对偏移 ({rel_arr[0]:.3f}, {rel_arr[1]:.3f}, {rel_arr[2]:.3f}) m '
                        '超出安全范围（dX∈[-0.05,0.15], dY∈[0.02,0.25], dZ∈[0.03,0.22]）'
                    )
            self.source.observation(prompt, dimension, policy_side)
            config = base_robot_config(self.source) if live else None
            safety = joint_inset_safety(config,self.settings) if live else None
            if live:self.check_lift_height(lift_approval)
            rejection_limit = self.settings.get('max_consecutive_rejections',30)
            if isinstance(rejection_limit,bool) or not isinstance(rejection_limit,int) or rejection_limit < 1:
                raise ValueError('最大连续拒绝次数必须为正整数')
            if preflight_cancel is not None and preflight_cancel.is_set():raise RuntimeError('已取消推理开始')
            self.cancelled = preflight_cancel if preflight_cancel is not None else threading.Event()
            self.error = ''
            self.running = True
            self.active_prompt = prompt
            self.requests = self.commands = 0
            self.prediction = None
            self.applied = {}
            self.last_gripper_targets = {}
            self.started_at, self.ended_at = time.monotonic(), None
            self.stop_reason = ''
            self.mode = 'live' if live else 'preview'
            self.rtc, self.rtc_tick = None, 0
            self.teleop_right_status = None
            self.rtc_fallback_reason = None
            self.bkfs_report = None
            self.bkfs_track_status = None
            self.consecutive_rejections = 0
            self.joint_limit_safety = safety
            self.rollout = None
            self.log_file = ROOT / 'x1_inference/logs' / (time.strftime('run-%Y%m%d-%H%M%S-') + uuid4().hex[:6] + '.jsonl')
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            grasp_teleop = bool(live and not once and 'left' in sides and 'right' in sides
                                and not bkfs_active
                                and self.settings.get('grasp_right_teleop', False))
            self.harness = (StageHarness(arm, self.settings['fps'], on_event=self._harness_event,
                                         single_stage=single_stage,
                                         cup_grasp_assist=(live and not once and 'right' in sides and not grasp_teleop
                                                           and not bkfs_active
                                                           and self.settings.get('cup_grasp_assist', False)),
                                         pour_top_timeout_s=6. if (self.settings.get('p0_field_revision') or self.settings.get('pour_relaxed_timeout', True)) else 0.,
                                         pour_relaxed_timeout=bool(self.settings.get('pour_relaxed_timeout', True)),
                                         right_grasp_timeout_s=45. if grasp_teleop else RIGHT_GRASP_TIMEOUT_S,
                                         require_right_grasp_s=(0.8 if grasp_teleop else (0.5 if bkfs_active else 0.)))
                            if harness else None)
            if self.harness is not None and harness_stage:
                self.harness.override(harness_stage, '开始时选择的起始阶段')
            if live:
                self.latest_rollout = None
            self.message = '实机连接准备中' if live else '正在推理预览'
            self.thread = threading.Thread(target=self._run, args=(prompt, sides, live, once, config, rtc),
                                           daemon=True, name='x1-policy-loop')
            if self.harness is not None:
                self.harness_stop.clear()
                self.harness_thread = threading.Thread(target=self._harness_loop, args=(self.harness, self.cancelled),
                                                       daemon=True, name='x1-stage-harness')
                self.harness_thread.start()
            self.thread.start()

    def _run(self, prompt, sides, live, once, config, rtc=False):
        dimension, policy_side = contract(self.metadata)
        client = self.client
        duration = self.settings.get('duration_s', 300.)
        deadline = self.started_at + duration
        run_event = self.cancelled
        timer = threading.Timer(max(.001, deadline - time.monotonic()),
                                lambda: self.pause('任务时限已到，已停止', expected_event=run_event))
        timer.daemon = True
        self.deadline_timer = timer
        request_ids = count(1)
        recorder = None
        try:
            timer.start()
            horizon = self.metadata.get('action_horizon') or (self.metadata.get('rtc') or {}).get('action_horizon')
            pipeline = self.settings.get('pipeline_sync', False) and not once and type(horizon) is int and 2 <= horizon <= 100
            if live and self.settings.get('record_rollouts', True):
                with self.source.store.lock:
                    clock = dict(offset_ns=self.source.store.offset_ns,
                                 uncertainty_s=self.source.store.clock_uncertainty_s)
                recorder = RolloutRecorder(self.settings['rollout_root'],
                    dict(prompt=prompt, sides=list(sides), mode='live', dimension=dimension,
                         observation_sides=['left', 'right'] if dimension == 14 else [policy_side],
                         dimension_names=[f'{s}_{name}' for s in (['left', 'right'] if dimension == 14 else [policy_side])
                                          for name in ('j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper')],
                         units=(['rad'] * 6 + ['ratio_0_closed_1_open']) * (2 if dimension == 14 else 1),
                         action_mode='absolute', adapt_to_pi=False,
                         initial_stage=self.harness.snapshot()['stage'] if self.harness is not None else None,
                         policy_side=policy_side, policy=self.metadata, settings=self.settings,
                         execution_mode='rtc' if rtc else ('async' if pipeline else 'sync'),
                         rtc=(dict(method=configured_method(self.settings, self.metadata['rtc']),
                                   beta=self.settings.get('rtc_beta', 5.),
                                   min_execute_steps=self.settings.get('rtc_execute_steps', 5),
                                   reinfer_immediate=self.settings.get('rtc_reinfer_immediate', False),
                                   blend_ms=self.settings.get('rtc_blend_ms', 0),
                                   delay_margin_steps=self.settings.get('rtc_delay_margin', 1),
                                   sync_stages=['grasp_soda_and_cup'] if self.harness is not None and not pipeline else []) if rtc else None),
                         collection_config=self.source.config, robot_config=config, clock=clock,
                         bkfs=(dict(mode=self.settings.get('bkfs_mode', 'off'),
                                    vision_mode=self.settings.get('bkfs_vision_mode', 'lingbot_yolo26'),
                                    cup_xyz_m=list(self.settings.get('bkfs_cup_xyz', [0.733, -0.243, 0.194])),
                                    bimanual_pour=bool(self.settings.get('bkfs_bimanual_pour', True)),
                                    standoff=bool(self.settings.get('bkfs_standoff', True)),
                                    handoff=bool(self.settings.get('bkfs_handoff', False)),
                                    live_track=bool(self.settings.get('bkfs_live_track', False)))
                               if self._bkfs_enabled() else None),
                         lift_start=self.lift_report,
                         run_log=str(self.log_file)), lambda reason: self.recording_failed(reason, run_event),
                    min_free_gb=self.source.config['min_free_gb'])
                self.rollout = recorder
                self.latest_rollout = str(recorder.path)
                self.source.attach_recorder(recorder)
                recorder.event('joint_limit_safety',**self.joint_limit_safety)
            self.log('开始实机推理' if live else '开始推理预览', prompt=prompt, sides=sides,
                     live=live, metadata=self.metadata)
            if not once and self._bkfs_enabled() and self.settings.get('bkfs_live_track', False):
                try:
                    from .bkfs_depth import LiveCupTracker

                    def _live_state():
                        try:
                            s, _ = self.source.state(('left', 'right'), dtype=np.float64)
                            return s
                        except Exception:
                            return None

                    def _live_stage():
                        if self.harness is None:
                            return (None, False)
                        with self.harness.lock:
                            return (
                                self.harness.tracker.stage,
                                bool(getattr(self.harness.tracker, '_right_opened', False)),
                            )

                    def _on_cup_update(new_cup, info):
                        with self.lock:
                            self.settings['bkfs_cup_xyz'] = list(new_cup)
                            self.bkfs_track_status = deepcopy(info)
                        if info.get('event') == 'acquired':
                            self.log(
                                f"BKFS 实时目标追踪已锁定新目标位：({new_cup[0]:.3f}, {new_cup[1]:+.3f}, {new_cup[2]:.3f}) m",
                                bkfs_cup_track={k: v for k, v in info.items() if k != 't_color_lift'},
                            )
                        elif info.get('event') in ('dynamic_shift', 'relocated'):
                            self.log(
                                f"BKFS 实时目标追踪检测到移至目标：({new_cup[0]:.3f}, {new_cup[1]:+.3f}, {new_cup[2]:.3f}) m",
                                bkfs_cup_track={k: v for k, v in info.items() if k != 't_color_lift'},
                            )
                        elif recorder and not recorder.closed:
                            recorder.event(
                                'bkfs_cup_track',
                                **{k: v for k, v in info.items() if k != 't_color_lift'},
                            )

                    vision_mode = str(self.settings.get('bkfs_vision_mode', 'lingbot_yolo26') or 'lingbot_yolo26')
                    use_yolo_seg = vision_mode != 'lingbot'
                    tracker = LiveCupTracker(
                        self.source.config,
                        initial_cup_xyz=self.settings.get('bkfs_cup_xyz', [0.733, -0.243, 0.194]),
                        state_provider=_live_state,
                        stage_provider=_live_stage,
                        on_update=_on_cup_update,
                        use_yolo_seg=use_yolo_seg,
                        require_fresh_acquire=True,
                    )
                    tracker.start()
                    with self.lock:
                        self.bkfs_tracker = tracker
                    vision_label = 'LingBot+YOLO26' if use_yolo_seg else '单纯 LingBot'
                    self.log(f'BKFS 运行中实时目标追踪（{vision_label} ~4 Hz）已启动')
                except Exception as exc:
                    self.log(f'BKFS 实时目标追踪启动失败（将沿用初始静态目标位）：{exc}')
            if live:
                measured, _ = self.source.state(sides, dtype=np.float64)
                for index, side in enumerate(sides):
                    offset = index * 7
                    validate_measured_joints(measured[offset:offset + 6], self.arm_models[side], side)
                self.motion = MotionProcess()
                self.motion.on_event = lambda event: self.sdk_event(event,recorder)
                self.motion.start(config, sides, dict(self.settings, task_deadline_mono=deadline), self.cancelled)
            fresh_after = 0
            fallback = None

            def rtc_ready():
                stage = self._stage()
                return stage != 'grasp_soda_and_cup' and (fallback is None or stage != fallback[0])

            while not self.cancelled.is_set():
                if pipeline:
                    self._rtc_loop(prompt, sides, live, dimension, policy_side, recorder, request_ids,
                                   fresh_after, pipeline=True, use_reference=rtc)
                    break
                use_rtc = rtc and rtc_ready()
                mode = 'rtc' if use_rtc else 'sync'
                if recorder:
                    recorder.event('execution_mode_change', execution_mode=mode)
                if use_rtc:
                    fallback = None
                    with self.lock:
                        self.rtc_fallback_reason = None
                    fallback = self._rtc_loop(prompt, sides, live, dimension, policy_side, recorder,
                                              request_ids, fresh_after)
                else:
                    fallback_reason = fallback[1] if fallback is not None else None
                    with self.lock:
                        self.rtc, self.rtc_tick = None, 0
                        self.prediction = None
                        self.rtc_fallback_reason = fallback_reason
                        if fallback_reason:
                            self.message = 'RTC 无法续接，正在用同步执行继续'
                    self._sync_loop(prompt, sides, live, once, dimension, policy_side, recorder,
                                    client, request_ids, fresh_after,
                                    resume_rtc=rtc_ready if rtc else None,
                                    recover_first=fallback_reason is not None)
                if not rtc:
                    break
                fresh_after = time.time_ns()
        except Exception as exc:
            if not self.cancelled.is_set():
                with self.lock:
                    self.error = str(exc)
                    self.message = '推理已停止：' + str(exc)
                self.log('推理停止', error=str(exc))
            # A timed-out websocket cannot be reused: its old reply might still arrive.
            self.disconnect_policy()
        finally:
            with self.lock:
                tracker, self.bkfs_tracker = self.bkfs_tracker, None
                if tracker is not None:
                    self.bkfs_track_status = tracker.snapshot()
            if tracker is not None:
                try:
                    tracker.stop()
                except Exception:
                    pass
            self.harness_stop.set()
            if self.harness_thread is not None:
                self.harness_thread.join()
                self.harness_thread = None
            timer.cancel()
            try:
                if self.motion:
                    self.motion.close()
                    self.motion = None
            except Exception as exc:
                with self.lock:
                    self.error = str(exc)
                self.log('清理仍未完成', error=str(exc))
            if recorder:
                try:
                    # A final measured observation is retained separately from model requests.
                    obs, stamp = self.source.observation(prompt, dimension, policy_side)
                    recorder.observation(obs, stamp, self.source.observation_provenance, kind='final_observation')
                except Exception as exc:
                    recorder.event('final_observation_unavailable', reason=str(exc))
                self.source.detach_recorder(recorder)
                try:
                    recorder.event('run_end', reason=self.stop_reason or 'run_ended', error=self.error,
                                   motion_cleanup_complete=self.motion is None)
                    recorder.finish(self.stop_reason or 'run_ended', self.error, self.motion is None)
                    if recorder.error:
                        self.error = recorder.error
                except Exception as exc:
                    self.error = 'Rollout 保存失败：' + str(exc)
                    recorder.fail(self.error)
            if self.harness is not None:
                self.log('阶段状态机结束', **self.harness.snapshot())
            with self.lock:
                self.running = False
                self.ended_at = time.monotonic()
                if not self.error:
                    self.message = self.stop_reason or ('已完成单次预览' if once else '已结束；重新运行需手动开始')
            self.log('本次推理结束')

    def _stage(self):
        return self.harness.stage if self.harness is not None else None

    def _grasping(self):
        return self._stage() == 'grasp_soda_and_cup'

    def _grasp_teleop_enabled(self, sides, live=True):
        return bool(live and self.settings.get('grasp_right_teleop', False)
                    and 'left' in sides and 'right' in sides)

    def _grasp_teleop_active(self, sides, live=True):
        return self._grasp_teleop_enabled(sides, live) and self._grasping()

    def _policy_sides(self, sides, live=True):
        return tuple(s for s in sides if s != 'right') if self._grasp_teleop_active(sides, live) else sides

    def _joint_mask_for_sides(self, active_sides, dimension, policy_side):
        if dimension != 14:
            return np.arange(dimension) != 6
        mask = np.zeros(14, dtype=bool)
        if 'left' in active_sides:
            mask[0:6] = True
        if 'right' in active_sides:
            mask[7:13] = True
        return mask

    def _wait_motion(self, *, recovery=False, teleop_right=False):
        extra = {'teleop_right': bool(teleop_right)} if self.settings.get('grasp_right_teleop', False) else {}
        response = self.motion.wait_for_prediction(self.cancelled, recovery=recovery, **extra)
        if isinstance(response, dict) and 'teleop_right' in response:
            with self.lock:
                self.teleop_right_status = response['teleop_right']
        return response

    def _bkfs_enabled(self):
        mode = str(self.settings.get('bkfs_mode', 'off') or 'off').strip()
        if mode in ('', 'off'):
            return False
        if self.mode == 'live' and self.settings.get('grasp_right_teleop', False):
            return False
        return True

    def _bkfs_request(self):
        with self.lock:
            cup_xyz = list(self.settings.get('bkfs_cup_xyz', [0.733, -0.243, 0.194]))
            pour_rel = list(self.settings.get('bkfs_pour_rel_xyz', [0.021, 0.076, 0.135]))
            mode = str(self.settings.get('bkfs_mode', 'off')).strip()
            bimanual_pour = bool(self.settings.get('bkfs_bimanual_pour', True))
            standoff = bool(self.settings.get('bkfs_standoff', True))
            handoff = bool(self.settings.get('bkfs_handoff', False))
            inset = max(0.055, float(self.settings.get('joint_limit_inset', 0.015)))
        req = dict(
            mode=mode,
            cup_xyz_m=[float(v) for v in cup_xyz],
            pour_rel_xyz_m=[float(v) for v in pour_rel],
            bimanual_pour=bimanual_pour,
            standoff=standoff,
            handoff=handoff,
            joint_inset=inset,
            # Rows are executed at this rate; the server sizes metric corridor speeds with it.
            fps=float(self.settings.get('fps', 30)),
        )
        tracker = self.bkfs_tracker
        if tracker is not None:
            req['cup_acquired'] = bool(tracker.filter.acquired)
        if self.harness is not None:
            with self.harness.lock:
                req['stage'] = self.harness.tracker.stage
                req['right_opened'] = bool(getattr(self.harness.tracker, '_right_opened', False))
        return req

    @staticmethod
    def _tail_velocity(pipe, tick):
        """Per-row velocity of the buffered chunk that is still being executed at `tick` (or None)."""
        selected = pipe.row_for(tick) if pipe is not None else None
        if selected is None:
            return None
        chunk, index = selected
        if index - 1 < chunk.first_row:
            return None
        return np.asarray(chunk.actions[index], dtype=float) - np.asarray(chunk.actions[index - 1], dtype=float)

    def _record_bkfs_result(self, result, request_id, recorder):
        report = result.get('bkfs') if isinstance(result, dict) else None
        if not isinstance(report, dict):
            return
        with self.lock:
            self.bkfs_report = deepcopy(report)
        if recorder:
            recorder.event('bkfs_step', request_id=request_id, **report)

    def _expo_enabled(self):
        if self._bkfs_enabled():
            return False
        if self.mode == 'live' and self.settings.get('grasp_right_teleop', False):
            return False
        return bool(self.settings.get('expo_live') or self.settings.get('expo_preview'))

    def _expo_observation(self, obs, sides, *, rtc=None):
        allow_rtc = rtc is None or (isinstance(rtc, dict) and rtc.get('dims') == 7)
        if (self._expo_enabled() and self._grasping() and 'right' in sides
                and self._base_prompt(obs['prompt']).startswith('[both arms] grasp the soda water')
                and 'rtc' not in obs and allow_rtc):
            explore = (float(self.settings.get('expo_explore_scale', 0.25))
                       if self.settings.get('expo_live') and self.settings.get('expo_explore', True)
                       else 0.0)
            payload = dict(obs, expo_samples=4, expo_rank=True)
            if explore > 0.0:
                payload['expo_explore_scale'] = explore
            if rtc is not None:
                payload['rtc'] = rtc
            return payload
        return dict(obs, rtc=rtc) if rtc is not None else obs

    def _prepare_observation(self, obs, sides, *, rtc=None):
        allow_expo_rtc = rtc is None or (isinstance(rtc, dict) and rtc.get('dims') == 7)
        payload = self._expo_observation(obs, sides, rtc=rtc) if allow_expo_rtc else dict(obs, rtc=rtc)
        if self._bkfs_enabled() and 'left' in sides and 'right' in sides:
            payload = dict(payload, bkfs=self._bkfs_request())
        return payload

    def _prepare_prediction(self, result, dimension, side, state, sides, rid, recorder, *,
                            free_start=0, first=0, continuity_ref=None):
        baseline = self._condition(result['actions'], dimension, side, rid, recorder, free_start=free_start)
        if not self._expo_enabled() or not self._grasping() or 'expo_bank' not in result:
            return baseline
        beta_scale = float(self.settings.get('expo_beta_scale', 1.0)) if self.settings.get('expo_live') else 1.0
        actions, decision = select_window(result['actions'], result.get('expo_candidates'), result['expo_bank'],
                                          first, state, self.arm_models, self.settings, sides, baseline,
                                          beta_scale=beta_scale, continuity_ref=continuity_ref,
                                          pos_penalty=float(self.settings.get('expo_pos_penalty', 0.6)),
                                          vel_penalty=float(self.settings.get('expo_vel_penalty', 0.05)))
        decision = dict(decision, beta_scale=beta_scale, live_expo=bool(self.settings.get('expo_live')))
        if decision.get('scores'):
            audit = dict(first_row=first, right_original=np.asarray(result['expo_candidates'])[:,first:first+10,7:].tolist(),
                         right_window=np.asarray(result['expo_candidates'])[:,:18,7:].tolist(),
                         right_edited=np.asarray(result['expo_bank']['edited'])[first].tolist(), scores=decision['scores'])
            if recorder:
                recorder.event('expo_candidates', request_id=rid, **audit)
            else:
                self.log('EXPO 候选', request_id=rid, **audit)
        self.log('EXPO 候选选择', request_id=rid, **decision)
        if recorder:
            recorder.event('expo_selected', request_id=rid, **decision)
        return actions

    def _smooth_grasp_handoff(self, actions, applied, measured, sides, dimension, policy_side):
        """Fade in the new position goals while the SDK keeps its current trajectory state."""
        offsets = {'left': 0, 'right': 7} if dimension == 14 else {policy_side: 0}
        count = min(4, len(actions), self.settings['execute_steps'])
        if count < 2:
            return actions
        weights = 1 - np.arange(1, count + 1)[:, None] / count
        modified = None
        for side in sides:
            if side not in applied:
                continue
            offset = offsets[side]
            joints = slice(offset, offset + 6)
            anchor = np.asarray(applied[side])[:6]
            shift = anchor - actions[0, joints]
            if np.max(np.abs(shift)) <= self.settings['max_step_rad']:
                continue
            if modified is None:
                modified = actions.copy()
            modified[:count, joints] += weights * shift
        if modified is not None:
            try:
                validate_execution_chunk(modified, measured, sides, dimension, policy_side, self.arm_models, self.settings)
            except PredictionRejected:
                return actions
            return modified
        return actions

    def _sync_loop(self, prompt, sides, live, once, dimension, policy_side, recorder, client, request_ids,
                   fresh_after, *, resume_rtc, recover_first):
        after_ns = None
        buffered = None
        grasp_applied = {}
        observed_sides = ('left', 'right') if dimension == 14 else (policy_side,)

        def observe():
            return self.source.observation(self.policy_prompt(prompt), dimension, policy_side)

        def record_response(request_id, result, latency):
            if recorder:
                recorder.event('policy_response', request_id=request_id, result=result,
                               latency_ms=latency, cancelled=self.cancelled.is_set())

        while not self.cancelled.is_set() and (resume_rtc is None or not resume_rtc()):
            if recorder and recorder.error:
                raise RuntimeError(recorder.error)
            if live:
                self.motion.wait_for_prediction(self.cancelled, recovery=recover_first or after_ns is not None)
                recover_first = False
            grasping = live and not once and self._grasping()
            if not grasping:
                grasp_applied = {}
            from_prefetch = buffered is not None
            if from_prefetch:
                item, buffered = buffered, None
                obs, stamp, request_id = item['obs'], item['stamp'], item['request_id']
                if (not grasping or obs['prompt'] != self.policy_prompt(prompt)
                        or not 0 <= (time.time_ns() - stamp) / 1e9 <= self.settings['observation_ttl_s']):
                    if recorder:
                        recorder.event('sync_prefetch_drop', request_id=request_id, reason='阶段已变更或观测过期')
                    continue
                result, latency = item['result'], item['latency_ms']
            else:
                obs, stamp = observe()
            if stamp <= max(fresh_after, after_ns or 0):
                self.cancelled.wait(.05)
                continue  # All contributing streams must advance past the rejection, never replay its cache.
            if resume_rtc is not None and resume_rtc():
                return
            if not from_prefetch:
                request_id = next(request_ids)
                if recorder:
                    recorder.observation(obs, stamp, self.source.observation_provenance, request_id=request_id)
                started = time.monotonic()
                result = client.infer(self._prepare_observation(obs, self._policy_sides(sides, live)))
                latency = (time.monotonic() - started) * 1000
                record_response(request_id, result, latency)
                self._record_bkfs_result(result, request_id, recorder)
            if self.cancelled.is_set() or (resume_rtc is not None and resume_rtc()):
                break
            if (resume_rtc is not None or grasping) and obs['prompt'] != self.policy_prompt(prompt):
                fresh_after = time.time_ns()
                continue
            if not 0 <= (time.time_ns() - stamp) / 1e9 <= self.settings['observation_ttl_s']:
                raise ValueError('策略响应对应的观测已过期，本次动作已丢弃')
            with self.lock:
                self.requests += 1
                self.latency_ms = latency
            exec_sides = self._policy_sides(sides, live)
            try:
                prepared = self._prepare_prediction(result, dimension, policy_side, obs['state'], exec_sides, request_id, recorder)
                actions = self.validate_prediction(prepared,dimension,policy_side,request_id,recorder,
                                                   execute_steps=self.settings['execute_steps'],
                                                   active_sides=exec_sides)
                if live:
                    measured, _ = self.source.state(observed_sides, dtype=np.float64)
                    validate_execution_chunk(actions, measured, exec_sides, dimension, policy_side,
                                             self.arm_models, self.settings)
            except PredictionRejected as exc:
                after_ns = self.reject_prediction(str(exc), result['actions'], request_id=request_id)
                self.cancelled.wait(.05)
                continue
            if from_prefetch:
                drift = handover_jump(obs['state'], measured, exec_sides, dimension, policy_side)
                lead = handover_jump(measured, actions[0], exec_sides, dimension, policy_side)
                if drift > self.settings['max_raw_jump_rad'] or lead > self.settings['max_target_delta_rad']:
                    if recorder:
                        recorder.event('sync_prefetch_drop', request_id=request_id, reason='预测与当前实测偏差过大',
                                       drift_rad=drift, lead_rad=lead)
                    fresh_after = time.time_ns()
                    continue
            if grasping:
                original = actions
                actions = self._smooth_grasp_handoff(actions, grasp_applied, measured, exec_sides, dimension, policy_side)
                if recorder and actions is not original:
                    recorder.event('sync_grasp_handoff', request_id=request_id)
            if live and self.harness and self.harness.cup is not None and 'right' in exec_sides:
                self.harness.cup_plan(request_id, self._base_prompt(obs['prompt']), actions[:, 13])
            after_ns = None
            with self.lock:
                self.prediction = dict(actions=actions.tolist(), state=obs['state'].tolist(),
                                       dimension=dimension, side=policy_side)
                self.message = '实机推理运行中' if live else '推理预览中 · 机器人未执行动作'
            self.log('策略返回', latency_ms=latency, observation_stamp=stamp,
                     state=obs['state'].tolist(), actions=actions.tolist())
            if live:
                prefetch_results = None
                policy_fps = int(self.settings['fps'])
                send_fps = command_frequency(self.settings)
                upsample = send_fps != policy_fps
                scheduled = upsample or send_fps > 30
                end = min(len(actions), self.settings['execute_steps'])
                reference = self._tracking_reference(actions[:end])
                samples = math.ceil(end * send_fps / policy_fps)
                started = time.monotonic()
                sample_index = 0
                while sample_index < samples:
                    if scheduled:
                        self.cancelled.wait(max(0., started + sample_index / send_fps - time.monotonic()))
                        sample_index = max(sample_index, int((time.monotonic() - started) * send_fps))
                        if sample_index >= samples:
                            break
                    tick = time.monotonic()
                    if self.cancelled.is_set() or (resume_rtc is not None and resume_rtc()):
                        break
                    if (resume_rtc is not None or grasping) and obs['prompt'] != self.policy_prompt(prompt):
                        fresh_after = time.time_ns()
                        break
                    step_index, remainder = divmod(sample_index * policy_fps, send_fps)
                    row = interpolate_action(actions, step_index, remainder / send_fps, end)
                    exec_sides = self._policy_sides(sides, live)
                    teleop_now = self._grasp_teleop_active(sides, live)
                    tracking = None
                    if reference is not None:
                        row, tracking = reference.command(row, step_index, remainder / send_fps, send_fps, exec_sides)
                    response = self._send_row(row, request_id, step_index, stamp, exec_sides, dimension,
                                              policy_side, recorder, tracking=tracking,
                                              sample_index=sample_index if upsample else None,
                                              teleop_right=teleop_now)
                    if self.cancelled.is_set():
                        break
                    if response.get('rejected'):
                        after_ns = self.reject_prediction(response['reason'], result['actions'], request_id=request_id)
                        grasp_applied = {}
                        break  # Discard the remaining prefix; next attempt starts from new observations.
                    if response.get('discarded'):
                        self.log('SDK 已激活，丢弃激活前的观测并重新推理')
                        if grasping:
                            fresh_after = time.time_ns()
                            grasp_applied = {}
                        break
                    if grasping:
                        grasp_applied = response.get('applied', {})
                        if (prefetch_results is None and end >= 4 and end // 2 <= step_index + 1 < end
                                and self._grasping() and obs['prompt'] == self.policy_prompt(prompt)):
                            ahead, ahead_stamp = observe()
                            if ahead_stamp > stamp and ahead['prompt'] == obs['prompt'] and not self.cancelled.is_set():
                                next_id = next(request_ids)
                                if recorder:
                                    recorder.observation(ahead, ahead_stamp, self.source.observation_provenance,
                                                         request_id=next_id)
                                    recorder.event('sync_prefetch', request_id=next_id, previous_request_id=request_id,
                                                   after_step_index=step_index)
                                prefetch_results = queue.Queue()
                                info = dict(obs=ahead, stamp=ahead_stamp, request_id=next_id)
                                ahead_payload = self._prepare_observation(ahead, self._policy_sides(sides, live))
                                threading.Thread(target=self._rtc_infer, args=(client, ahead_payload, info, prefetch_results),
                                                 daemon=True, name='x1-sync-prefetch').start()
                    sample_index += 1
                    if not scheduled:
                        self.cancelled.wait(max(0., 1 / send_fps - (time.monotonic() - tick)))
                else:
                    if scheduled:
                        self.cancelled.wait(max(0., started + end / policy_fps - time.monotonic()))
                if prefetch_results is not None and not self.cancelled.is_set():
                    if prefetch_results.empty():
                        self.motion.wait_for_prediction(self.cancelled, recovery=after_ns is not None)
                    while not self.cancelled.is_set():
                        try:
                            item = prefetch_results.get(timeout=.05)
                        except queue.Empty:
                            continue
                        if item['error'] is not None:
                            if not self.cancelled.is_set():
                                raise item['error']
                            break
                        record_response(item['request_id'], item['result'], item['latency_ms'])
                        self._record_bkfs_result(item['result'], item['request_id'], recorder)
                        if (item['stamp'] > max(fresh_after, after_ns or 0) and self._grasping()
                                and item['obs']['prompt'] == self.policy_prompt(prompt)):
                            buffered = item
                        elif recorder:
                            recorder.event('sync_prefetch_drop', request_id=item['request_id'],
                                           reason='动作或阶段已更新')
                        break
            if after_ns is not None:
                self.cancelled.wait(.05)
                continue
            if once:
                break
            if not live:
                self.cancelled.wait(.1)

    # ------------------------------------------------------------------ RTC execution
    def _rtc_infer(self, client, observation, info, results):
        started = time.monotonic()
        try:
            result, error = client.infer(observation), None
        except Exception as exc:  # reported on the control thread; a cancelled run ignores it
            result, error = None, exc
        results.put(dict(info, result=result, error=error, latency_ms=(time.monotonic() - started) * 1000))

    def _tracking_reference(self, rows):
        if self.settings.get('track_velocity', False) and self.settings.get('inference_trajectory', 'ruckig') == 'ruckig':
            return TrackingReference(rows, self.settings['fps'])
        return None

    def _condition(self, raw, dimension, side, request_id, recorder, *, free_start=0):
        if not self.settings.get('condition_chunks', False):
            return np.array(raw, dtype=float, copy=True)
        prepared, report = condition_chunk(raw, dimension, side, free_start=free_start)
        if recorder:
            recorder.event('chunk_conditioned', request_id=request_id, **report)
        return prepared

    def _rtc_loop(self, prompt, sides, live, dimension, policy_side, recorder, request_ids, fresh_after,
                  *, pipeline=False, use_reference=True):
        """Time-indexed execution with one inference in flight (see x1_inference/rtc.py)."""
        settings = self.settings
        fps = int(settings['fps'])
        send_fps = command_frequency(settings) if live else fps
        step = 1. / send_fps
        upsample = send_fps != fps
        capability = self.metadata.get('rtc') or {}
        horizon = self.metadata.get('action_horizon') or capability['action_horizon']
        method = configured_method(settings, capability) if use_reference else 'none'
        revised = pipeline and settings.get('p0_field_revision', False)
        blend_ms = settings.get('rtc_blend_ms', 0)
        blend_steps = min(horizon, max(1, round(blend_ms * fps / 1000))) if method == 'guided' and blend_ms else None
        immediate = bool(settings.get('rtc_reinfer_immediate', False) and horizon == 50)
        ttl = settings['observation_ttl_s']
        pipe = RtcPipeline(horizon, fps, min_execute=settings.get('rtc_execute_steps', 5),
                           margin=settings.get('rtc_delay_margin', 1), method=method,
                           beta=settings.get('rtc_beta', 5.), observation_ttl_s=ttl,
                           immediate=immediate, blend_steps=blend_steps)
        self.log('RTC 调度窗口', action_horizon=horizon, usable_horizon=pipe.usable_horizon,
                 method=method, immediate=immediate, blend_steps=blend_steps)
        with self.lock:
            self.rtc = pipe
        session = uuid4().hex[:16]
        client = self.client
        results = queue.Queue()
        inflight = None
        last_observation_ns = None
        after_ns = fresh_after   # observations at or before the last reset are stale
        last_raw = None
        active_prompt = self.policy_prompt(prompt)
        active_stage = self._stage()
        carry = None
        observed_sides = ('left', 'right') if dimension == 14 else (policy_side,)
        fallback = None
        tick = 0
        sample_index = 0
        last_accounted_tick = None

        reset_generation = self.harness.scheduling_state()[2] if revised and self.harness else 0
        failed_blocks = 0
        recovery_blocks = 0
        retry_due = False
        last_mode = None

        def bkfs_grasp_rtc_active():
            return (
                pipeline
                and use_reference
                and self._grasping()
                and recovery_blocks == 0
                and method == 'inpaint'
                and self._bkfs_enabled()
                and 'left' in sides
                and 'right' in sides
                and not self._grasp_teleop_enabled(sides, live)
                and dimension == 14
            )

        def left_rtc_grasp_active():
            return (
                pipeline
                and use_reference
                and self._grasping()
                and recovery_blocks == 0
                and bool(capability.get('partial_dims'))
                and method == 'inpaint'
                and 'left' in sides
                and dimension == 14
                and not bkfs_grasp_rtc_active()
            )

        def update_mode():
            nonlocal last_mode
            if not pipeline:
                return
            left_rtc = left_rtc_grasp_active()
            bkfs_grasp_rtc = bkfs_grasp_rtc_active()
            referenced = use_reference and (not self._grasping() or left_rtc or bkfs_grasp_rtc) and recovery_blocks == 0
            pipe.method = method if referenced else 'none'
            pipe.immediate = immediate if (referenced and not left_rtc and not bkfs_grasp_rtc) else False
            pipe.blend_steps = blend_steps if referenced else None
            pipe.min_execute = (settings.get('rtc_execute_steps', 5) if referenced or self._grasping()
                                else min(25, horizon))
            if revised and (referenced or self._grasping()):
                long_stage = active_stage in ('pour_soda_water', 'place_soda_and_cup')
                pipe.min_execute = settings['rtc_execute_steps'] if long_stage else 5
                pipe.immediate = False
                if referenced and method == 'inpaint':
                    if left_rtc or bkfs_grasp_rtc:
                        delay = pipe.delay_steps() or 8
                        pipe.blend_steps = min(horizon, max(16, delay + 8))
                    else:
                        pipe.blend_steps = min(horizon, 20 if long_stage else 8)
            if self._expo_enabled() and self._grasping() and 'right' in self._policy_sides(sides, live):
                pipe.min_execute = 10
            mode = 'rtc_left' if left_rtc else ('rtc' if referenced else 'async')
            if mode != last_mode:
                event('execution_mode_change', execution_mode=mode)
                last_mode = mode

        def leave_for_grasp():
            return not pipeline and self._grasping()

        def current_tick():
            return max(0, int((time.monotonic() - t0) * fps))

        def event(kind, **data):
            if recorder:
                recorder.event(kind, **data)

        def restart(reason):
            """Drop the old timeline and require a new observation."""
            nonlocal after_ns, last_raw, carry
            if self.harness and self.harness.cup is not None:
                self.harness.discard_cup_plan()
            pipe.reset()
            last_raw = None
            carry = None
            after_ns = time.time_ns()
            self.log(reason)
            if live:
                self._wait_motion(recovery=False, teleop_right=self._grasp_teleop_active(sides, live))

        def fall_back(reason, request_id, *, rejected_actions=None):
            nonlocal fallback, recovery_blocks, after_ns, last_raw, carry, failed_blocks
            failed_blocks = 0
            stage = self._stage()
            if rejected_actions is not None:
                self.reject_prediction(reason, rejected_actions, request_id=request_id)
            pipe.reset()
            if pipeline:
                after_ns = time.time_ns()
                last_raw = carry = None
                recovery_blocks = 3 if use_reference else 0
                self.rtc_fallback_reason = reason if use_reference else None
                event('rtc_fallback', stage=stage, reason=reason, request_id=request_id)
                if live:
                    settle = rejected_actions is not None or not (revised and settings.get('track_velocity')
                                                                 and settings.get('inference_trajectory') == 'ruckig')
                    self._wait_motion(recovery=settle, teleop_right=self._grasp_teleop_active(sides, live))
                update_mode()
                return
            fallback = (stage, reason)
            event('rtc_fallback', stage=stage, reason=reason, request_id=request_id)
            self.log('RTC 无法续接，改用同步执行继续', stage=stage, reason=reason, request_id=request_id)

        def failed_block(reason, rid):
            nonlocal failed_blocks, retry_due
            failed_blocks += 1
            retry_due = True
            event('rtc_block_failure', request_id=rid, consecutive=failed_blocks, reason=reason)
            if failed_blocks >= 3:
                fall_back(reason, rid)

        def drop(item, reason, age_s):
            nonlocal recovery_blocks
            if self.harness and self.harness.cup is not None:
                self.harness.discard_cup_plan()
            if recovery_blocks:
                recovery_blocks = 3
            pipe.stats['dropped'] += 1
            self.log('RTC 丢弃动作块', request_id=item['request_id'], reason=reason, age_s=round(age_s, 3))
            event('rtc_drop', request_id=item['request_id'], reason=reason, age_s=age_s, tick=current_tick())

        def end_tail(reason):
            nonlocal carry, last_raw
            carry = None
            last_raw = None
            pipe.reset()
            self._wait_motion(recovery=False, teleop_right=self._grasp_teleop_active(sides, live))
            event('rtc_stage_tail_end', reason=reason)

        def refresh_prompt():
            nonlocal active_prompt, active_stage, after_ns, carry, reset_generation, failed_blocks
            if carry is not None and (time.monotonic() >= carry.deadline or pipe.row_for(current_tick()) is None):
                end_tail('旧动作缓冲或续接时限已用完')
            if revised and self.harness:
                next_prompt, next_stage, generation = self.harness.scheduling_state()
                next_prompt = self._decorate_prompt(next_prompt)
            else:
                next_prompt, next_stage, generation = self.policy_prompt(prompt), self._stage(), reset_generation
            interrupted = generation != reset_generation
            if next_prompt != active_prompt or interrupted:
                if self.harness and self.harness.cup is not None:
                    self.harness.discard_cup_plan()
                failed_blocks = 0
                reset_generation = generation
                previous_prompt = active_prompt
                active_prompt = next_prompt
                teleop_boundary = (self._grasp_teleop_enabled(sides, live)
                                   and ((active_stage == 'grasp_soda_and_cup') != (next_stage == 'grasp_soda_and_cup')))
                can_carry = (live and not interrupted and not teleop_boundary
                             and carry is None and last_raw is not None
                             and pipe.row_for(current_tick()) is not None)
                active_stage = next_stage
                if can_carry and revised:
                    after_ns = time.time_ns()
                    carry = StageTail(time.monotonic() + STAGE_TAIL_S, last_raw[6::7].copy())
                    event('rtc_stage_tail', request_id=pipe.current.request_id, max_duration_s=STAGE_TAIL_S)
                else:
                    restart('抓取阶段右臂遥操切换，按当前实测姿态重新推理' if teleop_boundary
                            else 'RTC 阶段提示词已更新，清空旧动作块')
                with self.lock:
                    if carry is None:
                        self.prediction = None
                event('rtc_prompt_change', previous_prompt=previous_prompt, prompt=next_prompt,
                      retained_tail=carry is not None)
                return
            active_stage = next_stage

        def reject_chunk(reason, raw, request_id, now_tick):
            nonlocal recovery_blocks, retry_due
            retry_due = pipeline
            if recovery_blocks:
                recovery_blocks = 3
            pipe.stats['rejected'] += 1
            if revised:
                self.reject_prediction(reason, raw, request_id=request_id, keep_prediction=pipe.row_for(now_tick) is not None)
                return failed_block(reason, request_id)
            if pipe.current is not None and pipe.row_for(now_tick) is None:
                if live:
                    fall_back(reason, request_id, rejected_actions=raw)
                else:
                    self.reject_prediction(reason, raw, request_id=request_id)
                    restart('RTC 动作块被拒且缓冲已耗尽，用新观测重新推理')
                return
            self.log('RTC 新动作块被拒绝，等待合法动作块', reason=reason, request_id=request_id)
            self.reject_prediction(reason, raw, request_id=request_id, keep_prediction=pipe.current is not None)

        def arrive(item, *, discard_reason=None):
            nonlocal inflight, last_raw, carry, recovery_blocks, retry_due, failed_blocks
            inflight = None
            if item['error'] is not None:
                if self.cancelled.is_set():
                    return
                raise item['error']
            result, stamp, rid = item['result'], item['stamp'], item['request_id']
            age_s = (time.time_ns() - stamp) / 1e9
            pipe.estimator.add(age_s)
            event('policy_response', request_id=rid, result=result, latency_ms=item['latency_ms'],
                  cancelled=self.cancelled.is_set())
            self._record_bkfs_result(result, rid, recorder)
            if self.cancelled.is_set():
                return
            if discard_reason or leave_for_grasp():
                return drop(item, discard_reason or '抓取阶段切换为同步执行', age_s)
            refresh_prompt()
            with self.lock:
                self.requests += 1
                self.latency_ms = item['latency_ms']
            report = result.get('rtc') or {}
            if item['wanted_reference'] and not report.get('applied'):
                pipe.stats['not_applied'] += 1
            if item['prompt'] != active_prompt:
                return drop(item, '阶段提示词已更新', age_s)
            if after_ns is not None and stamp <= after_ns:
                return drop(item, '观测早于上次重置', age_s)
            if not 0 <= age_s <= ttl:
                reason = f'观测已过期（{age_s:.2f} s）'
                drop(item, reason, age_s)
                if revised:
                    failed_block(reason, rid)
                return
            frozen = item['freeze']
            if revised:
                frozen = min(frozen, report.get('frozen', 0)) if report.get('applied') else 0
            # Skip elapsed rows only on an existing timeline. A new live timeline starts at zero.
            now_tick = max(tick, current_tick())
            can_anchor = (live and not item['wanted_reference']
                          and not (pipeline and (pipe.started or item['prefetched'])))
            anchor_now = can_anchor and pipe.row_for(now_tick) is None
            free_start = max(frozen, 0 if anchor_now else now_tick - item['obs_tick']) if revised else 0
            exec_sides = self._policy_sides(sides, live)
            try:
                expo_first = 0 if anchor_now else max(0, now_tick - item['obs_tick'])
                continuity_ref = None
                if not anchor_now and pipe.current is not None and dimension == 14 and 'right' in exec_sides:
                    cur = pipe.current
                    ci = now_tick - cur.obs_tick
                    if cur.first_row <= ci < cur.valid_rows:
                        pos = cur.actions[ci, 7:13]
                        if ci + 1 < cur.valid_rows and ci > cur.first_row:
                            vel = 0.5 * (cur.actions[ci + 1, 7:13] - cur.actions[ci - 1, 7:13]) * fps
                        elif ci > cur.first_row:
                            vel = (cur.actions[ci, 7:13] - cur.actions[ci - 1, 7:13]) * fps
                        elif ci + 1 < cur.valid_rows:
                            vel = (cur.actions[ci + 1, 7:13] - cur.actions[ci, 7:13]) * fps
                        else:
                            vel = np.zeros(6, dtype=float)
                        continuity_ref = dict(pos=pos, vel=vel, fps=fps)
                full = self._prepare_prediction(result, dimension, policy_side, item['state'], exec_sides, rid, recorder,
                                                free_start=free_start, first=expo_first, continuity_ref=continuity_ref)
            except PredictionRejected as exc:
                return reject_chunk(str(exc), result['actions'], rid, now_tick)
            now_tick = max(tick, current_tick())
            elapsed = max(0, now_tick - item['obs_tick'])
            cold_start = can_anchor and pipe.row_for(now_tick) is None
            first_row = 0 if cold_start else elapsed
            if first_row >= len(full):
                retry_due = len(full) < len(result['actions'])
                reason = f'动作块到达时已用完 RTC 时间窗（延迟 {elapsed} 步 ≥ 动作窗 {len(full)}）'
                drop(item, reason, age_s)
                if revised:
                    failed_block(reason, rid)
                elif live and pipe.row_for(now_tick) is None:
                    fall_back(reason, rid)
                return
            reach = pipe.validated_rows(first_row)
            if settings.get('blend_chunks', False):
                reach += 8  # reserve a validated tail for the next overlap
            if revised:
                reach = pipe.usable_horizon
            count = min(reach, len(full) - first_row, pipe.usable_horizon - elapsed)
            if count < 1:
                reason = '没有可按 RTC 时间轴执行的动作行'
                drop(item, reason, age_s)
                if revised:
                    failed_block(reason, rid)
                elif live and pipe.row_for(now_tick) is None:
                    fall_back(reason, rid)
                return
            if revised and len(full) < len(result['actions']) and count <= (pipe.delay_steps() or 1):
                reason = '截断后剩余可执行行数不足以衔接下一块'
                drop(item, reason, age_s)
                return failed_block(reason, rid)
            jump = None
            joint_mask = self._joint_mask_for_sides(exec_sides, dimension, policy_side)
            try:
                checked = self.validate_prediction(full[first_row:first_row + count],dimension,policy_side,rid,
                                                   recorder,step_offset=first_row,active_sides=exec_sides)
                if live:
                    measured, _ = self.source.state(observed_sides, dtype=np.float64)
                    validate_execution_chunk(checked, measured, exec_sides, dimension, policy_side, self.arm_models, settings,
                                             execute_steps=len(checked))
                    if pipeline and not item['referenced_mode'] and item['prefetched']:
                        drift = handover_jump(item['state'], measured, exec_sides, dimension, policy_side)
                        lead = handover_jump(measured, checked[0], exec_sides, dimension, policy_side)
                        if drift > settings['max_raw_jump_rad'] or lead > settings['max_target_delta_rad']:
                            raise PredictionRejected('无参考预取块与当前实测偏差过大')
                if not cold_start and last_raw is not None and pipe.current is not None:
                    jump = handover_jump(last_raw, checked[0], exec_sides, dimension, policy_side)
                    bkfs_stage_bridge = (
                        settings.get('blend_chunks', False)
                        and isinstance(carry, StageTail)
                        and self._bkfs_enabled()
                    )
                    if bkfs_stage_bridge:
                        # On BKFS stage transitions (e.g. steered grasp_soda_and_cup -> pour_soda_water),
                        # the first chunk of the new stage may start > max_raw_jump_rad away and already be
                        # moving. Track it from the last sent target (continuing its velocity) with a
                        # per-arm coordinated velocity/acceleration-limited catch-up.
                        bridge_cap = max(float(settings['max_raw_jump_rad']), 0.85)
                        if jump > bridge_cap + 1e-9:
                            raise PredictionRejected(f'拼接处目标跳变超限（{jump:.4f} > {bridge_cap:.4f} rad）')
                        checked = stage_entry_bridge(last_raw, self._tail_velocity(pipe, now_tick), checked)
                        checked = self.validate_prediction(checked, dimension, policy_side, rid, recorder,
                                                           step_offset=first_row, active_sides=exec_sides)
                        previous = np.vstack((last_raw, checked))
                        if np.any(joint_mask) and np.max(np.abs(np.diff(previous, axis=0))[:, joint_mask]) > .1 + 1e-9:
                            raise PredictionRejected('阶段过渡融合轨迹关节步长超过 0.1 rad')
                        if live:
                            validate_execution_chunk(checked, measured, exec_sides, dimension, policy_side,
                                                     self.arm_models, settings, execute_steps=len(checked))
                        jump = handover_jump(last_raw, checked[0], exec_sides, dimension, policy_side)
                    else:
                        if jump > settings['max_raw_jump_rad'] + 1e-9:
                            raise PredictionRejected(f'拼接处目标跳变超限（{jump:.4f} > {settings["max_raw_jump_rad"]:.4f} rad）')
                        if settings.get('blend_chunks', False) and carry is None:
                            checked = fuse_rows(pipe.current, now_tick, checked, frozen=frozen - elapsed)
                            checked = self.validate_prediction(checked, dimension, policy_side, rid, recorder,
                                                               step_offset=first_row, active_sides=exec_sides)
                            previous = np.vstack((last_raw, checked))
                            if np.any(joint_mask) and np.max(np.abs(np.diff(previous, axis=0))[:, joint_mask]) > .1 + 1e-9:
                                raise PredictionRejected('融合轨迹关节步长超过 0.1 rad')
                            if live:
                                validate_execution_chunk(checked, measured, exec_sides, dimension, policy_side,
                                                         self.arm_models, settings, execute_steps=len(checked))
                            jump = handover_jump(last_raw, checked[0], exec_sides, dimension, policy_side)
                elif (live and not cold_start and last_raw is None and settings.get('blend_chunks', False)
                      and self._bkfs_enabled() and np.shape(measured)[-1] == checked.shape[1]):
                    # The old-stage tail expired while this prefetched chunk was in flight: the robot is
                    # holding at its measured pose, but the chunk resumes `elapsed` rows into its own
                    # timeline. Bridge from the measured pose instead of jumping onto it in one tick.
                    checked = stage_entry_bridge(measured, None, checked)
                    checked = self.validate_prediction(checked, dimension, policy_side, rid, recorder,
                                                       step_offset=first_row, active_sides=exec_sides)
                    validate_execution_chunk(checked, measured, exec_sides, dimension, policy_side,
                                             self.arm_models, settings, execute_steps=len(checked))
                    jump = handover_jump(measured, checked[0], exec_sides, dimension, policy_side)
            except PredictionRejected as exc:
                return reject_chunk(str(exc), result['actions'], rid, now_tick)
            if cold_start and last_raw is not None:
                if not pipe.in_underrun:
                    self._wait_motion(recovery=False, teleop_right=self._grasp_teleop_active(sides, live))
                last_raw = None
            full[first_row:first_row + count] = checked
            timeline_start = now_tick if cold_start else item['obs_tick']
            tracking = self._tracking_reference(checked) if live else None
            pipe.install(Chunk(request_id=rid, actions=full, stamp_ns=stamp, obs_tick=timeline_start,
                               arrival_tick=now_tick, first_row=first_row, valid_rows=first_row + count,
                               tracking=tracking, referenceable=item['referenced_mode'],
                               first_sample=sample_index if cold_start and upsample else None,
                               raw_actions=np.array(result['actions'],dtype=np.float64,copy=True)))
            if live and self.harness and self.harness.cup is not None and 'right' in exec_sides:
                self.harness.cup_plan(rid, self._base_prompt(item['prompt']), full[max(first_row, free_start):, 13])
            if recovery_blocks and not item['referenced_mode']:
                recovery_blocks -= 1
                if recovery_blocks == 0:
                    self.rtc_fallback_reason = None
                    event('rtc_recovered', request_id=rid)
            failed_blocks = 0
            carry = None
            with self.lock:
                self.prediction = dict(actions=checked.tolist(), state=item['state'], dimension=dimension,
                                       side=policy_side)
                self.message = ('实机流水线运行中' if live else '流水线推理预览中 · 机器人未执行动作')
            event('rtc_switch', request_id=rid, first_row=first_row, rows=count, age_s=age_s, junction=jump,
                  applied=report.get('applied'), reason=report.get('reason'), tick=now_tick,
                  timeline_start=timeline_start, cold_start=cold_start, stage_ms=result.get('stage_ms'))
            self.log('策略返回', latency_ms=item['latency_ms'], observation_stamp=stamp, state=item['state'],
                     actions=checked.tolist(), first_row=first_row, rtc=report)

        def launch_if_due():
            nonlocal inflight, last_observation_ns, retry_due
            if fallback is not None or leave_for_grasp():
                return
            refresh_prompt()
            update_mode()
            now_tick = max(tick, current_tick())
            short_tail = (pipe.current is not None and len(pipe.current.actions) < horizon and
                          pipe.current.valid_rows - (now_tick - pipe.current.obs_tick) <= (pipe.delay_steps() or 1) + 1)
            if inflight is not None or (carry is None and not retry_due and not short_tail and not pipe.due(now_tick, False)):
                return
            obs, stamp = self.source.observation(active_prompt, dimension, policy_side)
            if self.cancelled.is_set() or (after_ns is not None and stamp <= after_ns):
                return
            if pipeline and last_observation_ns is not None and stamp <= last_observation_ns:
                return
            obs_tick = round((stamp / 1e9 - wall0) * fps)
            if pipe.current is not None and obs_tick < pipe.current.obs_tick:
                return  # Wait for camera data after a newly anchored timeline.
            if leave_for_grasp():
                return
            request_id = next(request_ids)
            request, delay, _ = pipe.build_request(session, request_id, obs_tick, launch_tick=now_tick,
                                                   allow_reference=carry is None)
            left_rtc = left_rtc_grasp_active()
            if left_rtc:
                request['dims'] = 7
            if recorder:
                recorder.observation(obs, stamp, self.source.observation_provenance, request_id=request_id)
            event('rtc_request', delay_estimate=delay, obs_tick=obs_tick, tick=now_tick, **request)
            retry_due = False
            last_observation_ns = stamp
            pipe.mark_launched(now_tick)
            inflight = dict(request_id=request_id, stamp=stamp, obs_tick=obs_tick,
                            state=obs['state'].tolist(), prompt=obs['prompt'],
                            prefetched=pipe.current is not None, freeze=request['delay'],
                            referenced_mode=pipe.method != 'none', rtc_dims=request.get('dims'),
                            wanted_reference='prev_request_id' in request)
            exec_sides = self._policy_sides(sides, live)
            if left_rtc:
                payload = self._prepare_observation(obs, exec_sides, rtc=request)
            elif pipe.method == 'none':
                payload = self._prepare_observation(obs, exec_sides)
            else:
                payload = self._prepare_observation(obs, exec_sides, rtc=request)
            threading.Thread(target=self._rtc_infer, args=(client, payload, inflight, results),
                             daemon=True, name='x1-rtc-infer').start()

        update_mode()
        t0, wall0 = time.monotonic(), time.time()
        if live:
            self._wait_motion(recovery=False, teleop_right=self._grasp_teleop_active(sides, live))
        while not self.cancelled.is_set() and not leave_for_grasp() and fallback is None:
            # Sleep until the tick, but act on a response the moment it lands (and start the next
            # inference right away) instead of noticing it up to a whole tick late.
            tick = sample_index * fps // send_fps
            due_at = t0 + sample_index * step
            while not self.cancelled.is_set() and not leave_for_grasp() and fallback is None:
                remaining = due_at - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = results.get(timeout=min(remaining, .004))
                except queue.Empty:
                    continue
                arrive(item)
                if not live and not self.cancelled.is_set():
                    launch_if_due()
            if self.cancelled.is_set() or leave_for_grasp() or fallback is not None:
                break
            late = int((time.monotonic() - t0) / step) - sample_index
            if late >= (1 if upsample or send_fps > 30 else 2):  # skip missed send points
                pipe.stats['overruns'] += late
                sample_index += late
            tick, remainder = divmod(sample_index * fps, send_fps)
            self.rtc_tick = tick
            if recorder and recorder.error:
                raise RuntimeError(recorder.error)
            try:
                arrive(results.get_nowait())
            except queue.Empty:
                pass
            if self.cancelled.is_set() or leave_for_grasp() or fallback is not None:
                break
            refresh_prompt()
            if leave_for_grasp():
                break
            marker = pipe.note_row(tick) if tick != last_accounted_tick else None
            last_accounted_tick = tick
            if marker:
                event('rtc_underrun', state=marker, tick=tick)
                if marker == 'underrun_start':
                    with self.lock:
                        self.message = '等待新动作块（缓冲不足，机器人保持当前目标）'
                    if live:
                        self._wait_motion(recovery=False, teleop_right=self._grasp_teleop_active(sides, live))
                else:
                    with self.lock:
                        self.message = '实机 RTC 运行中' if live else 'RTC 推理预览中 · 机器人未执行动作'
            selected = pipe.row_for(tick)
            if selected is not None:
                chunk, index = selected
                if (time.time_ns() - chunk.stamp_ns) / 1e9 > ttl - EXECUTION_TTL_MARGIN_S:
                    pipe.stats['dropped'] += 1        # the SDK worker would refuse it; hold and re-infer instead
                    pipe.current = None
                    event('rtc_drop', request_id=chunk.request_id, reason='执行时观测已过期', tick=tick)
                    sample_index += 1
                    continue
                row = chunk.actions[index]
                if live:
                    if leave_for_grasp():
                        break
                    fraction = 0 if chunk.first_sample == sample_index else remainder / send_fps
                    row = interpolate_action(chunk.actions, index, fraction, chunk.valid_rows)
                    if carry is not None:
                        row = carry.continue_with(row)
                        if row is None:
                            end_tail('阶段过渡续接已结束')
                            launch_if_due()
                            sample_index += 1
                            continue
                    exec_sides = self._policy_sides(sides, live)
                    teleop_now = self._grasp_teleop_active(sides, live)
                    tracking = None
                    if chunk.tracking is not None and carry is None:
                        row, tracking = chunk.tracking.command(row, index - chunk.first_row, fraction, send_fps, exec_sides)
                    response = self._send_row(row, chunk.request_id, index, chunk.stamp_ns, exec_sides, dimension,
                                              policy_side, recorder, tracking=tracking,
                                              sample_index=sample_index if upsample else None,
                                              teleop_right=teleop_now)
                    if self.cancelled.is_set():
                        break
                    if response.get('rejected'):
                        raw = chunk.raw_actions if chunk.raw_actions is not None else chunk.actions
                        fall_back(response['reason'], chunk.request_id, rejected_actions=raw)
                        if not pipeline:
                            break
                    elif response.get('discarded'):
                        restart('SDK 已激活，丢弃激活前的观测并重新推理')
                    else:
                        last_raw = row.copy()
                else:
                    last_raw = row.copy()
            if not self.cancelled.is_set():
                launch_if_due()
            sample_index += 1

        if inflight is not None and not self.cancelled.is_set():
            # Finish reading the RTC reply before using this websocket for sync inference.
            if live:
                self._wait_motion(recovery=False, teleop_right=self._grasp_teleop_active(sides, live))
            while not self.cancelled.is_set():
                try:
                    item = results.get(timeout=.05)
                except queue.Empty:
                    continue
                reason = 'RTC 无法续接，切换为同步执行' if fallback is not None else '抓取阶段切换为同步执行'
                arrive(item, discard_reason=reason)
                break
        return fallback

    def _send_row(self, row, request_id, step_index, stamp, sides, dimension, policy_side, recorder, *,
                  sample_index=None, tracking=None, teleop_right=False):
        """One physical command with every per-step check; shared by the sync and RTC loops."""
        # Check live sensor health for every action, even within a chunk.
        state, state_stamp = self.source.state(('left', 'right') if dimension == 14 else (policy_side,))
        with self.source.store.lock:
            self.source.store.camera_samples(time.time_ns())
        offsets = {'left': 0, 'right': 7} if dimension == 14 else {policy_side: 0}
        targets = {s: row[offsets[s]:offsets[s] + 7].tolist() for s in sides}
        if (self.harness and self.harness.cup is not None and 'right' in targets
                and 0 <= (time.time_ns() - state_stamp) / 1e9 <= MAX_SAMPLE_GAP_S
                and not self.cancelled.is_set()):
            original = targets['right'][6]
            targets['right'][6], commit = self.harness.cup_command(request_id, original, state, state_stamp)
            if commit:
                self._harness_event('cup_grasp_commit', step_index=step_index, **commit)
        if recorder:
            if recorder.error:
                raise RuntimeError(recorder.error)
            context = dict(request_id=request_id, step_index=step_index)
            if self.harness and self.harness.cup is not None and 'right' in targets:
                context['policy_right_gripper'] = float(row[offsets['right'] + 6])
            if sample_index is not None:
                context['sample_index'] = sample_index
            self.motion.context = context
            if not recorder.event('action_request', target=targets, observation_stamp_ns=stamp, tracking=tracking, **context):
                raise RuntimeError(recorder.error or 'Rollout 已关闭')
        if self.cancelled.is_set():
            return dict(discarded=True)
        extra = {}
        if tracking:
            extra['tracking'] = tracking
        if self.settings.get('grasp_right_teleop', False):
            extra['teleop_right'] = bool(teleop_right)
        response = self.motion.send(targets, stamp, self.cancelled, **extra)
        if recorder:
            recorder.event('action_response', response=response, **context)
        if not response.get('rejected') and not response.get('discarded'):
            with self.lock:
                self.applied = response.get('applied', {})
                for side_name, values in targets.items():
                    self.last_gripper_targets[side_name] = float(values[6])
                if 'teleop_right' in response:
                    self.teleop_right_status = response['teleop_right']
                self.commands += len(self.applied)
                if self.applied or teleop_right:
                    self.consecutive_rejections = 0
            self.log('实机回执', **response)
        return response

    def validate_prediction(self, raw, dimension, policy_side, request_id, recorder, *, execute_steps=None,
                            step_offset=0, active_sides=None):
        clips = []
        actions = validate_actions(raw,dimension,self.arm_models,policy_side,execute_steps=execute_steps,
            gripper_tolerance=self.settings.get('gripper_tolerance',0.),
            joint_limit_tolerance=self.settings.get('joint_limit_tolerance',0.),
            joint_limit_inset=self.settings.get('joint_limit_inset',0.),joint_clips=clips,
            active_sides=active_sides)
        if recorder:
            if clips:
                joints = {}
                for item in clips:
                    key = f"{item['side']}_{item['joint']}"
                    summary = joints.setdefault(key,dict(side=item['side'],joint=item['joint'],count=0,
                        max_correction_rad=0.,max_overshoot_rad=0.))
                    summary['count'] += 1
                    for field, source in [('max_correction_rad','correction_rad'),('max_overshoot_rad','overshoot_rad')]:
                        summary[field] = max(summary[field],item[source])
                count = len(actions) if execute_steps is None else min(len(actions),execute_steps)
                recorder.event('joint_clipped',request_id=request_id,first_row=step_offset,rows=count,
                    changed_values=len(clips),inset_rad=self.settings.get('joint_limit_inset',0.),
                    max_correction_rad=max(c['correction_rad'] for c in clips),
                    max_overshoot_rad=max(c['overshoot_rad'] for c in clips),joints=list(joints.values()))
            offsets = [6,13] if dimension==14 else [6]
            count = len(actions) if execute_steps is None else min(len(actions),execute_steps)
            grip_delta = float(np.max(np.abs(actions[:count,offsets]-np.asarray(raw)[:count,offsets])))
            if grip_delta > 0:
                recorder.event('gripper_clipped',request_id=request_id,max_overshoot=grip_delta)
        return actions

    def sdk_event(self, event, recorder):
        if event.get('event')=='joint_ack':
            with self.lock:
                if self.stop_reason!='stalled':
                    self.consecutive_rejections = 0
        if recorder:
            recorder.event('sdk_event',**event)

    def reject_prediction(self, reason, actions, *, request_id=None, keep_prediction=False):
        now = time.time_ns()
        if self.harness and self.harness.cup is not None:
            self.harness.discard_cup_plan()
        with self.lock:
            if not keep_prediction:
                self.prediction = None
            self.consecutive_rejections += 1
            count = self.consecutive_rejections
            limit = self.settings.get('max_consecutive_rejections',30)
            self.message = f'等待合法解：{reason}'
        raw = actions.tolist() if isinstance(actions, np.ndarray) else actions
        self.log('预测已丢弃，等待新观测后重新推理', reason=reason,
                 raw_actions=diagnostic_data(raw), rejected_at_ns=now,request_id=request_id)
        if self.rollout and not self.rollout.closed:
            self.rollout.event('prediction_rejected', request_id=request_id, reason=reason,
                               rejected_at_ns=now,consecutive_rejections=count)
        if count >= limit:
            message = f'连续 {count} 次预测被拒（最近原因：{reason}），已停止；请检查起始姿态/限位/模型输出'
            with self.lock:
                self.stop_reason = 'stalled'
            self.log(message,consecutive_rejections=count,request_id=request_id)
            if self.rollout and not self.rollout.closed:
                self.rollout.event('stalled',request_id=request_id,consecutive_rejections=count,reason=reason,
                                   error=message)
            raise RuntimeError(message)
        return now

    # ------------------------------------------------------------------ stage harness
    def _decorate_prompt(self, base):
        if (self.metadata or {}).get('recap'):
            prefix = (self.metadata or {}).get('advantage_prefix') or 'Advantage: positive. '
            if prefix and not base.startswith(prefix):
                return prefix + base
        return base

    def _base_prompt(self, prompt):
        text = str(prompt or '')
        if (self.metadata or {}).get('recap'):
            prefix = (self.metadata or {}).get('advantage_prefix') or 'Advantage: positive. '
            if prefix and text.startswith(prefix):
                return text[len(prefix):]
        return text

    def policy_prompt(self, prompt):
        harness = self.harness
        base = harness.prompt() if harness is not None and self.running else prompt
        return self._decorate_prompt(base)

    def _harness_event(self, kind, **data):
        title = {'stage_transition': '阶段切换', 'stage_override': '阶段人工切换', 'stage_alarm': '阶段报警',
                 'stage_complete': '单阶段完成', 'cup_grasp_commit': '右夹爪提前闭合'}.get(kind, kind)
        details = data.copy()
        if 'message' in details:
            title += ' · ' + details.pop('message')
        self.log(title, **details)
        recorder = self.rollout
        if recorder is not None and not recorder.closed:
            try:
                recorder.event(kind, **data)
            except Exception:
                pass

    def _harness_loop(self, harness, run_event):
        """Feed the measured state to the stage harness at the control rate while the run lasts."""
        fps = self.settings['fps']
        failures = 0
        reward = None
        while not (run_event.is_set() or self.harness_stop.is_set()):
            tick = time.monotonic()
            try:
                state, stamp = self.source.state(('left', 'right'), dtype=np.float64)
                failures = 0
                transition, new = harness.feed(state, stamp=stamp)
                if self._expo_enabled():
                    if harness.stage == 'grasp_soda_and_cup':
                        if reward is None:
                            reward = GraspReward()
                        reason = reward.observe(stamp / 1e9, state[7:14])
                    else:
                        reason = reward.finish() if reward is not None else None
                        reward = None
                    if reason:
                        src = 'measured_live' if self.mode == 'live' else 'measured_preview'
                        self._harness_event('expo_reward', reason=reason, reward=int(reason=='held_in_pose'),
                                            source=src, stamp_ns=stamp)
                if harness.single_stage and harness.finished:
                    reason = '当前阶段已完成，单阶段运行结束'
                    self.pause(reason, expected_event=run_event)
                    self._harness_event('stage_complete', stage=harness.snapshot()['stage'],
                                        reason=transition[3] if transition else reason, prompt=harness.prompt())
                    return
                pausing_alarm = next((a for a in new if not a.get('advisory_only')), None)
                if pausing_alarm and self.settings.get('harness_alarm_pause', False) and self.mode == 'live':
                    self.pause('阶段报警，已暂停：' + pausing_alarm['message'], expected_event=run_event)
            except Exception as exc:
                failures += 1
                if failures == fps:                      # one second without a valid state
                    harness.external_alarm('state', '阶段状态机读不到关节状态：' + str(exc))
            self.harness_stop.wait(max(0., 1 / fps - (time.monotonic() - tick)))

    def harness_step(self, delta):
        if self.harness is None:
            raise ValueError('阶段状态机未启用')
        self.harness.step(delta)

    def harness_acknowledge(self):
        if self.harness is not None:
            self.harness.acknowledge()

    def pause(self, reason='已暂停；重新连接策略后可手动开始', expected_event=None):
        with self.lock:
            if expected_event is not None and (self.cancelled is not expected_event or not self.running):
                return
            self.stop_reason = reason
            self.cancelled.set()
            client, self.client = self.client, None
            motion = self.motion
        # EOF reaches the command worker immediately; an in-flight policy call
        # or SDK RPC cannot cause another arm/gripper command after cancellation.
        if motion and motion.process:
            with motion.io_lock:
                if not motion.process.stdin.closed:
                    motion.process.stdin.close()
        if client:
            client.close()

    def close(self):
        self.pause()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=30)
            if self.thread.is_alive():
                raise RuntimeError('推理线程仍在清理，请稍后重试')
        if self.motion:
            self.motion.close()
            self.motion = None
        self.source.close()

    def snapshot(self):
        with self.lock:
            return dict(running=self.running, message=self.message, error=self.error,
                        policy_connected=self.client is not None, metadata=deepcopy(self.metadata),
                        prediction=deepcopy(self.prediction), applied=deepcopy(self.applied),
                        requests=self.requests, commands=self.commands, latency_ms=self.latency_ms,
                        consecutive_rejections=self.consecutive_rejections,
                        max_consecutive_rejections=self.settings.get('max_consecutive_rejections',30),
                        elapsed_s=(0. if self.started_at is None else
                                   (time.monotonic() if self.running else self.ended_at or self.started_at) - self.started_at),
                        duration_s=self.settings.get('duration_s', 300.), mode=self.mode,
                        rollout_path=self.latest_rollout,
                        rtc=(self.rtc.status(self.rtc_tick) if self.rtc is not None else None),
                        rtc_fallback_reason=self.rtc_fallback_reason,
                        rollout_recording=bool(self.rollout and not self.rollout.closed),
                        rollout_error=self.rollout.error if self.rollout else '',
                        teleop_right=deepcopy(self.teleop_right_status),
                        bkfs=deepcopy(self.bkfs_report),
                        bkfs_track=(self.bkfs_tracker.snapshot() if self.bkfs_tracker is not None
                                    else deepcopy(self.bkfs_track_status)),
                        harness=self.harness.snapshot() if self.harness is not None else None,
                        active_prompt=(self._decorate_prompt(
                            self.harness.prompt() if self.harness is not None else self.active_prompt
                        ) if (self.running or self.harness is not None or self.active_prompt) else ''),
                        logs=list(self.logs))
