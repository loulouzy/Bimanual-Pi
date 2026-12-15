import os
"""Read-only observations and policy contract shared by GUI and execution worker."""
from copy import deepcopy
import json
from pathlib import Path
import threading
import time

import numpy as np

from x1_data_collection.core import SampleStore, load_config, SourceSampleRejected
from x1_data_collection.sources import RemoteSource, calibrate_clock
from piper_x1_teleop.teleop.kinematics import ArmModel, MODELS

from .checkpoint import PROFILES, checkpoint_available
from .rollout import DEFAULT_ROLLOUT_ROOT

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = Path(os.environ.get('X1_CHECKPOINTS_DIR', str(Path.home() / 'x1_checkpoints')))
CAMERAS = {'head': 'front', 'left_wrist': 'left', 'right_wrist': 'right'}
NAMES = [f'{side}_{name}' for side in ('left', 'right') for name in
         ('J1', 'J2', 'J3', 'J4', 'J5', 'J6', '夹爪')]


class PredictionRejected(ValueError):
    """Recoverable model content error, distinct from feedback or transport faults."""


def defaults():
    return dict(collection_config=str(ROOT / 'x1_data_collection/config.json'),
                endpoint='ws://127.0.0.1:8000', service_mode='local', weights_root=str(DEFAULT_WEIGHTS),
                policy_python=str(ROOT / '.venvs/x1-openpi-inference/bin/python'),
                openpi_root=str(ROOT / 'third_party/openpi'), device='cuda', preload_model=True,
                fps=30, command_fps=0, execute_steps=10, response_timeout_s=3., observation_ttl_s=1.5,
                arm_feedback_ttl_s=.75, max_target_delta_rad=.4, max_step_rad=.08,
                tracking_error_grace_s=.25, tracking_error_hard_rad=.22,
                max_raw_jump_rad=.35, plausible_speed_rad_s=2.,
                inference_max_speed_rad_s=[.4]*6, inference_max_accel_rad_s2=[1.2]*6,
                inference_trajectory="ruckig", inference_max_jerk_rad_s3=[75.]*6,
                lift_reference_m=.304, lift_warning_tolerance_m=.005, rtc_default_enabled=True,
                gripper_step_ratio=.015/.08, duration_s=300.,
                gripper_tolerance=.05, rtc_method='inpaint', rtc_execute_steps=20, rtc_beta=5.,
                rtc_reinfer_immediate=False, rtc_blend_ms=680,
                joint_limit_tolerance=.05, joint_limit_inset=.015, max_consecutive_rejections=30,
                cup_grasp_assist=False, grasp_right_teleop=False, pour_relaxed_timeout=True,
                bkfs_mode='off', bkfs_vision_mode='lingbot_yolo26', bkfs_cup_xyz=[0.733, -0.243, 0.194],
                bkfs_pour_rel_xyz=[0.021, 0.076, 0.135],
                bkfs_bimanual_pour=True, bkfs_standoff=True, bkfs_handoff=False, bkfs_live_track=False,
                expo_preview=False, expo_live=False, expo_beta_scale=.5,
                expo_explore=True, expo_explore_scale=.25, expo_pos_penalty=.6, expo_vel_penalty=.05,
                expo_online_work_dir=str(ROOT / 'outputs/expo_ft_assessment/online_run'),
                condition_chunks=True, blend_chunks=True, pipeline_sync=True, track_velocity=True,
                p0_field_revision=True, harness_default_enabled=True,
                rtc_delay_margin=1, denoise_steps=10, record_rollouts=True, rollout_root=DEFAULT_ROLLOUT_ROOT,
                preparation_timeout_s=420., stable_observation_s=5.)


def checkpoint_matches(metadata, expected):
    if not expected:
        return True
    actual = metadata.get('checkpoint')
    return bool(actual and Path(actual).expanduser().resolve() == Path(expected).expanduser().resolve())


def models():
    return {side: ArmModel(MODELS / 'ex001_robot.urdf', f'{side}_arm_joint', True)
            for side in ('left', 'right')}


def contract(metadata):
    if not isinstance(metadata, dict):
        raise ValueError('策略服务没有提供 X1 元数据')
    if metadata.get('robot_type') != 'quanta_x1' or metadata.get('action_mode') != 'absolute':
        raise ValueError('策略必须声明 quanta_x1 / absolute，不能使用其他机器人的动作协议')
    dimension = metadata.get('dimension', len(metadata.get('dimension_names', [])))
    if dimension not in (7, 14) or metadata.get('adapt_to_pi') is not False:
        raise ValueError('策略必须为 7/14 维，且 adapt_to_pi=false')
    if dimension == 7 and metadata.get('side') not in ('left', 'right'):
        raise ValueError('7 维策略必须声明 side=left/right')
    return dimension, metadata.get('side')


def validate_actions(value, dimension, arm_models, side=None, *, execute_steps=None, gripper_tolerance=0.,
                     joint_limit_tolerance=0., joint_limit_inset=0., joint_clips=None, active_sides=None):
    actions = np.asarray(value, dtype=np.float64)
    if actions.ndim != 2 or not 1 <= len(actions) <= 100 or actions.shape[1] != dimension:
        raise ValueError(f'动作必须是 [1..100, {dimension}]，实际为 {actions.shape}')
    if not np.isfinite(actions).all():
        raise PredictionRejected('策略动作包含 NaN/Inf')
    if execute_steps is not None and (isinstance(execute_steps, bool) or
            not isinstance(execute_steps, (int, np.integer)) or execute_steps < 1):
        raise ValueError('执行前缀长度必须为正整数')
    for name, number in [('gripper_tolerance',gripper_tolerance), ('joint_limit_tolerance',joint_limit_tolerance),
                         ('joint_limit_inset',joint_limit_inset)]:
        if not np.isfinite(number) or number < 0:
            raise ValueError(name + ' 必须为非负有限数')
    # Every response retains its complete shape and finite-value check. Only
    # the prefix consumed before replanning can become a physical target.
    checked = actions if execute_steps is None else actions[:execute_steps]
    sides = ('left', 'right') if dimension == 14 else (side,)
    enforced = set(sides) if active_sides is None else set(active_sides)
    for index, name in enumerate(sides):
        limits = arm_models[name].limits
        if np.any(limits[:,0]+joint_limit_inset >= limits[:,1]-joint_limit_inset):
            raise ValueError(name + ' 关节内缩量过大')
        if name not in enforced:
            continue
        for step, row in enumerate(checked):
            joints = row[index*7:index*7+6]
            excess = np.maximum(np.maximum(limits[:,0]-joints,joints-limits[:,1]),0.)
            if np.max(excess) > joint_limit_tolerance + 1e-9:
                j = int(np.argmax(excess))
                raise PredictionRejected(f'{name} 第 {step+1} 步策略关节目标越界：J{j+1} '
                                         f'原始值 {joints[j]:.6f}，超限 {excess[j]:.6f} rad '
                                         f'> 容差 {joint_limit_tolerance:.6f} rad')
        grip = checked[:, index * 7 + 6]
        # A flow model regresses to values like -0.02 at a fully open/closed gripper. That is
        # numerical noise, not a bad prediction: tolerate it and clip, but reject real violations.
        bad = (grip < -gripper_tolerance) | (grip > 1 + gripper_tolerance)
        if np.any(bad):
            step = int(np.flatnonzero(bad)[0])
            raise PredictionRejected(f'策略夹爪必须在 0–1 范围内（{name} 第 {step+1} 步：{grip[step]:.6f}）')
    if gripper_tolerance > 0 or joint_limit_tolerance > 0 or joint_limit_inset > 0 or enforced != set(sides):
        # Only the prefix that can become a physical target is clipped; the unexecuted tail stays raw.
        actions = actions.copy()
        clips = []
        max_excess = 0.
        for index,name in enumerate(sides):
            limits = arm_models[name].limits
            raw = checked[:,index*7:index*7+6]
            bounded = np.clip(raw,limits[:,0]+joint_limit_inset,limits[:,1]-joint_limit_inset)
            arm_models[name].validate(bounded[0])
            if name in enforced:
                excess = np.maximum(np.maximum(limits[:,0]-raw,raw-limits[:,1]),0.)
                max_excess = max(max_excess,float(np.max(excess)))
                for step,joint in np.argwhere(bounded != raw):
                    clips.append(dict(side=name,joint=f'J{joint+1}',joint_index=int(joint),step_index=int(step),
                                      raw_value=float(raw[step,joint]),clipped_value=float(bounded[step,joint]),
                                      overshoot_rad=float(excess[step,joint]),
                                      correction_rad=float(abs(bounded[step,joint]-raw[step,joint])),
                                      inset_rad=float(joint_limit_inset)))
            actions[:len(checked),index*7:index*7+6] = bounded
            column = index * 7 + 6
            actions[:len(checked), column] = np.clip(actions[:len(checked), column], 0., 1.)
        if joint_clips is not None:
            joint_clips.extend(dict(item,max_overshoot=max_excess) for item in clips)
    return actions


def command_frequency(settings):
    """Zero or missing means send at the policy frequency (including older saved settings)."""
    policy_fps = float(settings['fps'])
    command_fps = float(settings.get('command_fps', 0)) or policy_fps
    if (not np.isfinite([policy_fps, command_fps]).all()
            or not 10 <= policy_fps <= command_fps <= 50
            or not (policy_fps.is_integer() and command_fps.is_integer())):
        raise ValueError('关节发令频率须至少等于动作序列频率，最高 50 Hz，且均为整数')
    return int(command_fps)


def interpolate_action(actions, index, fraction, end):
    """Interpolate joint targets within a validated chunk and hold the gripper value."""
    row = actions[index]
    if fraction == 0 or index + 1 >= end:
        return row
    sample = row + fraction * (actions[index + 1] - row)
    sample[6::7] = row[6::7]
    return sample


def inference_motion_limits(config, settings):
    """Inference-only override, capped by the training trajectory limits.

    Keep the collection/teleoperation config and initial-pose limits untouched.
    Older callers without the override retain their supplied base limits.
    """
    values = []
    for key, base, cap in [('inference_max_speed_rad_s', 'max_speed_rad_s', 1.5),
                           ('inference_max_accel_rad_s2', 'max_accel_rad_s2', 7.5)]:
        value = np.asarray(settings.get(key, config[base]), dtype=float)
        if value.shape != (6,) or not np.isfinite(value).all() or np.any(value <= 0) or np.any(value > cap):
            raise ValueError(f'{key} 必须为 J1–J6 的六个正有限值，且不超过采集上限 {cap}')
        values.append(value)
    speed, accel = values
    fps, step = command_frequency(settings), float(settings['max_step_rad'])
    if not np.isfinite([fps, step]).all() or fps < 10 or step <= 0:
        raise ValueError('推理频率须至少 10 Hz，实际下发步长须为正有限值')
    trajectory = settings.get('inference_trajectory','ruckig')
    if trajectory not in ('ruckig','rate_limiter'):
        raise ValueError('inference_trajectory 必须为 ruckig 或 rate_limiter')
    jerk = np.asarray(settings.get('inference_max_jerk_rad_s3',[75.]*6),dtype=float)
    if jerk.shape != (6,) or not np.isfinite(jerk).all() or np.any(jerk<=0) or np.any(jerk>75):
        raise ValueError('推理 jerk 必须为六个正有限值，且不超过采集上限 75 rad/s³')
    profile = 'custom'
    for name, v, a in [('default', .4, 1.2), ('A', .8, 3.), ('B', 1.5, 7.5)]:
        if np.allclose(speed, v, rtol=0, atol=1e-9) and np.allclose(accel, a, rtol=0, atol=1e-9):
            profile = name
    return dict(profile=profile,trajectory=trajectory,jerk_rad_s3=jerk.tolist(), requested_speed_rad_s=speed.tolist(),
                effective_speed_rad_s=np.minimum(speed, step*fps).tolist(), accel_rad_s2=accel.tolist())


def joint_inset_safety(config, settings):
    """Conservative discrete braking invariant: v²/(2a) - distance <= V*dt.

    From rest, with goals inside the inset interval, a braking step reduces
    this surplus by a*dt²/2; a speed-selected step bounds it by V*dt. Hence
    crossing the goal cannot pass the physical limit when inset > V*dt.
    An already infeasible measured/moving state is still rejected by the SDK.
    """
    fps = command_frequency(settings)
    if not np.isfinite(fps) or fps < 10:
        raise ValueError('关节内缩核算需要至少 10 Hz 的有限频率')
    dt = 1./fps
    motion = inference_motion_limits(config, settings)
    speed = np.asarray(motion['effective_speed_rad_s'])
    accel = np.asarray(motion['accel_rad_s2'])
    if (not np.isfinite(dt) or not 0 < dt <= .1 or speed.shape != (6,) or accel.shape != (6,) or
            not np.isfinite(speed).all() or not np.isfinite(accel).all() or
            np.any(speed <= 0) or np.any(accel <= 0)):
        raise ValueError('关节内缩核算所需限速参数无效')
    bound = float(np.max(speed*dt))
    inset = float(settings['joint_limit_inset'])
    if motion['trajectory']=='ruckig':
        if not np.isfinite(inset) or inset <= 1e-8:
            raise ValueError('Ruckig 预测目标内缩须大于 1e-8 rad 数值精度')
        jerk = np.asarray(motion['jerk_rad_s3'])
        # Stop from the speed ceiling with zero acceleration; this is a
        # diagnostic distance, not an inset minimum or an arbitrary-state bound.
        brake = np.where(speed >= accel**2/jerk,
                         speed/2*(speed/accel+accel/jerk),speed*np.sqrt(speed/jerk))
        return dict(dt_s=dt,**motion,inset_rad=inset,
                    braking_distance_zero_acceleration_rad=brake.tolist(),
                    guard='exact_polynomial_full_path_and_bounded_velocity_stop',
                    inset_is_braking_distance=False,
                    limitation='Every proposed Ruckig path, including braking, must fit physical limits. '
                               'Inset alone does not guarantee feasibility of an existing moving state.')
    if not np.isfinite(inset) or inset <= bound + 1e-9:
        raise ValueError(f'关节内缩 {inset:.6f} rad 不足；当前限速需大于 {bound:.6f} rad（有效速度 / 频率）')
    return dict(dt_s=dt,**motion,
                braking_distance_rad=(speed**2/(2*accel)).tolist(),
                single_step_overshoot_bound_rad=bound,inset_rad=inset)


def validate_measured_joints(measured, arm_model, side=None):
    """Apply the strict arm limits and identify the axis in a feedback fault."""
    arm = {'left': '左臂', 'right': '右臂'}.get(side, '机械臂')
    try:
        return arm_model.validate(measured)
    except ValueError as exc:
        joints = np.asarray(measured, dtype=float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError(f'{arm}实测关节反馈无效，需要六个有限数值') from exc
        lower, upper = arm_model.limits.T
        excess = np.maximum(lower - joints, joints - upper)
        joint = int(np.argmax(excess))
        raise ValueError(
            f'{arm} J{joint+1} 实测关节反馈越界：{joints[joint]:+.6f} rad，'
            f'允许范围 [{lower[joint]:g}, {upper[joint]:g}] rad，'
            f'超限 {excess[joint]:.3g} rad'
        ) from exc


def guard_target(target, measured, previous, arm_model, max_delta, max_step, *, side=None):
    # Bad hardware feedback is fatal, never an excuse to retry model predictions.
    measured = validate_measured_joints(measured, arm_model, side)
    target = np.asarray(target, dtype=float)
    if target.shape != (7,):
        raise ValueError('实机动作协议必须为 7 维')
    if not np.isfinite(target).all() or not 0 <= target[6] <= 1:
        raise PredictionRejected('策略目标数值非法或夹爪不在 0–1 范围内')
    try:
        arm_model.validate(target[:6])
    except ValueError as exc:
        raise PredictionRejected('策略关节目标越界') from exc
    def difference_reason(reference, limit, reason):
        delta = np.abs(target[:6] - reference)
        joint = int(np.argmax(delta))
        if delta[joint] > limit + 1e-9:
            name = f'{side} J{joint+1}' if side else f'J{joint+1}'
            raise PredictionRejected(f'{reason}（{name}：{delta[joint]:.4f} > {limit:.4f} rad；'
                                     f'参考 {reference[joint]:.4f} → 目标 {target[joint]:.4f}）')
    if max_delta is not None:
        difference_reason(measured, max_delta, '策略目标偏离实测关节过大')
    if previous is not None:
        difference_reason(np.asarray(previous), max_step, '相邻策略目标跳变超限')
    return target


def limit_target_delta(target, measured, max_delta):
    """Limit a validated policy target relative to fresh feedback, before trajectory planning."""
    if not np.isfinite(max_delta) or max_delta <= 0:
        raise ValueError('策略目标相对实测限幅必须为正有限值')
    joints = np.clip(target[:6], measured - max_delta, measured + max_delta)
    return target if np.array_equal(joints, target[:6]) else np.r_[joints, target[6]]


def validate_execution_chunk(actions, state, sides, dimension, policy_side, arm_models, settings, *,
                             legacy_delta_check=False, execute_steps=None):
    """Check policy rows before execution. The worker limits their lead against fresh feedback."""
    if legacy_delta_check:
        plausible_speed = float(settings.get('plausible_speed_rad_s', 2.))
        if not np.isfinite(plausible_speed) or plausible_speed < 0:
            raise ValueError('规划合理速度必须为非负有限值')
    offsets = {'left': 0, 'right': 7} if dimension == 14 else {policy_side: 0}
    for side in sides:
        offset = offsets[side]
        measured = state[offset:offset + 6]
        # A new prediction starts a new goal sequence. Its first goal is
        # approached through the SDK limiter, rather than compared to an ACK
        # that may deliberately lag behind the previous policy goal.
        last = None
        count = settings['execute_steps'] if execute_steps is None else execute_steps
        for i, row in enumerate(actions[:count]):
            allowed = settings['max_target_delta_rad'] + i / settings['fps'] * plausible_speed if legacy_delta_check else None
            try:
                target = guard_target(row[offset:offset + 7], measured, last, arm_models[side],
                                      allowed, settings['max_raw_jump_rad'], side=side)
            except PredictionRejected as exc:
                limit = '' if allowed is None else f'，允许值 {allowed:.4f} rad'
                raise PredictionRejected(f'第 {i} 行（从 0 开始）{limit}：{exc}') from exc
            last = target[:6]


class ObservationSource:
    """Reuse ROS subscription and causal alignment, without opening Piper CAN."""
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.config = load_config(self.config_path)
        self.store = SampleStore(self.config)
        self.remote = None
        self.connected = False
        self.lifecycle = threading.RLock()
        self.recording_lock = threading.RLock()
        self.recorder = None
        self.observation_provenance = {}

    def configure_freshness(self, settings):
        arm_age = float(settings['arm_feedback_ttl_s'])
        camera_age = float(settings['observation_ttl_s'])
        if not np.isfinite([arm_age,camera_age]).all() or min(arm_age,camera_age) <= 0:
            raise ValueError('反馈/观测年龄必须为正有限值')
        with self.store.lock:
            # Source ingestion accepts both streams; state selection below
            # independently enforces the stricter arm-feedback age.
            self.config.update(max_age_s=max(arm_age,camera_age),
                               camera_max_age_s=camera_age, inference_arm_age_s=arm_age)

    def error(self, stream, reason):
        with self.store.lock:
            self.store.errors[stream] = str(reason)
        with self.recording_lock:
            if self.recorder:
                self.recorder.event('source_error', stream=stream, reason=str(reason))

    def ingest(self, meta, payload):
        stream = meta['stream']
        if stream == 'error':
            self.error('remote', meta['reason'])
            return
        if stream == 'source/rejected':
            self.error(meta['source_stream'], meta['reason'])
            return
        try:
            accepted = self.store.ingest(meta, payload)
            with self.recording_lock:
                if self.recorder:
                    self.recorder.sample(accepted, payload)
        except (SourceSampleRejected, ValueError, KeyError, TypeError) as exc:
            self.error(stream, str(exc))

    def attach_recorder(self, recorder):
        with self.recording_lock:
            if self.recorder:
                raise RuntimeError('已有 Rollout 在记录')
            with self.store.lock:
                for history in self.store.history.values():
                    if history:
                        recorder.sample(*history[-1])
            self.recorder = recorder

    def detach_recorder(self, recorder):
        with self.recording_lock:
            if self.recorder is recorder:
                self.recorder = None

    def connect(self):
        with self.lifecycle:
            if self.remote:
                raise ValueError('请先断开已有相机连接')
            self.store = SampleStore(self.config)
            clock = calibrate_clock(self.config['ssh_host'])
            self.store.offset_ns = clock['offset_ns']
            self.store.clock_uncertainty_s = clock['uncertainty_s']
            remote = RemoteSource(self.config, self.ingest, self.error,
                                  ROOT / 'x1_inference/logs/cameras.log')
            self.remote = remote
            try:
                remote.start()
                self.connected = True
            except Exception:
                remote.close()
                self.remote = None
                raise

    def close(self):
        with self.lifecycle:
            self.connected = False
            if self.remote:
                self.remote.close()
                self.remote = None

    def state(self, sides=('left', 'right'), now=None, *, dtype=np.float32):
        now = time.time_ns() if now is None else now
        with self.store.lock:
            if not self.connected or 'remote' in self.store.errors:
                raise ValueError(self.store.errors.get('remote', '相机和状态尚未连接'))
            uncertainty = self.store.clock_uncertainty_s
            if uncertainty is None or uncertainty > self.config['max_clock_uncertainty_s']:
                raise ValueError('跨机时钟误差过大，请重新连接')
            arm_age = self.config.get('inference_arm_age_s', self.config['max_age_s'])
            status = self.store.choose('robot_state', now, arm_age)
            data = status['data']
            if data.get('robot_state') == 7 or data.get('error_msg', '').strip():
                raise ValueError('X1 保护/错误：' + str(data))
            state, stamps = [], [status['aligned_timestamp_ns']]
            for side in sides:
                arm = self.store.choose('arm_state/' + side, now, arm_age)
                grip = self.store.choose('gripper_state/' + side, now, arm_age)
                state.extend(arm['position'])
                state.append(float(np.clip(grip['position'][0] / self.config['x1_gripper_full_open'], 0, 1)))
                stamps.extend([arm['aligned_timestamp_ns'], grip['aligned_timestamp_ns']])
            return np.asarray(state, dtype=dtype), min(stamps)

    def observation(self, prompt, dimension=14, side=None):
        import cv2
        now = time.time_ns()
        sides = ('left', 'right') if dimension == 14 else (side,)
        with self.store.lock:
            state, stamp = self.state(sides, now)
            cameras = self.store.camera_samples(now)
            streams = ['robot_state', *[f'{kind}/{s}' for s in sides
                       for kind in ('arm_state', 'gripper_state')]]
            self.observation_provenance = {name: deepcopy(self.store.choose(name, now,
                                           self.config.get('inference_arm_age_s', self.config['max_age_s'])))
                                           for name in streams}
            self.observation_provenance.update({'camera/' + key: deepcopy(meta) for key, meta in cameras.items()})
            payloads = {}
            for key, meta in cameras.items():
                payloads[key] = next(payload for sample, payload in self.store.history['camera/' + key]
                                     if sample is meta)
                stamp = min(stamp, meta['aligned_timestamp_ns'])
        images = {}
        for key, payload in payloads.items():
            bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(key + ' 图像解码失败')
            # Match export_edited's training pixels, rather than relying on a
            # different image library to rescale the native camera resolution.
            height, width = bgr.shape[:2]
            scale = min(224 / width, 224 / height)
            resized = cv2.resize(bgr, (max(1, round(width * scale)), max(1, round(height * scale))))
            canvas = np.zeros((224, 224, 3), dtype=np.uint8)
            h, w = resized.shape[:2]
            canvas[(224 - h) // 2:(224 - h) // 2 + h, (224 - w) // 2:(224 - w) // 2 + w] = resized
            images[CAMERAS[key]] = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        return dict(state=state, images=images, prompt=prompt), stamp


def checkpoints(root):
    """Only published checkpoints, never .upload directories."""
    root = Path(root).expanduser()
    if not root.is_dir():
        return []
    if checkpoint_available(root):
        return [root] if root.name.isdigit() else []
    # Prefer RECAP families first (newest first), then static PROFILES order.
    dynamic = sorted(
        [p for p in root.iterdir()
         if p.is_dir() and not p.name.startswith('.') and p.name not in PROFILES
         and ((p / 'recap_profile.json').is_file() or p.name.startswith('x1_recap_'))],
        key=lambda p: p.name, reverse=True,
    )
    families = dynamic + [root / name for name in PROFILES if (root / name).is_dir()]
    published = []
    for family in families or [root]:
        steps = [p for p in family.iterdir() if p.is_dir() and p.name.isdigit() and checkpoint_available(p)]
        published.extend(sorted(steps, key=lambda p: int(p.name), reverse=True))
    return published


def base_robot_config(source):
    dual_path = (source.config_path.parent / source.config['teleop_config']).resolve()
    dual = json.loads(dual_path.read_text())
    base = json.loads((dual_path.parent / dual['base_config']).read_text())
    if base['feedback_ssh_host'] != source.config['ssh_host']:
        raise ValueError('推理与实机控制配置的 SSH 主机不一致')
    if not base.get('live_motion_verified') or base.get('simulation_only'):
        raise ValueError('当前实机配置未启用 live_motion_verified')
    base = deepcopy(base)
    if 'inference_arm_age_s' in source.config:
        base['feedback_timeout_s'] = source.config['inference_arm_age_s']
    return base
