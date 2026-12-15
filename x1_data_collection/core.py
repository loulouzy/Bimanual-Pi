"""Timestamp validation, causal alignment and durable episode storage."""
from collections import Counter, deque
from copy import deepcopy
from datetime import datetime
import json
import math
import re
import os
from pathlib import Path
import queue
import shutil
import threading
import time
from uuid import uuid4
from contextlib import ExitStack
from .storage import EpisodeReader, MCAPWriter, mcap_api, verify_mcap
from .tasks import DEFAULT_TASK_EN, TASK_INSTRUCTIONS_EN
from piper_x1_teleop.teleop.arm_pairing import leader_side_for, validate_arm_pairing, validate_motion_direction
from piper_x1_teleop.teleop.can_reader import decode_gripper_command

HOLDABLE_PREFIXES = ('arm_command/', 'piper_gripper/', 'piper_joints/')


class CameraFrameUnavailable(ValueError):
    """A sampling tick has no valid causal camera frame; retry future ticks."""


class SourceSampleRejected(ValueError):
    """Quarantine a duplicate or small reorder without changing its timestamp."""
    def __init__(self, reason, details):
        super().__init__(reason)
        self.details = details


def english_task(task):
    task = task.strip()
    if not task or not task.isascii() or not re.search('[A-Za-z]', task):
        raise ValueError('请用英文填写任务指令（English task instruction），不要使用中文或只有数字的指令')
    return task


def may_hold(stream, config):
    return config.get('leader_idle_policy') == 'hold_last_valid' and stream.startswith(HOLDABLE_PREFIXES)


def atomic_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def diagnostic_data(value):
    """Keep malformed numeric input inspectable without breaking JSON finalization."""
    if isinstance(value,dict):
        return {str(key):diagnostic_data(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [diagnostic_data(item) for item in value]
    if isinstance(value,float) and not math.isfinite(value):
        return repr(value)
    if value is None or isinstance(value,(str,int,float,bool)):
        return value
    return repr(value)


def load_config(path=None):
    cfg = json.loads(Path(path or Path(__file__).with_name('config.json')).read_text())
    cfg.setdefault('leader_idle_policy','hold_last_valid')
    cfg.setdefault('arm_pairing','same_side')
    validate_arm_pairing(cfg['arm_pairing'])
    cfg.setdefault('motion_direction','native')
    cfg.setdefault('storage_format','legacy_files')
    cfg.setdefault('camera_gap_timeout_s',2.)
    cfg.setdefault('camera_queue_depth',3)
    cfg.setdefault('source_reject_timeout_s',.5)
    if type(cfg['camera_queue_depth']) is not int or not 1 <= cfg['camera_queue_depth'] <= 8:
        raise ValueError('camera_queue_depth 必须为 1–8 的整数')
    if cfg['storage_format'] not in ('legacy_files','mcap_zstd'):
        raise ValueError('不支持的片段存储格式')
    validate_motion_direction(cfg['motion_direction'])
    if set(cfg['cameras']) != {'head', 'left_wrist', 'right_wrist'}:
        raise ValueError('必须配置头部、左腕、右腕三路相机')
    if len({s['topic'] for s in cfg['cameras'].values()}) != 3:
        raise ValueError('三路相机话题不能重复')
    if not 1 <= cfg['fps'] <= 60:
        raise ValueError('采样率必须在 1–60 Hz')
    if cfg['raw_image_format'] not in ('png','jpeg') or not 1 <= cfg['jpeg_quality'] <= 100:
        raise ValueError('图像编码设置无效')
    if cfg.get('leader_idle_policy') not in (None,'hold_last_valid'):
        raise ValueError('主臂等待策略无效')
    for key in ('alignment_delay_s', 'max_age_s', 'camera_max_age_s', 'max_camera_skew_s', 'max_clock_uncertainty_s', 'camera_gap_timeout_s', 'source_reject_timeout_s',
                'gripper_full_open_m', 'x1_gripper_full_open', 'min_free_gb'):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(key + ' 必须为正有限数')
    for spec in cfg['cameras'].values():
        if spec['type'] not in ('raw', 'compressed') or not spec['topic'].startswith('/'):
            raise ValueError('相机类型或话题无效')
    return cfg


def finite(values, length):
    if len(values) != length or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        raise ValueError(f'需要 {length} 个有限数')
    return list(values)


class SampleStore:
    def __init__(self, config):
        self.config = config
        self.lock = threading.RLock()
        self.history = {}
        self.errors = {}
        self.offset_ns = 0
        self.clock_uncertainty_s = None
        self.last_stamp = {}
        self.total_counts = Counter()

    def ingest(self, meta, payload=b''):
        meta = dict(meta)
        stream = meta['stream']
        received = time.time_ns()
        if 'remote_receive_ns' in meta:
            stamp = meta.get('source_timestamp_ns')
            if stamp is not None:
                age = (meta['remote_ros_now_ns'] - stamp) / 1e9
                if not 0 <= age <= self.config['max_age_s']:
                    raise ValueError(f'{stream} 源时间戳过期/超前 ({age:.3f}s)')
                # Translate the source's ROS time through its own wall clock.
                canonical = (stamp-self.offset_ns if meta.get('source_clock_system') is True else
                             meta['remote_receive_ns']-round(age*1e9)-self.offset_ns)
                meta['timestamp_alignment'] = 'system_source' if meta.get('source_clock_system') is True else 'legacy_ros_wall_pair'
            else:
                # Controller commands are unstamped. Preserve that fact; use ROS
                # receipt time, never label it a hardware source timestamp.
                canonical = meta['remote_receive_ns'] - self.offset_ns
        else:
            canonical = meta['source_timestamp_ns']
        meta['aligned_timestamp_ns'] = canonical
        meta['local_receive_ns'] = received
        if stream.startswith('arm_state/'):
            side = stream.split('/')[1]
            if meta['names'] != [f'{side}_arm_joint{i}' for i in range(1, 7)]:
                raise ValueError(stream + ' 关节顺序异常')
            finite(meta['position'], 6)
        elif stream.startswith('arm_command/'):
            finite(meta['position'], 6)
        elif stream.startswith('gripper_state/'):
            side = stream.split('/')[1]
            if meta['names'] != [side+'_arm_gripper']:
                raise ValueError(stream + ' 夹爪关节名异常')
            finite(meta['position'], 1)
            margin = 0.15
            if not -margin <= meta['position'][0] <= self.config['x1_gripper_full_open'] + margin:
                raise ValueError(f'{stream} 夹爪开度越界（{meta["position"][0]:+.3f} rad）')
        elif stream.startswith('piper_gripper/'):
            finite([meta['opening_m']], 1)
            if meta.get('source_kind')=='piper_gripper_command':
                parsed=decode_gripper_command(bytes.fromhex(meta['raw_hex']))
                if meta.get('can_id')!='0x159' or abs(parsed['opening_m']-meta['opening_m'])>1e-9:
                    raise ValueError(stream+' 夹爪目标与原始 CAN 帧不一致')
                meta.update(parsed)
                meta['normalized_opening']=min(1.,max(0.,meta['opening_m']/self.config['gripper_full_open_m']))
                meta['normalization_saturated']=(parsed['target_opening_um']<0 or
                    meta['opening_m']>self.config['gripper_full_open_m'])
            elif not 0 <= meta['opening_m'] <= .1:
                raise ValueError(stream + ' Piper 开度越界')
        if stream.startswith(('piper_gripper/','piper_joints/','arm_command/')):
            side = stream.split('/')[1]
            pairing = self.config.get('arm_pairing','same_side')
            expected = leader_side_for(side,pairing)
            if meta.get('arm_pairing',pairing) != pairing:
                raise ValueError(stream+' 主从对应模式与采集配置不一致')
            if meta.get('motion_direction',self.config.get('motion_direction','native')) != self.config.get('motion_direction','native'):
                raise ValueError(stream+' 运动方向与采集配置不一致')
            if meta.get('leader_side',expected) != expected or meta.get('robot_side',side) != side:
                raise ValueError(stream+' 主从侧别与采集配置不一致')
            if pairing == 'cross_side' and stream.startswith(('piper_gripper/','piper_joints/')) and 'leader_side' not in meta:
                raise ValueError(stream+' 左右交换模式缺少物理主臂来源')
        with self.lock:
            previous = self.last_stamp.get(stream)
            if previous is not None and canonical <= previous:
                details=dict(previous_aligned_timestamp_ns=previous,
                             rejected_aligned_timestamp_ns=canonical,backward_ns=previous-canonical)
                if previous-canonical>50_000_000:
                    raise ValueError(stream+f' 时间戳大幅回退 ({(previous-canonical)/1e6:.3f}ms)')
                raise SourceSampleRejected(stream+' 重复或轻微乱序样本已隔离',details)
            self.last_stamp[stream] = canonical
            self.total_counts[stream] += 1
            samples = self.history.setdefault(stream, deque(maxlen=45 if stream.startswith('camera/') else 300))
            samples.append((meta, payload))
            self.errors.pop(stream, None)
        return meta

    def choose(self, stream, now_ns, max_age):
        for item, _ in reversed(self.history.get(stream, ())):
            if item['aligned_timestamp_ns'] <= now_ns:
                age = (now_ns-item['aligned_timestamp_ns'])/1e9
                if max_age is not None and age > max_age:
                    error = CameraFrameUnavailable if stream.startswith('camera/') else ValueError
                    raise error(f'{stream} 数据过期 ({age:.3f}s)')
                if stream in self.errors:
                    raise ValueError(self.errors[stream])
                return item
        error = CameraFrameUnavailable if stream.startswith('camera/') else ValueError
        raise error(stream + ' 尚无数据')

    def camera_samples(self,now_ns):
        """Newest mutually aligned, causal camera samples within age limits."""
        with self.lock:
            names=['camera/'+key for key in self.config['cameras']]
            selected=[self.choose(name,now_ns,self.config['camera_max_age_s']) for name in names]
            skew_ns=self.config['max_camera_skew_s']*1e9
            def aligned(samples):
                stamps=[sample['aligned_timestamp_ns'] for sample in samples]
                return max(stamps)-min(stamps)<=skew_ns
            if not aligned(selected):
                # A slower camera can have a valid frame while the newest
                # wrist frame is too far ahead. Search the existing history;
                # every selected source remains causal and <= max_age old.
                candidates={name:[sample for sample,_ in reversed(self.history[name])
                    if 0 <= (now_ns-sample['aligned_timestamp_ns'])/1e9 <= self.config['camera_max_age_s']]
                    for name in names}
                upper_bounds=sorted({sample['aligned_timestamp_ns'] for rows in candidates.values()
                                     for sample in rows},reverse=True)
                for upper in upper_bounds:
                    group=[next((sample for sample in candidates[name]
                        if sample['aligned_timestamp_ns']<=upper),None) for name in names]
                    if all(sample is not None for sample in group) and aligned(group):
                        selected=group
                        break
                else:
                    raise CameraFrameUnavailable('三相机时间差过大')
            return dict(zip(self.config['cameras'],selected))

    def frame(self, now_ns, sides=('left', 'right')):
        with self.lock:
            if self.clock_uncertainty_s is None or self.clock_uncertainty_s > self.config['max_clock_uncertainty_s']:
                raise ValueError('跨机时钟尚未校准或误差过大')
            status = self.choose('robot_state', now_ns, self.config['max_age_s'])
            data = status['data']
            if data.get('robot_state') == 7 or data.get('error_msg', '').strip():
                raise ValueError('X1 保护/错误: ' + data.get('error_msg', 'robot_state=7'))
            state, action, sources = [], [], {'robot_state': status}
            held_sources = {}
            for side in sides:
                samples = {}
                for prefix in ('arm_state', 'gripper_state', 'arm_command', 'piper_gripper', 'piper_joints'):
                    name = prefix + '/' + side
                    samples[prefix] = self.choose(name, now_ns, None if may_hold(name,self.config) else self.config['max_age_s'])
                    sources[name] = samples[prefix]
                    sample = samples[prefix]
                    age = (now_ns-sample['aligned_timestamp_ns'])/1e9
                    if may_hold(name,self.config) and age > self.config['max_age_s']:
                        held_sources[name] = dict(age_s=age,
                            aligned_timestamp_ns=sample['aligned_timestamp_ns'],
                            reason='no_new_sample; last_valid_value_held')
                state.extend(samples['arm_state']['position'])
                state.append(min(1., max(0., samples['gripper_state']['position'][0]/self.config['x1_gripper_full_open'])))
                action.extend(samples['arm_command']['position'])
                action.append(min(1., max(0., samples['piper_gripper']['opening_m']/self.config['gripper_full_open_m'])))
            images = {}
            for key,item in self.camera_samples(now_ns).items():
                stream = 'camera/' + key
                images[key] = item.get('path')
                sources[stream] = item
            return dict(timestamp_ns=now_ns, **{'observation.state': state}, action=action,
                        images=images, sources=sources, held_sources=held_sources)

    def health(self):
        now = time.time_ns()
        with self.lock:
            return {name: dict(age_s=(now-items[-1][0]['aligned_timestamp_ns'])/1e9,
                               count=self.total_counts[name],
                               hz=(len(items)-1)*1e9/(items[-1][0]['aligned_timestamp_ns']-items[0][0]['aligned_timestamp_ns']) if len(items)>1 else 0.,
                               sample=items[-1][0], error=self.errors.get(name, ''))
                    for name, items in self.history.items() if items}


class EpisodeWriter:
    """One bounded disk queue. Overflow/disk errors make the episode unusable."""
    def __init__(self, root, config, task, sides, clock, *, queue_size=2048):
        self.mcap_storage = config.get('storage_format','legacy_files') == 'mcap_zstd'
        if self.mcap_storage:
            mcap_api()
        root = Path(root).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < config['min_free_gb'] * 1e9:
            raise ValueError('可用磁盘空间不足')
        self.path = root / (datetime.now().strftime('episode_%Y%m%d_%H%M%S_') + uuid4().hex[:8])
        self.path.mkdir()
        if not self.mcap_storage:
            for key in config['cameras']:
                (self.path / 'images' / key).mkdir(parents=True)
        self.queue = queue.Queue(maxsize=queue_size)
        self.error = ''
        self.counts = Counter()
        self.saturated_gripper_counts = Counter()
        self.frame_count = 0
        self.skipped_frames = 0
        self.camera_skipped_frames = 0
        self.camera_gaps = []
        self.closed = False
        self.ready_event = threading.Event()
        self.meta = dict(schema='x1_bimanual_v1', robot_type='quanta_x1', task=task,
                         arm_pairing=config.get('arm_pairing','same_side'),
                         motion_direction=config.get('motion_direction','native'),
                         leader_by_robot_arm={s:leader_side_for(s,config.get('arm_pairing','same_side')) for s in sides},
                         sides=list(sides), fps=config['fps'], started_ns=time.time_ns(),
                         status='recording', usable=False, outcome='unassessed',
                         config=deepcopy(config), clock=clock,
                         dimension_names=[f'{s}_{n}' for s in sides for n in ('j1','j2','j3','j4','j5','j6','gripper')],
                         units=(['rad']*6+['ratio_0_closed_1_open'])*len(sides),
                         action_source='X1 confirmed SDK joint targets (built-in follow) or ROS controller targets (external); Piper 0x159 normalized command target',
                         action_timestamp_policy='SDK targets: local RPC acknowledgment time; external ROS commands: remote receipt time (no header); Piper: kernel receive time',
                         idle_action_policy=config.get('leader_idle_policy','require_fresh'),
                         image_policy=f'native compressed bytes; raw images encoded as {config["raw_image_format"]} (JPEG quality {config["jpeg_quality"]}); native resolution',
                         source_rejected_counts={},
                         state_source='X1 measured arm/gripper joint_states; no state-to-action copying')
        self.meta['recording_storage'] = (dict(storage_id='mcap',compression='zstd',chunk_size=4194304,
            file='recording.mcap',index='storage_index.json',profile='x1_bimanual',
            lossless_payloads=True,chunk_crcs=True,message_indexes=True) if self.mcap_storage else dict(storage_id='files'))
        self.meta['camera_encoding'] = {key:dict(topic=spec['topic'],transport=spec['type'],
            policy='native compressed bytes preserved' if spec['type']=='compressed' else config['raw_image_format'],
            additional_lossy_encoding=spec['type']=='raw' and config['raw_image_format']=='jpeg')
            for key,spec in config['cameras'].items()}
        atomic_json(self.path/'episode.json', self.meta)
        self.thread = threading.Thread(target=self._run, name='episode-writer', daemon=True)
        self.thread.start()

    def wait_ready(self, timeout=5.):
        if not self.ready_event.wait(timeout):
            raise ValueError('录制写盘初始化超时')
        if self.error:
            raise ValueError(self.error)

    def submit(self, kind, meta, payload=b''):
        if self.closed or self.error:
            return False
        try:
            self.queue.put_nowait((kind, meta, payload))
            return True
        except queue.Full:
            self.error = '写盘队列已满，数据不能完整保存'
            return False

    def _run(self):
        try:
            with ExitStack() as files:
                sink = MCAPWriter(self.path) if self.mcap_storage else None
                if sink is not None:
                    files.callback(sink.finish)
                else:
                    events = files.enter_context((self.path/'events.jsonl').open('w',encoding='utf-8'))
                    frames = files.enter_context((self.path/'frames.jsonl').open('w',encoding='utf-8'))
                self.ready_event.set()
                last_flush = time.monotonic()
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    kind, meta, payload = item
                    if sink is not None:
                        sink.append(kind,meta,payload)
                    else:
                        if payload:
                            (self.path/meta['path']).write_bytes(payload)
                        target = frames if kind == 'frame' else events
                        target.write(json.dumps(meta, ensure_ascii=False, allow_nan=False)+'\n')
                    if kind == 'frame':
                        self.frame_count += 1
                    else:
                        self.counts[meta['stream']] += 1
                        if meta['stream'].startswith('piper_gripper/') and meta.get('normalization_saturated'):
                            self.saturated_gripper_counts[meta['stream']] += 1
                    if sink is None and time.monotonic()-last_flush > 1:
                        events.flush()
                        frames.flush()
                        last_flush = time.monotonic()
                if sink is None:
                    for f in (events, frames):
                        f.flush()
                        os.fsync(f.fileno())
        except Exception as exc:
            self.error = '写盘失败: ' + str(exc)
            self.ready_event.set()

    def close(self, disposition='keep', reason=''):
        self.closed = True
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except queue.Full:
                continue
        self.thread.join()
        try:
            validation = validate_episode(self.path, self.meta, self.frame_count, self.counts)
        except Exception as exc:
            validation = dict(frames=self.frame_count, errors=['验证失败: '+str(exc)])
        if self.skipped_frames:
            validation['errors'].append(f'采样调度错过 {self.skipped_frames} 帧')
        validation['camera_skipped_frames'] = self.camera_skipped_frames
        validation['camera_gaps'] = self.camera_gaps
        validation['source_rejected_counts'] = self.meta['source_rejected_counts']
        validation['saturated_gripper_counts'] = dict(self.saturated_gripper_counts)
        if self.camera_skipped_frames:
            validation.setdefault('warnings',[]).append(f'相机数据不合格，跳过 {self.camera_skipped_frames} 次采样；已保留真实时间戳')
        for error in (reason, self.error):
            if error:
                validation['errors'].append(error)
        usable = disposition in ('keep','suboptimal') and not validation['errors']
        self.meta.update(status='complete', ended_ns=time.time_ns(), usable=usable,
                         outcome='partial' if disposition == 'suboptimal' else 'success' if usable else 'unassessed',
                         disposition='usable' if usable else 'unusable',
                         frames=self.frame_count, skipped_frames=self.skipped_frames,
                         camera_skipped_frames=self.camera_skipped_frames,camera_gaps=self.camera_gaps,
                         saturated_gripper_counts=dict(self.saturated_gripper_counts),
                         validation_errors=list(validation['errors']),
                         held_frames=validation.get('held_frames',0),
                         held_stream_frame_counts=validation.get('held_stream_frame_counts',{}),
                         event_counts=dict(self.counts), stop_reason=reason or self.error)
        validation['usable'] = usable
        atomic_json(self.path/'validation.json', validation)
        atomic_json(self.path/'episode.json', self.meta)
        return self.meta


def validate_episode(path, meta, frame_count=None, counts=None):
    with EpisodeReader(path) as reader:
        result = _validate_frames(reader,meta)
        if reader.mcap:
            try:
                result['storage'] = verify_mcap(path)
            except Exception as exc:
                result['errors'].append('MCAP 完整性验证失败: '+str(exc))
        return result


def _validate_frames(reader, meta):
    errors = []
    count, last = 0, None
    fps, dimension = meta['fps'], len(meta['sides'])*7
    config = meta['config']
    publishers = {s:set() for s in meta['sides']}
    image_paths = set()
    held_frames = 0
    held_counts = Counter()
    for row in reader.rows():
        count += 1
        finite(row['observation.state'], dimension)
        finite(row['action'], dimension)
        if set(row['images']) != set(config['cameras']):
            errors.append('图像必须包含三路相机')
        stamp = row['timestamp_ns']
        if last is not None and (stamp <= last or stamp-last > 2.5e9/fps):
            errors.append('帧时间戳不连续')
        last = stamp
        for name in row['images'].values():
            if name not in image_paths:
                if not reader.image_exists(name):
                    errors.append('帧图像缺失')
                image_paths.add(name)
        sources = row['sources']
        held_sources = row.get('held_sources',{})
        if held_sources:
            held_frames += 1
        expected_held = set()
        for stream, sample in sources.items():
            max_age = config['camera_max_age_s'] if stream.startswith('camera/') else config['max_age_s']
            age = (stamp-sample['aligned_timestamp_ns'])/1e9
            if age > max_age and may_hold(stream,config):
                expected_held.add(stream)
                held_counts[stream] += 1
                held = held_sources.get(stream,{})
                if held.get('aligned_timestamp_ns') != sample['aligned_timestamp_ns'] or \
                   not isinstance(held.get('age_s'),(int,float)) or \
                   not math.isfinite(held['age_s']) or abs(held['age_s']-age)>1e-6:
                    errors.append('保持目标的标注缺失或与源时间戳不一致: '+stream)
            elif not 0 <= age <= max_age:
                errors.append('源时间戳过期或使用了未来数据: '+stream)
        if set(held_sources) != expected_held:
            errors.append('保持目标的标注与实际过期来源不一致')
        image_stamps = [sources['camera/'+k]['aligned_timestamp_ns'] for k in config['cameras']]
        if max(image_stamps)-min(image_stamps) > config['max_camera_skew_s']*1e9:
            errors.append('相机时间差过大')
        for i, side in enumerate(meta['sides']):
            command = sources['arm_command/'+side]
            measured = sources['arm_state/'+side]
            piper = sources['piper_gripper/'+side]
            if piper.get('source_kind')=='piper_gripper_command':
                try:
                    parsed=decode_gripper_command(bytes.fromhex(piper['raw_hex']))
                    if piper.get('can_id')!='0x159' or abs(parsed['opening_m']-piper['opening_m'])>1e-9:
                        errors.append('夹爪目标与原始 CAN 帧不一致: '+side)
                except (ValueError,KeyError,TypeError):
                    errors.append('夹爪源 CAN 帧无效: '+side)
            expected_leader = leader_side_for(side,config.get('arm_pairing','same_side'))
            for sample in (piper,sources['piper_joints/'+side],command):
                if sample.get('leader_side',expected_leader) != expected_leader or sample.get('arm_pairing',config.get('arm_pairing','same_side')) != config.get('arm_pairing','same_side'):
                    errors.append('主从对应关系与片段配置不一致: '+side)
                if sample.get('motion_direction',config.get('motion_direction','native')) != config.get('motion_direction','native'):
                    errors.append('运动方向与片段配置不一致: '+side)
            if config.get('arm_pairing')=='cross_side' and any('leader_side' not in s for s in (piper,sources['piper_joints/'+side])):
                errors.append('左右交换片段缺少物理主臂来源: '+side)
            finite(sources['piper_joints/'+side]['position'],6)
            grip = min(1.,max(0.,piper['opening_m']/config['gripper_full_open_m']))
            obs_grip = min(1.,max(0.,sources['gripper_state/'+side]['position'][0]/config['x1_gripper_full_open']))
            expected_action = command['position']+[grip]
            expected_state = measured['position']+[obs_grip]
            if any(abs(a-b)>1e-6 for a,b in zip(row['action'][i*7:i*7+7],expected_action)):
                errors.append('动作与独立控制目标不一致')
            if any(abs(a-b)>1e-6 for a,b in zip(row['observation.state'][i*7:i*7+7],expected_state)):
                errors.append('状态与 X1 实测反馈不一致')
            if command.get('publisher_gid'):
                publishers[side].add(command['publisher_gid'])
    if any(len(values)>1 for values in publishers.values()):
        errors.append('同一片段混入多个 X1 控制目标发布源')
    if count < fps:
        errors.append('有效时长不足 1 秒')
    return dict(schema='x1_bimanual_validation_v1', frames=count,
                held_frames=held_frames,held_stream_frame_counts=dict(held_counts),
                errors=sorted(set(errors)), checked_ns=time.time_ns())
