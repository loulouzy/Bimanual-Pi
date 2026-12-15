import threading
import time
from pathlib import Path
import shutil

from .core import CameraFrameUnavailable, SourceSampleRejected, EpisodeWriter, atomic_json, SampleStore, may_hold, diagnostic_data
from .lift import collection_lift_snapshot
from .sources import RemoteSource, PiperSource, calibrate_clock
from .tasks import recording_root
from piper_x1_teleop.teleop.arm_pairing import leader_side_for, validate_arm_pairing, validate_motion_direction


class Collector:
    def __init__(self, config, config_path=None):
        validate_arm_pairing(config.get('arm_pairing','same_side'))
        self.config_path = config_path
        self.config = config
        self.store = SampleStore(config)
        self.lock = threading.RLock()
        self.remote = None
        self.pipers = []
        self.connected = False
        self.writer = None
        self.starting = False
        self.start_generation = 0
        self.saving = False
        self.finalize_lock = threading.Lock()
        self.last_episode = None
        self.last_stop_reason = ''
        self.source_rejections = {}
        self.message = '点击连接，打开头部与左右腕相机和状态预览'
        self.failure = ''
        self.clock = None
        self.sdk_actions_active = False
        self.last_tick = None
        self.next_disk_check = 0
        self.camera_wait = None
        self.camera_wait_since = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True, name='collector-clock')
        self.thread.start()

    def connect(self):
        if self.remote is not None:
            raise ValueError('请先断开已有连接')
        self.store = SampleStore(self.config)
        self.failure = ''
        self.source_rejections.clear()
        self.clock = calibrate_clock(self.config['ssh_host'])
        self.store.offset_ns = self.clock['offset_ns']
        self.store.clock_uncertainty_s = self.clock['uncertainty_s']
        try:
            self.remote = RemoteSource(self.config, self.ingest, self.error,
                                       Path(__file__).parent/'logs'/'remote.log')
            self.remote.start()
            pairing = self.config.get('arm_pairing','same_side')
            for side in self.config['arms']:
                leader = leader_side_for(side,pairing)
                spec = self.config['arms'][leader]
                def ingest_piper(meta,payload,physical_side=leader,robot_side=side):
                    self.ingest(dict(meta,leader_side=physical_side,robot_side=robot_side,
                                     arm_pairing=pairing,motion_direction=self.config.get('motion_direction','native')),payload)
                source = PiperSource(side, spec, ingest_piper, self.error)
                self.pipers.append(source)
            self.start_piper_readers()
            self.connected = True
            self.message = f'已连接只读采集；跨机时钟不确定度 ±{self.clock["uncertainty_s"]*1000:.1f} ms'
        except Exception:
            self.disconnect()
            raise

    def start_piper_readers(self):
        errors = []
        for source in self.pipers:
            try:
                source.start()
            except Exception as exc:
                reason = str(exc)
                errors.append(reason)
                for prefix in ('piper_joints/', 'piper_gripper/'):
                    self.error(prefix + source.side, reason)
        return errors

    def set_arm_pairing(self, mode):
        validate_arm_pairing(mode)
        with self.lock:
            if self.connected or self.remote is not None or self.writer is not None or self.saving:
                raise RuntimeError('请先断开采集和示教，再切换主从对应模式')
            self.config['arm_pairing'] = mode
            self.store = SampleStore(self.config)
            self.message = '主从对应已更新；连接后按新对应关系读取主臂，尚未开始跟随'

    def set_motion_direction(self, mode):
        validate_motion_direction(mode)
        with self.lock:
            if self.connected or self.remote is not None or self.writer is not None or self.saving:
                raise RuntimeError('请先断开采集和示教，再切换运动方向')
            self.config['motion_direction']=mode
            self.store=SampleStore(self.config)

    def error(self, stream, reason, details=None):
        with self.lock, self.store.lock:
            self.store.errors[stream] = stream + ': ' + reason
            self.message = stream + ': ' + reason
            required = {'remote','robot_state', *('camera/'+k for k in self.config['cameras'])}
            if self.writer is not None:
                required.update(prefix+'/'+side for side in self.writer.meta['sides']
                                for prefix in ('arm_state','gripper_state','arm_command','piper_gripper','piper_joints'))
            if self.writer is not None and stream in required:
                if not self.failure:
                    self.writer.meta['stop_diagnostic']=diagnostic_data(dict(details or {},stream=stream,reason=reason,
                                                             local_receive_ns=time.time_ns()))
                self.failure = self.failure or self.message

    def reject_sample(self, stream, reason, meta):
        """Audit bad input; wait briefly for a new valid sample, never use the bad one."""
        with self.lock:
            now,mono=time.time_ns(),time.monotonic()
            pending=self.source_rejections.setdefault(stream,dict(started_ns=now,
                started_mono=mono,count=0,reason=reason))
            pending.update(count=pending['count']+1,last_rejected_ns=now,reason=reason)
            event=diagnostic_data(dict(meta,stream='source/rejected',source_stream=stream,reason=reason,
                       local_receive_ns=now,aligned_timestamp_ns=now))
            pending['last_event']=event
            if self.writer:
                counts=self.writer.meta.setdefault('source_rejected_counts',{})
                counts[stream]=counts.get(stream,0)+1
                if not self.writer.submit('event',event):
                    self.failure=self.failure or self.writer.error
            self.message=f'已隔离异常样本，等待 {stream} 新的有效数据：{reason}'

    def _recover_source(self, stream):
        pending=self.source_rejections.pop(stream,None)
        if pending and self.writer:
            now=time.time_ns()
            event=dict(stream='source/recovered',source_stream=stream,
                local_receive_ns=now,aligned_timestamp_ns=now,rejected_count=pending['count'],
                started_ns=pending['started_ns'],duration_s=max(0.,time.monotonic()-pending['started_mono']))
            if not self.writer.submit('event',event):
                self.failure=self.failure or self.writer.error
            self.message=f'{stream} 有效数据已恢复；隔离了 {pending["count"]} 条异常样本'

    def _check_rejections(self, sides, mono):
        required={'remote','robot_state',*('camera/'+key for key in self.config['cameras']),
                  *(prefix+'/'+side for side in sides for prefix in
                    ('arm_state','gripper_state','arm_command','piper_gripper','piper_joints'))}
        for stream,pending in self.source_rejections.items():
            if stream in required and mono-pending['started_mono']>=self.config.get('source_reject_timeout_s',.5):
                if self.writer:
                    self.writer.meta.setdefault('stop_diagnostic',pending['last_event'])
                raise ValueError(f'{stream} 异常后持续未恢复有效数据；已隔离 {pending["count"]} 条：{pending["reason"]}')
            if stream in required and self.writer is None:
                raise ValueError(f'等待 {stream} 异常后的有效数据恢复：{pending["reason"]}')

    def ingest(self, meta, payload):
        stream = meta['stream']
        if stream=='source/rejected':
            self.reject_sample(meta['source_stream'],meta['reason'],meta)
            return
        if stream == 'error':
            self.error('remote', meta['reason'])
            return
        if stream.startswith('camera/'):
            key = stream.split('/')[1]
            stamp = meta.get('source_timestamp_ns') or meta.get('remote_receive_ns')
            meta = dict(meta, path=f'images/{key}/{stamp}{meta["suffix"]}')
        try:
            with self.lock:
                if self.sdk_actions_active and stream.startswith('arm_command/') and 'remote_receive_ns' in meta:
                    meta = dict(meta,stream='ros_'+stream)
                    stream = meta['stream']
                checked = self.store.ingest(meta, payload)
                self._recover_source(stream)
                if self.writer:
                    if not self.writer.submit('event', checked, payload):
                        self.failure = self.writer.error
        except SourceSampleRejected as exc:
            self.reject_sample(stream,str(exc),dict(meta,category='timestamp_order',**exc.details))
        except (ValueError, KeyError, TypeError) as exc:
            self.error(stream,str(exc),meta)

    def set_sdk_actions(self, active):
        with self.lock, self.store.lock:
            if self.sdk_actions_active != active:
                self.sdk_actions_active = active
                for side in ('left','right'):
                    stream = 'arm_command/'+side
                    self.store.history.pop(stream,None)
                    self.store.last_stamp.pop(stream,None)
                    self.store.errors.pop(stream,None)

    def ready(self, sides):
        if not self.connected:
            raise ValueError('请先连接相机和数据源')
        if 'remote' in self.store.errors:
            raise ValueError(self.store.errors['remote'])
        if self.saving:
            raise ValueError('正在保存上一段数据')
        with self.lock:
            self._check_rejections(sides,time.monotonic())
        return self.store.frame(time.time_ns()-round(self.config['alignment_delay_s']*1e9), sides)

    def start_episode(self, task, sides):
        from .core import english_task
        task = english_task(task)
        with self.lock:
            if self.writer or self.starting or self.saving:
                raise ValueError('正在录制、准备或保存')
            self.starting = True
            token = self.start_generation
            requested_ns = time.time_ns()
            self.message = '正在准备录制：初始化写盘与缓存'
        writer = None
        try:
            fresh_clock = calibrate_clock(self.config['ssh_host'])
            # Disk creation, fsync and writer-thread startup must not block
            # image/state ingestion or publish a partly initialized recorder.
            root = recording_root(self.config, task)
            writer = EpisodeWriter(root, dict(self.config, output_root=str(root)), task, sides, fresh_clock)
            writer.wait_ready()
            writer.meta['lift_start']=collection_lift_snapshot(self.config,self.config_path)
            atomic_json(writer.path/'episode.json',writer.meta)
            with self.lock, self.store.lock:
                if token != self.start_generation:
                    raise ValueError('录制启动已取消')
                difference = fresh_clock['offset_ns']-self.store.offset_ns
                for stream, items in self.store.history.items():
                    for sample,_ in items:
                        if 'remote_receive_ns' in sample:
                            sample['aligned_timestamp_ns'] -= difference
                    if items:
                        self.store.last_stamp[stream] = items[-1][0]['aligned_timestamp_ns']
                self.store.offset_ns = fresh_clock['offset_ns']
                self.store.clock_uncertainty_s = fresh_clock['uncertainty_s']
                self.clock = fresh_clock
                self.ready(sides)
                writer.meta['task_language'] = 'en'
                since = time.time_ns()-int((self.config['alignment_delay_s']+self.config['max_age_s'])*1e9)
                seeded = 0
                for items in self.store.history.values():
                    for meta,payload in items:
                        if meta['aligned_timestamp_ns'] >= since:
                            if not writer.submit('event',meta,payload):
                                raise ValueError(writer.error)
                            seeded += 1
                # Preserve the true provenance of held inputs older than pre-roll.
                cutoff = time.time_ns()-round(self.config['alignment_delay_s']*1e9)
                for side in sides:
                    for prefix in ('arm_command/','piper_gripper/','piper_joints/'):
                        stream = prefix+side
                        if may_hold(stream,self.config):
                            sample = self.store.choose(stream,cutoff,None)
                            if sample['aligned_timestamp_ns'] < since:
                                if not writer.submit('event',sample):
                                    raise ValueError(writer.error)
                                seeded += 1
                ready_ns = time.time_ns()
                writer.meta['startup'] = dict(requested_ns=requested_ns,ready_ns=ready_ns,
                    preparation_s=(ready_ns-requested_ns)/1e9,seeded_events=seeded,
                    policy='initialize_before_publish; timestamp_after_lock; per_episode_monotonic_schedule')
                self.failure = ''
                self.last_tick = None
                self.next_disk_check = time.monotonic()+2
                self.camera_wait = self.camera_wait_since = None
                self.writer = writer
                self.message = '正在采集 · ' + writer.path.name
        except Exception as exc:
            if writer is not None:
                writer.close('unusable','录制准备失败：'+str(exc))
            raise
        finally:
            with self.lock:
                self.starting = False

    def stop_episode(self, disposition='keep', reason='', *, expected_writer=None):
        with self.finalize_lock:
            with self.lock:
                if expected_writer is not None and self.writer is not expected_writer:
                    return
                self.start_generation += 1
                if self.writer is not None and self.camera_wait is not None:
                    try:
                        self._end_camera_wait(self.writer,'recording_ended',time.time_ns(),time.monotonic())
                    except Exception as exc:
                        self.failure = self.failure or str(exc)
                    finally:
                        self.camera_wait = self.camera_wait_since = None
                writer, self.writer = self.writer, None
                reason = reason or self.failure
                self.failure = ''
                self.saving = writer is not None
            try:
                if writer:
                    if disposition in ('keep','suboptimal') and not reason and not writer.error:
                        try:
                            clock_end = calibrate_clock(self.config['ssh_host'])
                            writer.meta['clock_end'] = clock_end
                            drift = abs(clock_end['offset_ns']-self.clock['offset_ns'])/1e9
                            writer.meta['clock_drift_s'] = drift
                            if drift + clock_end['uncertainty_s'] + self.clock['uncertainty_s'] > self.config['max_clock_uncertainty_s']:
                                reason = '录制期间跨机时钟变化超出允许误差'
                        except Exception as exc:
                            reason = '结束时无法验证跨机时钟: ' + str(exc)
                    writer.meta['lift_end']=collection_lift_snapshot(self.config,self.config_path)
                    result = writer.close(disposition, reason)
                    auto_note = ''
                    try:
                        from .auto_segment import auto_segment_raw_episode, is_usable_dual_soda_water
                        if is_usable_dual_soda_water(result):
                            entry = auto_segment_raw_episode(
                                writer.path,
                                index_path=writer.path.parent / 'auto_segment_index.json',
                            )
                            if entry is not None:
                                if entry['verdict'] in ('ok', 'hint'):
                                    auto_note = f'；自动切分：{len(entry["stages"])} 阶段正常'
                                elif entry['verdict'] == 'count':
                                    auto_note = f'；自动切分：{len(entry["stages"])} 阶段（放回待确认）'
                                else:
                                    detail = entry.get('error') or '；'.join(
                                        f for f in entry['flags'] if not f.startswith('提示：')
                                    )
                                    auto_note = f'；自动切分需检查（{detail}）' if detail else '；自动切分需检查'
                    except Exception as exc:
                        auto_note = f'；自动切分异常：{exc}'
                    with self.lock:
                        self.last_episode = writer.path
                        self.last_stop_reason = reason or '；'.join(result.get('validation_errors',[]))
                        self.message = ('已保存，可训练' if result['usable'] else '已保存，标记不可用') + '：' + str(writer.path) + auto_note
                        if result.get('outcome') == 'partial':
                            self.message = '质量：次优；' + self.message
                        if reason:
                            self.message = '录制已停止；停止原因：' + reason + '；' + self.message
                        elif result.get('validation_errors'):
                            self.message = '质量检查未通过：' + '；'.join(result['validation_errors'][:3]) + '；' + self.message
                    return result
            finally:
                self.saving = False

    def _sample(self):
        period = 1/self.config['fps']
        active = None
        deadline = None
        wait = period
        while not self.stop_event.is_set():
            if self.stop_event.wait(wait):
                break
            with self.lock:
                writer = self.writer
                if writer is None:
                    active = deadline = None
                    wait = period
                    continue
                # Read both clocks only after startup/ingest releases the lock.
                mono = time.monotonic()
                if writer is not active:
                    active, deadline = writer, mono
                if mono < deadline:
                    wait = deadline-mono
                    continue
                missed = max(0,int((mono-deadline)/period))
                failure = self._sample_once(time.time_ns(),mono,scheduler_missed=missed,
                                  scheduled_mono=deadline,defer_stop=True)
                deadline += (missed+1)*period
                wait = max(0.,deadline-time.monotonic())
            if failure is not None:
                self.stop_episode('unusable',failure,expected_writer=writer)

    def _camera_event(self, writer, phase, gap, now):
        event = dict(stream='recording/camera_gap',phase=phase,local_receive_ns=now,
                     aligned_timestamp_ns=now-round(self.config['alignment_delay_s']*1e9),**gap)
        if not writer.submit('event',event):
            raise ValueError(writer.error or '无法保存相机缺帧日志')

    def _end_camera_wait(self, writer, phase, now, mono):
        gap = self.camera_wait
        if gap is None:return
        gap.update(status=phase,ended_ns=now,duration_s=max(0.,mono-self.camera_wait_since))
        self._camera_event(writer,phase,dict(gap),now)
        self.camera_wait = self.camera_wait_since = None

    def _skip_camera_tick(self, writer, exc, now, mono):
        if self.camera_wait is None:
            self.camera_wait_since = mono
            self.camera_wait = dict(started_ns=now,last_skipped_ns=now,skipped_frames=0,
                                    reason=str(exc),status='waiting')
            writer.camera_gaps.append(self.camera_wait)
            self._camera_event(writer,'started',dict(self.camera_wait),now)
        writer.camera_skipped_frames += 1
        self.camera_wait.update(last_skipped_ns=now,skipped_frames=self.camera_wait['skipped_frames']+1,
                                reason=str(exc),duration_s=max(0.,mono-self.camera_wait_since))
        elapsed = mono-self.camera_wait_since
        self.message = f'仍在录制，等待相机恢复（{elapsed:.1f}s）；已跳过 {writer.camera_skipped_frames} 次采样：{exc}'
        if elapsed >= self.config.get('camera_gap_timeout_s',2.):
            self._end_camera_wait(writer,'timeout',now,mono)
            raise ValueError(f'相机数据连续 {elapsed:.1f}s 不可用，停止录制：{exc}')

    def _sample_once(self, now=None, mono=None, *, scheduler_missed=0, scheduled_mono=None, defer_stop=False):
        """Process one real clock tick, never fabricate a frame for a camera gap."""
        with self.lock:
            writer = self.writer
            if writer is None:return
            now = time.time_ns() if now is None else now
            mono = time.monotonic() if mono is None else mono
            try:
                if self.failure or writer.error:
                    raise ValueError(self.failure or writer.error)
                self._check_rejections(writer.meta['sides'],mono)
                if scheduler_missed:
                    writer.skipped_frames += scheduler_missed
                    event=dict(stream='recording/scheduler_gap',local_receive_ns=now,
                        aligned_timestamp_ns=now,missed_frames=scheduler_missed,
                        scheduled_mono=scheduled_mono,actual_mono=mono,
                        delay_s=mono-scheduled_mono if scheduled_mono is not None else None)
                    if not writer.submit('event',event):
                        raise ValueError(writer.error)
                writer.meta.setdefault('sampling_started_ns',now)
                self.last_tick = now
                if mono > self.next_disk_check:
                    self.next_disk_check = mono+2
                    if shutil.disk_usage(writer.path).free < self.config['min_free_gb']*1e9:
                        raise ValueError('剩余磁盘空间不足，已停止采集')
                try:
                    frame = self.store.frame(now-round(self.config['alignment_delay_s']*1e9),tuple(writer.meta['sides']))
                except CameraFrameUnavailable as exc:
                    self._skip_camera_tick(writer,exc,now,mono)
                    return
                if self.camera_wait is not None:
                    self._end_camera_wait(writer,'recovered',now,mono)
                    self.message = f'相机已恢复，继续录制；累计跳过 {writer.camera_skipped_frames} 次采样'
                if not writer.submit('frame',frame):
                    raise ValueError(writer.error)
            except Exception as exc:
                reason = str(exc)
            else:return
        # Finalize off the GUI thread. Safety, invalid input, transport and disk
        # failures still stop immediately; only typed camera gaps are tolerated.
        if defer_stop:
            return reason
        self.stop_episode('unusable',reason,expected_writer=writer)

    def disconnect(self):
        self.stop_episode('unusable', '采集时断开连接')
        if self.remote:
            self.remote.close()
            self.remote = None
        for source in self.pipers:
            source.close()
        self.pipers = []
        self.connected = False

    def close(self):
        self.stop_event.set()
        self.disconnect()
        self.thread.join(timeout=3)
