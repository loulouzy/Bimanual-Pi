"""Durable rollout archives and independently versioned human outcome annotations.

Raw sensor messages, exact policy inputs, proposals and SDK acknowledgments have
separate records. This format deliberately does not invent rewards or equate
acknowledgment timestamps with physical execution timestamps.
"""
from collections import Counter
from contextlib import closing, contextmanager
from copy import deepcopy
from datetime import datetime
import fcntl
import getpass
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import shutil
import threading
import time
from uuid import uuid4

import numpy as np

from x1_data_collection.core import atomic_json, diagnostic_data

QUALITIES = {'success': '成功', 'suboptimal': '次优', 'failure': '失败'}
SCHEMA = 'x1_rollout_v1'
DEFAULT_ROLLOUT_ROOT = str(Path.home() / 'x1_data/rollouts')
SETTINGS_PATH = Path.home() / '.config/x1_inference/settings.json'
IMAGE_CHUNK_BYTES = 64 * 1024**2
CHECKPOINT_SECONDS = 1.0
# Live sensors arrive at ~2,100 records/s. 512 items buffered only ~0.24 s, less than one
# fsync latency spike on the shared disk (247 ms image + 163 ms index on 2026-11-20).
QUEUE_ITEMS = 8192
QUEUE_BYTES = 256 * 1024**2
# fsync runs off the ingest thread; a disk that cannot complete one for this long is a fault.
SYNC_STALL_SECONDS = 10.0
FINAL_SYNC_TIMEOUT_S = 20.0


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_data(value):
    if isinstance(value, np.ndarray):
        return json_data(value.tolist())
    if isinstance(value, np.generic):
        return json_data(value.item())
    if isinstance(value, dict):
        return {str(k): json_data(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_data(v) for v in value]
    return diagnostic_data(value)


def contained(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root):
        raise ValueError('Rollout 文件路径越出目录')
    return path


def image_suffix(value):
    return value if value in ('.jpg', '.jpeg', '.png', '.bin') else '.bin'


def load_sample_payload(root, sample):
    """Read and verify one sensor payload from either storage layout."""
    path = contained(root, sample['path'])
    size = sample['bytes']
    if type(size) is not int or size < 0:
        raise ValueError('Rollout 原始图像长度无效')
    if 'offset' in sample:
        offset = sample['offset']
        if type(offset) is not int or offset < 0:
            raise ValueError('Rollout 原始图像偏移无效')
        with path.open('rb') as stream:
            if offset + size > os.fstat(stream.fileno()).st_size:
                raise ValueError('Rollout 原始图像分块已截断：'+sample['path'])
            stream.seek(offset)
            payload = stream.read(size)
    else:
        payload = path.read_bytes()
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != sample['sha256']:
        raise ValueError('Rollout 原始图像校验失败：'+sample['path'])
    return payload


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class DurabilitySyncer:
    """Run fsync on its own thread so a slow disk never stalls queue ingestion.

    Every job owns duplicated descriptors, so the writer may rotate or close a file while an
    older fsync of it is still running. Jobs run in submission order: image bytes and
    observation files are made durable before the index lines that reference them.
    """

    def __init__(self, measure):
        self.measure = measure
        self.jobs = queue.Queue()
        self.condition = threading.Condition()
        self.pending = []          # submit times of queued/running jobs, FIFO
        self.checkpoint_jobs = 0   # periodic checkpoint jobs not yet finished
        self.coalesced = 0
        self.error = ''
        self.thread = threading.Thread(target=self._run, name='rollout-fsync', daemon=True)
        self.thread.start()

    def submit(self, name, fds, *, checkpoint=False):
        with self.condition:
            if self.error:
                for fd in fds:
                    os.close(fd)
                raise OSError(self.error)
            self.pending.append(time.monotonic())
            self.checkpoint_jobs += checkpoint
        self.jobs.put((name, fds, checkpoint))

    def checkpoint_busy(self):
        with self.condition:
            return self.checkpoint_jobs > 0

    def status(self):
        with self.condition:
            oldest = self.pending[0] if self.pending else None
            return dict(sync_pending=len(self.pending), sync_coalesced=self.coalesced,
                        sync_oldest_age_s=None if oldest is None else round(time.monotonic()-oldest, 3))

    def check(self, stall_s=None):
        """Raise on an fsync failure or (optionally) a job that has not finished within stall_s."""
        stall_s = SYNC_STALL_SECONDS if stall_s is None else stall_s
        with self.condition:
            if self.error:
                raise OSError(self.error)
            if self.pending and time.monotonic() - self.pending[0] > stall_s:
                raise OSError(f'磁盘同步超过 {stall_s:.0f} 秒未完成')

    def wait(self, timeout):
        deadline = time.monotonic() + timeout
        with self.condition:
            while self.pending and not self.error:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise OSError(f'最终磁盘同步超过 {timeout:.0f} 秒未完成')
                self.condition.wait(remaining)
            if self.error:
                raise OSError(self.error)

    def close(self):
        self.jobs.put(None)
        self.thread.join(timeout=FINAL_SYNC_TIMEOUT_S)

    def _run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            name, fds, checkpoint = job
            try:
                if not self.error:
                    with self.measure(name):
                        for fd in fds:
                            os.fsync(fd)
            except Exception as exc:
                with self.condition:
                    self.error = self.error or f'fsync 失败（{name}）：{exc}'
            finally:
                for fd in fds:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                with self.condition:
                    self.pending.pop(0)
                    self.checkpoint_jobs -= checkpoint
                    self.condition.notify_all()


def directory_fd(path):
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY)


class ImageChunks:
    def __init__(self, root, measure, syncer):
        self.root = root
        self.measure = measure
        self.syncer = syncer
        self.stream = None
        self.number = 0
        self.offset = 0
        self.synced = 0
        self.new_file = False

    def append(self, payload):
        if self.stream is not None and self.offset + len(payload) > IMAGE_CHUNK_BYTES:
            self.sync()
            self.close()
        if self.stream is None:
            self.name = f'images/chunk_{self.number:06d}.bin'
            self.stream = (self.root/self.name).open('xb', buffering=1024**2)
            self.number += 1
            self.offset = self.synced = 0
            self.new_file = True
        offset = self.offset
        with self.measure('image_write'):
            self.stream.write(payload)
        self.offset += len(payload)
        return dict(path=self.name, offset=offset, bytes=len(payload),
                    sha256=hashlib.sha256(payload).hexdigest())

    def sync(self, *, checkpoint=False):
        """Hand the written bytes to the fsync thread; returns immediately."""
        if self.offset == self.synced:
            return
        self.stream.flush()
        fds = [os.dup(self.stream.fileno())]
        if self.new_file:
            fds.append(directory_fd(self.root/'images'))
            self.new_file = False
        self.syncer.submit('image_sync', fds, checkpoint=checkpoint)
        self.synced = self.offset

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None


class RecordingQueue(queue.Queue):
    peak = 0

    def _put(self, item):
        # Queue calls this with its mutex held, before a consumer can pop the item.
        super()._put(item)
        if item is not None:
            self.peak = max(self.peak, self._qsize())


class RolloutRecorder:
    def __init__(self, root, metadata, on_error=None, *, queue_size=QUEUE_ITEMS, queue_bytes=QUEUE_BYTES,
                 min_free_gb=10):
        root = Path(root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < min_free_gb * 1024**3:
            raise RuntimeError('Rollout 目录剩余空间不足')
        self.path = root / ('rollout_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid4().hex[:10])
        self.path.mkdir()
        self.owner = (self.path / '.recording.lock').open('a')
        fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.queue = RecordingQueue(maxsize=queue_size)
        self.queue_bytes = int(queue_bytes)
        self.queued_bytes = self.queued_bytes_peak = 0
        self.enqueued = self.queue_full = self.dequeued = 0
        self.writer_started_at = time.monotonic()
        self.writer_timings = {}
        self.writer_summary = None
        self.lock = threading.RLock()
        self.error = ''
        self.closed = False
        self.on_error = on_error
        self.syncer = None
        self.counts = Counter()
        self.observations = 0
        self.ready = threading.Event()
        self.meta = dict(schema=SCHEMA, rollout_id=self.path.name, status='recording',
            started_ns=time.time_ns(), pid=os.getpid(), quality=None, data_complete=False,
            action_semantics='model prediction != joint/gripper RPC acknowledgment != measured motion',
            timestamp_semantics='source and aligned sensor times preserved; SDK times are local RPC times',
            reward=None, **json_data(metadata))
        self.meta['sensor_payload_layout'] = 'chunked_v1'
        try:
            atomic_json(self.path / 'rollout.json', self.meta)
        except Exception:
            self.owner.close()
            raise
        self.thread = threading.Thread(target=self._write, name='rollout-writer', daemon=True)
        self.thread.start()
        if not self.ready.wait(5) or self.error:
            if not self.error:
                self.fail('Rollout 写盘初始化超时')
            self.finish('recording_initialization_error', self.error or '写盘初始化超时', False)
            raise RuntimeError(self.error or 'Rollout 写盘初始化超时')

    def fail(self, reason):
        with self.lock:
            if self.error:
                return
            self.error = str(reason)
        if self.on_error:
            # Cancellation may close a websocket. Never block a sensor receiver.
            threading.Thread(target=self.on_error, args=(self.error,), daemon=True).start()

    @staticmethod
    def payload_bytes(payload):
        if isinstance(payload, (bytes, bytearray, memoryview)):
            return len(payload)
        if isinstance(payload, dict):
            return sum(getattr(value, 'nbytes', 0) for value in payload.values())
        return 0

    def submit(self, kind, value, payload=None):
        size = self.payload_bytes(payload)
        with self.lock:
            if self.closed or self.error:
                return False
            try:
                if self.queued_bytes + size > self.queue_bytes:
                    raise queue.Full
                self.queue.put_nowait((kind, value, payload, size))
                self.enqueued += 1
                self.queued_bytes += size
                self.queued_bytes_peak = max(self.queued_bytes_peak, self.queued_bytes)
                return True
            except queue.Full:
                self.queue_full += 1
                self.fail('Rollout 写盘队列已满，记录不完整')
                return False

    def sample(self, meta, payload=b''):
        return self.submit('sample', deepcopy(meta), bytes(payload))

    def event(self, kind, **data):
        return self.submit('event', dict(kind=kind, time_ns=time.time_ns(),
            monotonic_ns=time.monotonic_ns(), **json_data(data)))

    def observation(self, observation, stamp, provenance, *, kind='policy_observation', request_id=None):
        with self.lock:
            self.observations += 1
            index = self.observations
        arrays = {'state': np.array(observation['state'], copy=True)}
        arrays.update({f'image_{k}': np.array(v, copy=True) for k, v in observation['images'].items()})
        record = dict(kind=kind, time_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
            observation_id=index, request_id=request_id, observation_stamp_ns=stamp,
            prompt=observation['prompt'], provenance=json_data(provenance),
            path=f'observations/{index:08d}.npz')
        self.submit('observation', record, arrays)
        return index

    @contextmanager
    def measure(self, name):
        start = time.monotonic_ns()
        try:
            yield
        finally:
            elapsed = time.monotonic_ns()-start
            with self.lock:
                timing = self.writer_timings.setdefault(name, dict(calls=0, total_ns=0, max_ns=0))
                timing['calls'] += 1
                timing['total_ns'] += elapsed
                timing['max_ns'] = max(timing['max_ns'],elapsed)

    def writer_snapshot(self):
        syncer = self.syncer.status() if self.syncer is not None else {}
        with self.lock:
            return dict(time_ns=time.time_ns(), elapsed_s=time.monotonic()-self.writer_started_at,
                        queue_capacity=self.queue.maxsize, queue_depth=max(0,self.enqueued-self.dequeued),
                        queue_peak=self.queue.peak, queue_full=self.queue_full, enqueued=self.enqueued,
                        dequeued=self.dequeued, queue_bytes_capacity=self.queue_bytes,
                        queue_bytes=self.queued_bytes, queue_bytes_peak=self.queued_bytes_peak,
                        timing=deepcopy(self.writer_timings), **syncer)

    def checkpoint(self, images, samples, events, *, final=False):
        """Flush Python buffers here (cheap) and let the fsync thread make them durable.

        A periodic checkpoint is skipped while the previous one is still syncing; the next one
        covers the same bytes. The final checkpoint waits until every submitted fsync is done.
        """
        if not final and self.syncer.checkpoint_busy():
            with self.syncer.condition:
                self.syncer.coalesced += 1
            return
        images.sync(checkpoint=not final)
        for stream in (samples, events):
            stream.flush()
        fds = [os.dup(samples.fileno()), os.dup(events.fileno())]
        if final:
            fds.append(directory_fd(self.path/'observations'))
        self.syncer.submit('index_sync', fds, checkpoint=not final)
        if final:
            self.syncer.wait(FINAL_SYNC_TIMEOUT_S)

    def report_writer(self, metrics, previous):
        current = self.writer_snapshot()
        interval = current['elapsed_s'] - previous['elapsed_s']
        if interval > 0:
            for key in ('enqueued', 'dequeued'):
                current[key+'_per_s'] = round((current[key]-previous[key])/interval, 1)
        metrics.write(json.dumps(current, allow_nan=False)+'\n')
        metrics.flush()
        return current

    def _write(self):
        seen = set()
        hashes = {}
        self.syncer = DurabilitySyncer(self.measure)
        try:
            (self.path / 'observations').mkdir()
            (self.path / 'images').mkdir()
            with ((self.path / 'samples.jsonl').open('x') as samples,
                  (self.path / 'events.jsonl').open('x') as events,
                  (self.path / 'writer_metrics.jsonl').open('x') as metrics,
                  closing(ImageChunks(self.path,self.measure,self.syncer)) as images):
                fsync_directory(self.path)
                previous = self.writer_snapshot()
                self.ready.set()
                checkpoint_at = time.monotonic() + CHECKPOINT_SECONDS
                while True:
                    if time.monotonic() >= checkpoint_at:
                        self.syncer.check()
                        self.checkpoint(images,samples,events)
                        previous = self.report_writer(metrics,previous)
                        if shutil.disk_usage(self.path).free < 1024**3:
                            raise OSError('Rollout 剩余空间不足 1 GiB')
                        checkpoint_at = time.monotonic() + CHECKPOINT_SECONDS
                    try:
                        item = self.queue.get(timeout=.1)
                    except queue.Empty:
                        if self.closed:
                            break
                        continue
                    if item is None:
                        break
                    kind, value, payload, size = item
                    with self.lock:
                        self.dequeued += 1
                        self.queued_bytes -= size
                    if kind == 'sample':
                        stream = value['stream']
                        key = (stream, value.get('aligned_timestamp_ns'), value.get('source_timestamp_ns'))
                        if key in seen and value.get('aligned_timestamp_ns') is not None:
                            continue
                        seen.add(key)
                        record = dict(kind='sensor', sample=value)
                        if payload:
                            record.update(images.append(payload), suffix=image_suffix(value.get('suffix')))
                            self.counts['payload'] += 1
                        samples.write(json.dumps(json_data(record), ensure_ascii=False, allow_nan=False) + '\n')
                        self.counts['sensor/' + stream] += 1
                    else:
                        if kind == 'observation':
                            path = contained(self.path, value['path'])
                            buffer = io.BytesIO()
                            with self.measure('observation_compress'):
                                np.savez_compressed(buffer, **payload)
                            data = buffer.getvalue()
                            with path.open('xb') as saved:
                                saved.write(data)
                                saved.flush()
                                # Durable before the index line that references it (FIFO syncer).
                                self.syncer.submit('observation_sync', [os.dup(saved.fileno())])
                            value['sha256'] = hashlib.sha256(data).hexdigest()
                        events.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
                        self.counts[value['kind']] += 1
                self.checkpoint(images,samples,events,final=True)
                self.report_writer(metrics,previous)
            for name in ('samples.jsonl', 'events.jsonl'):
                hashes[name] = sha256_file(self.path / name)
            self.meta['index_sha256'] = hashes
        except Exception as exc:
            self.fail('Rollout 写盘失败：' + str(exc))
        finally:
            self.syncer.close()
            if self.syncer.thread.is_alive():
                self.fail('Rollout 磁盘同步线程未能结束')
            self.writer_summary = self.writer_snapshot()
            self.ready.set()

    def finish(self, reason, run_error='', motion_cleanup_complete=True):
        with self.lock:
            if self.closed:
                return self.meta
            self.closed = True
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass  # The writer drains queued records, then observes closed.
        self.thread.join(timeout=30)
        if self.thread.is_alive():
            self.fail('Rollout 写盘尚未完成')
        complete = not self.error and not self.thread.is_alive() and motion_cleanup_complete
        self.meta.update(status='complete' if complete else 'incomplete', ended_ns=time.time_ns(),
            data_complete=complete, stop_reason=reason, run_error=run_error,
            recording_error=self.error, motion_cleanup_complete=motion_cleanup_complete,
            task_terminated=None, time_limit_reached=reason.startswith('任务时限'),
            terminal_reward=None, counts=dict(self.counts),
            writer_metrics=self.writer_summary or self.writer_snapshot())
        try:
            atomic_json(self.path / 'rollout.json', self.meta)
            fsync_directory(self.path)
        finally:
            if not self.thread.is_alive():
                self.owner.close()
        return self.meta


def recording_active(path):
    with (Path(path) / '.recording.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


def read_rollout(path):
    path = Path(path).resolve()
    meta = json.loads((path / 'rollout.json').read_text())
    if meta.get('schema') != SCHEMA:
        raise ValueError('不是 X1 Rollout')
    meta['recording_active'] = recording_active(path)
    if meta['status'] == 'recording' and not meta['recording_active']:
        meta.update(status='interrupted', data_complete=False)
    annotation = path / 'annotation.json'
    meta['annotation'] = json.loads(annotation.read_text()) if annotation.exists() else dict(revision=0, quality=None, notes='', history=[])
    meta['quality'] = meta['annotation']['quality']
    meta['path'] = str(path)
    return meta


def rollout_finalized(meta):
    return (not meta['recording_active'] and meta['status'] in ('complete', 'incomplete')
            and type(meta.get('ended_ns')) is int)


def list_rollouts(root):
    result = []
    for path in Path(root).expanduser().glob('rollout_*/rollout.json'):
        try:
            result.append(read_rollout(path.parent))
        except (OSError, ValueError, KeyError):
            continue
    return sorted(result, key=lambda row: row['started_ns'], reverse=True)


def annotate(path, quality, notes='', *, expected_revision=None):
    if quality not in QUALITIES:
        raise ValueError('质量标签只能为成功、次优、失败')
    path = Path(path).resolve()
    with (path / '.annotation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta = read_rollout(path)
        if meta['recording_active']:
            raise ValueError('请等待本条 Rollout 完成保存后再标注')
        previous = meta['annotation']
        if expected_revision is not None and previous['revision'] != expected_revision:
            raise ValueError('标签已被其他窗口修改，请刷新后重试')
        change = dict(quality=quality, notes=str(notes), annotated_ns=time.time_ns(),
                      annotator=getpass.getuser(), revision=previous['revision'] + 1)
        change['history'] = [*previous.get('history', []), {k: v for k, v in change.items() if k != 'history'}]
        atomic_json(path / 'annotation.json', change)
        return change


def trash_rollout(root, path, move_to_trash, *, expected_identity=None):
    """Move one inactive direct-child archive to trash; no permanent deletion fallback."""
    root = Path(root).expanduser().resolve()
    candidate = Path(path).expanduser().absolute()
    if candidate.is_symlink():
        raise ValueError('不能删除符号链接形式的 Rollout')
    path = candidate.resolve(strict=True)
    if path.parent != root or not path.name.startswith('rollout_') or not path.is_dir():
        raise ValueError('只能删除当前数据目录内的 Rollout 记录')
    identity = (path.stat().st_dev, path.stat().st_ino)
    if expected_identity is not None and identity != expected_identity:
        raise ValueError('所选记录已改变，请刷新后重新选择')
    with (path / '.recording.lock').open('a') as active, (path / '.annotation.lock').open('a') as annotation:
        try:
            fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(annotation, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('该记录正在录制、保存或修改标签，请稍后重试') from exc
        meta = json.loads((path / 'rollout.json').read_text())
        if meta.get('schema') != SCHEMA:
            raise ValueError('所选目录不是 X1 Rollout')
        if candidate.is_symlink() or (path.stat().st_dev, path.stat().st_ino) != identity:
            raise ValueError('所选记录已改变，请刷新后重新选择')
        result = move_to_trash(str(path))
        success = result[0] if isinstance(result, tuple) else bool(result)
        if not success:
            raise OSError('无法移到系统回收站，记录未删除；请检查目录权限或回收站支持')
        return result[1] if isinstance(result, tuple) and len(result) > 1 else ''


def iter_events(path):
    with (Path(path) / 'events.jsonl').open() as stream:
        for line in stream:
            yield json.loads(line)


def load_observation(path, event):
    data = contained(path, event['path'])
    if hashlib.sha256(data.read_bytes()).hexdigest() != event['sha256']:
        raise ValueError('Rollout 观测文件校验失败')
    with np.load(data, allow_pickle=False) as arrays:
        return {name: arrays[name].copy() for name in arrays.files}


def verify_archive(path, *, payloads=True):
    """Offline integrity check; human quality and physical task success are independent."""
    path = Path(path).resolve()
    meta = read_rollout(path)
    errors = []
    if meta['status'] != 'complete' or not meta['data_complete']:
        errors.append('记录未完整结束')
    for name in ('samples.jsonl', 'events.jsonl'):
        try:
            if sha256_file(path / name) != meta.get('index_sha256', {}).get(name):
                errors.append(name + ' 索引校验失败')
        except OSError as exc:
            errors.append(str(exc))
    if payloads and not errors:
        try:
            with (path / 'samples.jsonl').open() as samples:
                for line in samples:
                    sample = json.loads(line)
                    if 'path' in sample:
                        load_sample_payload(path,sample)
            for event in iter_events(path):
                if 'observation_id' in event:
                    load_observation(path, event)
        except (OSError, ValueError, KeyError) as exc:
            errors.append(str(exc))
    return dict(valid=not errors, errors=errors, payloads_checked=payloads and not errors)


def export_manifest(root, output):
    """Reference all three labelled live outcomes. No implicit success-only filtering."""
    records = []
    output = Path(output).expanduser().resolve()
    for meta in list_rollouts(root):
        if output.is_relative_to(Path(meta['path'])):
            raise ValueError('清单必须保存在 Rollout 记录目录之外，避免覆盖原始文件')
        if meta['status'] != 'complete' or not meta['data_complete'] or meta['quality'] not in QUALITIES or meta['mode'] != 'live':
            continue
        verification = verify_archive(meta['path'], payloads=False)
        if not verification['valid']:
            raise ValueError(meta['rollout_id'] + '：' + '；'.join(verification['errors']))
        annotation = meta['annotation']
        records.append(dict(rollout_id=meta['rollout_id'], path=meta['path'],
            quality=meta['quality'], annotation_revision=annotation['revision'],
            notes=annotation['notes'], checkpoint=meta['policy'].get('checkpoint'),
            policy=meta['policy'], counts=meta['counts'], stop_reason=meta['stop_reason'],
            prompt=meta['prompt'], sides=meta['sides'], run_error=meta['run_error'],
            index_sha256=meta['index_sha256'],
            sensor_payload_layout=meta.get('sensor_payload_layout','individual_files'), reward=None))
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + '.' + uuid4().hex + '.tmp')
    try:
        with temp.open('x') as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush(); os.fsync(stream.fileno())
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return len(records)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    label = sub.add_parser('label')
    label.add_argument('path'); label.add_argument('quality', choices=QUALITIES)
    label.add_argument('--notes', default='')
    export = sub.add_parser('manifest')
    export.add_argument('root'); export.add_argument('output')
    verify = sub.add_parser('verify')
    verify.add_argument('path')
    args = parser.parse_args()
    if args.command == 'label':
        print(json.dumps(annotate(args.path, args.quality, args.notes), ensure_ascii=False))
    elif args.command == 'manifest':
        print(f'{export_manifest(args.root, args.output)} labelled rollouts exported')
    else:
        result = verify_archive(args.path)
        print(json.dumps(result, ensure_ascii=False))
        raise SystemExit(0 if result['valid'] else 1)


if __name__ == '__main__':
    main()
