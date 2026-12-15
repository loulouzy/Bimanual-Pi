"""Adapt native X1 rollout archives to the offline trajectory editor."""

from bisect import bisect_right
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np

from x1_inference.rollout import (
    contained, image_suffix, load_observation, load_sample_payload, read_rollout,
    rollout_finalized, sha256_file, verify_archive,
)
from x1_inference.rollout_edit import automatic_stages
from .core import atomic_json
from .trajectory_editor import CAMERAS, CONTRACT, setup_editor

SOURCE = 'x1_policy_rollout'
EXPORT_FILE = 'cut_rollout.json'
OBSERVATIONS = {'policy_observation', 'final_observation'}


def project_preview_stats(project, manifest, annotations):
    """Summarize the saved preview using only the replay's timestamp array."""
    from pi05_piper.feedback.editing import clips

    with np.load(contained(project, manifest['arrays']), allow_pickle=False) as arrays:
        times = arrays['ros_time_ns']
    timeline = SimpleNamespace(times=times, origin=int(times[0]), end=manifest['end_time_ns'], data={})
    kept = clips(timeline, annotations['edit'])
    qualities = np.full(len(times), 'uncertain', dtype=object)
    for segment in annotations['segments']:
        first, stop = times.searchsorted([segment['start_ns'],segment['end_ns']])
        qualities[first:stop] = segment['quality']
    counts = Counter(quality for clip in kept for quality in qualities[clip['first']:clip['stop']])
    duration_ns = sum(clip['end_ns']-clip['start_ns'] for clip in kept)
    return duration_ns, timeline.end-timeline.origin, counts


def checked_rollout(source):
    meta = read_rollout(source)
    if not rollout_finalized(meta):
        raise ValueError('请选择已结束录制和写盘的 Rollout')
    if meta['status'] == 'complete':
        result = verify_archive(source, payloads=False)
        if not result['valid']:
            raise ValueError('；'.join(result['errors']))
        return meta

    # Write failures can leave saved rows without a final index checksum.
    # Fingerprint those files here so later exports still detect source changes.
    recorded = meta.get('index_sha256', {})
    digests = {}
    for name in ('events.jsonl', 'samples.jsonl'):
        try:
            digest = sha256_file(contained(source, name))
        except FileNotFoundError:
            if name == 'events.jsonl':
                raise ValueError('Rollout 缺少观测事件索引') from None
            continue
        if recorded.get(name) not in (None, digest):
            raise ValueError(name + ' 索引校验失败')
        digests[name] = digest
    meta['index_sha256'] = digests
    return meta


def index_record(line, name, *, partial):
    try:
        row = json.loads(line)
        if name == 'events.jsonl':
            if type(row['time_ns']) is not int or not isinstance(row['kind'], str):
                raise ValueError('事件时间或类型无效')
            if row['kind'] in OBSERVATIONS and (type(row.get('observation_id')) is not int or 'path' not in row):
                raise ValueError('观测索引缺少 ID 或路径')
        else:
            stamp = row['sample'].get('aligned_timestamp_ns')
            if stamp is not None and type(stamp) is not int:
                raise ValueError('传感器索引时间无效')
        if 'path' in row and (not isinstance(row['path'], str) or not row['path']):
            raise ValueError('载荷路径无效')
        return row
    except (AttributeError, TypeError, KeyError, ValueError):
        if not partial:
            raise
        return None


def sampled_targets(events, times, sides):
    """Causal, sample-and-hold preview of SDK-confirmed targets on the observation clock."""
    updates = []
    for event in events:
        if event['kind'] != 'sdk_event' or event.get('side') not in sides:
            continue
        offset = sides.index(event['side'])*7
        stamp = event.get('ack_ns')
        if type(stamp) is not int:
            continue
        if event.get('event') == 'joint_ack':
            columns = slice(offset, offset+6)
            value = np.asarray(event['target'], dtype=float)
            if value.shape != (6,):
                raise ValueError('关节回执维度无效')
        elif event.get('event') == 'gripper_ack' and event.get('target_ratio') is not None:
            columns = offset+6
            value = float(event['target_ratio'])
        else:
            continue
        if np.isfinite(value).all():
            updates.append((stamp, columns, value))
    updates.sort(key=lambda item: item[0])
    width = 7*len(sides)
    actions = np.full((len(times), width), np.nan)
    stamps = np.zeros(actions.shape, np.int64)
    target = np.full(width, np.nan)
    last_ack = np.zeros(width, np.int64)
    cursor = 0
    for index, time_ns in enumerate(times):
        while cursor < len(updates) and updates[cursor][0] <= time_ns:
            stamp, columns, value = updates[cursor]
            target[columns] = value
            last_ack[columns] = stamp
            cursor += 1
        actions[index] = target
        stamps[index] = last_ack
    return actions, stamps


def stage_entry(meta, events, times, end_ns):
    method, labels = automatic_stages(meta, events, int(times[0]), end_ns)
    if method == 'unknown':
        return dict(stages=[], method=method, flags=[])
    # A boundary first applies to the observation at or after the recorded transition.
    by_frame = {int(np.searchsorted(times, row['start_ns'])): row['stage'] for row in labels}
    starts = [frame for frame in by_frame if frame < len(times)]
    stages = [dict(name=by_frame[first], start=first, end=stop)
              for first, stop in zip(starts, starts[1:] + [len(times)])]
    flags = ['来自观测提示词变化，请核对阶段'] if method == 'prompt_changes' else []
    return dict(stages=stages, method=method, flags=flags)


def import_rollout(source, output, progress=print):
    """Build a replay cache from exact recorded observations, leaving raw logs in place."""
    setup_editor()
    from PIL import Image
    from pi05_piper.feedback.bundle import AnnotationStore, ReplayBundle, new_segment

    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.exists() or source == output or source in output.parents or output in source.parents:
        raise ValueError('请选择原始 Rollout 之外的全新剪辑工程目录')
    meta = checked_rollout(source)
    sides = meta.get('observation_sides')
    if sides not in (['left'], ['right'], ['left', 'right']):
        raise ValueError('Rollout 关节观测的手臂顺序无效')
    names = [f'{side}_{name}' for side in sides for name in ('j1','j2','j3','j4','j5','j6','gripper')]
    units = (['rad']*6 + ['ratio_0_closed_1_open'])*len(sides)
    if (meta.get('dimension') != len(names) or meta.get('dimension_names') != names
            or meta.get('units') != units):
        raise ValueError('Rollout 关节名称、顺序或单位无效')
    partial = meta['status'] == 'incomplete'
    with contained(source, 'events.jsonl').open('rb') as rows:
        events = [row for line in rows if (row := index_record(line, 'events.jsonl', partial=partial)) is not None]
    candidates = sorted((row for row in events if row['kind'] in OBSERVATIONS),
                        key=lambda row: (row['time_ns'], row['observation_id']))
    end_ns = meta['ended_ns'] + 1
    stage = output.with_name('.'+output.name+'.import-'+uuid4().hex)
    try:
        frames, state = [], []
        images, image_hashes = {camera: [] for camera in CAMERAS}, {}
        image_times = np.zeros((len(candidates), len(CAMERAS)), np.int64)
        camera_times = np.zeros_like(image_times)
        camera_age_ms = meta.get('collection_config', {}).get('camera_max_age_s', .2)*1000
        for event in candidates:
            stamp = event['time_ns']
            if not meta['started_ns'] <= stamp < end_ns or (frames and stamp <= frames[-1]['time_ns']):
                if partial:
                    continue
                raise ValueError('观测时间超出录制范围或没有严格递增')
            try:
                observation = load_observation(source, event)
                measured = observation['state']
                if measured.shape != (len(names),) or not np.isfinite(measured).all():
                    raise ValueError('Rollout 观测状态无效')
                previews = {camera: Image.fromarray(observation['image_'+camera]) for camera in CAMERAS}
                if any(image.mode != 'RGB' for image in previews.values()):
                    raise ValueError('Rollout 观测图像不是 RGB')
            except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError):
                if partial:
                    continue
                raise
            index = len(frames)
            frames.append(event)
            state.append(measured)
            for column, (camera, stream) in enumerate(CAMERAS.items()):
                relative = f'preview_images/{camera}/{index:08d}.jpg'
                path = stage/relative
                path.parent.mkdir(parents=True, exist_ok=True)
                previews[camera].save(path, quality=95)
                images[camera].append(relative)
                image_hashes[relative] = sha256_file(path)
                camera_stamp = event.get('provenance', {}).get('camera/'+stream, {}).get('aligned_timestamp_ns')
                if isinstance(camera_stamp, int) and camera_stamp > 0:
                    camera_times[index, column] = camera_stamp
                # The JPEG preview comes from the recorded policy input even if a native stamp is missing.
                image_times[index, column] = camera_stamp if 0 < camera_times[index, column] <= stamp else stamp
            if index % 100 == 0:
                progress(f'导入 Rollout 三相机观测：{index+1}/{len(candidates)}', flush=True)
        if len(frames) < 2:
            raise ValueError('可读取的推理或结束观测不足两帧，无法建立剪辑时间轴')
        skipped = len(candidates) - len(frames)
        times = np.array([row['time_ns'] for row in frames], np.int64)
        image_times, camera_times = image_times[:len(frames)], camera_times[:len(frames)]
        actions, ack_times = sampled_targets(events, times, sides)
        available = np.isfinite(actions).all(axis=1)
        timing_verified = bool(np.array_equal(image_times, camera_times))
        valid = np.all(times[:,None] - image_times <= int(camera_age_ms*1e6), axis=1) & timing_verified
        np.savez_compressed(stage/'trajectory.npz',
            state=np.asarray(state), action=actions, action_available=available, ros_time_ns=times,
            observation_id=np.array([row['observation_id'] for row in frames]),
            observation_stamp_ns=np.array([row.get('observation_stamp_ns') or 0 for row in frames], np.int64),
            ack_time_ns=ack_times, camera_source_time_ns=camera_times, image_time_ns=image_times,
            image_index=np.repeat(np.arange(len(frames))[:,None], len(CAMERAS), axis=1),
            valid=valid, source=np.where(available, 'model', 'observation'),
            generation=np.zeros(len(frames), np.int64), sequence=np.arange(len(frames)))
        contract = dict(kind=CONTRACT, robot_type='quanta_x1', arm_order=sides,
            state_names=names, action_names=names, state_units=units, action_units=units,
            state_representation='policy_observation_state', action_representation='latest_sdk_acknowledged_targets')
        atomic_json(stage/'bundle.json', dict(schema_version=1, kind='robot_feedback_replay', complete=True,
            source=SOURCE, robot_type='quanta_x1', prompt=meta['prompt'],
            checkpoint=meta.get('policy', {}).get('checkpoint') or 'X1 Rollout',
            arrays='trajectory.npz', arrays_sha256=sha256_file(stage/'trajectory.npz'),
            images=images, image_sha256=image_hashes, required_cameras=list(CAMERAS),
            end_time_ns=end_ns, total_commands=len(frames), valid_commands=int(valid.sum()),
            max_camera_age_ms=camera_age_ms, timing_verified=timing_verified, signal_contract=contract,
            time_basis='rollout_event_wall_time_ns',
            source_root=str(source), source_rollout_id=meta['rollout_id'], source_index_sha256=meta['index_sha256'],
            source_quality=meta['quality'], source_status=meta['status'],
            source_data_complete=meta['data_complete'], source_recording_error=meta.get('recording_error', ''),
            skipped_observations=skipped, rollout_auto_stages=stage_entry(meta,events,times,end_ns),
            action_representation=contract['action_representation'],
            action_warning=(f'保存不完整 · 已载入 {len(frames)} 帧 · 跳过 {skipped} 帧 · ' if partial else 'Rollout · ')
                + '三相机采用推理观测预览 · 虚线为最近 SDK 确认目标 · 原始事件按时间范围导出',
            training_ready=False, robot_execution_ready=False))
        bundle = ReplayBundle(stage)
        AnnotationStore(bundle).save([new_segment(bundle.origin,bundle.end,meta['quality'] or 'uncertain',
                                                  meta['annotation']['notes'])],0)
        stage.rename(output)
        return output
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def copy_native_clips(source, output, kept, index_digests, *, partial):
    """Partition original index rows and byte-exact referenced payloads by kept source range."""
    for index, clip in enumerate(kept):
        root = output/f'native/clip_{index:05d}'
        clip['native_path'] = str(root.relative_to(output))
        root.mkdir(parents=True)
    ends = [clip['end_ns'] for clip in kept]
    recovery = dict(missing_indexes=[], skipped_index_rows={}, skipped_payloads=0)
    for name in ('events.jsonl', 'samples.jsonl'):
        if name not in index_digests:
            recovery['missing_indexes'].append(name)
            continue
        with ExitStack() as stack:
            handles = [stack.enter_context((output/clip['native_path']/name).open('xb')) for clip in kept]
            source_file = stack.enter_context(contained(source, name).open('rb'))
            digest = hashlib.sha256()
            for line in source_file:
                digest.update(line)
                row = index_record(line, name, partial=partial)
                if row is None:
                    counts = recovery['skipped_index_rows']
                    counts[name] = counts.get(name, 0) + 1
                    continue
                stamp = row.get('time_ns') if name == 'events.jsonl' else row['sample'].get('aligned_timestamp_ns')
                if stamp is None:
                    continue
                index = bisect_right(ends, stamp)
                if index == len(kept) or stamp < kept[index]['start_ns']:
                    continue
                if name == 'samples.jsonl' and 'offset' in row:
                    try:
                        payload = load_sample_payload(source,row)
                    except (FileNotFoundError, ValueError, KeyError):
                        if not partial:
                            raise
                        recovery['skipped_payloads'] += 1
                        continue
                    suffix = image_suffix(row.pop('suffix',row['sample'].get('suffix')))
                    chunk = Path(row['path']).stem
                    offset = row.pop('offset')
                    row['path'] = f'images/{chunk}_{offset:012d}{suffix}'
                    destination = contained(output/kept[index]['native_path'],row['path'])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(payload)
                    handles[index].write(json.dumps(row,ensure_ascii=False,allow_nan=False).encode()+b'\n')
                    continue
                if 'path' in row:
                    original = contained(source, row['path'])
                    destination = contained(output/kept[index]['native_path'], row['path'])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        shutil.copyfile(original, destination)
                        valid = sha256_file(destination) == row.get('sha256')
                    except FileNotFoundError:
                        if not partial:
                            raise
                        valid = False
                    if not valid:
                        if not partial:
                            raise ValueError('Rollout 载荷校验失败：'+row['path'])
                        destination.unlink(missing_ok=True)
                        recovery['skipped_payloads'] += 1
                        continue
                handles[index].write(line)
            if digest.hexdigest() != index_digests[name]:
                raise ValueError('Rollout 原始索引已改变：'+name)
    return recovery


def export_rollout_clips(bundle_path, output, revision=None, progress=print, *, video=False, camera='front', for_save=False):
    """Publish a standalone edited replay and the source records for each retained block."""
    setup_editor()
    from pi05_piper.feedback.bundle import AnnotationStore, ReplayBundle
    from pi05_piper.feedback.editing import clips, export_rollout

    bundle = ReplayBundle(bundle_path)
    if bundle.manifest.get('source') != SOURCE:
        raise ValueError('请选择已导入的 Rollout 剪辑工程')
    annotations = AnnotationStore(bundle).load()
    if revision is not None and annotations['revision'] != revision:
        raise ValueError('剪辑工程版本已改变，请保存后重试')
    output = Path(output).resolve()
    source = Path(bundle.manifest['source_root']).resolve()
    for parent in (source, bundle.root):
        if output.exists() or output == parent or parent in output.parents or output in parent.parents:
            raise ValueError('请选择源素材之外的全新 Rollout 导出目录')
    kept = clips(bundle, annotations['edit'])
    if not kept and not for_save:
        raise ValueError('没有保留块，不能导出空 Rollout')
    stage = output.with_name('.'+output.name+'.export-'+uuid4().hex)
    try:
        if kept:
            meta = checked_rollout(source)
            if (meta['rollout_id'] != bundle.manifest['source_rollout_id']
                    or meta['index_sha256'] != bundle.manifest['source_index_sha256']):
                raise ValueError('原始 Rollout 与剪辑工程不匹配')
            bundle.manifest['prompt'] = annotations.get('task_prompt', bundle.manifest['prompt'])
            descriptor = export_rollout(bundle, annotations, stage, camera=camera, video=video,
                                        progress=lambda message: progress(message, flush=True))
            progress('正在复制保留块的原始传感器、事件与载荷…', flush=True)
            descriptor['native_recovery'] = copy_native_clips(
                source, stage, descriptor['clips'], meta['index_sha256'], partial=meta['status'] == 'incomplete')
            shutil.copyfile(contained(source, 'rollout.json'), stage/'source_rollout.json')
        else:
            stage.mkdir(parents=True)
            descriptor = dict(schema_version=1, kind='robot_edited_rollout', complete=True,
                              annotation_revision=annotations['revision'], clips=[], video=None,
                              training_ready=False, robot_execution_ready=False)
        descriptor.update(source_bundle=str(bundle.root), bundle_sha256=bundle.fingerprint,
                          source_rollout=str(source), source_rollout_id=bundle.manifest['source_rollout_id'],
                          source_index_sha256=bundle.manifest['source_index_sha256'],
                          source_status=bundle.manifest.get('source_status', 'complete'),
                          source_data_complete=bundle.manifest.get('source_data_complete', True),
                          source_recording_error=bundle.manifest.get('source_recording_error', ''),
                          skipped_observations=bundle.manifest.get('skipped_observations', 0),
                          native_sensor_payload_layout='individual_files',
                          native_time_basis=dict(events='time_ns', samples='aligned_timestamp_ns'))
        atomic_json(stage/EXPORT_FILE, descriptor)
        stage.rename(output)
        return output
    finally:
        if stage.exists():
            shutil.rmtree(stage)
