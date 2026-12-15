"""Offline X1 adapter for the installed trajectory editor; no robot connection."""
from __future__ import annotations

import argparse
import fcntl
from collections import Counter
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4
from contextlib import ExitStack

import numpy as np

from .core import atomic_json, load_config, validate_episode
from .storage import EpisodeReader, MCAPWriter, iter_rows, is_mcap, MCAP_FILE, INDEX_FILE
from .tasks import DEFAULT_TASK_EN, recording_root

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EDITOR_ROOT = Path(os.environ.get('X1_TRAJECTORY_EDITOR_ROOT', PROJECT_ROOT/'trajectory_editor'))
WORKSPACE = Path.home()/'x1_trajectory_editor'
ROLLOUT_WORKSPACE = Path.home()/'x1_rollout_editor'
CAMERAS = {'front': 'head', 'left': 'left_wrist', 'right': 'right_wrist'}
CONTRACT = 'x1_joint_rad_gripper_ratio_v1'


def setup_editor():
    for directory in ('src', 'gui'):
        path = EDITOR_ROOT/directory
        if not path.is_dir():
            raise FileNotFoundError('未找到轨迹剪辑台源码：'+str(path))
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def contained(root, name):
    path = (Path(root)/name).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('文件路径越出片段目录：'+str(name))
    return path


def read_episode(path):
    path = Path(path).expanduser().resolve()
    meta = json.loads((path/'episode.json').read_text())
    if meta.get('schema') != 'x1_bimanual_v1' or meta.get('robot_type') != 'quanta_x1':
        raise ValueError('请选择 X1 采集片段（x1_bimanual_v1）')
    if meta.get('status') != 'complete':
        raise ValueError('该片段仍在录制或保存，请结束后再导入剪辑')
    sides = meta.get('sides')
    if sides not in (['left'], ['right'], ['left', 'right']):
        raise ValueError('X1 手臂顺序无效')
    names = [f'{s}_{n}' for s in sides for n in ('j1','j2','j3','j4','j5','j6','gripper')]
    units = (['rad']*6+['ratio_0_closed_1_open'])*len(sides)
    if meta.get('dimension_names') != names or meta.get('units') != units:
        raise ValueError('X1 关节名称、顺序或单位不符合采集格式')
    result = validate_episode(path, meta)
    if result['errors']:
        raise ValueError('X1 数据完整性检查未通过：'+'；'.join(result['errors']))
    rows = list(iter_rows(path))
    if len(rows) != meta.get('frames'):
        raise ValueError('帧数与片段元数据不一致')
    for row in rows:
        for name in row['images'].values():
            contained(path, name)
    return meta, rows


def import_episode(source, output, progress=print):
    """Copy a self-contained source snapshot, preserving JPEG bytes and stamps."""
    setup_editor()
    from pi05_piper.hgdagger import file_sha256
    from pi05_piper.feedback.bundle import ReplayBundle, AnnotationStore, new_segment
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or source == output or source in output.parents or output in source.parents:
        raise ValueError('请选择源片段之外的全新导入目录')
    meta, rows = read_episode(source)
    stage = output.with_name('.'+output.name+'.import-'+uuid4().hex)
    try:
        snapshot = stage/'source_episode'
        snapshot.mkdir(parents=True)
        hashes = {}
        archived = is_mcap(source)
        files = ['episode.json','validation.json',MCAP_FILE,INDEX_FILE] if archived else ['episode.json','validation.json','frames.jsonl','events.jsonl']
        if not archived:
            files += sorted(str(p.relative_to(source)) for p in (source/'images').rglob('*') if p.is_file())
        size = sum(contained(source, name).stat().st_size for name in files)
        preview_names = {name for row in rows for name in row['images'].values()}
        if archived:
            with EpisodeReader(source) as reader:
                size += sum(reader.index['images'][name]['size'] for name in preview_names)
        if shutil.disk_usage(stage).free < size+100_000_000:
            raise ValueError('磁盘空间不足以保存独立的剪辑素材副本')
        for i, name in enumerate(files):
            original = contained(source, name)
            digest = file_sha256(original)
            destination = contained(snapshot, name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, destination)
            if file_sha256(destination) != digest:
                raise ValueError('源文件在复制时发生变化：'+name)
            hashes[name] = digest
            if i % 300 == 0:
                progress(f'导入 X1 原始图像与轨迹：{i+1}/{len(files)}', flush=True)
        # Catch a concurrent review change rather than giving it the old label.
        if file_sha256(source/'episode.json') != hashes['episode.json']:
            raise ValueError('片段评审在导入过程中改变，请重试')
        if archived:
            progress('正在从 MCAP 无损解压剪辑台预览图像…',flush=True)
            with EpisodeReader(snapshot) as reader:
                reader.extract_images(stage/'preview_images',preview_names)
                image_digests = {name:spec['sha256'] for name,spec in reader.index['images'].items()}
        count = len(rows)
        images, image_hashes = {}, {}
        image_indices = np.empty((count,3), np.int64)
        image_times = np.empty((count,3), np.int64)
        for column, (camera, stream) in enumerate(CAMERAS.items()):
            unique = list(dict.fromkeys(row['images'][stream] for row in rows))
            lookup = {name:i for i,name in enumerate(unique)}
            prefix = 'preview_images/' if archived else 'source_episode/'
            images[camera] = [prefix+name for name in unique]
            image_hashes.update({prefix+name:(image_digests[name] if archived else hashes[name]) for name in unique})
            for i,row in enumerate(rows):
                image_indices[i,column] = lookup[row['images'][stream]]
                image_times[i,column] = row['sources']['camera/'+stream]['aligned_timestamp_ns']
        times = np.asarray([r['timestamp_ns'] for r in rows], np.int64)
        streams = [stream for side in meta['sides'] for stream in (['arm_command/'+side]*6+['piper_gripper/'+side])]
        arrays = dict(state=np.asarray([r['observation.state'] for r in rows], np.float64),
            action=np.asarray([r['action'] for r in rows], np.float64), ros_time_ns=times,
            image_index=image_indices, image_time_ns=image_times,
            valid=np.all((image_times>0) & (times[:,None]-image_times <= meta['config']['camera_max_age_s']*1e9), axis=1),
            action_available=np.ones(count,bool), source=np.full(count,'demonstration'),
            generation=np.zeros(count,np.int64), sequence=np.arange(count),
            source_frame_index=np.arange(count),
            action_held=np.asarray([[s in r.get('held_sources',{}) for s in streams] for r in rows],bool),
            action_source_age_s=np.asarray([[(r['timestamp_ns']-r['sources'][s]['aligned_timestamp_ns'])/1e9 for s in streams] for r in rows]),
            leader_waiting=np.asarray([['piper_joints/'+s in r.get('held_sources',{}) for s in meta['sides']] for r in rows],bool))
        np.savez_compressed(stage/'trajectory.npz', **arrays)
        signals = dict(kind=CONTRACT, robot_type='quanta_x1', arm_order=meta['sides'],
            state_names=meta['dimension_names'], action_names=meta['dimension_names'],
            state_units=meta['units'], action_units=meta['units'],
            state_representation=meta['state_source'], action_representation=meta['action_source'],
            arm_pairing=meta.get('arm_pairing'), motion_direction=meta.get('motion_direction'))
        soda_water_auto = None
        from .auto_segment import (
            is_usable_dual_soda_water,
            segment_action_entry,
            upsert_index_entry,
        )
        if is_usable_dual_soda_water(meta):
            soda_water_auto = segment_action_entry(
                arrays['action'], fps=int(meta.get('fps', 30)), source=str(source)
            )
        manifest = dict(schema_version=1, kind='robot_feedback_replay', complete=True,
            source='x1_bimanual_episode', robot_type='quanta_x1', prompt=meta['task'],
            checkpoint='X1 / Piper 示教', arrays='trajectory.npz', arrays_sha256=file_sha256(stage/'trajectory.npz'),
            images=images, image_sha256=image_hashes, required_cameras=list(CAMERAS),
            max_camera_age_ms=meta['config']['camera_max_age_s']*1000,
            end_time_ns=int(times[-1])+round(1e9/meta['fps']),
            total_commands=count, valid_commands=int(arrays['valid'].sum()), signal_contract=signals,
            action_representation=signals['action_representation'], time_basis='x1_aligned_host_epoch_ns',
            timing_verified=True, source_root=str(source), source_snapshot='source_episode',
            source_snapshot_sha256=hashes, source_usable=meta.get('usable',False), source_outcome=meta.get('outcome'),
            training_ready=False, robot_execution_ready=False,
            action_warning='X1 · 关节 rad / 夹爪 0–1 · 主臂等待保留原目标和源时间戳 · '
                f'原片段：{meta.get("outcome")} / {"可用" if meta.get("usable") else "不可用"} · 导出 X1 片段后需单独评审')
        if soda_water_auto is not None:
            manifest['soda_water_auto_stages'] = soda_water_auto
        atomic_json(stage/'bundle.json', manifest)
        bundle = ReplayBundle(stage)
        quality = {'success':'success','partial':'suboptimal','failure':'failure'}.get(meta.get('outcome'),'uncertain')
        segments = [new_segment(bundle.origin,bundle.end,quality,meta.get('notes',''))]
        if soda_water_auto is not None and soda_water_auto['verdict'] in ('ok','hint','count') and soda_water_auto['stages']:
            from pi05_piper.feedback.bundle import validate_segments
            from .stage_prompts import autofill_segments
            try:
                candidate = autofill_segments(segments, soda_water_auto, bundle.times, fine=False)
                validate_segments(bundle, candidate)
                segments = candidate
            except Exception:
                pass
        AnnotationStore(bundle).save(segments,0)
        stage.rename(output)
        if soda_water_auto is not None:
            try:
                upsert_index_entry(source.parent/'auto_segment_index.json', source.name, soda_water_auto)
            except OSError:
                pass
        return output
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def export_x1_episodes(bundle_path, output, revision=None, progress=print, *, for_save=False):
    """Export every kept block as an independent, review-required X1 episode."""
    setup_editor()
    from pi05_piper.hgdagger import file_sha256
    from pi05_piper.feedback.bundle import ReplayBundle, AnnotationStore
    from pi05_piper.feedback.editing import clips, effective_segments
    bundle = ReplayBundle(bundle_path)
    if bundle.manifest.get('source') != 'x1_bimanual_episode':
        raise ValueError('原生 X1 导出需要未拼接的 X1 导入素材，请从素材库打开原始 X1 素材')
    annotations = AnnotationStore(bundle).load()
    if revision is not None and annotations['revision'] != revision:
        raise ValueError('剪辑工程版本已改变，请保存后重试')
    prompt = annotations.get('task_prompt',bundle.manifest['prompt'])
    if not isinstance(prompt,str) or not prompt.strip():
        raise ValueError('剪辑工程的任务提示词无效')
    output = Path(output).resolve()
    if output.exists() or output == bundle.root or output in bundle.root.parents or bundle.root in output.parents:
        raise ValueError('请选择素材目录之外的全新导出目录')
    snapshot = contained(bundle.root,bundle.manifest['source_snapshot'])
    for name,digest in bundle.manifest['source_snapshot_sha256'].items():
        if file_sha256(contained(snapshot,name)) != digest:
            raise ValueError('原始素材副本已改变，导出中止：'+name)
    meta, rows = read_episode(snapshot)
    kept = clips(bundle,annotations['edit'])
    if not kept and not for_save:
        raise ValueError('没有保留块，不能导出空片段')
    if not for_save and any(c['stop']-c['first'] < meta['fps'] for c in kept):
        raise ValueError('有保留块不足 1 秒。请撤销多余分割或删除短块后再导出 X1 训练候选片段')
    stage = output.with_name('.'+output.name+'.export-'+uuid4().hex)
    results = []
    try:
        stage.mkdir(parents=True)
        for number, clip in enumerate(kept,1):
            selected = rows[clip['first']:clip['stop']]
            name = datetime.now().strftime('episode_%Y%m%d_%H%M%S_')+uuid4().hex[:8]
            target = stage/name
            target.mkdir()
            required = {(s['stream'],s['aligned_timestamp_ns']) for row in selected for s in row['sources'].values()}
            seen, counts = set(), Counter()
            image_names = {name for row in selected for name in row['images'].values()}
            with ExitStack() as handles:
                source_reader = handles.enter_context(EpisodeReader(snapshot))
                sink = MCAPWriter(target) if source_reader.mcap else None
                if sink is not None:
                    handles.callback(sink.finish)
                else:
                    frames_file = handles.enter_context((target/'frames.jsonl').open('x'))
                    events_file = handles.enter_context((target/'events.jsonl').open('x'))
                for row in selected:
                    if sink:
                        sink.append('frame',row)
                    else:
                        frames_file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                for event in source_reader.rows('event'):
                    stamp = event['aligned_timestamp_ns']
                    identity = (event['stream'],stamp)
                    if identity in required or clip['start_ns'] <= stamp < clip['end_ns']:
                        if sink:
                            payload = source_reader.image_bytes(event['path']) if event['stream'].startswith('camera/') else b''
                            sink.append('event',event,payload)
                        else:
                            events_file.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')
                        seen.add(identity)
                        counts[event['stream']] += 1
                        if event['stream'].startswith('camera/'):
                            image_names.add(event['path'])
            if not required <= seen:
                raise ValueError('保留帧的原始来源事件缺失，无法导出完整片段')
            if not is_mcap(snapshot):
                for image in image_names:
                    destination = contained(target,image)
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(contained(snapshot,image),destination)
            derived = deepcopy(meta)
            derived.update(task=prompt, status='complete', frames=len(selected), started_ns=clip['start_ns'], ended_ns=clip['end_ns'],
                usable=False, disposition='needs_review', event_counts=dict(counts), skipped_frames=0,
                stop_reason='', notes=meta.get('notes',''),
                edit_provenance=dict(source_root=bundle.manifest['source_root'],
                    source_episode_sha256=bundle.manifest['source_snapshot_sha256']['episode.json'],
                    bundle_sha256=bundle.fingerprint, annotation_revision=annotations['revision'],
                    source_frame_range=[clip['first'],clip['stop']],
                    source_time_range_ns=[clip['start_ns'],clip['end_ns']],
                    timestamp_policy='original timestamps and held-source ages preserved',
                    labels=[s for s in effective_segments(bundle,annotations)
                            if s['start_ns'] < clip['end_ns'] and s['end_ns'] > clip['start_ns']]))
            validation = validate_episode(target,derived)
            fatal_errors = [error for error in validation['errors']
                            if not (for_save and error == '有效时长不足 1 秒')]
            if fatal_errors:
                raise ValueError('剪后片段验证失败：'+'；'.join(fatal_errors))
            derived.update(held_frames=validation['held_frames'],held_stream_frame_counts=validation['held_stream_frame_counts'])
            validation['usable'] = False
            atomic_json(target/'episode.json',derived)
            atomic_json(target/'validation.json',validation)
            results.append(dict(episode=name,frames=len(selected),source_frame_range=[clip['first'],clip['stop']]))
            progress(f'导出 X1 保留块：{number}/{len(kept)}，{len(selected)} 帧',flush=True)
        atomic_json(stage/'x1_edit_export.json',dict(schema='x1_edit_export_v1',source_bundle=str(bundle.root),
            bundle_sha256=bundle.fingerprint, task_prompt=prompt, reviewed=annotations.get('reviewed') is True,
            annotation_revision=annotations['revision'], episodes=results,
            training_ready=False, review_required=True, discontinuities='separate episodes; never concatenated'))
        stage.rename(output)
        return output
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def has_timeline_edits(bundle, annotations):
    from pi05_piper.feedback.editing import clips
    kept = clips(bundle,annotations['edit'])
    return not (len(kept) == 1 and kept[0]['first'] == 0 and kept[0]['stop'] == len(bundle.times))


def save_edited_data(bundle_path, revision=None, progress=print):
    """Replace this replay's saved data only after a complete, verified write.

    A relative symlink publishes a complete generation atomically; the import
    snapshot stays available for undo and the original recording is untouched.
    """
    setup_editor()
    from pi05_piper.feedback.bundle import ReplayBundle, AnnotationStore
    bundle = ReplayBundle(bundle_path)
    from .rollout_editor import EXPORT_FILE, SOURCE, export_rollout_clips
    is_rollout = bundle.manifest.get('source') == SOURCE
    exporter = export_rollout_clips if is_rollout else export_x1_episodes
    descriptor_name = EXPORT_FILE if is_rollout else 'x1_edit_export.json'
    store = AnnotationStore(bundle)
    destination = bundle.root/'saved_data'
    # The immutable array file already exists. Lock it instead of creating an
    # extra file for an unedited recording; annotation writers use their own lock.
    with contained(bundle.root,bundle.manifest['arrays']).open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        annotations = store.load()
        if revision is not None and annotations['revision'] != revision:
            raise ValueError('剪辑工程版本已改变，请保存后重试')
        previous = None
        if destination.is_symlink():
            previous = destination.resolve(strict=True)
            if previous.parent != bundle.root or not previous.name.startswith('.saved-data-'):
                raise ValueError('剪后数据保存位置已被其他文件占用')
            descriptor = json.loads((previous/descriptor_name).read_text())
            if descriptor.get('source_bundle') != str(bundle.root):
                raise ValueError('剪后数据不属于当前素材')
        elif destination.exists():
            raise ValueError('剪后数据保存位置已被其他文件占用')
        if not has_timeline_edits(bundle,annotations):
            with store._lock():
                if store.load() != annotations:
                    raise ValueError('剪辑工程在保存数据期间发生变化，请重新按 Ctrl+S 保存')
                if previous is not None:
                    destination.unlink()
                    shutil.rmtree(previous)
                legacy_lock = bundle.root/'.saved_data.lock'
                if legacy_lock.is_file() and not legacy_lock.is_symlink():
                    legacy_lock.unlink()
            progress('未剪辑：仅保存工程，不生成剪后数据副本',flush=True)
            return None
        if previous is not None and (descriptor.get('annotation_revision') == annotations['revision'] and
                descriptor.get('bundle_sha256') == bundle.fingerprint):
            progress('剪后数据已是当前保存版本',flush=True)
            return destination
        token = uuid4().hex
        temporary = bundle.root.parent/('.'+bundle.root.name+'.save-'+token)
        generation = bundle.root/('.saved-data-'+token)
        link = bundle.root/('.saved-link-'+token)
        published = False
        try:
            exporter(bundle.root,temporary,annotations['revision'],progress,for_save=True)
            with store._lock():
                if store.load() != annotations:
                    raise ValueError('剪辑工程在保存数据期间发生变化，请重新按 Ctrl+S 保存')
                temporary.rename(generation)
                link.symlink_to(generation.name,target_is_directory=True)
                os.replace(link,destination)
                published = True
            if previous is not None:
                shutil.rmtree(previous)
            progress('剪后数据已保存：'+str(destination),flush=True)
            return destination
        finally:
            if link.is_symlink():
                link.unlink()
            if temporary.exists():
                shutil.rmtree(temporary)
            if not published and generation.exists():
                shutil.rmtree(generation)


def configured_rollout_root():
    from x1_inference.rollout import DEFAULT_ROLLOUT_ROOT, SETTINGS_PATH
    if SETTINGS_PATH.exists():
        return json.loads(SETTINGS_PATH.read_text()).get('rollout_root') or DEFAULT_ROLLOUT_ROOT
    return DEFAULT_ROLLOUT_ROOT


def launch_editor(data_root, episode=None, *, rollout=False, demo_workspace=None):
    setup_editor()
    environment = os.environ.copy()
    for key in ('QT_QPA_PLATFORM_PLUGIN_PATH','QT_QPA_FONTDIR'):
        if 'cv2' in environment.get(key,''):
            environment.pop(key)
    root_option = '--rollout-root' if rollout else '--data-root'
    arguments = ['/usr/bin/python3','-m','x1_data_collection.trajectory_editor',root_option,str(data_root)]
    if demo_workspace is not None:
        arguments += ['--workspace',str(demo_workspace)]
    if episode:
        arguments += ['--episode',str(episode)]
    log = PROJECT_ROOT/'x1_data_collection/logs/trajectory_editor.log'
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as handle:
        return subprocess.Popen(arguments,cwd=PROJECT_ROOT,env=environment,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--workspace',type=Path,default=WORKSPACE)
    parser.add_argument('--rollout-root',type=Path,help='打开剪辑台的独立 Rollout 素材库')
    parser.add_argument('--rollout-workspace',type=Path,default=ROLLOUT_WORKSPACE)
    parser.add_argument('--episode',type=Path)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--import-episode',type=Path)
    operation.add_argument('--import-rollout',type=Path)
    operation.add_argument('--export-bundle',type=Path)
    operation.add_argument('--export-rollout',type=Path)
    operation.add_argument('--save-edited',type=Path)
    parser.add_argument('--video',action='store_true')
    parser.add_argument('--camera',choices=CAMERAS,default='front')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--revision',type=int)
    args = parser.parse_args(argv)
    if args.save_edited:
        print(save_edited_data(args.save_edited,args.revision),flush=True)
        return 0
    if args.import_episode or args.export_bundle or args.import_rollout or args.export_rollout:
        if args.output is None:
            parser.error('导入/导出需要 --output')
        from .rollout_editor import import_rollout, export_rollout_clips
        if args.import_episode:
            result = import_episode(args.import_episode,args.output)
        elif args.export_bundle:
            result = export_x1_episodes(args.export_bundle,args.output,args.revision)
        elif args.import_rollout:
            result = import_rollout(args.import_rollout,args.output)
        else:
            result = export_rollout_clips(args.export_rollout,args.output,args.revision,
                                          video=args.video,camera=args.camera)
        print(result,flush=True)
        return 0
    setup_editor()
    from .trajectory_editor_gui import run
    if args.rollout_root is not None:
        rollout_workspace = args.rollout_workspace.expanduser().resolve()
        demo_workspace = args.workspace.expanduser().resolve()
        if (rollout_workspace == demo_workspace or rollout_workspace in demo_workspace.parents
                or demo_workspace in rollout_workspace.parents):
            parser.error('Rollout 工作区必须与示教工作区使用互不包含的目录')
        return run(args.rollout_root,rollout_workspace,args.episode,rollout=True)
    root = args.data_root
    if root is None:
        cfg = load_config()
        root = recording_root(cfg,cfg.get('default_task',DEFAULT_TASK_EN))
    return run(root,args.workspace,args.episode)


if __name__ == '__main__':
    raise SystemExit(main())
