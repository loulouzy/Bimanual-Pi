"""Export reviewed X1 editor projects to OpenPI's pinned LeRobot v2.1 format."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import itertools
import json
import multiprocessing
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np

from .core import atomic_json, load_config, validate_episode
from .export import CAMERA_KEYS
from .stage_prompts import (arm_from_prompt, frame_prompt, load_index, plan_from_segments, project_stage_plan,
                            prompt_runs)
from .statistics import _editor_quality
from .storage import EpisodeReader, MCAP_FILE, is_mcap
from .trajectory_editor import CONTRACT, WORKSPACE, contained, setup_editor


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def unchanged(project):
    root = Path(project['bundle'])
    for name,key in (('bundle.json','bundle_sha256'),('annotations.json','annotations_sha256')):
        if digest(root/name) != project[key]:
            raise ValueError('剪辑工程已改变，请重新生成转换计划：'+str(root))
    if 'source_meta_sha256' in project and digest(Path(project['source'])/'episode.json') != project['source_meta_sha256']:
        raise ValueError('原始片段评审已改变，请重新生成转换计划：'+project['source'])


def build_plan(source_root, replay_root=WORKSPACE/'replays', progress=print, stage_index=None, stage_fine=False,
               stage_use_flagged=False):
    """``stage_index``: path of an auto_segment_index.json; when given, recordings with a sound segmentation
    get one prompt per stage (per frame) instead of the single whole-episode prompt."""
    setup_editor()
    stages = load_index(stage_index) if stage_index else {}
    from pi05_piper.feedback.bundle import ReplayBundle, AnnotationStore
    from pi05_piper.feedback.editing import clips
    source_root, replay_root = Path(source_root).resolve(),Path(replay_root).resolve()
    projects,excluded,seen = [],[],set()
    for path in sorted(replay_root.glob('*/bundle.json')):
        manifest = json.loads(path.read_text())
        if manifest.get('signal_contract',{}).get('kind') != CONTRACT:
            continue
        source = Path(manifest['source_root']).resolve()
        if source.parent != source_root:
            continue
        if source in seen:
            raise ValueError('同一原始录制有多个剪辑工程，请先确定使用哪个版本：'+str(source))
        seen.add(source)
        bundle = ReplayBundle(path.parent)
        store = AnnotationStore(bundle)
        with store._lock():
            a = store.load()
            annotations_sha256 = digest(store.path) if store.path.exists() else None
        source_bytes = (source/'episode.json').read_bytes()
        meta = json.loads(source_bytes)
        quality = _editor_quality(a)
        reason = ('尚未审阅' if a.get('reviewed') is not True else
                  '原始片段未完成或不可用' if meta.get('status') != 'complete' or not meta.get('usable') else
                  '保留区间未标为成功/次优' if quality not in ('success','suboptimal') else '')
        if reason:
            excluded.append(dict(source=str(source),reason=reason))
            continue
        prompt = a.get('task_prompt',manifest['prompt'])
        if not isinstance(prompt,str) or not prompt.strip() or not prompt.isascii():
            raise ValueError('任务提示词必须是非空英文：'+str(path.parent))
        kept = clips(bundle,a['edit'])
        if any(c['stop']-c['first'] < meta['fps'] for c in kept):
            raise ValueError('剪后保留块不足1秒，请先复查：'+str(path.parent))
        if len(bundle.times) != meta['frames']:
            raise ValueError('导入素材与原始片段帧数不一致：'+str(path.parent))
        task_kind = 'soda_water'
        entry = stages.get(source.name)
        if entry and entry.get('task', 'soda_water') != task_kind:
            entry = None
        stage_plan = (plan_from_segments(a['segments'],bundle.times,(entry or {}).get('arm') or arm_from_prompt(prompt),task=task_kind)
                      or project_stage_plan(entry,stage_use_flagged,stage_fine))
        projects.append(dict(bundle=str(bundle.root),source=str(source),
            bundle_sha256=bundle.fingerprint,annotations_sha256=annotations_sha256,
            source_meta_sha256=hashlib.sha256(source_bytes).hexdigest(),
            revision=a['revision'],quality=quality,task=prompt,fps=meta['fps'],
            stage_plan=stage_plan,
            dimension_names=meta['dimension_names'],units=meta['units'],source_frames=len(bundle.times),
            clips=[dict(**clip,first_timestamp_ns=int(bundle.times[clip['first']]),
                        last_timestamp_ns=int(bundle.times[clip['stop']-1])) for clip in kept]))
        progress(f'已核对剪辑工程 {len(projects)}：{source.name}',flush=True)
    for path in sorted(source_root.glob('episode_*/episode.json')):
        if path.parent.resolve() not in seen:
            excluded.append(dict(source=str(path.parent.resolve()),reason='没有已审阅剪辑工程'))
    if not projects:
        raise ValueError('没有已审阅且质量为成功或次优的素材')
    first = projects[0]
    if any(p['dimension_names'] != first['dimension_names'] or p['units'] != first['units'] or p['fps'] != first['fps'] for p in projects):
        raise ValueError('不能混合不同维度、单位或采样率')
    plan = dict(schema='x1_reviewed_lerobot_plan_v1',source_root=str(source_root),replay_root=str(replay_root),
        projects=projects,excluded=excluded,source_episodes=len(projects),
        output_episodes=sum(len(p['clips']) for p in projects),
        source_frames=sum(p['source_frames'] for p in projects),
        selected_frames=sum(c['stop']-c['first'] for p in projects for c in p['clips']),
        fps=first['fps'],dimension_names=first['dimension_names'],units=first['units'],
        stage_prompts=dict(index=str(stage_index) if stage_index else None,fine=bool(stage_fine),
            use_flagged=bool(stage_use_flagged),with_stages=sum(1 for p in projects if p['stage_plan']),
            from_editor=sum(1 for p in projects if (p['stage_plan'] or {}).get('verdict') == 'manual')))
    for project in projects:
        unchanged(project)
    return plan


def _export_dataset(plan, destination, repo_id, size, progress, storage='video'):
    import cv2
    import datasets
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, CODEBASE_VERSION
    if CODEBASE_VERSION != 'v2.1':
        raise ValueError('请使用当前 OpenPI 固定的 LeRobot v2.1（0cf8648），不能直接使用 v3 数据格式')
    if int(datasets.__version__.split('.')[0]) >= 4:
        raise ValueError('此 OpenPI 固定版本需要 datasets 3.x；建议使用锁文件中的 datasets==3.6.0')
    cv2.setNumThreads(1)
    features = {key:dict(dtype='float32',shape=(len(plan['dimension_names']),),names=[plan['dimension_names']])
                for key in ('observation.state','action')}
    features['source_timestamp_ns'] = dict(dtype='int64',shape=(1,),names=['source_timestamp_ns'])
    for name in CAMERA_KEYS.values():
        features['observation.images.'+name] = dict(dtype=storage,shape=(3,size,size),names=['channels','height','width'])
    dataset = LeRobotDataset.create(repo_id=repo_id,root=destination,fps=plan['fps'],robot_type='quanta_x1',
        features=features,use_videos=storage == 'video',image_writer_processes=0,image_writer_threads=4)
    if storage == 'video':
        from types import MethodType
        from .video_storage import encode_episode_videos
        dataset.encode_episode_videos = MethodType(encode_episode_videos,dataset)
    from pi05_piper.feedback.bundle import ReplayBundle
    mapping = []
    try:
        for project in plan['projects']:
            unchanged(project)
            bundle = ReplayBundle(project['bundle'])
            manifest = bundle.manifest
            snapshot = contained(bundle.root,manifest['source_snapshot'])
            hashes = manifest['source_snapshot_sha256']
            for name in ('episode.json',MCAP_FILE if is_mcap(snapshot) else 'frames.jsonl'):
                if digest(contained(snapshot,name)) != hashes[name]:
                    raise ValueError('导入快照已改变：'+str(snapshot/name))
            meta = json.loads((snapshot/'episode.json').read_text())
            result = validate_episode(snapshot,meta)
            if result['errors']:
                raise ValueError('素材验证失败：'+str(snapshot)+'；'+'；'.join(result['errors']))
            with EpisodeReader(snapshot) as reader:
                for clip in project['clips']:
                    count = 0
                    rows = itertools.islice(reader.rows(),clip['first'],clip['stop'])
                    for index,row in enumerate(rows,clip['first']):
                        if (row['timestamp_ns'] != int(bundle.times[index]) or
                            not np.array_equal(row['action'],bundle.data['action'][index]) or
                            not np.array_equal(row['observation.state'],bundle.data['state'][index])):
                            raise ValueError('相机/状态/动作与剪辑索引不匹配：'+str(snapshot))
                        frame = {key:np.asarray(row[key],np.float32) for key in ('observation.state','action')}
                        frame['task'] = frame_prompt(project.get('stage_plan'),index,project['task'])
                        frame['source_timestamp_ns'] = np.asarray([row['timestamp_ns']],np.int64)
                        for key,name in CAMERA_KEYS.items():
                            image_path = row['images'][key]
                            data = reader.image_bytes(image_path)
                            expected = (manifest.get('image_sha256',{}).get('preview_images/'+image_path) if reader.mcap
                                        else hashes.get(image_path))
                            if expected is None or hashlib.sha256(data).hexdigest() != expected:
                                raise ValueError('图像校验失败：'+image_path)
                            pixels = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
                            if pixels is None:
                                raise ValueError('图像无法解码：'+image_path)
                            h,w = pixels.shape[:2]
                            scale = min(size/w,size/h)
                            resized = cv2.resize(pixels,(max(1,round(w*scale)),max(1,round(h*scale))))
                            canvas = np.zeros((size,size,3),np.uint8)
                            h,w = resized.shape[:2]
                            canvas[(size-h)//2:(size-h)//2+h,(size-w)//2:(size-w)//2+w] = resized
                            frame['observation.images.'+name] = cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
                        dataset.add_frame(frame)
                        count += 1
                        if count % 500 == 0:
                            progress(f'转换 {len(mapping)+1}/{plan["output_episodes"]}：{count}/{clip["stop"]-clip["first"]} 帧',flush=True)
                    if count != clip['stop']-clip['first']:
                        raise ValueError('源片段帧数不足')
                    dataset.save_episode()
                    # v2.1 retains every embedded image in an in-memory Arrow
                    # concatenation. The parquet and metadata are already saved;
                    # keep writing from an empty table to bound memory per episode.
                    dataset.hf_dataset = dataset.create_hf_dataset()
                    gc.collect()
                    mapping.append(dict(episode_index=len(mapping),source=project['source'],bundle=project['bundle'],
                        annotation_revision=project['revision'],quality=project['quality'],task=project['task'],
                        source_frame_range=[clip['first'],clip['stop']],frames=count,
                        frame_prompts=prompt_runs(project.get('stage_plan'),clip['first'],clip['stop'],project['task']),
                        first_timestamp_ns=clip['first_timestamp_ns'],last_timestamp_ns=clip['last_timestamp_ns']))
                    progress(f'已保存 LeRobot episode {len(mapping)}/{plan["output_episodes"]}，{count} 帧',flush=True)
            unchanged(project)
    finally:
        dataset.stop_image_writer()
    return mapping


def _shard_worker(job):
    plan, shard, repo_id, size, storage = job
    return _export_dataset(plan, shard, repo_id, size, print, storage)


def split_projects(projects, workers):
    """Contiguous groups with similar frame counts (keeps the global episode order)."""
    workers = max(1, min(int(workers), len(projects)))
    frames = [sum(c['stop']-c['first'] for c in p['clips']) for p in projects]
    target, groups, current, total = sum(frames)/workers, [], [], 0.
    for project, count in zip(projects, frames):
        if current and len(groups) < workers-1 and total+count/2 > target*(len(groups)+1):
            groups.append(current)
            current = []
        current.append(project)
        total += count
    groups.append(current)
    return groups


def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def merge_shards(shards, destination):
    """Concatenate LeRobot v2.1 shards (each made by ``_export_dataset``) into one dataset.

    Episodes keep their order; ``episode_index``, ``index`` and ``task_index`` are renumbered in the
    parquet files and in the per-episode statistics; tasks are unified by text.
    """
    import math
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.common.datasets.compute_stats import get_feature_stats
    destination = Path(destination)
    destination.mkdir(parents=True)
    tasks, episode_lines, stats_lines, mapping, offset = {}, [], [], [], 0
    info = None
    for shard, shard_mapping in shards:
        shard = Path(shard)
        shard_info = json.loads((shard/'meta'/'info.json').read_text())
        info = info or shard_info
        if shard_info['features'].keys() != info['features'].keys() or shard_info['fps'] != info['fps']:
            raise ValueError('分片的特征或帧率不一致')
        video_keys = [k for k, f in shard_info['features'].items() if f['dtype'] == 'video']
        remap = {row['task_index']: tasks.setdefault(row['task'], len(tasks)) for row in _jsonl(shard/'meta'/'tasks.jsonl')}
        episodes = {row['episode_index']: row for row in _jsonl(shard/'meta'/'episodes.jsonl')}
        stats = {row['episode_index']: row['stats'] for row in _jsonl(shard/'meta'/'episodes_stats.jsonl')}
        chunk = shard_info['chunks_size']
        for entry in shard_mapping:
            local, new = entry['episode_index'], len(mapping)
            table = pq.read_table(shard/shard_info['data_path'].format(episode_chunk=local//chunk, episode_index=local))
            count = table.num_rows
            columns = dict(episode_index=np.full(count, new, np.int64), index=np.arange(offset, offset+count, dtype=np.int64),
                           task_index=np.array([remap[t] for t in table['task_index'].to_pylist()], np.int64))
            for name, values in columns.items():
                k = table.schema.get_field_index(name)
                table = table.set_column(k, table.schema.field(k), pa.array(values, type=table.schema.field(k).type))
            target = destination/info['data_path'].format(episode_chunk=new//chunk, episode_index=new)
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, target)
            for key in video_keys:
                source = shard/shard_info['video_path'].format(episode_chunk=local//chunk, video_key=key, episode_index=local)
                destination_video = destination/info['video_path'].format(episode_chunk=new//chunk, video_key=key, episode_index=new)
                destination_video.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), destination_video)
            episode_lines.append(dict(episodes[local], episode_index=new))
            episode_stats = stats[local]
            for name, values in columns.items():
                episode_stats[name] = {k: np.asarray(v).tolist() for k, v in get_feature_stats(values, axis=0, keepdims=True).items()}
            stats_lines.append(dict(episode_index=new, stats=episode_stats))
            mapping.append(dict(entry, episode_index=new))
            offset += count
    meta = destination/'meta'
    meta.mkdir()
    (meta/'tasks.jsonl').write_text(''.join(json.dumps(dict(task_index=i, task=t), ensure_ascii=False)+'\n' for t, i in tasks.items()))
    (meta/'episodes.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in episode_lines))
    (meta/'episodes_stats.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in stats_lines))
    info.update(total_episodes=len(mapping), total_frames=offset, total_tasks=len(tasks),
                total_videos=len(mapping)*len(video_keys), total_chunks=math.ceil(len(mapping)/info['chunks_size']),
                splits={'train': f'0:{len(mapping)}'})
    (meta/'info.json').write_text(json.dumps(info, indent=4, ensure_ascii=False))
    return mapping


def _export_parallel(plan, destination, repo_id, size, progress, storage, workers):
    groups = split_projects(plan['projects'], workers)
    shards_dir = destination.with_name('.'+destination.name+'.shards-'+uuid4().hex)
    shards_dir.mkdir()
    try:
        jobs = [(dict(plan, projects=group, output_episodes=sum(len(p['clips']) for p in group)),
                 shards_dir/f'shard{i}', repo_id, size, storage) for i, group in enumerate(groups)]
        progress(f'并行转换：{len(jobs)} 个进程，每个进程的片段数 '+'/'.join(str(j[0]['output_episodes']) for j in jobs),flush=True)
        with ProcessPoolExecutor(max_workers=len(jobs), mp_context=multiprocessing.get_context('spawn')) as pool:
            results = list(pool.map(_shard_worker, jobs))
        progress('各分片转换完成，正在合并…',flush=True)
        return merge_shards([(job[1], mapping) for job, mapping in zip(jobs, results)], destination)
    finally:
        shutil.rmtree(shards_dir, ignore_errors=True)


def verify_dataset(plan, destination, mapping):
    """Read every numeric row back; sample images with the official loader."""
    import cv2
    import pyarrow.parquet as pq
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    from pi05_piper.feedback.bundle import ReplayBundle
    import torch
    dataset = LeRobotDataset('local/x1_edited_verification',root=destination)
    if len(dataset) != plan['selected_frames'] or dataset.num_episodes != plan['output_episodes']:
        raise ValueError('LeRobot 回读帧数/片段数不一致')
    offset = 0
    video = bool(dataset.meta.video_keys)
    psnr,mae = [],[]
    for entry in mapping:
        bundle = ReplayBundle(entry['bundle'])
        a,b = entry['source_frame_range']
        path = Path(destination)/dataset.meta.get_data_file_path(entry['episode_index'])
        table = pq.read_table(path,columns=['observation.state','action','source_timestamp_ns','episode_index','frame_index'])
        for field,key in (('observation.state','state'),('action','action')):
            actual = np.asarray(table[field].to_pylist(),np.float32)
            if not np.array_equal(actual,bundle.data[key][a:b].astype(np.float32)):
                raise ValueError('LeRobot 回读状态/动作不一致')
        times = np.asarray(table['source_timestamp_ns'].to_pylist(),np.int64).reshape(-1)
        if not np.array_equal(times,bundle.times[a:b]):
            raise ValueError('LeRobot 回读源时间戳不一致')
        if table['episode_index'].to_pylist() != [entry['episode_index']]*(b-a) or table['frame_index'].to_pylist() != list(range(b-a)):
            raise ValueError('LeRobot 片段边界不一致')
        prompts = [prompt for start,stop,prompt in entry['frame_prompts'] for _ in range(stop-start)]
        actual = [dataset.meta.tasks[int(t)] for t in pq.read_table(path,columns=['task_index'])['task_index'].to_pylist()]
        if actual != prompts:
            raise ValueError('LeRobot 逐帧任务提示词回读不一致')
        for index in {offset,offset+(b-a)//2,offset+(b-a)-1}:
            sample = dataset[index]
            if dataset.meta.tasks[int(sample['task_index'])] != prompts[index-offset]:
                raise ValueError('LeRobot 任务提示词回读不一致')
            for name in CAMERA_KEYS.values():
                image = sample['observation.images.'+name]
                if image.ndim != 3 or image.shape[0] != 3 or not torch.isfinite(image).all():
                    raise ValueError('LeRobot 图像回读失败')
                original = bundle.image_path(a+index-offset,name)
                pixels = cv2.imread(str(original),cv2.IMREAD_COLOR)
                if pixels is None:
                    raise ValueError('原始对照图像无法解码')
                size = image.shape[-1]
                h,w = pixels.shape[:2]
                scale = min(size/w,size/h)
                resized = cv2.resize(pixels,(max(1,round(w*scale)),max(1,round(h*scale))))
                canvas = np.zeros((size,size,3),np.uint8)
                h,w = resized.shape[:2]
                canvas[(size-h)//2:(size-h)//2+h,(size-w)//2:(size-w)//2+w] = resized
                expected = cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
                actual = np.rint(image.numpy().transpose(1,2,0)*255).astype(np.uint8)
                if video:
                    from .video_storage import check_rgb
                    p,m = check_rgb(actual,expected)
                    psnr.append(p)
                    mae.append(m)
                elif not np.array_equal(actual,expected):
                    raise ValueError('LeRobot 相机图像与剪辑来源不一致：'+name)
        offset += b-a
    result = dict(verified_frames=offset,verified_episodes=len(mapping),numeric_check='all rows',
        image_check=('lossy video RGB comparison' if video else 'exact RGB match')+' at first/middle/last per episode',
        task_check='per-frame prompts (all rows)')
    if video:
        result.update(min_psnr_db=min(psnr),max_mae=max(mae))
    return result


def export_reviewed(plan, destination, repo_id='local/x1_soda_water_edited', size=224, progress=print, storage='video',
                    workers=1):
    setup_editor()
    from .video_storage import ENCODING
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        raise FileExistsError('拒绝覆盖已有数据集：'+str(destination))
    if size < 1:
        raise ValueError('图像尺寸必须为正数')
    if storage not in ('image','video') or (storage == 'video' and size % 2):
        raise ValueError('存储方式必须是 image/video；视频尺寸必须是偶数')
    for project in plan['projects']:
        unchanged(project)
    stage = destination.with_name('.'+destination.name+'.build-'+uuid4().hex)
    try:
        mapping = (_export_dataset(plan,stage,repo_id,size,progress,storage) if workers <= 1 else
                   _export_parallel(plan,stage,repo_id,size,progress,storage,workers))
        verification = verify_dataset(plan,stage,mapping)
        for project in plan['projects']:
            unchanged(project)
        atomic_json(stage/'x1_editor_conversion.json',dict(plan=plan,episodes=mapping,verification=verification,
            repo_id=repo_id,image_transform=f'RGB letterbox {size}x{size}',lerobot_version='v2.1',storage=storage,
            video_encoding=ENCODING if storage == 'video' else None,
            action_layout=plan['dimension_names'],action_units=plan['units'],
            timestamp_policy='LeRobot frame_index/fps; original timestamps preserved in source_timestamp_ns',
            source_policy='latest saved editor ranges; no uncut fallback; one episode per contiguous kept block',
            openpi_repack=dict(images=dict(cam_high='observation.images.front',cam_left_wrist='observation.images.left',
                cam_right_wrist='observation.images.right'),state='observation.state',actions='action'),
            openpi_notes='Use adapt_to_pi=False for X1; prompt_from_task=True; compute new normalization statistics.'))
        stage.rename(destination)
        return destination
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path,nargs='?')
    parser.add_argument('--source-root',type=Path,default=Path(load_config()['output_root']))
    parser.add_argument('--replays',type=Path,default=WORKSPACE/'replays')
    parser.add_argument('--plan-only',type=Path)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--repo-id',default='local/x1_soda_water_edited')
    parser.add_argument('--image-size',type=int,default=224)
    parser.add_argument('--storage',choices=['video','image'],default='video')
    parser.add_argument('--workers',type=int,default=1,help='并行进程数（分片转换后合并）；默认 1 = 原来的单进程')
    parser.add_argument('--stage-index',type=Path,help='auto_segment_index.json：按阶段逐帧写提示词（默认仍用整段提示词）')
    parser.add_argument('--stage-fine',action='store_true',help='如有细分子阶段，提示词附带 “k of n”')
    parser.add_argument('--stage-use-flagged',action='store_true',help='有明确缺陷的切分也使用阶段提示词（默认退回整段提示词）')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text()) if args.plan else build_plan(args.source_root,args.replays,stage_index=args.stage_index,stage_fine=args.stage_fine,
                                      stage_use_flagged=args.stage_use_flagged)
    if args.plan_only:
        args.plan_only.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(args.plan_only,plan)
        print(json.dumps({k:plan[k] for k in ('source_episodes','output_episodes','source_frames','selected_frames')},ensure_ascii=False),flush=True)
    else:
        if args.destination is None:
            parser.error('请提供全新数据集保存目录')
        print(export_reviewed(plan,args.destination,args.repo_id,args.image_size,storage=args.storage,workers=args.workers),flush=True)


if __name__ == '__main__':
    main()
