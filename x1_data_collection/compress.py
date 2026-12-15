"""Offline conversion of completed image/JSON episodes to verified MCAP/Zstd.

The input is never modified or deleted. Run after collection to keep compression
and full read-back verification out of the live acquisition process.
"""
import argparse
from copy import deepcopy
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import shutil
import time
from uuid import uuid4

from .core import atomic_json, validate_episode
from .storage import EpisodeReader, MCAPWriter, MCAP_FILE, INDEX_FILE, is_mcap, safe_path, verify_mcap

SOURCE_FILES = ('episode.json','validation.json','frames.jsonl','events.jsonl')


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def compress_episode(source,destination):
    """Create one independent compressed episode, preserving review decisions."""
    source=Path(source).expanduser().resolve()
    destination=Path(destination).expanduser().resolve()
    if destination.exists() or destination==source or source in destination.parents or destination in source.parents:
        raise ValueError('请选择原片段目录之外、尚不存在的压缩输出目录')
    meta=json.loads((source/'episode.json').read_text())
    if meta.get('schema')!='x1_bimanual_v1':
        raise ValueError('源目录不是 X1 采集片段')
    if meta.get('status')!='complete':
        raise ValueError('片段仍在录制或保存，请结束后再压缩')
    if is_mcap(source):
        raise ValueError('源片段已经是 MCAP，无需再次压缩')
    hashes={name:file_sha256(safe_path(source,name)) for name in SOURCE_FILES}
    image_files={str(p.relative_to(source)) for p in (source/'images').rglob('*') if p.is_file()}
    source_bytes=sum(safe_path(source,name).stat().st_size for name in (*SOURCE_FILES,*image_files))
    source_validation=validate_episode(source,meta)
    destination.parent.mkdir(parents=True,exist_ok=True)
    stage=destination.with_name('.'+destination.name+'.compress-'+uuid4().hex)
    stage.mkdir()
    started=time.monotonic()
    try:
        writer=MCAPWriter(stage)
        try:
            with EpisodeReader(source) as original:
                for event in original.rows('event'):
                    payload=original.image_bytes(event['path']) if event['stream'].startswith('camera/') else b''
                    writer.append('event',event,payload)
                for frame in original.rows():
                    writer.append('frame',frame)
        finally:
            writer.finish()
        storage=verify_mcap(stage)
        counts={}
        with EpisodeReader(source) as original, EpisodeReader(stage) as archived:
            for kind in ('frame','event'):
                count=0
                for before,after in zip_longest(original.rows(kind),archived.rows(kind)):
                    if before!=after:
                        raise ValueError('压缩回读后的帧/事件与原始数据不一致')
                    count+=1
                counts[kind]=count
            if image_files!=set(archived.index['images']):
                raise ValueError('原始图像目录与源事件不一致，压缩中止以免遗漏图像')
            for name,spec in archived.index['images'].items():
                if file_sha256(safe_path(source,name))!=spec['sha256']:
                    raise ValueError('压缩回读图像与原始图像不一致：'+name)
        derived=deepcopy(meta)
        derived['recording_storage']=dict(storage_id='mcap',compression='zstd',chunk_size=4194304,
            file=MCAP_FILE,index=INDEX_FILE,profile='x1_bimanual',lossless_payloads=True,
            chunk_crcs=True,message_indexes=True)
        derived['config']['storage_format']='mcap_zstd'
        derived['compression_provenance']=dict(source=str(source),source_files_sha256=hashes,
            original_recording_storage=meta.get('recording_storage',{'storage_id':'files'}),
            method='offline_mcap_zstd',originals_retained=True)
        # Compression must not change quality findings or operator review.
        validation=validate_episode(stage,derived)
        if validation['errors']!=source_validation['errors']:
            raise ValueError('压缩前后数据验证结果发生变化')
        stored_validation=json.loads((source/'validation.json').read_text())
        stored_validation['storage']=storage
        if any(file_sha256(safe_path(source,name))!=digest for name,digest in hashes.items()):
            raise ValueError('压缩期间原片段发生变化，请结束录制或评审后重试')
        atomic_json(stage/'episode.json',derived)
        atomic_json(stage/'validation.json',stored_validation)
        stored_bytes=sum(p.stat().st_size for p in stage.iterdir() if p.is_file())
        report=dict(schema='x1_offline_compression_v1',source=str(source),destination=str(destination),
            source_bytes=source_bytes,compressed_bytes=stored_bytes,
            saved_percent=round(100*(1-stored_bytes/source_bytes),2),
            frames=counts['frame'],events=counts['event'],images=len(image_files),
            exact_records_verified=True,exact_image_bytes_verified=True,originals_retained=True,
            usable=meta.get('usable',False),validation_errors=validation['errors'],
            elapsed_s=round(time.monotonic()-started,2),storage=storage)
        atomic_json(stage/'compression.json',report)
        if destination.exists():
            raise FileExistsError('压缩输出目录已存在，拒绝覆盖')
        stage.rename(destination)
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def compress_path(source,destination):
    """Accept one episode or a collection root; never convert active episodes."""
    source=Path(source).expanduser().resolve()
    destination=Path(destination).expanduser().resolve()
    if (source/'episode.json').is_file():
        return dict(episodes=[compress_episode(source,destination)],skipped=[])
    paths=sorted(source.glob('episode_*/episode.json'))
    if not paths:
        raise ValueError('未找到 X1 采集片段')
    if destination.exists() or destination==source or source in destination.parents or destination in source.parents:
        raise ValueError('请选择采集目录之外、尚不存在的批量压缩目录')
    reports=[];skipped=[]
    for file in paths:
        meta=json.loads(file.read_text())
        if meta.get('status')!='complete' or is_mcap(file.parent):
            skipped.append(str(file.parent))
            continue
        print('正在离线压缩：'+file.parent.name,flush=True)
        reports.append(compress_episode(file.parent,destination/file.parent.name))
    return dict(episodes=reports,skipped=skipped)


def main():
    parser=argparse.ArgumentParser(description='将已结束的 X1 图像＋JSON 片段离线压缩为 MCAP＋Zstd；保留原文件并回读校验')
    parser.add_argument('source',help='一个 episode 目录，或包含 episode_* 的采集根目录')
    parser.add_argument('destination',help='全新的输出目录；不能在源目录内')
    args=parser.parse_args()
    try:
        report=compress_path(args.source,args.destination)
    except (ValueError,OSError,KeyError,RuntimeError) as exc:
        parser.exit(1,'压缩失败：'+str(exc)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
