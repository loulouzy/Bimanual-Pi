"""H.264 storage for the pinned LeRobot v2.1 format; no resampling of frames."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np

from .core import atomic_json

VIDEO_PATH = 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'
ENCODING = dict(codec='h264', encoder='libx264', crf=18, pixel_format='yuv420p',
                keyframe_interval=10, preset='fast', frame_policy='one input frame per video frame; no interpolation')


def encode_rgb(frames, path, fps):
    """Encode RGB arrays with explicit frame timestamps and short random-seek GOPs."""
    import av
    from fractions import Fraction
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=fps, options={
            'crf':'18', 'preset':'fast', 'g':'10', 'keyint_min':'10', 'sc_threshold':'0', 'bf':'0'})
        stream.pix_fmt = 'yuv420p'
        stream.codec_context.thread_count = 2
        for pixels in frames:
            h,w = pixels.shape[:2]
            if count == 0:
                if h % 2 or w % 2:
                    raise ValueError('H.264 yuv420p 图像宽高必须为偶数')
                stream.width,stream.height = w,h
            elif (w,h) != (stream.width,stream.height):
                raise ValueError('视频内图像尺寸发生变化')
            frame = av.VideoFrame.from_ndarray(pixels, format='rgb24')
            frame.pts,frame.time_base = count,Fraction(1,fps)
            for packet in stream.encode(frame):
                output.mux(packet)
            count += 1
        for packet in stream.encode():
            output.mux(packet)
    if not count:
        raise ValueError('不能编码空视频')
    return count


def encode_episode_videos(dataset, episode_index):
    """Override the pinned writer's AV1 default with consistent H.264 settings."""
    from PIL import Image
    paths = {}
    for key in dataset.meta.video_keys:
        path = dataset.root / dataset.meta.get_video_file_path(episode_index,key)
        image_dir = dataset._get_image_file_path(episode_index,key,0).parent
        def frames():
            for image in sorted(image_dir.glob('frame_*.png')):
                with Image.open(image) as pixels:
                    yield np.asarray(pixels.convert('RGB'))
        count = encode_rgb(frames(),path,dataset.fps)
        if count != len(dataset.episode_buffer['frame_index']):
            raise ValueError('视频编码帧数与片段数值行数不一致')
        paths[key] = str(path)
    return paths


def check_rgb(actual, expected):
    """Lossy video is expected; reject gross corruption/channel or source mixups."""
    if actual.shape != expected.shape:
        raise ValueError('视频图像尺寸不匹配')
    delta = actual.astype(np.float32)-expected.astype(np.float32)
    mse = float(np.mean(delta**2))
    psnr = float(10*np.log10(255**2/max(mse,1e-12)))
    mae = float(np.mean(np.abs(delta)))
    if psnr < 28 or mae > 5:
        raise ValueError(f'视频图像对照不通过：PSNR={psnr:.2f} dB, MAE={mae:.2f}')
    return psnr,mae


def _convert_camera(source, destination, relative, key, fps, count):
    import av
    import cv2
    import pyarrow.parquet as pq
    from lerobot.common.datasets.compute_stats import sample_indices, get_feature_stats
    column = pq.read_table(source/relative, columns=[key])[key].to_pylist()
    def rgb(index):
        image = cv2.imdecode(np.frombuffer(column[index]['bytes'],np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('嵌入图像无法解码')
        return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    if encode_rgb((rgb(i) for i in range(count)),destination,fps) != count:
        raise ValueError('视频编码帧数不一致')
    samples = set(sample_indices(count))
    decoded_samples,psnr,mae = [],[],[]
    decoded = 0
    with av.open(str(destination)) as container:
        for index,frame in enumerate(container.decode(video=0)):
            if index >= count or abs(float(frame.time)-index/fps) > 1e-6:
                raise ValueError('视频解码帧数/时间戳不一致')
            if index in samples:
                pixels = frame.to_ndarray(format='rgb24')
                p,m = check_rgb(pixels,rgb(index))
                psnr.append(p)
                mae.append(m)
                decoded_samples.append(pixels.transpose(2,0,1))
            decoded += 1
    if decoded != count:
        raise ValueError('视频完整解码后缺帧')
    stats = get_feature_stats(np.stack(decoded_samples),axis=(0,2,3),keepdims=True)
    stats = {k:(v if k == 'count' else np.squeeze(v/255.,axis=0)).tolist() for k,v in stats.items()}
    return dict(frames=decoded,min_psnr_db=min(psnr),max_mae=max(mae),stats=stats)


def convert_image_dataset(source, destination, progress=print):
    """Migrate an already cut image dataset without visiting/changing raw episodes."""
    import pyarrow.parquet as pq
    from lerobot.common.datasets.video_utils import get_video_info
    from .export_edited import verify_dataset
    from .trajectory_editor import setup_editor
    setup_editor()
    source,destination = Path(source).resolve(),Path(destination).resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError('请提供源目录以外的全新目标目录')
    info = json.loads((source/'meta/info.json').read_text())
    if info['codebase_version'] != 'v2.1' or info['total_videos']:
        raise ValueError('只支持 LeRobot v2.1 image 数据集')
    keys = [k for k,v in info['features'].items() if v['dtype'] == 'image']
    if not keys:
        raise ValueError('没有可转换的相机')
    report = json.loads((source/'x1_editor_conversion.json').read_text())
    before_report = (source/'x1_editor_conversion.json').read_bytes()
    stage = destination.with_name('.'+destination.name+'.build-'+uuid4().hex)
    try:
        shutil.copytree(source/'meta',stage/'meta')
        for path in source.glob('*.json'):
            shutil.copy2(path,stage/path.name)
        stats_rows = [json.loads(line) for line in (stage/'meta/episodes_stats.jsonl').read_text().splitlines()]
        checks = []
        with ThreadPoolExecutor(max_workers=len(keys)) as pool:
            for entry in report['episodes']:
                index,count = entry['episode_index'],entry['frames']
                fmt = dict(episode_index=index,episode_chunk=index//info['chunks_size'])
                relative = info['data_path'].format(**fmt)
                # Preserve Arrow numeric values and every non-camera column exactly.
                table = pq.read_table(source/relative)
                numeric = table.drop(keys)
                metadata = dict(numeric.schema.metadata or {})
                hf = json.loads(metadata[b'huggingface'])
                for key in keys:
                    hf['info']['features'].pop(key)
                metadata[b'huggingface'] = json.dumps(hf).encode()
                numeric = numeric.replace_schema_metadata(metadata)
                target = stage/relative
                target.parent.mkdir(parents=True,exist_ok=True)
                pq.write_table(numeric,target,compression='zstd')
                if not numeric.equals(pq.read_table(target)):
                    raise ValueError('数值 Parquet 往返不一致')
                del table
                futures = [(key,pool.submit(_convert_camera,source,stage/VIDEO_PATH.format(**fmt,video_key=key),
                                            relative,key,info['fps'],count)) for key in keys]
                for key,future in futures:
                    result = future.result()
                    stats_rows[index]['stats'][key] = result.pop('stats')
                    checks.append(dict(episode_index=index,camera=key,**result))
                progress(f'视频转换及完整解码 {index+1}/{info["total_episodes"]}：{count} 帧 × {len(keys)} 相机',flush=True)
        info['video_path'],info['total_videos'] = VIDEO_PATH,len(keys)*info['total_episodes']
        for key in keys:
            info['features'][key]['dtype'] = 'video'
            info['features'][key]['info'] = get_video_info(stage/VIDEO_PATH.format(
                episode_index=0,episode_chunk=0,video_key=key))
        atomic_json(stage/'meta/info.json',info)
        (stage/'meta/episodes_stats.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in stats_rows))
        verification = verify_dataset(report['plan'],stage,report['episodes'])
        verification.update(video_check='all frames decoded; every video PTS checked; sampled RGB quality checked',
            verified_videos=len(checks),min_psnr_db=min(c['min_psnr_db'] for c in checks),
            max_mae=max(c['max_mae'] for c in checks))
        report.update(verification=verification,storage='video',video_encoding=ENCODING,
            previous_image_verification=report['verification'],video_checks=checks)
        atomic_json(stage/'x1_editor_conversion.json',report)
        atomic_json(stage/'verification.json',verification)
        if (source/'x1_editor_conversion.json').read_bytes() != before_report:
            raise ValueError('转换期间源数据集发生改变')
        stage.rename(destination)
        return destination
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args = parser.parse_args()
    print(convert_image_dataset(args.source,args.destination),flush=True)


if __name__ == '__main__':
    main()
