"""Validated training exports. Never exports episodes marked unusable."""
import argparse
import json
from pathlib import Path

import numpy as np

from .core import atomic_json, validate_episode
from .storage import EpisodeReader, iter_rows, is_mcap

CAMERA_KEYS = {'head':'front', 'left_wrist':'left', 'right_wrist':'right'}


def checked_episode(path):
    path = Path(path)
    meta = json.loads((path/'episode.json').read_text())
    if meta['status'] != 'complete' or not meta.get('usable'):
        raise ValueError('只允许导出已完成且标记可训练的片段：' + str(path))
    result = validate_episode(path, meta)
    if result['errors']:
        raise ValueError('片段验证失败：' + '；'.join(result['errors']))
    return meta


def export_npz(path):
    path = Path(path)
    meta = checked_episode(path)
    rows = list(iter_rows(path))
    image_prefix = ''
    if is_mcap(path):
        image_prefix = 'training_images/'
        # Only explicit NPZ export materializes images; recording/playback stays compressed.
        import tempfile
        with tempfile.TemporaryDirectory(prefix='.npz-images-',dir=path) as temporary:
            with EpisodeReader(path) as reader:
                reader.extract_images(temporary,{name for row in rows for name in row['images'].values()})
            target_images = path/'training_images'
            if target_images.exists():
                import hashlib
                for file in Path(temporary).rglob('*'):
                    if file.is_file():
                        existing = target_images/file.relative_to(temporary)
                        if not existing.is_file() or hashlib.sha256(existing.read_bytes()).digest() != hashlib.sha256(file.read_bytes()).digest():
                            raise ValueError('已有 training_images 与本次导出不一致，请另存后重试')
            else:
                Path(temporary).rename(target_images)
    action_streams = [stream for side in meta['sides']
                      for stream in (['arm_command/'+side]*6+['piper_gripper/'+side])]
    target = path/'training.npz'
    temp = path/'training.npz.tmp'
    with temp.open('wb') as f:
        np.savez_compressed(f, **{
            'observation.state':np.asarray([r['observation.state'] for r in rows],dtype=np.float32),
            'action':np.asarray([r['action'] for r in rows],dtype=np.float32),
            'timestamp':(np.asarray([r['timestamp_ns'] for r in rows],dtype=np.int64)-rows[0]['timestamp_ns'])/1e9,
            'timestamp_ns':np.asarray([r['timestamp_ns'] for r in rows],dtype=np.int64),
            'task':np.asarray(meta['task']),
            'fps':np.asarray(meta['fps']),
            'dimension_names':np.asarray(meta['dimension_names']),
            'action_held':np.asarray([[s in r.get('held_sources',{}) for s in action_streams] for r in rows],dtype=np.bool_),
            'action_source_age_s':np.asarray([[(r['timestamp_ns']-r['sources'][s]['aligned_timestamp_ns'])/1e9
                                             for s in action_streams] for r in rows],dtype=np.float32),
            'leader_waiting':np.asarray([['piper_joints/'+s in r.get('held_sources',{}) for s in meta['sides']]
                                        for r in rows],dtype=np.bool_),
            **{f'observation.images.{name}':np.asarray([image_prefix+r['images'][key] for r in rows])
               for key,name in CAMERA_KEYS.items()}})
    temp.replace(target)
    return target


def export_lerobot(source, destination, repo_id, size=256):
    # Run in the user's pinned OpenPI/LeRobot environment, not the GUI runtime.
    import cv2
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError('拒绝覆盖已有数据集：' + str(destination))
    paths = []
    for file in sorted(source.glob('episode_*/episode.json')):
        meta = json.loads(file.read_text())
        if meta.get('usable') and meta.get('status') == 'complete':
            checked_episode(file.parent)
            paths.append((file.parent, meta))
    if not paths:
        raise ValueError('没有已验证可用的片段')
    first = paths[0][1]
    if any(meta['dimension_names'] != first['dimension_names'] or meta['fps'] != first['fps'] for _,meta in paths):
        raise ValueError('不能混合不同侧别/维度/采样率，请分别导出')
    names, dimension = first['dimension_names'], len(first['dimension_names'])
    features = {key:dict(dtype='float32',shape=(dimension,),names=[names])
                for key in ('observation.state','action')}
    for name in CAMERA_KEYS.values():
        features['observation.images.'+name] = dict(dtype='image',shape=(3,size,size),
                                                    names=['channels','height','width'])
    dataset = LeRobotDataset.create(repo_id=repo_id, root=destination, fps=first['fps'],
        robot_type='quanta_x1', features=features, use_videos=False,
        image_writer_processes=0, image_writer_threads=4)
    for path, meta in paths:
        with EpisodeReader(path) as reader:
            for row in reader.rows():
                frame = {key:np.asarray(row[key],dtype=np.float32) for key in ('observation.state','action')}
                frame['task'] = meta['task']
                for key,name in CAMERA_KEYS.items():
                    pixels = reader.image_bytes(row['images'][key])
                    image = cv2.imdecode(np.frombuffer(pixels,np.uint8),cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError('图像无法解码：' + row['images'][key])
                    # Keep aspect ratio, letterbox in black, then convert BGR→RGB.
                    height,width = image.shape[:2]
                    scale = min(size/width,size/height)
                    scaled = cv2.resize(image,(max(1,round(width*scale)),max(1,round(height*scale))))
                    canvas = np.zeros((size,size,3),np.uint8)
                    h,w = scaled.shape[:2]
                    y,x = (size-h)//2,(size-w)//2
                    canvas[y:y+h,x:x+w] = scaled
                    frame['observation.images.'+name] = cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
                dataset.add_frame(frame)
        dataset.save_episode()
    if hasattr(dataset,'finalize'):
        dataset.finalize()
    atomic_json(destination/'x1_collection_manifest.json',dict(
        source=str(source.resolve()),episodes=[str(p.resolve()) for p,_ in paths],
        action_layout=first['dimension_names'],action_units=first['units'],
        raw_actions='absolute X1 joints; absolute normalized grippers',
        idle_action_policy=first.get('idle_action_policy','require_fresh'),
        held_frames_by_episode={p.name:m.get('held_frames',0) for p,m in paths},
        image_transform=f'RGB letterbox {size}x{size}',
        openpi_repack={'images':{'cam_high':'observation.images.front',
                                'cam_left_wrist':'observation.images.left',
                                'cam_right_wrist':'observation.images.right'},
                       'state':'observation.state','actions':'action'},
        training_notes='Use an X1-specific config. Disable Trossen sign/gripper conversion; compute fresh normalization stats.'))
    return destination


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='format',required=True)
    npz = sub.add_parser('npz')
    npz.add_argument('episode')
    lerobot = sub.add_parser('lerobot')
    lerobot.add_argument('source')
    lerobot.add_argument('destination')
    lerobot.add_argument('--repo-id',default='local/x1_bimanual')
    lerobot.add_argument('--image-size',type=int,default=256)
    args = parser.parse_args()
    result = export_npz(args.episode) if args.format=='npz' else export_lerobot(
        args.source,args.destination,args.repo_id,args.image_size)
    print(result)


if __name__ == '__main__':
    main()
