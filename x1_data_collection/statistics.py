"""Collection counts including saved editor task and quality assessments."""
import hashlib
import json
from pathlib import Path

from .tasks import SODA_WATER_TASKS, normalized_task


def _editor_quality(annotations):
    """Use the lowest quality among retained, labelled intervals."""
    segments = annotations.get('segments',[])
    if not segments:
        return None
    edit = annotations.get('edit',{})
    deleted = sorted(edit.get('deleted',[]))
    qualities = set()
    for segment in segments:
        start,end = segment['start_ns'],segment['end_ns']
        start = max(start,edit.get('origin_ns',start))
        end = min(end,edit.get('observed_end_ns',end))
        cursor = start
        for a,b in deleted:
            if b <= cursor:
                continue
            if a > cursor:
                break
            cursor = max(cursor,b)
        if cursor < end:
            qualities.add(segment['quality'])
    if not qualities or qualities & {'failure','bad','uncertain'}:
        return 'unusable'
    if qualities & {'suboptimal','good'}:
        return 'suboptimal'
    if qualities <= {'success','excellent'}:
        return 'success'
    return None


def collection_statistics(data_root, replay_root=None):
    root = Path(data_root).expanduser().resolve()
    replay_root = (Path(replay_root) if replay_root is not None else
                   Path.home()/'x1_trajectory_editor'/'replays')
    overrides = {}
    for manifest_path in replay_root.glob('*/bundle.json'):
        try:
            raw = manifest_path.read_bytes()
            manifest = json.loads(raw)
            if manifest.get('signal_contract',{}).get('kind') != 'x1_joint_rad_gripper_ratio_v1':
                continue
            source = Path(manifest['source_root']).expanduser().resolve()
            if source.parent != root and source != root:
                continue
            path = manifest_path.parent/'annotations.json'
            annotations = json.loads(path.read_text())
            if annotations.get('bundle_sha256') != hashlib.sha256(raw).hexdigest():
                continue
            task = annotations.get('task_prompt')
            if not isinstance(task,str) or not task.strip():
                task = None
            quality = _editor_quality(annotations)
            if task is not None or quality is not None:
                modified = path.stat().st_mtime_ns
                if source not in overrides or modified > overrides[source][0]:
                    overrides[source] = (modified,task,quality)
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            continue
    counts = dict(total=0,success=0,suboptimal=0,unusable=0,both=0,single=0,unknown=0)
    kinds = {normalized_task(prompt): 'both' if arms == 'both' else 'single'
             for arms, prompt in SODA_WATER_TASKS.items()}
    files = [root/'episode.json'] if (root/'episode.json').is_file() else root.glob('episode_*/episode.json')
    for path in files:
        try:
            meta = json.loads(path.read_text())
            if meta.get('schema') != 'x1_bimanual_v1' or meta.get('status') != 'complete':
                continue
            counts['total'] += 1
            _,task,quality = overrides.get(path.parent.resolve(),(0,None,None))
            if meta.get('usable') is not True:
                counts['unusable'] += 1
            elif quality is not None:
                counts[quality] += 1
            elif meta.get('outcome') in ('partial','suboptimal'):
                counts['suboptimal'] += 1
            else:
                counts['success'] += 1
            task = task if task is not None else meta.get('task','')
            norm = normalized_task(task)
            kind = kinds.get(norm)
            if kind is None:
                if 'both arms' in norm:
                    kind = 'both'
                elif 'one arm' in norm:
                    kind = 'single'
                else:
                    kind = 'unknown'
            counts[kind] += 1
        except (OSError,ValueError,TypeError,AttributeError):
            continue
    return counts
