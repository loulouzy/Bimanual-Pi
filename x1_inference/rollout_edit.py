"""Non-destructive clip and stage metadata for X1 rollout archives."""

import fcntl
import json
from pathlib import Path

from x1_data_collection.core import atomic_json
from .rollout import contained, iter_events, read_rollout, verify_archive

SCHEMA = 'x1_rollout_edit_v1'
STAGE_EVENTS = {'stage_transition', 'stage_override'}


def automatic_stages(meta, events, start_ns, end_ns):
    """Return stage starts in source time, including the stage at the clip start."""
    transitions = sorted(
        (event for event in events if event['kind'] in STAGE_EVENTS and event.get('to_stage')),
        key=lambda event: event['time_ns'],
    )
    if transitions:
        initial = transitions[0].get('from_stage') or meta.get('initial_stage') or '未识别'
        changes = [(event['time_ns'], event['to_stage']) for event in transitions]
        method = 'stage_events'
    else:
        observations = sorted(
            (event for event in events if event['kind'] == 'policy_observation' and event.get('prompt')),
            key=lambda event: event['time_ns'],
        )
        initial = meta.get('initial_stage') or next(
            (event['stage'] for event in events if event['kind'] == 'stage_complete' and event.get('stage')), None)
        if initial:
            changes = []
        elif len({event['prompt'] for event in observations}) > 1:
            initial = observations[0]['prompt']
            changes = [(event['time_ns'], event['prompt']) for event in observations]
        else:
            changes = []
        method = 'prompt_changes' if changes else 'initial_stage' if initial else 'unknown'

    starts = {start_ns: initial or '未识别'}
    for stamp, stage in dict(changes).items():
        if stamp >= end_ns:
            break
        if stamp <= start_ns:
            starts[start_ns] = stage
        elif stage != next(reversed(starts.values())):
            starts[stamp] = stage
    return method, [dict(start_ns=stamp, stage=stage) for stamp, stage in starts.items()]


def edit_path(source):
    source = Path(source).resolve()
    return contained(source.parent, f'edited/{source.name}.json')


def load_edit(source):
    path = edit_path(source)
    if not path.exists():
        return None
    edit = json.loads(path.read_text())
    meta = read_rollout(source)
    if (edit.get('schema') != SCHEMA or edit.get('source_rollout_id') != meta['rollout_id']
            or edit.get('source_index_sha256') != meta.get('index_sha256')):
        raise ValueError('剪辑与原始 Rollout 索引不匹配')
    return edit


def save_edit(source, start_ns, end_ns, stages, method):
    meta = read_rollout(source)
    if meta['recording_active'] or meta['status'] != 'complete' or not meta['data_complete']:
        raise ValueError('仅支持编辑保存完整的 Rollout')
    if not meta['started_ns'] <= start_ns < end_ns <= meta['ended_ns'] + 1:
        raise ValueError('剪辑范围必须位于原始 Rollout 内')
    boundaries = [row['start_ns'] for row in stages] + [end_ns]
    if (boundaries[0] != start_ns or any(not row['stage'].strip() for row in stages)
            or any(left >= right for left, right in zip(boundaries, boundaries[1:]))):
        raise ValueError('阶段必须连续覆盖剪辑范围，起点递增且名称不能为空')
    path = edit_path(source)
    path.parent.mkdir(exist_ok=True)
    # Serialize writes because atomic_json uses a fixed temporary name.
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        atomic_json(path, dict(
            schema=SCHEMA, source_rollout_id=meta['rollout_id'],
            source_index_sha256=meta['index_sha256'], start_ns=start_ns,
            end_ns=end_ns, stage_method=method, stages=stages,
        ))
    return path


def iter_clip(source, stream):
    """Yield original records in the saved half-open range, retaining source references."""
    edit = load_edit(source)
    if edit is None:
        raise ValueError('该 Rollout 尚未保存剪辑')
    checked = verify_archive(source, payloads=False)
    if not checked['valid']:
        raise ValueError('；'.join(checked['errors']))
    start, end = edit['start_ns'], edit['end_ns']
    if stream == 'events':
        for record in iter_events(source):
            if start <= record['time_ns'] < end:
                yield record
    elif stream == 'samples':
        with contained(source, 'samples.jsonl').open() as rows:
            for line in rows:
                record = json.loads(line)
                sample = record['sample']
                stamp = sample.get('aligned_timestamp_ns')
                if stamp is not None and start <= stamp < end:
                    yield record
    else:
        raise ValueError('stream must be events or samples')
