"""Per-frame stage prompts for bimanual pouring soda water demos, driven by auto-segmentation results.

``build_index`` turns the outputs of ``auto_segment.py`` into one small JSON keyed by source recording
name. The trajectory editor reads it to show episode numbers and suspicious segmentations, and
``export_edited`` reads it to write a prompt per frame. Stage boundaries are stored in *source-frame*
coordinates, so they stay valid when the editor's cuts change.

Prompt = arm-mode prefix + stage sentence, e.g.
``[both arms] lift both and pour the soda water into the cup``.
Recordings whose segmentation failed, or has a real defect, keep their whole-episode prompt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import uuid

import numpy as np

PREFIX = {'both': '[both arms] ', 'one': '[one arm] '}
SODA_WATER_STAGE_SENTENCE = {
    'both': dict(
        grasp_soda_and_cup='grasp the soda water with the left hand and the cup with the right hand',
        pour_soda_water='lift both and pour the soda water into the cup',
        place_soda_and_cup='place the cup on the tray, put the soda water back on the left, and return',
    ),
}
STAGE_SENTENCE = SODA_WATER_STAGE_SENTENCE
TASK_STAGE_SENTENCE = {'soda_water': SODA_WATER_STAGE_SENTENCE}
STAGE_NAMES = tuple(SODA_WATER_STAGE_SENTENCE['both'])
SODA_WATER_STAGE_NAMES = STAGE_NAMES
LABEL_RE = re.compile(r'^(' + '|'.join(STAGE_NAMES) + r')(?: (\d+)/(\d+))?$')
TASK_LABEL_RE = {'soda_water': LABEL_RE}
DEFAULT_INDEX = Path.home() / 'x1_trajectory_editor' / 'auto_segment_index.json'
DEFAULT_DATASET = Path('~/x1_data/lerobot_stage_soda_water')
DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / 'outputs'


def is_hard(reasons):
    return any(not r.startswith('提示：') for r in reasons)


COUNT_ONLY = ('没有检测到夹爪松开', '没有检测到右夹爪松开', '没有检测到左夹爪松开', '放回阶段可能不完整')


def verdict(arm, entry):
    """'ok' | 'hint' (only soft hints) | 'count' (tail release warning only: stage boundaries still sound)
    | 'check' (segmentation failed or other defect) | 'exclude' (invalid arm mode)."""
    flags = entry.get('flags', [])
    if any('单臂示教里右臂在动' in f for f in flags):
        return 'exclude'
    if 'error' in entry:
        return 'check'
    hard_flags = [f for f in flags if not f.startswith('提示：')]
    if hard_flags:
        return 'count' if all(any(m in f for m in COUNT_ONLY) for f in hard_flags) else 'check'
    return 'hint' if flags else 'ok'


def stage_prompt(arm, name, fine=None, task='soda_water'):
    text = PREFIX[arm] + TASK_STAGE_SENTENCE[task][arm][name]
    return f'{text}, {fine}' if fine else text


def build_index(dual_json=None, one_json=None, conversion_json=None, task='soda_water'):
    """{source_name: dict(number, arm, task, verdict, flags, stages=[{name,start,end,...}] in source frames)}."""
    if task == 'soda_water' and one_json:
        raise ValueError('倒苏打水任务仅支持双臂，不支持单臂切分结果')
    if not dual_json and not one_json:
        raise ValueError('至少提供一份自动切分结果文件')
    numbers = None
    if conversion_json:
        conversion = json.loads(Path(conversion_json).read_text())
        numbers = {e['episode_index']: e for e in conversion['episodes']}
    index = {}
    for arm, path in (('both', dual_json), ('one', one_json)):
        if not path:
            continue
        payload = json.loads(Path(path).read_text())
        file_task = payload.get('task', 'soda_water')
        if file_task != task:
            raise ValueError(f'自动切分结果任务类型不匹配：{path} 为 {file_task}，期望 {task}')
        for key, entry in payload['episodes'].items():
            number = int(key) if str(key).isdigit() else None
            source = Path(entry['source']).name
            first = entry.get('source_first_frame', 0)
            row = dict(number=number, arm=arm, task=task, verdict=verdict(arm, entry),
                       flags=entry.get('flags', []), frames=entry['frames'], counts=entry.get('counts'), stages=[])
            if source in index:
                raise ValueError('同一原始录制出现在单臂和双臂两份结果里：' + source)
            if numbers is not None:
                if number not in numbers or source != Path(numbers[number]['source']).name:
                    raise ValueError(f'序号 {number} 与转换记录的来源不一致')
            fine = entry.get('fine', {})
            for stage in entry.get('stages', []):
                item = dict(name=stage['name'], start=first + stage['start'], end=first + stage['end'])
                if stage['name'] in fine:
                    item['fine'] = [dict(start=first + f['start'], end=first + f['end']) for f in fine[stage['name']]]
                row['stages'].append(item)
            index[source] = row
    note = ('序号 = 编辑版数据集的 episode_index。' if numbers is not None
            else '由原始录制自动切分生成（source_first_frame = 0）。')
    return dict(schema='x1_auto_segment_index_v1', task=task,
                dataset=str(conversion_json) if conversion_json else None,
                note=note, episodes=index)


def load_index(path=DEFAULT_INDEX):
    path = Path(path)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    if data.get('schema') != 'x1_auto_segment_index_v1':
        raise ValueError('自动切分索引格式不对：' + str(path))
    top_task = data.get('task', 'soda_water')
    episodes = data['episodes']
    for row in episodes.values():
        row.setdefault('task', top_task)
    return episodes


def project_stage_plan(entry, use_flagged=False, fine=False):
    """The stage list a project should use for export, or None to keep the whole-episode prompt."""
    if not entry or not entry['stages']:
        return None
    if entry['verdict'] in ('check', 'exclude') and not use_flagged:
        return None
    return dict(arm=entry['arm'], task=entry.get('task', 'soda_water'), verdict=entry['verdict'], fine=bool(fine),
                stages=[s if fine else {k: v for k, v in s.items() if k != 'fine'} for s in entry['stages']])


def frame_prompt(plan, frame, fallback):
    """Prompt for one source frame. Auto plans: outside the stages the nearest stage applies.
    Editor (strict) plans: frames outside every labelled stage keep the whole-episode prompt."""
    if not plan:
        return fallback
    stages = plan['stages']
    chosen = None
    for stage in stages:
        if stage['start'] <= frame < stage['end']:
            chosen = stage
            break
    if chosen is None:
        if plan.get('strict'):
            return fallback
        chosen = stages[0] if frame < stages[0]['start'] else stages[-1]
    detail = chosen.get('detail')
    if detail is None and plan['fine'] and chosen.get('fine'):
        for k, part in enumerate(chosen['fine'], 1):
            if part['start'] <= frame < part['end']:
                detail = f'{k} of {len(chosen["fine"])}'
                break
    return stage_prompt(plan['arm'], chosen['name'], detail, task=plan.get('task', 'soda_water'))


def parse_label(text, task='soda_water'):
    """'pour_soda_water' -> ('pour_soda_water', None); anything unknown -> None."""
    regex = TASK_LABEL_RE.get(task)
    if regex is None:
        return None
    match = regex.match((text or '').strip())
    if not match:
        return None
    name, k, n = match.groups()
    return name, (f'{k} of {n}' if k else None)


def plan_from_segments(segments, times_ns, arm, task='soda_water'):
    """Stage plan from the editor's labelled segments (source frames), or None when none is labelled."""
    valid_names = TASK_STAGE_SENTENCE.get(task, {}).get(arm)
    if not valid_names:
        return None
    stages = []
    for segment in sorted(segments, key=lambda row: row['start_ns']):
        label = parse_label(segment.get('stage', ''), task=task)
        if label is None or label[0] not in valid_names:
            continue
        start = int(np.searchsorted(times_ns, segment['start_ns']))
        end = int(np.searchsorted(times_ns, segment['end_ns']))
        if end > start:
            stages.append(dict(name=label[0], start=start, end=end, detail=label[1]))
    if not stages:
        return None
    return dict(arm=arm, task=task, verdict='manual', fine=True, strict=True, stages=stages)


def arm_from_prompt(prompt):
    return 'one' if 'one arm' in prompt.lower() else 'both'


def stage_intervals(entry, fine=False):
    """[(start_frame, end_frame, label)] from an index entry; k/n sub-labels when ``fine`` and available."""
    result = []
    for stage in entry['stages']:
        if stage['end'] <= stage['start']:
            continue
        parts = stage.get('fine') if fine else None
        if parts:
            result += [(p['start'], p['end'], f'{stage["name"]} {k}/{len(parts)}') for k, p in enumerate(parts, 1)]
            first = len(result) - len(parts)
            result[first] = (stage['start'], result[first][1], result[first][2])
            result[-1] = (result[-1][0], stage['end'], result[-1][2])
        else:
            result.append((stage['start'], stage['end'], stage['name']))
    return result


def autofill_segments(segments, entry, times_ns, fine=False):
    """Split each existing segment at the auto stage boundaries and label the pieces.

    Quality and note are kept. Pieces always start/end on frame timestamps, so each holds >= 1 frame.
    """
    intervals = stage_intervals(entry, fine)
    if not intervals:
        raise ValueError('这段录制没有可用的自动切分阶段')
    times_ns = np.asarray(times_ns)
    count = len(times_ns)

    def stamp(frame):
        return int(times_ns[min(max(frame, 0), count - 1)])

    marks = sorted({stamp(a) for a, _, _ in intervals} | {stamp(b) for _, b, _ in intervals if b < count})

    def label_at(time_ns):
        frame = int(np.searchsorted(times_ns, time_ns, side='right')) - 1
        for a, b, label in intervals:
            if a <= frame < b:
                return label
        return intervals[0][2] if frame < intervals[0][0] else intervals[-1][2]

    result = []
    for segment in sorted(segments, key=lambda row: row['start_ns']):
        cuts = [segment['start_ns']] + [m for m in marks if segment['start_ns'] < m < segment['end_ns']] + [segment['end_ns']]
        pieces = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            if np.any((times_ns >= a) & (times_ns < b)):
                pieces.append([a, b])
            elif pieces:
                pieces[-1][1] = b
        for k, (a, b) in enumerate(pieces):
            row = dict(segment, start_ns=int(a), end_ns=int(b), stage=label_at(a))
            row['id'] = segment['id'] if k == 0 else uuid.uuid4().hex
            result.append(row)
    return result


def prompt_runs(plan, first, stop, fallback):
    """Run-length list [[rel_start, rel_stop, prompt], ...] over source frames [first, stop)."""
    runs = []
    for frame in range(first, stop):
        prompt = frame_prompt(plan, frame, fallback)
        if runs and runs[-1][2] == prompt:
            runs[-1][1] += 1
        else:
            runs.append([frame - first, frame - first + 1, prompt])
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(description='生成剪辑台与导出使用的倒苏打水自动切分索引')
    parser.add_argument('--task', choices=('soda_water',), default='soda_water')
    parser.add_argument('--dual', type=Path, default=None)
    parser.add_argument('--one', type=Path, default=None)
    parser.add_argument('--conversion', type=Path, default=None)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args(argv)
    dual = args.dual if args.dual is not None else DEFAULT_RESULTS / 'auto_segment' / 'segments.json'
    out = args.out or DEFAULT_INDEX
    index = build_index(dual, args.one, args.conversion, task=args.task)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(index, ensure_ascii=False, indent=1))
    counts = {}
    for row in index['episodes'].values():
        counts[row['verdict']] = counts.get(row['verdict'], 0) + 1
    print(out, len(index['episodes']), counts)


if __name__ == '__main__':
    main()
