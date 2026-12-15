"""Write the automatic stage segmentation into each editor project's annotations.json.

Dry run by default. With ``--apply`` it does what a manual save in the editor does: backs the previous
annotations up to ``annotation_history/``, bumps ``revision`` and writes the stage-labelled segments, keeping
``reviewed`` as it was. Projects that already carry stage labels, that are unreviewed, or whose automatic
segmentation is unusable (failed / suspicious-arm) are skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import atomic_json
from .stage_prompts import (DEFAULT_INDEX, arm_from_prompt, autofill_segments, frame_prompt, load_index, parse_label,
                            plan_from_segments, project_stage_plan)
from .trajectory_editor import WORKSPACE, setup_editor


def run(replays, index_path, fine=False, apply=False, log=print):
    setup_editor()
    from pi05_piper.feedback.bundle import AnnotationStore, ReplayBundle, validate_segments
    index = load_index(index_path)
    summary = dict(written=[], skipped=[])
    for manifest_path in sorted(Path(replays).glob('*/bundle.json')):
        root = manifest_path.parent
        manifest = json.loads(manifest_path.read_text())
        name = Path(manifest['source_root']).name
        entry = index.get(name)
        number = entry['number'] if entry else None
        bundle = ReplayBundle(root)
        store = AnnotationStore(bundle)
        with store._lock():
            current = store.load()
            reason = None
            project_task = 'soda_water'
            entry_task = entry.get('task', 'soda_water') if entry else None
            if entry is None:
                reason = '不在自动切分索引里'
            elif project_task != entry_task:
                reason = '任务类型与自动切分索引不匹配'
            elif current.get('reviewed') is not True:
                reason = '未审阅'
            elif any(parse_label(s.get('stage', ''), task=project_task) for s in current['segments']):
                reason = '已有阶段标签'
            elif project_stage_plan(entry) is None:
                reason = '自动切分不可用（' + entry['verdict'] + '）'
            if reason:
                summary['skipped'].append((number, name, reason))
                continue
            segments = autofill_segments(current['segments'], entry, bundle.times, fine)
            validate_segments(bundle, segments)
            # the written labels must give exactly the prompts the automatic export gives
            prompt = current.get('task_prompt', manifest['prompt'])
            auto_plan = project_stage_plan(entry, fine=fine)
            written_plan = plan_from_segments(segments, bundle.times, entry['arm'] or arm_from_prompt(prompt), task=project_task)
            if any(frame_prompt(auto_plan, f, prompt) != frame_prompt(written_plan, f, prompt) for f in range(len(bundle.times))):
                raise ValueError(f'写入后的阶段提示词与自动切分不一致：#{number} {name}')
            if apply:
                history = root/'annotation_history'
                history.mkdir(exist_ok=True)
                backup = history/f"revision_{current['revision']:06d}.json"
                if backup.exists():
                    raise FileExistsError(str(backup))
                backup.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding='utf-8')
                data = {**current, 'revision': current['revision']+1,
                        'segments': sorted(segments, key=lambda row: row['start_ns'])}
                atomic_json(store.path, data)
            summary['written'].append((number, name, len(segments)))
    log(('已写入' if apply else '试运行（不写入）') + f'：{len(summary["written"])} 个；跳过 {len(summary["skipped"])} 个')
    for number, name, reason in summary['skipped']:
        log(f'  跳过 #{number} {name}：{reason}')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--replays', type=Path, default=WORKSPACE/'replays')
    parser.add_argument('--index', type=Path, default=DEFAULT_INDEX)
    parser.add_argument('--fine', action='store_true')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    run(args.replays, args.index, args.fine, args.apply)


if __name__ == '__main__':
    main()
