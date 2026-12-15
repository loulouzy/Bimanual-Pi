"""Replay soda-water demonstrations through the online StageTracker and compare with per-frame stage labels.

Reads either an exported LeRobot v2.1 dataset with per-frame stage prompts or a raw X1 recording directory,
feeds ``observation.state`` frame by frame (causal, exactly as on the robot), and reports per-episode
agreement, transition delays, and completion status.

    python -m x1_inference.stage_tracker_eval /path/to/dataset_or_raw_demos --out outputs/stage_tracker_eval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

from .stage_tracker import STAGES, StageTracker

LABEL = re.compile(r'^\[(both arms)\] (.+?)$')


def sentence_to_stage():
    from x1_data_collection.stage_prompts import STAGE_SENTENCE
    return {('both', sentence): name
            for name, sentence in STAGE_SENTENCE['both'].items()}


def parse(prompt, lookup):
    match = LABEL.match(prompt)
    if not match:
        return None
    key = ('both', match.group(2))
    if key not in lookup:
        return None
    return 'both', lookup[key], None


def evaluate_episode(states, labels, fps=30):
    arm = labels[0][0]
    tracker = StageTracker(arm=arm, fps=fps)
    predicted = []
    for state in states:
        tracker.update(state)
        predicted.append((tracker.stage, None))
    truth = [(stage, k) for _, stage, k in labels]
    stage_ok = np.array([p[0] == t[0] for p, t in zip(predicted, truth)])
    # transition delay per true boundary (positive = tracker late)
    delays = {}
    true_first = {}
    for i, (stage, _) in enumerate(truth):
        true_first.setdefault(stage, i)
    pred_first = {}
    for i, (stage, _) in enumerate(predicted):
        pred_first.setdefault(stage, i)
    for stage in STAGES[1:]:
        if stage in true_first and stage in pred_first:
            delays[stage] = (pred_first[stage] - true_first[stage]) / fps
        elif stage in true_first:
            delays[stage] = None          # never reached
        elif stage in pred_first:
            delays[stage] = 'extra'
    order = [STAGES.index(s) for s, _ in predicted]
    return dict(arm=arm, frames=len(states), stage_agreement=float(stage_ok.mean()),
                delays=delays,
                monotonic=bool(np.all(np.diff(order) >= 0)),
                final_stage=predicted[-1][0],
                both_released=tracker.both_released,
                history=[list(h) for h in tracker.history])


def _load_raw_eval_episodes(root: Path):
    from x1_data_collection.auto_segment import is_usable_dual_soda_water, segment_episode
    from x1_data_collection.storage import EpisodeReader
    loaded = []
    for meta_path in sorted(root.glob('episode_*/episode.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if not is_usable_dual_soda_water(meta):
            continue
        with EpisodeReader(meta_path.parent) as reader:
            rows = list(reader.rows())
        if not rows:
            continue
        fps = int(meta.get('fps', 30))
        actions = np.asarray([row['action'] for row in rows], dtype=float)
        states = np.asarray([row['observation.state'] for row in rows], dtype=float)
        seg = segment_episode(actions, fps=fps)
        labels = []
        for st in seg['stages']:
            labels.extend([('both', st['name'], None)] * (st['end'] - st['start']))
        loaded.append((meta_path.parent.name, states, labels, fps))
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--out', type=Path, default=Path('outputs/stage_tracker_eval'))
    args = parser.parse_args()
    results = {}
    if (args.dataset / 'meta' / 'tasks.jsonl').is_file():
        import pyarrow.parquet as pq
        tasks = {json.loads(l)['task_index']: json.loads(l)['task']
                 for l in (args.dataset / 'meta/tasks.jsonl').read_text().splitlines()}
        lookup = sentence_to_stage()
        conversion = json.loads((args.dataset / 'x1_editor_conversion.json').read_text())
        for entry in conversion['episodes']:
            index = entry['episode_index']
            path = next((args.dataset / 'data').rglob(f'episode_{index:06d}.parquet'))
            table = pq.read_table(path, columns=['observation.state', 'task_index'])
            labels = [parse(tasks[t], lookup) for t in table['task_index'].to_pylist()]
            if any(l is None for l in labels):
                continue
            states = np.asarray(table['observation.state'].to_pylist(), dtype=float)
            result = evaluate_episode(states, labels)
            result['source'] = Path(entry['source']).name
            results[index] = result
    else:
        for index, (source_name, states, labels, fps) in enumerate(_load_raw_eval_episodes(args.dataset)):
            result = evaluate_episode(states, labels, fps=fps)
            result['source'] = source_name
            results[index] = result

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'episodes.json').write_text(json.dumps(results, ensure_ascii=False, indent=1))
    agreement = [r['stage_agreement'] for r in results.values()]
    summary = dict(episodes=len(results),
                   stage_agreement_mean=float(np.mean(agreement)) if agreement else None,
                   stage_agreement_median=float(np.median(agreement)) if agreement else None,
                   stage_agreement_p10=float(np.percentile(agreement, 10)) if agreement else None,
                   not_monotonic=[k for k, r in results.items() if not r['monotonic']],
                   not_finished=[k for k, r in results.items() if r['final_stage'] != 'place_soda_and_cup'],
                   not_both_released=[k for k, r in results.items() if not r['both_released']])
    for stage in STAGES[1:]:
        values = [r['delays'].get(stage) for r in results.values()]
        numeric = [v for v in values if isinstance(v, float)]
        summary[f'delay_{stage}'] = dict(
            median=float(np.median(numeric)) if numeric else None,
            p90_abs=float(np.percentile(np.abs(numeric), 90)) if numeric else None,
            never=sum(v is None for v in values), extra=sum(v == 'extra' for v in values))
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
