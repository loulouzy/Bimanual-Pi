"""Automatic stage segmentation of the dual-arm X1 "pour the soda water" demonstrations.

Reads the 14-dim *action* stream (left j1..j6+gripper, right j1..j6+gripper) and cuts every episode
into 3 causal stages purely from signal shape, following the long-horizon stage segmentation workflow.

Demonstration structure (verified empirically across 40 real dual-arm pouring soda water recordings):
  grasp_soda_and_cup  left arm grasps the soda water container on the left (can or glass, L_GRIP closes
                      to ~0.0) and right arm gently grasps the deformable plastic cup on the right
                      (R_GRIP closes to ~0.23..0.46 to avoid crushing the cup). Because arm finish
                      order varies across episodes, the stage ends at the causal two-latch barrier
                      ``both_grasped = max(left_grasp_close, right_grasp_close)``.
  pour_soda_water     both arms lift and converge above the center tray (L_J1 ~ -0.40, R_J1 ~ +0.39),
                      left wrist rolls positive (L_J6 peaks at +1.47..+1.75 rad) to pour soda water
                      into the cup, and returns upright (L_J6 < 0.3 * peak).
  place_soda_and_cup  right arm places the filled cup onto the center tray and releases (R_J1 > +0.15),
                      left arm returns the soda water container to the left side of the table and
                      releases (L_J1 > -0.18), and both arms retract home.

Supports both raw X1 recording directories (``episode_*/episode.json``, legacy JSONL or MCAP) and
exported LeRobot v2.1 datasets (``meta/tasks.jsonl`` + ``data/*/episode_*.parquet``).

Only numpy is required by ``segment_episode``, ``flag_episodes``, and ``segment_action_entry``;
dataset I/O, signal plots, and boundary camera contact sheets additionally use pandas/matplotlib/PIL
when installed.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import glob
import json
import math
import os
from pathlib import Path

import numpy as np

if __package__:
    from .core import atomic_json
    from .stage_prompts import PREFIX, SODA_WATER_STAGE_SENTENCE, verdict as stage_verdict
    from .storage import EpisodeReader
    from .tasks import SODA_WATER_TASKS, normalized_task
else:  # Also support running this file directly.
    from stage_prompts import PREFIX, SODA_WATER_STAGE_SENTENCE, verdict as stage_verdict
    from storage import EpisodeReader
    from tasks import SODA_WATER_TASKS, normalized_task

    def atomic_json(path, data):
        path = Path(path)
        temp = path.with_suffix(path.suffix + '.tmp')
        with temp.open('w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)

FPS = 30
L_J1, L_J2, L_J3, L_J6, L_GRIP = 0, 1, 2, 5, 6
R_J1, R_J2, R_J3, R_J6, R_GRIP = 7, 8, 9, 12, 13

# Thresholds calibrated on 40 real demonstrations with generous margins on both action & state:
#   left grasp peaks: 0.66..0.99; left action hold: 0.00..0.14 (state hold: 0.21..0.38)
#   left release peaks: 0.47..1.00
#   right cup grasp peaks: 0.65..1.00; right cup release peaks: 0.76..0.99
#   right cup gentle hold (action == state): 0.23..0.463 (pre-close pause ~0.58)
OPEN_LEFT_GRASP = 0.55       # left gripper open threshold when grasping the soda water container
CLOSED_LEFT_GRASP = 0.25     # paired closed threshold strictly < OPEN_LEFT_GRASP
OPEN_LEFT_RELEASE = 0.40     # left gripper open threshold when releasing the soda water container
CLOSED_LEFT_RELEASE = 0.25   # paired closed threshold strictly < OPEN_LEFT_RELEASE
OPEN_RIGHT_CUP = 0.60        # right gripper open threshold when grasping or releasing the plastic cup
CLOSED_RIGHT_CUP = 0.50      # paired closed threshold strictly < OPEN_RIGHT_CUP
MIN_PULSE_S = 0.4            # s, ignores brief pre-reach gripper twitches when picking grasp pulses
MIN_RELEASE_S = 0.2          # s, minimum sustained opening for release pulses
POUR_MIN_J6 = 0.8            # rad, left wrist pour must roll L_J6 at least this far (real: +1.47..+1.75)
POUR_START_J6 = 0.15         # rad, onset of wrist roll before peak
POUR_COMMIT_J6 = 0.40        # rad, container is already lifted & tilting; grasps must finish before this
POUR_END_FRACTION = 0.3      # fraction of peak L_J6 below which pouring is considered finished
POUR_MIN_R_J1 = 0.15         # rad, right arm must hold cup over center tray during pour (real: +0.31..+0.57)
PLACE_CUP_MIN_R_J1 = 0.15    # rad, right arm must release cup over center tray (real: +0.31..+0.52)
PLACE_SODA_MIN_L_J1 = -0.18  # rad, left arm must return soda water back to left side (real: -0.08..+0.23)
RIGHT_HOLD_MIN_GRIP = 0.15   # soft hint lower bound for deformable cup hold aperture
RIGHT_HOLD_MAX_GRIP = 0.48   # soft hint upper bound for deformable cup hold aperture

COARSE = tuple(SODA_WATER_STAGE_SENTENCE['both'])
DEFAULT_PROMPTS = {k: PREFIX['both'] + v for k, v in SODA_WATER_STAGE_SENTENCE['both'].items()}
DEFAULT_RAW_ROOT = '~/x1_data/demos'

STAGE_COLORS = dict(
    grasp_soda_and_cup='#8ecae6',
    pour_soda_water='#52b788',
    place_soda_and_cup='#cdb4db',
)


class SegmentError(Exception):
    """A required landmark could not be found; carries what was found so far."""

    def __init__(self, message, partial=None):
        super().__init__(message)
        self.partial = partial or {}


def _find_pulses(grip, start, end, open_thresh, closed_thresh, allow_unclosed=False):
    """Find ``(open_idx, close_idx_or_None, peak_val)`` pulses of ``grip`` inside ``[start, end)``.

    A pulse begins when ``grip > open_thresh`` and ends at the first subsequent index where
    ``grip < closed_thresh``. Always requires ``closed_thresh < open_thresh``.
    """
    if closed_thresh >= open_thresh:
        raise ValueError(f'closed_thresh ({closed_thresh}) must be < open_thresh ({open_thresh})')
    end = min(len(grip), max(start, end))
    pulses = []
    i = max(0, start)
    while i < end:
        if grip[i] > open_thresh:
            opened = i
            j = i + 1
            while j < end and grip[j] >= closed_thresh:
                j += 1
            if j < end:
                pulses.append((opened, j, float(grip[opened:j].max())))
                i = j + 1
            else:
                if allow_unclosed:
                    pulses.append((opened, None, float(grip[opened:end].max())))
                break
        else:
            i += 1
    return pulses


def _pick_pulse(pulses, min_frames, which='last', end_limit=0):
    """Pick the first or last pulse, preferring pulses lasting at least ``min_frames``."""
    if not pulses:
        return None

    def duration(pulse):
        return (pulse[1] if pulse[1] is not None else end_limit) - pulse[0]

    long_enough = [p for p in pulses if duration(p) >= min_frames]
    pool = long_enough or pulses
    return pool[-1] if which == 'last' else pool[0]


def _detect_pour(j6, sign, start):
    """Detect a pour roll on ``j6[start:]`` with direction ``sign`` (+1 left, -1 right).

    Returns ``(pour_start, pour_commit, pour_peak, pour_end, signed_peak_val)`` or raises ``ValueError``.
    """
    signed = sign * j6[start:]
    if signed.size == 0:
        raise ValueError('轨迹为空')
    rel_peak = int(np.argmax(signed))
    peak = start + rel_peak
    mag = float(signed[rel_peak])
    if mag < POUR_MIN_J6:
        raise ValueError(f'幅度不足（峰值 {sign * mag:+.2f} rad，需 >= {POUR_MIN_J6:.2f} rad）')
    before = np.flatnonzero(signed[:rel_peak] < POUR_START_J6)
    pour_start = start + int(before[-1]) if before.size else start
    commit_hits = np.flatnonzero(signed[:rel_peak] >= POUR_COMMIT_J6)
    pour_commit = start + int(commit_hits[0]) if commit_hits.size else peak
    after = np.flatnonzero(signed[rel_peak:] < POUR_END_FRACTION * mag)
    if after.size == 0:
        raise ValueError('倒水后手腕没有回落')
    pour_end = peak + int(after[0])
    return pour_start, pour_commit, peak, pour_end, float(j6[peak])


def segment_episode(action, fps=FPS):
    """Landmarks and 3 causal stages for one dual-arm soda-water episode. ``action`` is ``[T, 14]``.

    Returns ``dict(events, stages, fine, counts, metrics)``. Raises ``SegmentError`` when a required
    landmark is missing or out of order (the exception carries the partial events found).
    """
    action = np.asarray(action, dtype=float)
    if action.ndim != 2 or action.shape[1] < 14:
        raise SegmentError(f'倒苏打水需要 14 维双臂动作，实际维度为 {action.shape}')
    length = len(action)
    if length == 0:
        raise SegmentError('轨迹为空')
    l_j1, l_j6, l_grip = action[:, L_J1], action[:, L_J6], action[:, L_GRIP]
    r_j1, r_grip = action[:, R_J1], action[:, R_GRIP]
    min_grasp = max(1, int(round(MIN_PULSE_S * fps)))
    min_release = max(1, int(round(MIN_RELEASE_S * fps)))
    events = {}

    # 1. Left arm pour (high-SNR anchor: L_J6 positive roll)
    try:
        l_pour_start, l_pour_commit, l_pour_peak, l_pour_end, l_j6_peak = _detect_pour(l_j6, +1.0, 0)
    except ValueError as exc:
        raise SegmentError(f'没有检测到左臂倒苏打水翻转（{exc}）', events)
    events['left_pour_start'] = l_pour_start
    events['left_pour_peak'] = l_pour_peak
    events['left_pour_end'] = l_pour_end

    # 2. Left grasp (soda water container): last sustained open->close before pour commitment
    l_grasp_pulses = _find_pulses(l_grip, 0, l_pour_commit, OPEN_LEFT_GRASP, CLOSED_LEFT_GRASP)
    if not l_grasp_pulses:
        l_grasp_pulses = _find_pulses(l_grip, 0, l_pour_peak, OPEN_LEFT_GRASP, CLOSED_LEFT_GRASP)
    l_grasp = _pick_pulse(l_grasp_pulses, min_grasp, which='last')
    if l_grasp is None:
        raise SegmentError('倒水前没有检测到左夹爪抓取闭合', events)
    events['left_grasp_open'], events['left_grasp_close'] = l_grasp[0], l_grasp[1]

    # 3. Right grasp (deformable cup, holds at ~0.23..0.46): last sustained open->close before pour commitment
    r_grasp_pulses = _find_pulses(r_grip, 0, l_pour_commit, OPEN_RIGHT_CUP, CLOSED_RIGHT_CUP)
    if not r_grasp_pulses:
        r_grasp_pulses = _find_pulses(r_grip, 0, l_pour_peak, OPEN_RIGHT_CUP, CLOSED_RIGHT_CUP)
    r_grasp = _pick_pulse(r_grasp_pulses, min_grasp, which='last')
    if r_grasp is None:
        raise SegmentError('倒水前没有检测到右夹爪抓杯闭合', events)
    events['right_grasp_open'], events['right_grasp_close'] = r_grasp[0], r_grasp[1]

    # 4. Causal two-latch barrier: both containers must be grasped before advancing to pour_soda_water
    both_grasped = max(l_grasp[1], r_grasp[1])
    events['both_grasped'] = both_grasped
    events['left_pour_start'] = max(l_pour_start, both_grasped)
    if both_grasped >= l_pour_end:
        raise SegmentError('双手抓取完成晚于倒水结束（顺序异常）', events)

    # 5. Quality invariants during place_soda_and_cup: cup release (right) and soda water release (left)
    r_rel_pulses = _find_pulses(r_grip, l_pour_end, length, OPEN_RIGHT_CUP, CLOSED_RIGHT_CUP, allow_unclosed=True)
    r_rel = _pick_pulse(r_rel_pulses, min_release, which='first', end_limit=length)
    right_release_r_j1 = float('nan')
    if r_rel is not None:
        events['right_release'] = r_rel[0]
        right_release_r_j1 = float(r_j1[r_rel[0]])
        if r_rel[1] is not None:
            events['right_release_close'] = r_rel[1]

    l_rel_pulses = _find_pulses(l_grip, l_pour_end, length, OPEN_LEFT_RELEASE, CLOSED_LEFT_RELEASE, allow_unclosed=True)
    l_rel = _pick_pulse(l_rel_pulses, min_release, which='first', end_limit=length)
    left_release_l_j1 = float('nan')
    if l_rel is not None:
        events['left_release'] = l_rel[0]
        left_release_l_j1 = float(l_j1[l_rel[0]])
        if l_rel[1] is not None:
            events['left_release_close'] = l_rel[1]

    if l_grasp[1] < r_grasp[1]:
        grasp_order = 'left_first'
    elif r_grasp[1] < l_grasp[1]:
        grasp_order = 'right_first'
    else:
        grasp_order = 'simultaneous'

    hold_start = max(both_grasped, l_pour_commit)
    hold_end = max(hold_start + 1, l_pour_end)
    right_hold_grip = float(np.median(r_grip[hold_start:hold_end]))
    left_hold_grip = float(np.median(l_grip[hold_start:hold_end]))
    release_skew_s = (
        abs(events['left_release'] - events['right_release']) / fps
        if ('left_release' in events and 'right_release' in events)
        else float('nan')
    )

    stage_bounds = [0, both_grasped, l_pour_end, length]
    stages = [
        dict(name=name, start=int(a), end=int(b))
        for name, a, b in zip(COARSE, stage_bounds[:-1], stage_bounds[1:])
    ]

    return dict(
        events=events,
        stages=stages,
        fine={},
        counts=dict(
            left_grasp_pulses=len(l_grasp_pulses),
            right_grasp_pulses=len(r_grasp_pulses),
            right_release_pulses=len(r_rel_pulses),
            left_release_pulses=len(l_rel_pulses),
        ),
        metrics=dict(
            arm='both',
            length_s=length / fps,
            left_pour_j6_peak=abs(l_j6_peak),
            left_pour_l_j1=float(l_j1[l_pour_peak]),
            right_pour_r_j1=float(r_j1[l_pour_peak]),
            left_hold_grip=left_hold_grip,
            right_hold_grip=right_hold_grip,
            grasp_order=grasp_order,
            grasp_skew_s=abs(l_grasp[1] - r_grasp[1]) / fps,
            right_release_found=('right_release' in events),
            right_release_r_j1=right_release_r_j1,
            left_release_found=('left_release' in events),
            left_release_l_j1=left_release_l_j1,
            release_skew_s=release_skew_s,
            left_motion=float(np.ptp(action[:, 0:6], axis=0).sum()),
            right_motion=float(np.ptp(action[:, 7:13], axis=0).sum()),
        ),
    )


def robust_outliers(values, threshold=3.5, min_scale=0.0):
    """Indices whose value is > threshold robust-z (median/MAD) away from the cohort (requires >= 5)."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size < 5:
        med = float(np.median(finite)) if finite.size else float('nan')
        return np.zeros(len(values), dtype=bool), med, 0.0
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)) * 1.4826)
    scale = max(mad, min_scale)
    if not scale:
        return np.zeros(len(values), dtype=bool), median, mad
    return np.abs(values - median) / scale > threshold, median, mad


def hard(reasons):
    """True when any reason is a real defect (not just a '提示：' duration/amplitude hint)."""
    return any(not r.startswith('提示：') for r in reasons)


def flag_episodes(results, fps=FPS):
    """``results: {episode_key: segment_episode result or dict(error=..., partial=...)} -> {key: [reasons]}``."""
    flags = {key: [] for key in results}
    ok = [key for key, r in results.items() if 'error' not in r]

    for key, r in results.items():
        if 'error' in r:
            flags[key].append('切分失败：' + r['error'])
            continue
        m = r['metrics']
        if not np.isfinite(m['right_pour_r_j1']) or m['right_pour_r_j1'] < POUR_MIN_R_J1:
            flags[key].append(f"倒水时右手未将杯子移向托盘中央（R_J1={m['right_pour_r_j1']:.2f} rad）")
        if not m['right_release_found']:
            flags[key].append('倒水后没有检测到右夹爪松开（放回阶段可能不完整）')
        elif not np.isfinite(m['right_release_r_j1']) or m['right_release_r_j1'] < PLACE_CUP_MIN_R_J1:
            flags[key].append(f"右手放杯时未在托盘上方（R_J1={m['right_release_r_j1']:.2f} rad）")
        if not m['left_release_found']:
            flags[key].append('倒水后没有检测到左夹爪松开（放回阶段可能不完整）')
        elif not np.isfinite(m['left_release_l_j1']) or m['left_release_l_j1'] < PLACE_SODA_MIN_L_J1:
            flags[key].append(f"左手放回苏打水时未回到左侧（L_J1={m['left_release_l_j1']:.2f} rad）")
        r_hold = m['right_hold_grip']
        if np.isfinite(r_hold):
            if r_hold < RIGHT_HOLD_MIN_GRIP:
                flags[key].append(f'提示：倒水期间右夹爪闭合偏紧（{r_hold:.2f}）')
            elif r_hold > RIGHT_HOLD_MAX_GRIP:
                flags[key].append(f'提示：倒水期间右夹爪闭合偏松（{r_hold:.2f}）')

    for name in COARSE:
        stages = [next(s for s in results[k]['stages'] if s['name'] == name) for k in ok]
        durations = [(s['end'] - s['start']) / fps for s in stages]
        bad, median, _ = robust_outliers(np.log(np.maximum(durations, 0.2)), min_scale=0.15)
        for k, sec, is_bad in zip(ok, durations, bad):
            if is_bad:
                flags[k].append(f'提示：{name} 阶段 {sec:.1f} s，偏离中位数 {np.exp(median):.1f} s 太多')

    peaks = [results[k]['metrics']['left_pour_j6_peak'] for k in ok]
    bad, median, _ = robust_outliers(peaks, min_scale=0.12)
    for k, val, is_bad in zip(ok, peaks, bad):
        if is_bad:
            flags[k].append(f'提示：左臂倒水 J6 幅度 {val:.2f} 偏离中位数 {median:.2f}')
    return flags


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def is_usable_dual_soda_water(meta):
    """True only when a finished recording is usable and is a dual-arm soda-water episode."""
    return (isinstance(meta, dict)
            and meta.get('status') == 'complete'
            and meta.get('usable') is True
            and meta.get('sides') == ['left', 'right']
            and normalized_task(meta.get('task')) == normalized_task(SODA_WATER_TASKS['both']))


def segment_action_entry(action, *, fps=FPS, source=''):
    """Segment one episode action array into a JSON-safe index/bundle stage entry."""
    action = np.asarray(action, dtype=float)
    try:
        raw = segment_episode(action, fps=fps)
    except SegmentError as exc:
        raw = dict(error=str(exc), partial=exc.partial)
    flags = flag_episodes({0: raw}, fps=fps)[0]
    probe = dict(flags=flags, **({'error': raw['error']} if 'error' in raw else {}))
    entry = dict(
        number=None,
        arm='both',
        task='soda_water',
        verdict=stage_verdict('both', probe),
        flags=list(flags),
        frames=len(action),
        counts=raw.get('counts'),
        stages=[],
    )
    if source:
        entry['source'] = str(source)
    if 'error' in raw:
        entry['error'] = raw['error']
        entry['events'] = {k: int(v) for k, v in raw['partial'].items()}
    else:
        entry['events'] = {k: int(v) for k, v in raw['events'].items()}
        entry['metrics'] = _json_safe(raw['metrics'])
        entry['stages'] = [dict(name=s['name'], start=int(s['start']), end=int(s['end'])) for s in raw['stages']]
    return _json_safe(entry)


def upsert_index_entry(index_path, source_name, entry):
    """Atomically upsert one soda-water episode's segmentation entry into an index JSON file."""
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = index_path.with_name('.' + index_path.name + '.lock')
    with lock_path.open('a+', encoding='utf-8') as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        data = None
        if index_path.is_file():
            try:
                loaded = json.loads(index_path.read_text(encoding='utf-8'))
                if (loaded.get('schema') == 'x1_auto_segment_index_v1'
                        and loaded.get('task') == 'soda_water'
                        and isinstance(loaded.get('episodes'), dict)):
                    data = loaded
            except (OSError, ValueError):
                data = None
        if data is None:
            data = dict(
                schema='x1_auto_segment_index_v1',
                task='soda_water',
                dataset=None,
                note='采集或导入可用倒苏打水片段时自动切分生成（source_first_frame = 0）。',
                episodes={},
            )
        stored = {k: v for k, v in entry.items() if k != 'source'}
        data['episodes'][source_name] = _json_safe(stored)
        atomic_json(index_path, data)
    return index_path


def write_batch_index(index_path, episodes, results, flags):
    """Atomically write a clean batch ``auto_segment_index.json`` matching current episodes."""
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = index_path.with_name('.' + index_path.name + '.lock')
    index_episodes = {}
    for key, r in results.items():
        e = episodes[key]
        source_name = Path(e['source']).name
        first = int(e.get('source_first_frame', 0))
        probe = dict(flags=flags[key], **({'error': r['error']} if 'error' in r else {}))
        row = dict(
            number=int(key) if isinstance(key, int) else None,
            arm='both',
            task='soda_water',
            verdict=stage_verdict('both', probe),
            flags=list(flags[key]),
            frames=len(e['action']),
            counts=r.get('counts'),
            stages=[],
        )
        if 'error' in r:
            row['error'] = r['error']
            row['events'] = {k: int(v) for k, v in r['partial'].items()}
        else:
            row['events'] = {k: int(v) for k, v in r['events'].items()}
            row['metrics'] = _json_safe(r['metrics'])
            row['stages'] = [
                dict(name=s['name'], start=first + int(s['start']), end=first + int(s['end']))
                for s in r['stages']
            ]
        index_episodes[source_name] = _json_safe(row)
    payload = _json_safe(dict(
        schema='x1_auto_segment_index_v1',
        task='soda_water',
        dataset=None,
        note='由双臂倒苏打水自动切分脚本批量生成（source_first_frame 坐标系）。',
        episodes=index_episodes,
    ))
    with lock_path.open('a+', encoding='utf-8') as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        atomic_json(index_path, payload)
    return index_path


def auto_segment_raw_episode(episode_dir, *, index_path=None):
    """Auto-segment a single raw soda-water recording if and only if it is complete and usable."""
    episode_dir = Path(episode_dir).expanduser().resolve()
    meta_path = episode_dir / 'episode.json'
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if not is_usable_dual_soda_water(meta):
        return None
    with EpisodeReader(episode_dir) as reader:
        actions = [row['action'] for row in reader.rows()]
    if not actions:
        return None
    entry = segment_action_entry(actions, fps=int(meta.get('fps', FPS)), source=str(episode_dir))
    if index_path is not None:
        upsert_index_entry(index_path, episode_dir.name, entry)
    return entry


# ---------------------------------------------------------------------------------------------
# Dataset I/O (supports both raw X1 recordings and exported LeRobot v2.1 datasets)
# ---------------------------------------------------------------------------------------------
def _matches_soda_water_stage(task_text):
    prefix = normalized_task(PREFIX['both'])
    sentences = {normalized_task(p) for p in DEFAULT_PROMPTS.values()}
    return task_text in sentences or (task_text.startswith(prefix) and any(task_text.startswith(s) for s in sentences))


def load_lerobot_episodes(root):
    import pandas as pd
    root = str(Path(root).expanduser())
    wanted = normalized_task(SODA_WATER_TASKS['both'])
    tasks = {}
    with open(os.path.join(root, 'meta', 'tasks.jsonl')) as handle:
        for line in handle:
            row = json.loads(line)
            tasks[row['task_index']] = row['task']
    conv_path = os.path.join(root, 'x1_editor_conversion.json')
    sources = {}
    if os.path.isfile(conv_path):
        with open(conv_path) as handle:
            sources = {e['episode_index']: e for e in json.load(handle)['episodes']}
    episodes = {}
    for path in sorted(glob.glob(os.path.join(root, 'data', '*', 'episode_*.parquet'))):
        index = int(os.path.basename(path)[8:14])
        info = sources.get(index, {})
        prompt = info.get('task')
        if prompt and normalized_task(prompt) != wanted:
            continue
        frame = pd.read_parquet(path, columns=['action', 'task_index'])
        frame_tasks = [normalized_task(tasks[i]) for i in frame['task_index'].unique()]
        if not frame_tasks or any(task != wanted and not (prompt and _matches_soda_water_stage(task))
                                  for task in frame_tasks):
            continue
        episodes[index] = dict(
            action=np.stack(frame['action'].to_numpy()),
            source=info.get('source') or os.path.basename(path),
            source_first_frame=(info.get('source_frame_range') or [0])[0],
        )
    return episodes


def load_raw_episodes(root, include_unusable=False):
    root = Path(root).expanduser()
    wanted = normalized_task(SODA_WATER_TASKS['both'])
    episodes = {}
    for meta_path in sorted(root.glob('episode_*/episode.json')):
        meta = json.loads(meta_path.read_text())
        if meta.get('status') != 'complete':
            continue
        if not include_unusable and not meta.get('usable'):
            continue
        sides = meta.get('sides')
        if sides is not None and sides != ['left', 'right']:
            continue
        if normalized_task(meta.get('task')) != wanted:
            continue
        ep_dir = meta_path.parent
        with EpisodeReader(ep_dir) as reader:
            rows = list(reader.rows())
        if not rows:
            continue
        actions = [row['action'] for row in rows]
        head_images = [row.get('images', {}).get('head') for row in rows]
        episodes[len(episodes)] = dict(
            action=np.asarray(actions, dtype=float),
            source=str(ep_dir),
            source_first_frame=0,
            fps=int(meta.get('fps', FPS)),
            head_images=head_images if any(head_images) else None,
        )
    return episodes


def load_episodes(root, include_unusable=False):
    root = Path(root).expanduser()
    if (root / 'meta' / 'tasks.jsonl').is_file():
        return load_lerobot_episodes(root), 'lerobot'
    return load_raw_episodes(root, include_unusable=include_unusable), 'raw'


def use_cjk_font():
    import matplotlib
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Noto Sans CJK SC', 'Droid Sans Fallback', 'AR PL UMing CN', 'WenQuanYi Zen Hei'):
        if name in names:
            matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', name]
            break
    matplotlib.rcParams['axes.unicode_minus'] = False


def draw_episode(axis, action, result, title, big=False, fps=FPS):
    t = np.arange(len(action)) / fps
    for stage in result.get('stages', []):
        color = STAGE_COLORS.get(stage['name'], '#dddddd')
        axis.axvspan(stage['start'] / fps, stage['end'] / fps, color=color, alpha=0.35, lw=0)
    axis.plot(t, action[:, L_J6], 'C0', lw=1.2, label='L J6')
    axis.plot(t, action[:, L_J1], 'C2', lw=0.8, ls=':', alpha=0.8, label='L J1')
    axis.plot(t, action[:, R_J1], 'C4', lw=0.8, ls=':', alpha=0.8, label='R J1')
    axis.plot(t, action[:, L_GRIP], 'g', lw=1.0, label='L grip')
    axis.plot(t, action[:, R_GRIP], 'r', lw=1.0, label='R grip')

    boundary_events = {'both_grasped', 'left_pour_end'}
    big_events = (
        'left_grasp_close', 'right_grasp_close', 'both_grasped',
        'left_pour_peak', 'left_pour_end', 'right_release', 'left_release',
    )
    ymin, ymax = axis.get_ylim()
    if big:
        axis.set_ylim(ymin, ymax + 0.30)
        ymin, ymax = axis.get_ylim()
        for stage in result.get('stages', []):
            mid = 0.5 * (stage['start'] + stage['end']) / fps
            axis.text(mid, ymax - 0.04, stage['name'], ha='center', va='top', fontsize=8, fontweight='bold', alpha=0.85)
    for name, index in result.get('events', {}).items():
        if not big and name not in boundary_events:
            continue
        if big and name not in big_events:
            continue
        is_bound = name in boundary_events
        axis.axvline(index / fps, color='k', lw=0.8 if is_bound else 0.45,
                     ls='-' if is_bound else '--', alpha=0.65)
        if big and name in big_events:
            axis.text(index / fps + 0.12, ymin + 0.05, name, rotation=90, va='bottom', ha='left', fontsize=7, alpha=0.85)
    axis.set_title(title, fontsize=8 if not big else 11)
    axis.tick_params(labelsize=6 if not big else 9)


def write_boundary_contact_sheet(episodes, results, out_path):
    """Render an overhead-RGB contact sheet at every internal stage boundary for visual audit."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    ok_keys = [k for k, r in results.items() if 'error' not in r and episodes[k].get('head_images')]
    if not ok_keys:
        return None
    n_bounds = len(COARSE) - 1
    per_row = 2 if len(ok_keys) > 12 else 1
    tw, th, hdr, gap = 240, 150, 20, 10
    row_blocks = int(np.ceil(len(ok_keys) / per_row))
    block_w = n_bounds * tw
    canvas_w = per_row * block_w + (per_row - 1) * gap
    canvas_h = row_blocks * (th + hdr)
    canvas = Image.new('RGB', (canvas_w, canvas_h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    pasted = 0
    for idx, key in enumerate(ok_keys):
        row_idx, block_idx = divmod(idx, per_row)
        ep = episodes[key]
        ep_dir = Path(ep['source'])
        head_images = ep['head_images']
        fps = ep.get('fps', FPS)
        stages = results[key]['stages']
        bx = block_idx * (block_w + gap)
        y0 = row_idx * (th + hdr)
        for col_idx in range(n_bounds):
            prev_stage = stages[col_idx]
            next_stage = stages[col_idx + 1]
            frame = min(max(0, int(prev_stage['end'])), len(head_images) - 1)
            rel_path = head_images[frame]
            x0 = bx + col_idx * tw
            label = f"ep{key:02d} {prev_stage['name'][:8]}->{next_stage['name'][:8]} @{frame / fps:.1f}s"
            draw.text((x0 + 3, y0 + 3), label, fill=(255, 255, 130))
            if rel_path:
                img_path = ep_dir / rel_path
                if img_path.is_file():
                    with Image.open(img_path) as im:
                        canvas.paste(im.resize((tw, th), Image.BILINEAR), (x0, y0 + hdr))
                        pasted += 1
    if pasted == 0:
        return None
    canvas.save(out_path, quality=88)
    return out_path


def write_outputs(episodes, results, flags, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    segments = {}
    for key, r in results.items():
        e = episodes[key]
        entry = dict(source=e['source'], source_first_frame=e['source_first_frame'],
                     frames=len(e['action']), flags=flags[key])
        if 'error' in r:
            entry.update(error=r['error'], events={k: int(v) for k, v in r['partial'].items()})
        else:
            entry.update(events=r['events'], counts=r['counts'], metrics=r['metrics'],
                         stages=[dict(s, prompt=DEFAULT_PROMPTS[s['name']]) for s in r['stages']],
                         fine=r['fine'])
        segments[str(key)] = entry
    payload = _json_safe(dict(task='soda_water', arm='both', fps=FPS,
                              default_prompts=DEFAULT_PROMPTS, episodes=segments))
    with open(os.path.join(out_dir, 'segments.json'), 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=1, ensure_ascii=False, allow_nan=False)

    with open(os.path.join(out_dir, 'summary.csv'), 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow([
            'episode', 'source', 'length_s', *[f'{n}_s' for n in COARSE],
            'grasp_order', 'grasp_skew_s', 'left_pour_j6_peak', 'right_hold_grip',
            'right_pour_r_j1', 'right_release_r_j1', 'left_release_l_j1', 'flags',
        ])
        for key, r in results.items():
            src_name = Path(episodes[key]['source']).name
            fps = episodes[key].get('fps', FPS)
            if 'error' in r:
                writer.writerow([key, src_name, f"{len(episodes[key]['action']) / fps:.1f}",
                                 *[''] * (len(COARSE) + 7), ' | '.join(flags[key])])
                continue
            seconds = [(s['end'] - s['start']) / fps for s in r['stages']]
            m = r['metrics']
            writer.writerow([
                key, src_name, f"{m['length_s']:.1f}", *[f'{x:.1f}' for x in seconds],
                m['grasp_order'], f"{m['grasp_skew_s']:.2f}",
                f"{m['left_pour_j6_peak']:.2f}", f"{m['right_hold_grip']:.2f}",
                f"{m['right_pour_r_j1']:.2f}", f"{m['right_release_r_j1']:.2f}",
                f"{m['left_release_l_j1']:.2f}", ' | '.join(flags[key]),
            ])

    write_boundary_contact_sheet(episodes, results, os.path.join(out_dir, 'boundary_contact_sheet.jpg'))

    keys = list(results)
    flagged = [k for k in keys if hard(flags[k])]
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return flagged
    use_cjk_font()

    cols = min(5, max(1, len(keys)))
    rows = int(np.ceil(len(keys) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.6, rows * 2.8), squeeze=False)
    for axis in np.ravel(axes):
        axis.axis('off')
    for idx, (axis, key) in enumerate(zip(np.ravel(axes), keys)):
        axis.axis('on')
        mark = ' !' if hard(flags[key]) else ''
        short = Path(episodes[key]['source']).name
        draw_episode(axis, episodes[key]['action'], results[key],
                     f'ep {key} ({short[-8:]}){mark}', fps=episodes[key].get('fps', FPS))
        if idx == 0:
            axis.legend(ncol=3, fontsize=6, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'contact_sheet.png'), dpi=100)
    plt.close(fig)

    flagged_dir = os.path.join(out_dir, 'flagged')
    os.makedirs(flagged_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(flagged_dir, 'ep_*.png')):
        os.remove(stale)
    for key in flagged:
        fig, axis = plt.subplots(figsize=(15, 4.8))
        draw_episode(axis, episodes[key]['action'], results[key],
                     f'ep {key} ({Path(episodes[key]["source"]).name}): ' + '；'.join(flags[key]),
                     big=True, fps=episodes[key].get('fps', FPS))
        axis.legend(ncol=5, fontsize=8, loc='lower left')
        fig.tight_layout()
        fig.savefig(os.path.join(flagged_dir, f'ep_{key:06d}.png'), dpi=90)
        plt.close(fig)

    preview_dir = os.path.join(out_dir, 'episodes')
    if os.path.isdir(preview_dir):
        for stale in glob.glob(os.path.join(preview_dir, 'ep_*.png')):
            os.remove(stale)
    if len(keys) <= 10:
        os.makedirs(preview_dir, exist_ok=True)
        for key in keys:
            fig, axis = plt.subplots(figsize=(15, 4.8))
            suffix = (' · ' + '；'.join(flags[key])) if flags[key] else ''
            draw_episode(axis, episodes[key]['action'], results[key],
                         f'ep {key} ({Path(episodes[key]["source"]).name}){suffix}',
                         big=True, fps=episodes[key].get('fps', FPS))
            axis.legend(ncol=5, fontsize=8, loc='lower left')
            fig.tight_layout()
            fig.savefig(os.path.join(preview_dir, f'ep_{key:06d}.png'), dpi=90)
            plt.close(fig)
    return flagged


def build_report(episodes, results, flags, out_dir, root, source_kind='raw'):
    ok = [k for k, r in results.items() if 'error' not in r]

    lines = [
        '# 双臂倒苏打水示教自动切分结果（3 阶段因果流程）',
        '',
        f'- 数据来源：`{root}`（{source_kind}），双臂倒苏打水任务共 **{len(results)}** 段，30 fps，基于动作（action）通道切分。',
        f'- 完整切分：**{len(ok)}** 段；切分失败：**{len(results) - len(ok)}** 段；可疑（需人工看）：**{sum(hard(f) for f in flags.values())}** 段。',
        '',
        '## 阶段划分与提示词',
        '',
        '| 阶段 | 因果边界 | 英文提示词 |',
        '|---|---|---|',
        f'| `grasp_soda_and_cup` | `0 → max(left_grasp_close, right_grasp_close)` | `{DEFAULT_PROMPTS["grasp_soda_and_cup"]}` |',
        f'| `pour_soda_water` | `both_grasped → left_pour_end` | `{DEFAULT_PROMPTS["pour_soda_water"]}` |',
        f'| `place_soda_and_cup` | `left_pour_end → T` | `{DEFAULT_PROMPTS["place_soda_and_cup"]}` |',
    ]

    if ok:
        lines += ['', '## 各阶段耗时（秒，成功切分的段）', '', '| 阶段 | 中位数 | p10 | p90 | 最小 | 最大 |', '|---|---|---|---|---|---|']
        for name in COARSE:
            seconds = [
                next(s['end'] - s['start'] for s in results[k]['stages'] if s['name'] == name) / episodes[k].get('fps', FPS)
                for k in ok
            ]
            p10, p50, p90 = np.percentile(seconds, [10, 50, 90])
            lines.append(f'| `{name}` | {p50:.1f} | {p10:.1f} | {p90:.1f} | {min(seconds):.1f} | {max(seconds):.1f} |')

        l_peaks = [results[k]['metrics']['left_pour_j6_peak'] for k in ok]
        r_hold = [results[k]['metrics']['right_hold_grip'] for k in ok]
        r_pour = [results[k]['metrics']['right_pour_r_j1'] for k in ok]
        r_rel = [results[k]['metrics']['right_release_r_j1'] for k in ok]
        l_rel = [results[k]['metrics']['left_release_l_j1'] for k in ok]
        skews = [results[k]['metrics']['grasp_skew_s'] for k in ok]
        n_lfirst = sum(1 for k in ok if results[k]['metrics']['grasp_order'] == 'left_first')
        n_rfirst = sum(1 for k in ok if results[k]['metrics']['grasp_order'] == 'right_first')
        lines += [
            '',
            '## 抓取协同、倒水幅度与放回姿态统计',
            '',
            f'- 抓取完成顺序：左手先完成 **{n_lfirst}** 段，右手先完成 **{n_rfirst}** 段，同步 **{len(ok) - n_lfirst - n_rfirst}** 段；双臂抓取时差中位 {np.nanmedian(skews):.2f} s（max {np.nanmax(skews):.2f} s）',
            f'- 左臂倒水 |L_J6| 峰值：中位 {np.nanmedian(l_peaks):.2f} rad（min {np.nanmin(l_peaks):.2f}，max {np.nanmax(l_peaks):.2f}）',
            f'- 右臂轻握塑料杯开度（R_GRIP）：中位 {np.nanmedian(r_hold):.2f}（min {np.nanmin(r_hold):.2f}，max {np.nanmax(r_hold):.2f}）',
            f'- 右臂托盘位置 R_J1：倒水时中位 {np.nanmedian(r_pour):+.2f} rad（min {np.nanmin(r_pour):+.2f}），放杯时中位 {np.nanmedian(r_rel):+.2f} rad（min {np.nanmin(r_rel):+.2f}）',
            f'- 左臂放回位置 L_J1：中位 {np.nanmedian(l_rel):+.2f} rad（min {np.nanmin(l_rel):+.2f}，max {np.nanmax(l_rel):+.2f}）',
        ]

    flagged = [k for k in results if hard(flags[k])]
    soft_only = [k for k in results if flags[k] and not hard(flags[k])]
    lines += ['', f'## 可疑段（{len(flagged)}）', '']
    if flagged:
        lines += ['图在 `flagged/ep_XXXXXX.png`，彩色底色是切分出的阶段，竖线是检测到的关键时刻。', '',
                  '| 段 | 来源 | 时长 | 问题 |', '|---|---|---|---|']
        for key in flagged:
            fps = episodes[key].get('fps', FPS)
            lines.append(f"| {key} | `{Path(episodes[key]['source']).name}` | {len(episodes[key]['action']) / fps:.1f} s | {'；'.join(flags[key])} |")
    else:
        lines.append('无。')

    if soft_only:
        lines += ['', f'## 仅提示（{len(soft_only)}，耗时或幅度偏离，不一定有问题）', '']
        lines += [f"- {k}（`{Path(episodes[k]['source']).name}`）：{'；'.join(flags[k])}" for k in soft_only]

    if ok:
        header_cols = ' | '.join(f'{n} 结束' for n in COARSE[:-1])
        lines += ['', '## 全部段落切分点（秒）', '',
                  f'| 段 | 来源 | {header_cols} | 总长 |',
                  '|---|---|' + '---|' * len(COARSE)]
        for key in ok:
            r = results[key]
            fps = episodes[key].get('fps', FPS)
            ends = [f"{s['end'] / fps:.1f}" for s in r['stages'][:-1]]
            lines.append(f"| {key} | `{Path(episodes[key]['source']).name}` | {' | '.join(ends)} | {r['metrics']['length_s']:.1f} |")

    with open(os.path.join(out_dir, 'report.md'), 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', default=DEFAULT_RAW_ROOT,
                        help='原始倒苏打水录制目录或导出的 LeRobot v2.1 数据集目录')
    parser.add_argument('--include-unusable', action='store_true', help='原始录制模式下包含未标为可用的片段')
    parser.add_argument('--out', default=None)
    parser.add_argument('--write-index', default=None,
                        help='可选：同步原子写入任务级自动切分索引 JSON 路径（例如 <root>/auto_segment_index.json）')
    args = parser.parse_args(argv)

    args.out = args.out or os.path.join(os.path.dirname(__file__), '..', 'outputs', 'auto_segment')
    episodes, source_kind = load_episodes(args.root, include_unusable=args.include_unusable)
    if not episodes:
        print('没有匹配的双臂倒苏打水片段，已跳过自动切分。')
        return
    results = {}
    for key, e in episodes.items():
        try:
            results[key] = segment_episode(e['action'], fps=e.get('fps', FPS))
        except SegmentError as exc:
            results[key] = dict(error=str(exc), partial=exc.partial)
    flags = flag_episodes(results)
    out = os.path.abspath(args.out)
    write_outputs(episodes, results, flags, out)
    build_report(episodes, results, flags, out, args.root, source_kind=source_kind)
    if args.write_index:
        write_batch_index(args.write_index, episodes, results, flags)
    print(f'{len(results)} episodes ({source_kind}), {sum(hard(f) for f in flags.values())} flagged -> {out}')


if __name__ == '__main__':
    main()
