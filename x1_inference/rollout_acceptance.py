"""Compute observed Stage B A/B metrics from completed or interrupted rollout archives."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.signal import welch

from .chunk_trajectory import condition_chunk, joint_columns
from .core import PredictionRejected
from .motion_analysis import load_rollout
from .rollout import read_rollout


def request_modes(events):
    modes = {}
    for e in events:
        if e['kind'] == 'rtc_request':
            modes[e['request_id']] = 'async' if e['method'] == 'none' else 'rtc'
    return modes


def seam_disagreement(events, meta, modes):
    """Compare conditioned, pre-fusion model outputs on the same policy tick."""
    blocks = {}
    free_starts = {e['request_id']: e.get('free_start', 0) for e in events if e['kind'] == 'chunk_conditioned'}
    previous = None
    values = defaultdict(lambda: {k: [] for k in (0, 4, 8)})
    dim = meta['dimension']
    cols = joint_columns(dim)
    if dim == 14:
        cols = np.concatenate([np.arange(6) + (7 if side == 'right' else 0) for side in meta['sides']])
    for e in events:
        kind = e['kind']
        if kind == 'policy_response':
            try:
                blocks[e['request_id']], _ = condition_chunk(
                    e['result']['actions'], dim, meta.get('policy_side'), free_start=free_starts.get(e['request_id'], 0))
            except PredictionRejected:
                pass
        elif kind in ('execution_mode_change', 'rtc_fallback', 'rtc_prompt_change', 'rtc_underrun'):
            previous = None
        elif kind == 'rtc_switch':
            rid = e['request_id']
            block = blocks.get(rid)
            mode = modes.get(rid, 'sync')
            origin = e['timeline_start']
            if previous is not None and block is not None and not e['cold_start'] and mode == previous[2]:
                old, old_origin, _ = previous
                for k in values[mode]:
                    i, j = e['tick'] + k - origin, e['tick'] + k - old_origin
                    if 0 <= i < len(block) and 0 <= j < len(old):
                        values[mode][k].append(float(np.abs(block[i, cols] - old[j, cols]).max()))
            previous = None if block is None else (block, origin, mode)
    return {m: {k: dict(n=len(x), p50_rad=float(np.median(x)), p90_rad=float(np.percentile(x, 90)))
                if x else dict(n=0) for k, x in data.items()} for m, data in values.items()}


def runs(times, labels):
    cuts = [i for i in range(1, len(times)) if labels[i] != labels[i - 1] or not 0 < times[i] - times[i-1] <= .1]
    return np.split(np.arange(len(times)), cuts)


def hf_rms(times, positions, labels, fps):
    """Integrate per-axis velocity PSD above 3 Hz, pooled by contiguous segment duration."""
    power = defaultdict(lambda: np.zeros(6))
    duration = defaultdict(float)
    counts = defaultdict(int)
    for idx in runs(times, labels):
        if len(idx) < 2:
            continue
        t = times[idx] - times[idx[0]]
        grid = np.arange(int(t[-1] * fps) + 1) / fps
        if len(grid) < fps:  # at least one second for a usable velocity spectrum
            continue
        q = np.column_stack([np.interp(grid, t, positions[idx, j]) for j in range(6)])
        f, psd = welch(np.gradient(q, 1 / fps, axis=0), fs=fps, nperseg=min(256, len(q)), axis=0)
        mode = labels[idx[0]][0]
        duration[mode] += grid[-1]
        counts[mode] += 1
        power[mode] += grid[-1] * psd[f >= 3].sum(axis=0) * (f[1] - f[0])
    return {m: dict(segments=counts[m], duration_s=duration[m],
                    rms_rad_s=np.sqrt(power[m] / duration[m]).tolist()) for m in power}


def measured_streams(path):
    data = defaultdict(dict)
    sample_file = path / 'samples.jsonl'
    if not sample_file.exists():
        return {}
    with sample_file.open() as src:
        for line in src:
            if 'arm_state/' not in line:
                continue
            s = json.loads(line)['sample']
            name = s['stream']
            if name in ('arm_state/left', 'arm_state/right'):
                data[name.split('/')[1]][s['aligned_timestamp_ns']] = s['position']
    result = {}
    for side, rows in data.items():
        times = sorted(rows)
        result[side] = (np.asarray(times) / 1e9, np.array([rows[t] for t in times]))
    return result


def physical_metrics(times, commands, labels, measured, fps):
    gap_ms = np.diff(times) * 1000
    indices = np.flatnonzero(gap_ms > 100)
    accels, errors = [], []
    flips = np.zeros(6)
    duration = 0.
    for idx in runs(times, labels):
        if len(idx) < 4:
            continue
        t = times[idx]
        grid = t[0] + np.arange(int((t[-1] - t[0]) * fps) + 1) / fps
        if len(grid) < 4:
            continue
        q = np.column_stack([np.interp(grid, t, commands[idx, j]) for j in range(6)])
        vel = np.gradient(q, 1 / fps, axis=0)
        duration += grid[-1] - grid[0]
        for j in range(6):
            signs = np.sign(vel[np.abs(vel[:, j]) > .03, j])
            flips[j] += np.count_nonzero(np.diff(signs))

    # Include physical motion during inference pauses. Split only on missing feedback.
    mt, mq = measured
    lo = np.searchsorted(mt, times[0])
    hi = np.searchsorted(mt, times[-1], side='right')
    lags = np.arange(0., .401, .01)
    lag_acks = 0
    for idx in np.split(np.arange(lo, hi), np.flatnonzero(np.diff(mt[lo:hi]) > .1) + 1):
        if len(idx) < 4:
            continue
        t = mt[idx]
        grid = t[0] + np.arange(int((t[-1] - t[0]) * fps) + 1) / fps
        if len(grid) >= 5:
            m = np.column_stack([np.interp(grid, t, mq[idx, j]) for j in range(6)])
            accels.append(np.abs(np.gradient(np.gradient(m, 1/fps, axis=0), 1/fps, axis=0))[2:-2])
        # Fixed common support for every lag estimate.
        keep = (times >= t[0]) & (times + lags[-1] <= t[-1])
        if keep.sum() < 4 or np.max(np.ptp(commands[keep], axis=0)) < 1e-4:
            continue
        lag_acks += int(keep.sum())
        errors.append([np.sum((np.column_stack([np.interp(times[keep]+lag, t, mq[idx,j])
                       for j in range(6)]) - commands[keep])**2) for lag in lags])
    return dict(gaps_over_100ms=len(indices), gaps_over_300ms=int(np.sum(gap_ms > 300)), gap_duration_s=float(gap_ms[indices].sum()/1000),
                same_mode_prompt_gaps=sum(labels[i] == labels[i+1] for i in indices),
                command_reversals_per_s=(flips/duration).tolist() if duration else None,
                measured_accel_p95_rad_s2=np.percentile(np.vstack(accels),95,axis=0).tolist() if accels else None,
                best_tracking_lag_ms=int(round(lags[np.argmin(np.sum(errors, axis=0))]*1000)) if errors else None,
                lag_windows=len(errors), lag_acks=lag_acks)


def pour_outcomes(events, meta, measured_left):
    """Measure each pour separately, including unfinished and manually skipped pours."""
    start = meta['started_ns'] if meta.get('initial_stage') == 'pour' else None
    attempts = []
    changes = [e for e in events if e['kind'] in ('stage_transition', 'stage_override')]
    for e in [*changes, dict(kind='run_end', time_ns=meta.get('ended_ns') or (events[-1]['time_ns'] if events else 0))]:
        if start is not None:
            end = e['time_ns']
            dwell = None
            if measured_left is not None:
                ts, q = measured_left
                keep = (ts >= start / 1e9) & (ts <= end / 1e9)
                t, j6 = ts[keep], q[keep, 5]
                if len(t) >= 2:
                    high = np.flatnonzero(j6 >= max(.8, j6.max() - .1))
                    spans = np.split(high, np.flatnonzero((np.diff(high) > 1) | (np.diff(t[high]) > .1)) + 1)
                    dwell = max((float(t[i[-1]] - t[i[0]]) for i in spans if len(i)), default=0.)
            automatic = (e['kind'] == 'stage_transition' and e.get('from_stage') == 'pour'
                         and e.get('to_stage') == 'place_soda_and_cup' and e.get('reason', '').startswith('L_J6 back from'))
            attempts.append(dict(natural_return=automatic, end_event=e['kind'], reason=e.get('reason'),
                                 longest_continuous_top_s=dwell))
            start = None
        if e.get('to_stage') == 'pour':
            start = e['time_ns']
    return dict(attempts=attempts, manual_stage_changes=sum(e['kind']=='stage_override' for e in changes),
                timeout_alarms=sum(e['kind']=='stage_alarm' and e.get('code')=='pour_top_timeout' for e in events))


def analyze(path):
    meta = read_rollout(path)
    events, streams, sent = load_rollout(path)
    modes = request_modes(events)
    observations = {e['request_id']: e['prompt'] for e in events if e['kind']=='policy_observation'}
    measured = measured_streams(path)
    arms = {}
    fps = meta['settings']['fps']
    for side, acks in streams.items():
        if not acks:
            continue
        times = np.array([e['ack_ns'] / 1e9 for e in acks])
        labels, targets = [], []
        for e in acks:
            cx = e['context']
            rid = cx['request_id']
            labels.append((modes.get(rid, 'sync'), observations.get(rid)))
            targets.append(sent[rid, cx['step_index'], cx.get('sample_index')]['target'][side][:6])
        commands = np.array([e['target'] for e in acks])
        arms[side] = dict(policy_hf_by_mode=hf_rms(times, np.array(targets), labels, fps),
                          command_hf_by_mode=hf_rms(times, commands, labels, fps),
                          physical=physical_metrics(times, commands, labels,
                              measured.get(side, (np.array([]), np.empty((0,6)))), fps))
    return dict(rollout=path.name, checkpoint=meta['policy'].get('checkpoint'), quality=meta['quality'],
                data_complete=meta['data_complete'], prompt=meta.get('prompt'), initial_stage=meta.get('initial_stage'),
                lift_height_m=(meta.get('lift_start') or {}).get('position_m'),
                execution_mode=meta.get('execution_mode'), actual_rtc_method=(meta.get('rtc') or {}).get('method'),
                policy_denoise_steps=meta['policy'].get('num_steps'), settings={k: meta['settings'].get(k) for k in
                ('rtc_method', 'condition_chunks','blend_chunks','pipeline_sync','track_velocity','p0_field_revision',
                 'inference_max_speed_rad_s','inference_max_accel_rad_s2','denoise_steps')},
                pour=pour_outcomes(events, meta, measured.get('left')),
                observed=arms, model_seam_disagreement=seam_disagreement(events,meta,modes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rollout', type=Path, nargs='+')
    args = parser.parse_args()
    print(json.dumps([analyze(p) for p in args.rollout], indent=2, allow_nan=False))
