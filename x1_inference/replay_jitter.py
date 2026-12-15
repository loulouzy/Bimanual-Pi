"""Counterfactual replay at recorded switch and ACK times. All input files are read-only."""
import json
from collections import Counter
import numpy as np
from scipy.signal import welch

from .chunk_trajectory import TrackingReference, condition_chunk, fuse_rows, joint_columns
from .core import PredictionRejected, defaults, inference_motion_limits, models, validate_actions, validate_execution_chunk
from .motion_analysis import load_rollout, metrics
from .motion_worker import new_planner
from .tracking_planner import MovingEndpointStep
from .rtc import Chunk
from .rollout_acceptance import hf_rms, request_modes, seam_disagreement


def hf_fraction(q, fps):
    f, power = welch(np.gradient(q, 1 / fps, axis=0), fs=fps, nperseg=len(q), axis=0)
    return float(np.median(power[f >= 3].sum(axis=0) / np.maximum(power[f > .2].sum(axis=0), 1e-12)))


def replay(path):
    meta = json.loads((path / 'rollout.json').read_text())
    settings = dict(defaults(), **meta['settings'])
    dimension, side, sides = meta['dimension'], meta['policy_side'], meta['sides']
    fps = settings['fps']
    cols = joint_columns(dimension)
    events, streams, sent = load_rollout(path)
    arms = models()
    limits = inference_motion_limits(meta['robot_config'], settings)
    counters = Counter()
    hf_before, hf_after, fit, seams_before, seams_after = [], [], [], [], []
    chunks, switches, requests, refs = {}, {}, {}, {}
    previous = None
    modes = request_modes(events)
    prompts = {e['request_id']: e['prompt'] for e in events if e['kind'] == 'policy_observation'}
    cold_first_samples = {}
    for e in events:
        rid = e.get('request_id')
        kind = e['kind']
        if kind == 'policy_response':
            raw = np.asarray(e['result']['actions'])
            counters['chunks'] += 1
            try:
                rows, report = condition_chunk(raw, dimension, side)
            except PredictionRejected:
                counters['invalid_responses'] += 1
                continue
            if len(rows) >= 4:
                hf_before.append(hf_fraction(raw[:len(rows), cols], fps))
                hf_after.append(hf_fraction(rows[:, cols], fps))
            fit.append(report['max_fit_delta_rad'])
            counters['truncated'] += len(rows) < len(raw)
            counters['repaired_values'] += report['repaired_values']
            counters['remaining_steps_above_0.1'] += int((np.abs(np.diff(rows[:, cols], axis=0)) > .1).sum())
            chunks[rid] = rows
        elif kind == 'rtc_request':
            requests[rid] = e
        elif kind in ('rtc_fallback', 'rtc_prompt_change', 'execution_mode_change', 'rtc_underrun'):
            previous = None
        elif kind == 'rtc_switch':
            start, tick = e['first_row'], e['tick']
            origin = e['timeline_start']
            if rid not in chunks:
                previous = None
                continue
            rows = chunks[rid]
            # Use only the window certified in the recording. A cut can shorten it further.
            checked = rows[start:start + e['rows']]
            if not len(checked):
                previous = None
                counters['expired_after_cut'] += 1
                continue
            try:
                checked = _validate(checked, dimension, side, sides, arms, settings)
            except PredictionRejected:
                counters['invalid_recorded_windows'] += 1
                previous = None
                continue
            if (previous is not None and e['junction'] is not None and not e['cold_start']
                    and previous.first_row <= tick - 1 - previous.obs_tick
                    and tick - previous.obs_tick < previous.valid_rows):
                old_row = previous.actions[tick - 1 - previous.obs_tick]
                freeze = requests[rid]['delay'] - (tick - requests[rid]['obs_tick'])
                checked = fuse_rows(previous, tick, checked, freeze)
                try:
                    checked = _validate(checked, dimension, side, sides, arms, settings)
                    if np.abs(np.diff(np.vstack((old_row, checked))[:, cols], axis=0)).max() > .1 + 1e-9:
                        raise PredictionRejected('融合轨迹关节步长超过 0.1 rad')
                except PredictionRejected:
                    counters['invalid_fused_windows'] += 1
                    previous = None
                    continue
                seams_before.append(e['junction'])
                seams_after.append(float(np.max(np.abs((checked[0] - old_row)[cols]))))
            full = rows.copy()
            full[start:start + len(checked)] = checked
            previous = Chunk(rid, full, 0, origin, tick, start, start + len(checked))
            if e['cold_start']:
                cold_first_samples[rid] = None
            switches[rid] = start
            refs[rid] = TrackingReference(checked, fps)
    # Replay each recorded ACK with its fresh measured position for lead limiting.
    # Large recorded gaps restart both alternatives from the same recorded previous command.
    planner_report = {}
    for arm, acks in streams.items():
        if not acks:
            continue
        offset = 6 if arm == 'right' and dimension == 14 else 0
        last_ns = None
        errors = {'position_only': [], 'tracking': []}
        failures = Counter()
        moving_endpoint_steps = 0
        times, recorded_goals, tracked_goals, commands, labels = [], [], [], [], []
        for ack in acks:
            rid, index = (ack['context'][key] for key in ('request_id', 'step_index'))
            if rid not in refs:
                if rid in requests or rid not in chunks:
                    last_ns = None
                    continue
                prefix = chunks[rid][:settings['execute_steps']]
                try:
                    valid = _validate(prefix, dimension, side, sides, arms, settings)
                except PredictionRejected:
                    last_ns = None
                    continue
                refs[rid] = TrackingReference(valid, fps)
            ref = refs[rid]
            i = index - switches.get(rid, 0)
            if not 0 <= i < len(ref.rows):
                last_ns = None
                continue
            dt = ack['sample_dt_s']
            if last_ns is None or ack['ack_ns'] - last_ns > 100_000_000:
                planners = {k: new_planner(ack['previous_command'], limits, arms[arm].limits) for k in errors}
            last_ns = ack['ack_ns']
            measured = np.asarray(ack['measured_before_rpc'])
            lead = settings['max_target_delta_rad']
            sl = slice(offset, offset + 6)
            sample = ack['context'].get('sample_index')
            send_fps = round(1 / dt)
            fraction = 0 if sample is None else (sample * fps % send_fps) / send_fps
            if rid in cold_first_samples:
                if cold_first_samples[rid] is None:
                    cold_first_samples[rid] = sample
                if sample == cold_first_samples[rid]:
                    fraction = 0
            p, v, a = ref.sample(i, fraction, send_fps)
            pos = ref.rows[i, ref.cols][sl].copy()
            if i + 1 < len(ref.rows):
                pos += fraction * (ref.rows[i + 1, ref.cols][sl] - pos)
            times.append(last_ns / 1e9)
            labels.append((modes.get(rid, 'sync'), prompts.get(rid)))
            key = (rid, index, sample)
            recorded_goals.append(sent[key]['target'][arm][:6])
            tracked_goals.append(p[sl])
            for kind, planner in planners.items():
                try:
                    goal = p[sl] if kind == 'tracking' else pos
                    goal = np.clip(goal, measured - lead, measured + lead)
                    if kind == 'tracking':
                        clipped = goal != p[sl]
                        step = planner.propose_tracking(goal, dt, np.where(clipped, 0., v[sl]), np.where(clipped, 0., a[sl]))
                    else:
                        step = planner.propose(goal, dt)
                    if isinstance(step, MovingEndpointStep):
                        moving_endpoint_steps += 1
                    planner.commit(step)
                except (RuntimeError, ValueError):
                    failures[kind] += 1
                errors[kind].append(np.mean((planner.position - pos)**2))
            commands.append(planners['tracking'].position.copy())
        planner_report[arm] = {k: dict(samples=len(v), planner_rejections=failures[k],
                                      rms_to_current_reference_rad=float(np.sqrt(np.mean(v))) if v else None) for k,v in errors.items()}
        planner_report[arm]['tracking']['moving_endpoint_steps'] = moving_endpoint_steps
        if len(times) >= 8:
            # Removed ACKs and phase changes leave holes in the matched trace.
            # Do not count a simulated hold-and-release across a hole as high-frequency motion.
            gaps = [(before - times[0], after - times[0]) for before, after in zip(times, times[1:])
                    if after - before > .1]
            for label, signal in [('recorded_policy', recorded_goals), ('replayed_policy', tracked_goals),
                                  ('replayed_command', commands)]:
                planner_report[arm][label] = dict(by_mode=hf_rms(np.asarray(times), np.asarray(signal), labels, fps))
                if len({mode for mode, _ in labels}) == 1:
                    # Historical replay_split.py explicitly requests just one mode.
                    axes = metrics(times, signal, fps, exclude=gaps)['raw']
                    planner_report[arm][label].update(hf_fraction_by_axis=[r['hf_velocity_fraction'] for r in axes],
                        max_speed_reversals_per_s=max(r['speed_reversals_per_s'] for r in axes))
    return dict(rollout=path.name, counts=dict(counters), comparable_hf_chunks=len(hf_after),
                median_chunk_hf_before=float(np.median(hf_before)) if hf_before else None,
                median_chunk_hf_after=float(np.median(hf_after)) if hf_after else None,
                max_fit_delta_rad=max(fit, default=None), matched_rtc_switches=len(seams_after),
                junction_p90_before_rad=float(np.percentile(seams_before, 90)) if seams_before else None,
                junction_p90_after_rad=float(np.percentile(seams_after, 90)) if seams_after else None,
                model_seam_disagreement=seam_disagreement(events, meta, modes),
                planner=planner_report)


def _validate(rows, dimension, side, sides, arms, settings):
    rows = validate_actions(rows, dimension, arms, side, gripper_tolerance=settings['gripper_tolerance'],
                            joint_limit_tolerance=settings['joint_limit_tolerance'],
                            joint_limit_inset=settings['joint_limit_inset'])
    validate_execution_chunk(rows, rows[0], sides, dimension, side, arms, settings, execute_steps=len(rows))
    return rows
