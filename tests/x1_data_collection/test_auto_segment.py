import json
import os
import sys

import numpy as np
import pytest

from x1_data_collection import auto_segment as seg
from x1_data_collection.stage_prompts import (
    SODA_WATER_STAGE_SENTENCE,
    build_index,
    frame_prompt,
    parse_label,
    plan_from_segments,
    project_stage_plan,
    stage_prompt,
    verdict,
)

FPS = 30


def synthetic_soda_water(
    duration_s=32.0,
    left_grasp=(3.0, 9.0),
    right_grasp=(3.5, 8.0),
    right_hold_grip=0.33,
    left_twitch=False,
    right_twitch=False,
    left_regrasp=False,
    right_regrasp=False,
    right_preclose_pause=False,
    include_pour=True,
    pour_recover=True,
    pour_peak=1.72,
    pour_r_j1=0.40,
    include_left_grasp=True,
    include_right_grasp=True,
    include_right_release=True,
    include_left_release=True,
    right_release_unclosed=False,
    left_release_unclosed=False,
    left_release_peak=0.80,
    right_release_r_j1=0.40,
    left_release_l_j1=0.05,
):
    """A compact 32 s synthetic dual-arm soda-water demo matching the real 40-episode geometry."""
    t = np.arange(int(round(duration_s * FPS))) / FPS
    a = np.zeros((len(t), 14))

    # Optional brief pre-reach twitches (< MIN_PULSE_S = 0.4 s)
    if left_twitch:
        a[(t >= 0.4) & (t < 0.65), seg.L_GRIP] = 0.80
    if right_twitch:
        a[(t >= 0.5) & (t < 0.75), seg.R_GRIP] = 0.85

    # Left grasp (soda-water bottle/can, closes to 0.0)
    if include_left_grasp:
        l_open, l_close = left_grasp
        if left_regrasp:
            a[(t >= l_open) & (t < l_open + 2.0), seg.L_GRIP] = 0.78
            a[(t >= l_open + 2.5) & (t < l_close), seg.L_GRIP] = 0.86
        else:
            a[(t >= l_open) & (t < l_close), seg.L_GRIP] = 0.84

    # Right grasp (deformable plastic cup, closes to right_hold_grip ~0.23..0.46)
    r_rel_start = 24.5
    if include_right_grasp:
        r_open, r_close = right_grasp
        if right_regrasp:
            a[(t >= r_open) & (t < r_open + 1.8), seg.R_GRIP] = 0.82
            a[(t >= r_open + 1.8) & (t < r_open + 2.4), seg.R_GRIP] = 0.35
            a[(t >= r_open + 2.4) & (t < r_close), seg.R_GRIP] = 0.65
        elif right_preclose_pause:
            a[(t >= r_open) & (t < r_close - 1.5), seg.R_GRIP] = 0.88
            a[(t >= r_close - 1.5) & (t < r_close), seg.R_GRIP] = 0.58
        else:
            a[(t >= r_open) & (t < r_close), seg.R_GRIP] = 0.86
        a[(t >= r_close) & (t < r_rel_start), seg.R_GRIP] = right_hold_grip

    # Pouring: both move to center; left wrist rolls positive on L_J6
    a[(t >= 11.5) & (t < 22.5), seg.L_J1] = -0.42
    a[(t >= 11.5) & (t < 27.0), seg.R_J1] = pour_r_j1
    if include_pour:
        up = np.clip((t - 12.5) / 6.5, 0.0, 1.0)
        if pour_recover:
            down = np.clip((t - 20.5) / 2.0, 0.0, 1.0)
            a[:, seg.L_J6] = pour_peak * up * (1.0 - down)
        else:
            a[:, seg.L_J6] = pour_peak * up

    # Place & release: cup on center tray (R_J1 > 0.15), soda back on left (L_J1 > -0.18)
    a[t >= 23.0, seg.L_J1] = left_release_l_j1
    a[(t >= 23.5) & (t < 27.5), seg.R_J1] = right_release_r_j1
    if include_right_release:
        if right_release_unclosed:
            a[t >= r_rel_start, seg.R_GRIP] = 0.88
        else:
            a[(t >= r_rel_start) & (t < 27.0), seg.R_GRIP] = 0.88
    elif include_right_grasp:
        a[t >= r_rel_start, seg.R_GRIP] = right_hold_grip

    if include_left_release:
        if left_release_unclosed:
            a[t >= 25.5, seg.L_GRIP] = left_release_peak
        else:
            a[(t >= 25.5) & (t < 28.0), seg.L_GRIP] = left_release_peak

    return a


def test_dual_3_stages_order_and_clean_flags():
    r = seg.segment_episode(synthetic_soda_water())
    assert [s['name'] for s in r['stages']] == list(seg.COARSE)
    assert len(r['stages']) == 3
    bounds = [s['start'] for s in r['stages']] + [r['stages'][-1]['end']]
    assert bounds == sorted(bounds) and all(a < b for a, b in zip(bounds[:-1], bounds[1:]))
    assert bounds[0] == 0 and bounds[-1] == 32 * FPS
    assert 8.8 * FPS <= r['events']['both_grasped'] <= 9.2 * FPS
    assert r['metrics']['grasp_order'] == 'right_first'
    assert r['metrics']['right_release_found'] is True
    assert r['metrics']['left_release_found'] is True
    flags = seg.flag_episodes({0: r})[0]
    assert not seg.hard(flags) and flags == []


def test_flipped_parallel_grasp_order_uses_causal_two_latch_barrier():
    # Left closes first at 7.5 s, right closes later at 10.5 s -> boundary must be 10.5 s
    r_lfirst = seg.segment_episode(synthetic_soda_water(left_grasp=(2.5, 7.5), right_grasp=(6.0, 10.5)))
    assert r_lfirst['metrics']['grasp_order'] == 'left_first'
    assert 10.3 * FPS <= r_lfirst['events']['both_grasped'] <= 10.7 * FPS
    assert not seg.hard(seg.flag_episodes({0: r_lfirst})[0])

    # Right closes first at 7.0 s, left closes later at 10.0 s -> boundary must be 10.0 s
    r_rfirst = seg.segment_episode(synthetic_soda_water(left_grasp=(4.0, 10.0), right_grasp=(3.0, 7.0)))
    assert r_rfirst['metrics']['grasp_order'] == 'right_first'
    assert 9.8 * FPS <= r_rfirst['events']['both_grasped'] <= 10.2 * FPS
    assert not seg.hard(seg.flag_episodes({0: r_rfirst})[0])


def test_twitches_regrasps_gentle_cup_hold_and_narrow_or_unclosed_releases():
    # Gentle cup hold (0.46), L re-grasp, R re-grasp, narrow L release (0.47)
    r1 = seg.segment_episode(synthetic_soda_water(
        right_hold_grip=0.46,
        left_twitch=True,
        right_twitch=True,
        left_regrasp=True,
        right_regrasp=True,
        left_release_peak=0.47,
    ))
    assert 8.8 * FPS <= r1['events']['both_grasped'] <= 9.2 * FPS
    assert r1['metrics']['left_release_found'] is True
    assert r1['metrics']['right_release_found'] is True
    assert not seg.hard(seg.flag_episodes({0: r1})[0])

    # Pre-close pause at 0.58 and unclosed tail releases
    r2 = seg.segment_episode(synthetic_soda_water(
        right_preclose_pause=True,
        right_release_unclosed=True,
        left_release_unclosed=True,
    ))
    assert 8.8 * FPS <= r2['events']['both_grasped'] <= 9.2 * FPS
    assert r2['metrics']['left_release_found'] is True
    assert r2['metrics']['right_release_found'] is True
    assert not seg.hard(seg.flag_episodes({0: r2})[0])


def test_flags_distinguish_hard_defects_count_only_and_soft_hints():
    bad_pour_r = seg.segment_episode(synthetic_soda_water(pour_r_j1=-0.05))
    bad_place_cup = seg.segment_episode(synthetic_soda_water(right_release_r_j1=-0.10))
    bad_place_soda = seg.segment_episode(synthetic_soda_water(left_release_l_j1=-0.45))
    no_r_rel = seg.segment_episode(synthetic_soda_water(include_right_release=False))
    no_l_rel = seg.segment_episode(synthetic_soda_water(include_left_release=False))
    tight_cup = seg.segment_episode(synthetic_soda_water(right_hold_grip=0.10))

    flags = seg.flag_episodes({
        0: bad_pour_r, 1: bad_place_cup, 2: bad_place_soda,
        3: no_r_rel, 4: no_l_rel, 5: tight_cup,
    })

    assert seg.hard(flags[0]) and any('托盘中央' in f for f in flags[0])
    assert verdict('both', dict(flags=flags[0])) == 'check'

    assert seg.hard(flags[1]) and any('未在托盘上方' in f for f in flags[1])
    assert verdict('both', dict(flags=flags[1])) == 'check'

    assert seg.hard(flags[2]) and any('未回到左侧' in f for f in flags[2])
    assert verdict('both', dict(flags=flags[2])) == 'check'

    assert seg.hard(flags[3]) and verdict('both', dict(flags=flags[3])) == 'count'
    assert seg.hard(flags[4]) and verdict('both', dict(flags=flags[4])) == 'count'

    assert not seg.hard(flags[5]) and any(f.startswith('提示：') for f in flags[5])
    assert verdict('both', dict(flags=flags[5])) == 'hint'


@pytest.mark.parametrize('kw,msg', [
    (dict(include_pour=False), '倒苏打水翻转'),
    (dict(pour_recover=False), '没有回落'),
    (dict(include_left_grasp=False), '左夹爪抓取闭合'),
    (dict(include_right_grasp=False), '右夹爪抓杯闭合'),
])
def test_missing_landmarks_raise_segment_error_with_partial(kw, msg):
    with pytest.raises(seg.SegmentError, match=msg) as exc_info:
        seg.segment_episode(synthetic_soda_water(**kw))
    assert isinstance(exc_info.value.partial, dict)


def test_build_index_rejects_one_arm_for_soda_water(tmp_path):
    dummy = tmp_path / 'one.json'
    dummy.write_text('{}')
    with pytest.raises(ValueError, match='仅支持双臂'):
        build_index(one_json=dummy, task='soda_water')


def test_lerobot_loader_filters_only_dual_soda_water_and_keeps_existing_output(tmp_path):
    pd = pytest.importorskip('pandas')
    pytest.importorskip('pyarrow')
    data = tmp_path / 'data' / 'chunk-000'
    meta = tmp_path / 'meta'
    data.mkdir(parents=True)
    meta.mkdir()
    prompts = [
        'Pick and place a test block using one arm.',
        'Fold the towel using both arms.',
        'Pour the soda water into the cup using both arms.',
        '[both arms] ' + SODA_WATER_STAGE_SENTENCE['both']['pour_soda_water'],
    ]
    (meta / 'tasks.jsonl').write_text(''.join(json.dumps({'task_index': i, 'task': p}) + '\n' for i, p in enumerate(prompts)))
    rows = [
        {'episode_index': 0, 'task': prompts[0], 'source': '/d/ep0'},
        {'episode_index': 1, 'task': prompts[1], 'source': '/d/ep1'},
        {'episode_index': 2, 'task': prompts[2], 'source': '/d/ep2'},
        {'episode_index': 3, 'task': prompts[2], 'source': '/d/ep3'},
    ]
    for i in range(len(prompts)):
        pd.DataFrame({'action': [[0.] * 14], 'task_index': [i]}).to_parquet(data / f'episode_{i:06d}.parquet')
    (tmp_path / 'x1_editor_conversion.json').write_text(json.dumps({'episodes': rows}))

    both_eps, kind = seg.load_episodes(tmp_path)
    assert kind == 'lerobot' and set(both_eps) == {2, 3}

    for i in (2, 3):
        (data / f'episode_{i:06d}.parquet').unlink()
    out = tmp_path / 'prev'
    out.mkdir()
    (out / 'segments.json').write_text('keep')
    seg.main(['--root', str(tmp_path), '--out', str(out)])
    assert (out / 'segments.json').read_text() == 'keep'


def test_raw_loader_and_stage_prompt_index_roundtrip_and_strict_labels(tmp_path):
    raw_root = tmp_path / 'x1_soda_water'
    ep = raw_root / 'episode_20261211_000001_aaaaaaaa'
    ep.mkdir(parents=True)
    act = synthetic_soda_water()
    (ep / 'episode.json').write_text(json.dumps(dict(
        status='complete', usable=True, sides=['left', 'right'], fps=FPS,
        task='Pour the soda water into the cup using both arms.',
    )))
    with (ep / 'frames.jsonl').open('w') as handle:
        for i, row in enumerate(act):
            handle.write(json.dumps(dict(frame_index=i, action=row.tolist())) + '\n')

    # Unusable episode must be skipped by default
    bad = raw_root / 'episode_20261211_000002_bbbbbbbb'
    bad.mkdir(parents=True)
    (bad / 'episode.json').write_text(json.dumps(dict(
        status='complete', usable=False, sides=['left', 'right'], fps=FPS,
        task='Pour the soda water into the cup using both arms.',
    )))

    out = tmp_path / 'out'
    index_out = raw_root / 'auto_segment_index.json'
    seg.main(['--root', str(raw_root), '--out', str(out), '--write-index', str(index_out)])
    seg_json = out / 'segments.json'
    assert seg_json.is_file() and (out / 'report.md').is_file() and (out / 'summary.csv').is_file()
    assert index_out.is_file()

    idx = build_index(dual_json=seg_json, task='soda_water')
    assert idx['task'] == 'soda_water'
    entry = idx['episodes'][ep.name]
    assert entry['verdict'] == 'ok' and entry['task'] == 'soda_water'
    plan = project_stage_plan(entry)
    assert frame_prompt(plan, 2 * FPS, 'whole') == stage_prompt('both', 'grasp_soda_and_cup')
    assert frame_prompt(plan, 16 * FPS, 'whole') == stage_prompt('both', 'pour_soda_water')
    assert frame_prompt(plan, 27 * FPS, 'whole') == stage_prompt('both', 'place_soda_and_cup')

    assert parse_label('pour') is None
    assert parse_label('unknown_stage') is None
    assert parse_label('grasp_soda_and_cup') == ('grasp_soda_and_cup', None)

    times = np.arange(100) * 33_000_000 + 1_000
    manual = plan_from_segments(
        [dict(start_ns=int(times[0]), end_ns=int(times[50]), stage='pour_soda_water'),
         dict(start_ns=int(times[50]), end_ns=int(times[-1]) + 1, stage='unrecognized')],
        times, 'both',
    )
    assert frame_prompt(manual, 10, 'whole') == stage_prompt('both', 'pour_soda_water')
    assert frame_prompt(manual, 80, 'whole') == 'whole'
    assert plan_from_segments(
        [dict(start_ns=int(times[0]), end_ns=int(times[50]), stage='pour_soda_water')],
        times, 'one',
    ) is None
