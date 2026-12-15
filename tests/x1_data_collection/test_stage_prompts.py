import json

import numpy as np
import pytest

from x1_data_collection.stage_prompts import (
    arm_from_prompt,
    autofill_segments,
    build_index,
    frame_prompt,
    parse_label,
    plan_from_segments,
    project_stage_plan,
    prompt_runs,
    verdict,
)


def entry(**kw):
    base = dict(
        number=1,
        arm='both',
        task='soda_water',
        verdict='ok',
        flags=[],
        frames=100,
        stages=[
            dict(name='grasp_soda_and_cup', start=10, end=40),
            dict(name='pour_soda_water', start=40, end=70),
            dict(name='place_soda_and_cup', start=70, end=100),
        ],
    )
    base.update(kw)
    return base


def test_prompt_has_arm_prefix_and_stage():
    plan = project_stage_plan(entry())
    assert frame_prompt(plan, 20, 'whole') == (
        '[both arms] grasp the soda water with the left hand and the cup with the right hand'
    )
    assert frame_prompt(plan, 55, 'whole') == '[both arms] lift both and pour the soda water into the cup'
    assert frame_prompt(plan, 85, 'whole') == (
        '[both arms] place the cup on the tray, put the soda water back on the left, and return'
    )


def test_frames_outside_stages_use_nearest_stage():
    plan = project_stage_plan(entry())
    assert frame_prompt(plan, 0, 'w').endswith('with the right hand')
    assert frame_prompt(plan, 99, 'w').endswith('and return')


def test_defective_or_missing_segmentation_keeps_whole_prompt():
    assert project_stage_plan(entry(verdict='check')) is None
    assert project_stage_plan(entry(verdict='exclude')) is None
    assert project_stage_plan(entry(stages=[])) is None
    assert project_stage_plan(None) is None
    assert project_stage_plan(entry(verdict='check'), use_flagged=True) is not None
    plan = project_stage_plan(entry(verdict='check'))
    whole = 'Pour the soda water into the cup using both arms.'
    assert frame_prompt(plan, 20, whole) == whole


def test_prompt_runs_cover_clip_exactly():
    plan = project_stage_plan(entry())
    runs = prompt_runs(plan, 5, 80, 'w')
    assert runs[0][0] == 0 and runs[-1][1] == 75
    assert all(a[1] == b[0] for a, b in zip(runs, runs[1:]))
    assert [r[2] for r in runs] == [
        '[both arms] grasp the soda water with the left hand and the cup with the right hand',
        '[both arms] lift both and pour the soda water into the cup',
        '[both arms] place the cup on the tray, put the soda water back on the left, and return',
    ]
    assert all(p.isascii() for _, _, p in runs)


def test_verdicts():
    assert verdict('one', dict(flags=['单臂示教里右臂在动'])) == 'exclude'
    assert verdict('both', dict(flags=['提示：pour_soda_water 阶段 38.0 s，偏离中位数 15.3 s 太多'])) == 'hint'
    assert verdict('both', dict(flags=['没有检测到右夹爪松开'])) == 'count'
    assert verdict('both', dict(flags=['没有检测到左夹爪松开'])) == 'count'
    assert verdict('both', dict(flags=['倒水时右臂未移到托盘中央（R_J1=-0.05）'])) == 'check'
    assert verdict('both', dict(error='x', flags=['切分失败：x'])) == 'check'
    assert verdict('both', dict(flags=[])) == 'ok'


def test_build_index_uses_source_coordinates_and_rejects_mismatch(tmp_path):
    def seg_file(path, key, source, first):
        path.write_text(json.dumps(dict(episodes={key: dict(
            source=source,
            source_first_frame=first,
            frames=50,
            flags=[],
            stages=[dict(name='pour_soda_water', start=0, end=50)],
        )})))

    conversion = tmp_path / 'c.json'
    conversion.write_text(json.dumps(dict(episodes=[
        dict(episode_index=0, source='/d/episode_a'),
        dict(episode_index=1, source='/d/episode_b'),
    ])))
    dual = tmp_path / 'd.json'
    seg_file(dual, '1', '/d/episode_b', 200)
    index = build_index(dual, conversion_json=conversion)['episodes']
    assert index['episode_b']['stages'][0]['start'] == 200 and index['episode_b']['arm'] == 'both'
    seg_file(dual, '1', '/d/episode_a', 0)
    with pytest.raises(ValueError):
        build_index(dual, conversion_json=conversion)


TIMES = np.arange(0, 100) * 33_000_000 + 1_000


def seg(a, b, quality='success', note='', stage=''):
    return dict(
        id=f'id{a}',
        start_ns=int(TIMES[a]),
        end_ns=int(TIMES[b]) if b < 100 else int(TIMES[-1]) + 1,
        quality=quality,
        note=note,
        stage=stage,
    )


def test_parse_label():
    assert parse_label('grasp_soda_and_cup') == ('grasp_soda_and_cup', None)
    assert parse_label('pour_soda_water') == ('pour_soda_water', None)
    assert parse_label('place_soda_and_cup') == ('place_soda_and_cup', None)
    assert parse_label('抓取') is None and parse_label('') is None and parse_label('pour_soda_water 2') is None


def test_plan_from_segments_is_strict():
    plan = plan_from_segments(
        [
            seg(0, 40, stage='grasp_soda_and_cup'),
            seg(40, 70, stage='pour_soda_water'),
            seg(70, 100, stage='?'),
        ],
        TIMES,
        'both',
    )
    assert [s['start'] for s in plan['stages']] == [0, 40] and plan['strict']
    assert frame_prompt(plan, 50, 'whole') == '[both arms] lift both and pour the soda water into the cup'
    assert frame_prompt(plan, 80, 'whole') == 'whole'
    assert plan_from_segments([seg(0, 100, stage='抓取')], TIMES, 'both') is None


def test_arm_from_prompt():
    assert arm_from_prompt('Pour the soda water into the cup using both arms.') == 'both'
    assert arm_from_prompt('Pick up the cup using one arm.') == 'one'


def test_autofill_splits_keeps_quality_and_covers_everything():
    e = entry_for_autofill()
    out = autofill_segments([seg(0, 100, quality='suboptimal', note='n')], e, TIMES, fine=False)
    assert [s['stage'] for s in out] == ['grasp_soda_and_cup', 'pour_soda_water', 'place_soda_and_cup']
    assert all(s['quality'] == 'suboptimal' and s['note'] == 'n' for s in out)
    assert out[0]['id'] == 'id0' and len({s['id'] for s in out}) == 3
    assert all(a['end_ns'] == b['start_ns'] for a, b in zip(out, out[1:]))
    assert out[0]['start_ns'] == int(TIMES[0]) and out[-1]['end_ns'] == int(TIMES[-1]) + 1


def test_autofill_partial_segment_and_empty_error():
    e = entry_for_autofill()
    only = autofill_segments([seg(45, 100)], e, TIMES, fine=False)
    assert [s['stage'] for s in only] == ['pour_soda_water', 'place_soda_and_cup']
    with pytest.raises(ValueError):
        autofill_segments([seg(0, 100)], dict(stages=[]), TIMES)


def entry_for_autofill():
    return dict(
        arm='both',
        task='soda_water',
        stages=[
            dict(name='grasp_soda_and_cup', start=0, end=30),
            dict(name='pour_soda_water', start=30, end=65),
            dict(name='place_soda_and_cup', start=65, end=100),
        ],
    )
