import numpy as np

from x1_inference.stage_tracker import STAGES, StageTracker

FPS = 30


def episode(
    duration_s=32.0,
    left_grasp=(3.0, 9.0),
    right_grasp=(3.5, 8.0),
    left_hold=0.30,
    right_hold=0.34,
    pour_peak=1.68,
    pour_recover=True,
    include_releases=True,
):
    """Synthetic 14-D measured observation.state stream matching the 40 real pouring soda water demos."""
    t = np.arange(int(round(duration_s * FPS))) / FPS
    s = np.zeros((len(t), 14))
    l_open, l_close = left_grasp
    r_open, r_close = right_grasp

    # Left gripper (soda water bottle/can, measured hold ~0.21..0.38)
    s[(t >= l_open) & (t < l_close), 6] = 0.85
    s[t >= l_close, 6] = left_hold

    # Right gripper (deformable plastic cup, measured hold ~0.24..0.46)
    s[(t >= r_open) & (t < r_close), 13] = 0.88
    s[t >= r_close, 13] = right_hold

    # Pouring: both converge near center tray, left wrist rolls positive on L_J6
    s[(t >= 11.5) & (t < 22.5), 0] = -0.40
    s[(t >= 11.5) & (t < 27.0), 7] = 0.40
    up = np.clip((t - 12.5) / 6.0, 0.0, 1.0)
    if pour_recover:
        down = np.clip((t - 20.0) / 2.0, 0.0, 1.0)
        s[:, 5] = pour_peak * up * (1.0 - down)
    else:
        s[:, 5] = pour_peak * up

    # Place & release: cup on center tray (R_J1 >= 0.15), soda water back on left (L_J1 >= -0.18)
    s[t >= 23.0, 0] = 0.05
    if include_releases:
        s[(t >= 24.5) & (t < 27.0), 13] = 0.88
        s[(t >= 25.5) & (t < 28.0), 6] = 0.78
    return s


def run(states, **kwargs):
    tracker = StageTracker(**kwargs)
    stages = []
    for state in states:
        tracker.update(state)
        stages.append(tracker.stage)
    return tracker, stages


def test_full_3_stage_sequence_and_dual_release():
    tracker, stages = run(episode())
    assert STAGES == ('grasp_soda_and_cup', 'pour_soda_water', 'place_soda_and_cup')
    assert [h[2] for h in tracker.history] == ['pour_soda_water', 'place_soda_and_cup']
    assert tracker.left_grasped and tracker.right_grasped
    assert tracker.left_released and tracker.right_released and tracker.both_released
    pour_tick = tracker.history[0][0]
    place_tick = tracker.history[1][0]
    assert 8.9 * FPS <= pour_tick <= 9.5 * FPS
    assert 21.0 * FPS <= place_tick <= 22.5 * FPS


def test_order_agnostic_parallel_grasp_barrier():
    # Left grasps first at 6.5 s, right grasps later at 10.0 s -> pour starts after 10.0 s
    tr_lfirst, _ = run(episode(left_grasp=(2.0, 6.5), right_grasp=(5.0, 10.0)))
    assert [h[2] for h in tr_lfirst.history] == ['pour_soda_water', 'place_soda_and_cup']
    assert 9.9 * FPS <= tr_lfirst.history[0][0] <= 10.5 * FPS

    # Right grasps first at 6.0 s, left grasps later at 9.5 s -> pour starts after 9.5 s
    tr_rfirst, _ = run(episode(left_grasp=(4.0, 9.5), right_grasp=(2.0, 6.0)))
    assert [h[2] for h in tr_rfirst.history] == ['pour_soda_water', 'place_soda_and_cup']
    assert 9.4 * FPS <= tr_rfirst.history[0][0] <= 10.0 * FPS


def test_gentle_cup_hold_and_prompt_formatting():
    tr, _ = run(episode(left_hold=0.37, right_hold=0.46))
    assert [h[2] for h in tr.history] == ['pour_soda_water', 'place_soda_and_cup']
    assert tr.both_released
    assert StageTracker().prompt() == (
        '[both arms] grasp the soda water with the left hand and the cup with the right hand'
    )
    assert tr.prompt() == (
        '[both arms] place the cup on the tray, put the soda water back on the left, and return'
    )


def test_preopen_grippers_closing_empty_at_home_do_not_falsely_latch():
    """If an aborted run left either gripper open at t=0, closing it empty (< 0.15) at home
    must NOT prematurely latch `grasp_soda_and_cup -> pour_soda_water`."""
    s = episode()
    # Both grippers start pre-open (0.95) for 0.8 s, close empty (0.02) until 2.5 s, then genuinely grasp
    s[:int(0.8 * FPS), 6] = 0.95
    s[:int(0.8 * FPS), 13] = 0.95
    s[int(0.8 * FPS):int(2.5 * FPS), 6] = 0.02
    s[int(0.8 * FPS):int(2.5 * FPS), 13] = 0.02
    tracker, _ = run(s)
    pour_tick = tracker.history[0][0]
    assert pour_tick / FPS >= 8.8, f'premature pour_soda_water transition at t={pour_tick / FPS:.2f}s'


def test_regrasp_clears_latch_until_second_close():
    """If left arm opens again to adjust grip before right arm finishes, left latch clears cleanly."""
    s = episode(left_grasp=(2.0, 5.0), right_grasp=(6.0, 9.0))
    # Left re-opens at 6.5 s and re-closes at 10.5 s -> pour must wait for 10.5 s
    s[int(6.5 * FPS):int(10.5 * FPS), 6] = 0.86
    tracker, _ = run(s)
    pour_tick = tracker.history[0][0]
    assert pour_tick / FPS >= 10.4, f'expected pour wait for left re-grasp, got {pour_tick / FPS:.2f}s'


def test_pour_top_timeout_strict_vs_relaxed():
    # 1. Strict plateau mode: wobbling J6 resets plateau timer and stays in pour_soda_water
    strict = StageTracker(fps=FPS, pour_top_timeout_s=6.0, pour_relaxed_timeout=False)
    strict._go('pour_soda_water', 'test')
    st = np.zeros(14)
    st[6], st[13] = 0.30, 0.34
    for i in range(FPS * 10):
        st[5] = 1.60 if (i // (FPS * 2)) % 2 == 0 else 1.38
        assert strict.update(st) is None
    assert strict.stage == 'pour_soda_water'

    # 2. Relaxed cumulative mode: J6 >= 1.1 rad cumulative 6.0 s fires pour_top_timeout
    relaxed = StageTracker(fps=FPS, pour_top_timeout_s=6.0, pour_relaxed_timeout=True)
    relaxed._go('pour_soda_water', 'test')
    fired = None
    for i in range(FPS * 8):
        st[5] = 1.60 if (i // 30) % 2 == 0 else 1.25
        tr = relaxed.update(st)
        if tr is not None:
            fired = (i + 1, tr)
            break
    assert fired is not None and fired[0] == FPS * 6
    assert fired[1][2] == 'place_soda_and_cup' and fired[1][3] == 'pour_top_timeout'
