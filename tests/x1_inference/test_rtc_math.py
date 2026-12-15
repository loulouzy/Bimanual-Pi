import numpy as np
import pytest

from x1_inference.rtc_math import (RtcRequest, available_steps, build_reference, frozen_steps,
                                   guidance_coefficient, parse_request, soft_mask, window_report)


def request(**changes):
    value = dict(session='s', request_id=3, prev_request_id=2, k0=5, delay=4, execute=5, method='inpaint', beta=5.)
    value.update(changes)
    return RtcRequest(**value)


def raw(**changes):
    value = dict(session='abc', request_id=3, prev_request_id=2, k0=5, delay=4, execute=5, method='guided', beta=5)
    value.update(changes)
    return value


def test_parse_request_accepts_valid_and_defaults():
    parsed = parse_request(raw(), 10)
    assert parsed == RtcRequest('abc', 3, 2, 5, 4, 5, 'guided', 5.)
    first = parse_request(dict(session='abc', request_id=0, k0=0, delay=0, execute=5), 10)
    assert first.prev_request_id is None and first.method == 'inpaint' and first.beta == 5.


@pytest.mark.parametrize('change', [
    dict(session=''), dict(session=7), dict(session='x' * 65), dict(request_id=True), dict(request_id=-1),
    dict(request_id=1.5), dict(k0=11), dict(k0=-1), dict(delay=11), dict(execute=0), dict(execute=11),
    dict(method='magic'), dict(beta=0), dict(beta=51), dict(beta='5'), dict(prev_request_id='1')])
def test_parse_request_rejects_malformed_fields(change):
    with pytest.raises(ValueError):
        parse_request(raw(**change), 10)
    with pytest.raises(ValueError):
        parse_request('not a dict', 10)


def test_soft_mask_for_the_x1_chunk_h10_d4_s5():
    mask = soft_mask(10, request(k0=5, delay=4, execute=5), action_dims=14, total_dims=32)
    weights = mask[:, 0]
    assert mask.shape == (10, 32)
    assert np.all(weights[:4] == 1)
    c = (10 - 5 - 4) / (10 - 5 - 4 + 1)                                  # the single soft step, i = 4
    assert weights[4] == pytest.approx(c * (np.e ** c - 1) / (np.e - 1))
    assert 0 < weights[4] < 1 and np.all(weights[5:] == 0)
    assert np.all(mask[:, 14:] == 0), 'padded model dimensions must never be constrained'
    assert np.all(mask[:, :14] == weights[:, None])


def test_soft_mask_decays_monotonically_over_a_long_horizon():
    weights = soft_mask(50, request(k0=10, delay=4, execute=10), 14, 32)[:, 0]
    assert np.all(weights[:4] == 1) and np.all(weights[40:] == 0)
    soft = weights[4:40]
    assert np.all(soft > 0) and np.all(soft < 1) and np.all(np.diff(soft) < 0)


def test_soft_mask_never_constrains_steps_without_a_reference():
    weights = soft_mask(10, request(k0=8, delay=4, execute=2), 14, 32)[:, 0]
    assert available_steps(10, 8) == 2 and np.all(weights[2:] == 0) and np.all(weights[:2] == 1)
    assert frozen_steps(request(k0=8, delay=4), 10) == 2 and frozen_steps(request(k0=0, delay=4), 10) == 4
    assert np.all(soft_mask(10, request(k0=10, delay=4), 14, 32) == 0)


def test_explicit_blend_ends_at_the_configured_step_including_the_frozen_prefix():
    parsed = parse_request(raw(delay=7, blend_steps=12), 50)
    weights = soft_mask(50, parsed, 14, 32)[:, 0]
    assert np.all(weights[:7] == 1)
    assert np.all((weights[7:12] > 0) & (weights[7:12] < 1))
    assert np.all(weights[12:] == 0)
    with pytest.raises(ValueError, match='blend_steps'):
        parse_request(raw(blend_steps=51), 50)


def test_guidance_coefficient_is_capped_and_minimal_at_half():
    assert guidance_coefficient(0.5, 100) == pytest.approx(2.)
    assert guidance_coefficient(1.0, 5) == 5 and guidance_coefficient(0.0, 5) == 5   # diverging ends hit the cap
    assert guidance_coefficient(0.1, 5) == 5 and guidance_coefficient(0.2, 5) == pytest.approx(4.25)
    assert guidance_coefficient(0.3, 5) == pytest.approx(guidance_coefficient(0.7, 5))   # symmetric in t <-> 1-t
    for t in np.linspace(0, 1, 21):
        assert 2 - 1e-9 <= guidance_coefficient(t, 5) <= 5


def test_build_reference_shifts_the_previous_chunk_by_k0():
    prev = np.arange(10 * 4, dtype=np.float32).reshape(10, 4)
    reference = build_reference(prev, request(k0=6), 10, 4)
    assert np.array_equal(reference[:4], prev[6:]) and np.all(reference[4:] == 0)
    with pytest.raises(ValueError, match='形状'):
        build_reference(prev[:, :3], request(), 10, 4)


def test_window_report_matches_the_d_plus_s_le_h_rule():
    assert window_report(4, 5, 10) == (True, '')
    assert not window_report(7, 5, 10)[0] and not window_report(5, 6, 10)[0]
    assert window_report(5, 5, 10)[0] and window_report(9, 10, 50)[0]
