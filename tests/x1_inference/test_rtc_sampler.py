"""Needs torch: run with  .venvs/x1-openpi-inference/bin/python -m pytest tests/x1_inference/test_rtc_sampler.py"""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from x1_inference.rtc_math import RtcRequest, soft_mask
from x1_inference.rtc_policy import denoise_loop

H, D, ACTION_DIMS, BATCH = 10, 3, 2, 512


def request(method, **changes):
    value = dict(session='s', request_id=1, prev_request_id=0, k0=5, delay=4, execute=5, method=method, beta=5.)
    value.update(changes)
    return RtcRequest(**value)


def gaussian_denoiser(mean, covariance):
    """Exact flow of A ~ N(mean, covariance) over the H steps (independent per action dim).

    x_t = t*eps + (1-t)*A, E[A|x_t] = mu + (1-t) S ((1-t)^2 S + t^2 I)^-1 (x_t - (1-t) mu),
    and v = E[eps - A | x_t] = (x_t - E[A|x_t]) / t.
    """
    sigma = covariance.to(torch.float64)
    eye = torch.eye(H, dtype=torch.float64)
    mu = mean.to(torch.float64)

    def denoise(x, t):
        tt = float(t[0])
        gain = (1 - tt) * sigma @ torch.linalg.inv((1 - tt) ** 2 * sigma + tt ** 2 * eye)
        x64 = x.to(torch.float64)
        clean = mu + torch.einsum('ij,bjd->bid', gain, x64 - (1 - tt) * mu)
        return ((x64 - clean) / tt).to(x.dtype)
    return denoise


@pytest.fixture
def coupled():
    """A chunk is one random level plus small jitter: later steps strongly follow earlier ones."""
    sigma = torch.ones(H, H) + 0.05 ** 2 * torch.eye(H)
    mean = torch.zeros(1, H, 1)
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(BATCH, H, D, generator=generator)
    reference = torch.zeros(BATCH, H, D)
    reference[:, :, :ACTION_DIMS] = 1.5                      # previous chunk sat at level 1.5
    return gaussian_denoiser(mean.expand(1, H, D), sigma), noise, reference


def run(coupled, method, **changes):
    denoise, noise, reference = coupled
    req = request(method, **changes)
    mask = torch.from_numpy(soft_mask(H, req, ACTION_DIMS, D).astype(np.float32))[None].expand(BATCH, H, D)
    return denoise_loop(denoise, noise, reference, mask, req, num_steps=10, action_dims=ACTION_DIMS)


def baseline(coupled):
    """beta tiny + nothing frozen == the unguided stock Euler sampler."""
    return run(coupled, 'inpaint', delay=0)


def test_without_rtc_constraints_matches_plain_euler(coupled):
    denoise, noise, _ = coupled
    x, t = noise, 1.0
    for _ in range(10):
        x = x + (-0.1) * denoise(x, torch.full((BATCH,), t))
        t -= 0.1
    assert torch.allclose(baseline(coupled), x, atol=1e-5)


def test_inpainting_prefix_equals_the_reference_exactly(coupled):
    out = run(coupled, 'inpaint')
    reference = coupled[2]
    assert torch.allclose(out[:, :4, :ACTION_DIMS], reference[:, :4, :ACTION_DIMS], atol=1e-5)


def test_padded_dimensions_are_untouched_by_both_methods(coupled):
    plain = baseline(coupled)
    for method in ('inpaint', 'guided'):
        assert torch.allclose(run(coupled, method)[:, :, ACTION_DIMS:], plain[:, :, ACTION_DIMS:], atol=1e-5), method


@pytest.mark.parametrize('method', ['inpaint', 'guided'])
def test_continuation_moves_toward_the_previous_chunk(coupled, method):
    """Steps after the frozen prefix must follow the reference level more closely than without RTC."""
    reference = coupled[2]
    plain = (baseline(coupled)[:, 4:, :ACTION_DIMS] - reference[:, 4:, :ACTION_DIMS]).abs().mean()
    constrained = (run(coupled, method)[:, 4:, :ACTION_DIMS] - reference[:, 4:, :ACTION_DIMS]).abs().mean()
    assert constrained < 0.6 * plain, (method, float(constrained), float(plain))


def test_guidance_sign_error_would_be_detected(coupled):
    """Pulling the wrong way must be much worse than not guiding at all (guards the sign convention)."""
    reference = coupled[2]
    plain = (baseline(coupled)[:, :4, :ACTION_DIMS] - reference[:, :4, :ACTION_DIMS]).abs().mean()
    guided = (run(coupled, 'guided')[:, :4, :ACTION_DIMS] - reference[:, :4, :ACTION_DIMS]).abs().mean()
    assert guided < 0.5 * plain


def test_stronger_beta_fits_the_prefix_better(coupled):
    reference = coupled[2]
    errors = [float((run(coupled, 'guided', beta=beta)[:, :4, :ACTION_DIMS] - reference[:, :4, :ACTION_DIMS]).abs().mean())
              for beta in (0.5, 2., 8., 20.)]
    assert errors == sorted(errors, reverse=True) and errors[-1] < 0.4 * errors[0], errors


def test_guided_output_is_finite_and_detached(coupled):
    out = run(coupled, 'guided')
    assert torch.isfinite(out).all() and not out.requires_grad


def test_unconstrained_tail_steps_are_not_pinned_in_inpainting(coupled):
    plain, out = baseline(coupled), run(coupled, 'inpaint')
    assert not torch.allclose(out[:, 6:, :ACTION_DIMS], plain[:, 6:, :ACTION_DIMS], atol=1e-3)  # conditioned on the prefix


def test_shifted_initial_noise_uses_only_named_session_overlap(monkeypatch):
    from types import SimpleNamespace
    from x1_inference import rtc_policy
    class Stock:
        _model = SimpleNamespace(config=SimpleNamespace(action_horizon=5, action_dim=2), requires_grad_=lambda _:None)
        _sample_actions = staticmethod(lambda device, obs, noise: noise)
        def infer(self, obs, noise=None):
            out = self._sample_actions('cpu', obs, noise=torch.tensor(noise)[None])
            return dict(actions=out[0].numpy())
    policy = rtc_policy.X1RtcPolicy(Stock(), action_dims=2, reuse_noise=True, noise_temperature=.5)
    monkeypatch.setattr(rtc_policy, 'model_denoiser', lambda *_: None)
    monkeypatch.setattr(rtc_policy, 'denoise_loop', lambda denoiser, noise, *args, **kwargs: noise)
    first = np.arange(10, dtype=np.float32).reshape(5,2)
    fresh = np.full_like(first, 20)
    def infer(session, idx, shift, noise):
        req = dict(session=session, request_id=idx, k0=shift, delay=1, execute=2)
        if idx > 1:
            req['prev_request_id'] = idx-1
        return policy.infer(dict(rtc=req),noise=noise)['actions']
    np.testing.assert_array_equal(infer('s',1,0,first), first*.5)
    np.testing.assert_array_equal(infer('s',2,2,fresh), np.vstack((first[2:],fresh[-2:]))*.5)
    np.testing.assert_array_equal(infer('other',2,2,fresh), fresh*.5)


def test_soft_inpaint_limits_commitment_to_known_rows_and_action_dimensions():
    noise = torch.zeros(1, 10, 3)
    ref = torch.ones_like(noise)
    req = request('inpaint', k0=4, delay=2, blend_steps=8)
    mask = torch.from_numpy(soft_mask(10, req, 2, 3)).float()[None]
    out = denoise_loop(lambda x, t: torch.zeros_like(x), noise, ref, mask, req, action_dims=2)
    assert torch.allclose(out[0, :2, :2], ref[0, :2, :2])
    assert torch.all((out[0, 2:6, 0] > 0) & (out[0, 2:6, 0] < 1))
    assert torch.all(torch.diff(out[0, 2:6, 0]) < 0)
    assert not out[0, 6:].any() and not out[..., 2].any()


def test_partial_dims_left_only_rtc_inpaints_left_and_leaves_right_free():
    # 14 action dims (0..6 left, 7..13 right) + 2 padding dims, batch=4 EXPO samples.
    h, total = 12, 16
    gen = torch.Generator().manual_seed(42)
    noise = torch.randn(4, h, total, generator=gen)
    ref = torch.zeros(4, h, total)
    ref[:, :, :14] = 2.0
    req_left = RtcRequest(session='s', request_id=2, prev_request_id=1, k0=4, delay=3, execute=10,
                          method='inpaint', beta=5., blend_steps=8, dims=7)
    mask = torch.from_numpy(soft_mask(h, req_left, 14, total).astype(np.float32))[None].expand(4, h, total)
    assert np.all(mask[0, :3, :7].numpy() == 1.0)
    assert not mask[0, :, 7:].any()
    out = denoise_loop(lambda x, t: torch.zeros_like(x), noise, ref, mask, req_left, num_steps=10, action_dims=14)
    # Left arm prefix matches reference exactly; right arm matches unconstrained noise identically.
    assert torch.allclose(out[:, :3, :7], ref[:, :3, :7], atol=1e-5)
    assert torch.allclose(out[:, :, 7:], noise[:, :, 7:], atol=1e-5)


def test_batched_expo_with_left_only_rtc_stores_reference_and_rejects_full_dim_rtc(monkeypatch):
    from types import SimpleNamespace
    from x1_inference import rtc_policy

    class FakeModel:
        config = SimpleNamespace(action_horizon=10, action_dim=16)
        def requires_grad_(self, _): pass
        def sample_noise(self, shape, device):
            gen = torch.Generator().manual_seed(len(seen_calls))
            return torch.randn(shape, generator=gen, device=device)

    seen_calls = []
    class FakePolicy:
        _model = FakeModel()
        metadata = {'dimension': 14}
        def _sample_actions(self, device, obs, **kwargs):
            return self._model.sample_noise((1, 10, 16), device)
        def _output_transform(self, item):
            return {'actions': item['actions'][:, :14]}
        def infer(self, obs, noise=None):
            fake_obs = SimpleNamespace(state=torch.zeros(1, 14))
            out = self._sample_actions('cpu', fake_obs)
            return {'actions': out[0, :, :14].numpy()}

    policy = rtc_policy.X1RtcPolicy(FakePolicy(), action_dims=14)
    assert policy.rtc_metadata()['partial_dims'] is True
    monkeypatch.setattr(rtc_policy, 'model_denoiser', lambda model, obs, batch=1: (lambda x, t: torch.zeros_like(x)))

    # Full-dim RTC with expo_samples=4 is still rejected.
    with pytest.raises(ValueError, match='unreferenced right-arm'):
        policy.infer({'prompt': '[both arms] grasp the soda water with the left hand and the cup with the right hand',
                      'expo_samples': 4,
                      'rtc': {'session': 's', 'request_id': 1, 'k0': 0, 'delay': 2, 'execute': 5, 'method': 'inpaint'}})

    # Left-only dims=7 RTC with expo_samples=4 succeeds and chains across requests on dims 0..6 only.
    seen_calls.append(1)
    r1 = policy.infer({'prompt': '[both arms] grasp the soda water with the left hand and the cup with the right hand',
                       'expo_samples': 4,
                       'rtc': {'session': 's', 'request_id': 1, 'k0': 0, 'delay': 3, 'execute': 10,
                               'method': 'inpaint', 'blend_steps': 8, 'dims': 7}})
    assert r1['expo_candidates'].shape == (4, 10, 14) and r1['rtc']['applied'] is False
    seen_calls.append(2)
    r2 = policy.infer({'prompt': '[both arms] grasp the soda water with the left hand and the cup with the right hand',
                       'expo_samples': 4,
                       'rtc': {'session': 's', 'request_id': 2, 'prev_request_id': 1, 'k0': 4, 'delay': 3,
                               'execute': 10, 'method': 'inpaint', 'blend_steps': 8, 'dims': 7}})
    assert r2['rtc']['applied'] is True and r2['rtc']['dims'] == 7
    # Left arm (0..6) frozen prefix on all 4 candidates equals r1's candidate 0 shifted by k0=4.
    for c_idx in range(4):
        np.testing.assert_allclose(r2['expo_candidates'][c_idx, :3, :7], r1['expo_candidates'][0, 4:7, :7], atol=1e-5)
    # Right arm (7..13) remains diverse across the 4 candidates.
    assert np.max(np.ptp(r2['expo_candidates'][:, :, 7:14], axis=0)) > 0.2
