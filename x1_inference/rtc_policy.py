"""Server side of Real-Time Chunking for the X1 pi0.5 policy (PyTorch, eager).

* ``denoise_loop``  model-agnostic Euler flow integration with either inpainting or guidance.
* ``X1RtcPolicy``   wraps an openpi ``Policy``: keeps the model-space output of recent requests
  (so the client never has to invert normalisation), applies RTC when a request carries a valid
  ``rtc`` block and falls back to the untouched stock sampler otherwise, and reports per-stage
  timings. Requests without ``rtc`` take exactly the stock code path.
"""
from collections import OrderedDict
import threading
import time

import numpy as np

from .rtc_math import (build_reference, frozen_steps, guidance_coefficient, parse_request, soft_mask)

KEEP_REQUESTS = 8


def denoise_loop(denoise, noise, reference, mask, request, *, num_steps=10, action_dims=14):
    """Integrate x_t from noise (t=1) to data (t=0).

    denoise(x, t) -> v      velocity, with t a (batch,) tensor
    reference               Y, same shape as noise (zeros where unknown)
    mask                    W, same shape as noise (guidance weights, 0 = unconstrained)
    inpaint: after every Euler step the first ``frozen`` steps are re-imposed at the new noise
             level, x = t'*noise + (1-t')*Y, so the output prefix equals Y exactly.
    guided:  v' = v - c_t * (dA_hat/dx)^T [W * (Y - A_hat)],  A_hat = x - t*v   (ΠGDM).
    """
    import torch
    horizon = noise.shape[1]
    frozen = frozen_steps(request, horizon)
    dt = -1.0 / num_steps
    # float32 time accumulated exactly like the stock sampler, so an unconstrained run is bit-identical
    # (bf16 internals amplify even 1e-7 differences in t to ~5e-3 in the output).
    dt_tensor = torch.tensor(dt, dtype=torch.float32, device=noise.device)
    time_tensor = torch.tensor(1.0, dtype=torch.float32, device=noise.device)
    x = noise
    for _ in range(num_steps):
        t = float(time_tensor)
        tensor_t = time_tensor.expand(noise.shape[0])
        if request.method == 'guided':
            with torch.enable_grad():
                leaf = x.detach().requires_grad_(True)
                v = denoise(leaf, tensor_t)
                clean = leaf - t * v
                gradient, = torch.autograd.grad(clean, leaf, grad_outputs=mask * (reference - clean.detach()))
            v = v.detach() - guidance_coefficient(t, request.beta) * gradient
            x = (x + dt * v).detach()
        else:
            with torch.no_grad():
                v = denoise(x, tensor_t)
            x = x + dt * v
        if request.method == 'inpaint' and request.blend_steps is not None:
            # W is zero on padding and outside the certified overlap.
            t_next = max(0., float(time_tensor + dt_tensor))
            target = t_next * noise + (1 - t_next) * reference
            x = torch.lerp(x, target.to(x.dtype), mask.to(x.dtype))
        elif frozen and (request.method == 'inpaint' or request.blend_steps is not None):
            active_dims = action_dims if request.dims is None else min(action_dims, request.dims)
            t_next = float(time_tensor + dt_tensor)
            x = x.clone()
            x[:, :frozen, :active_dims] = (t_next * noise[:, :frozen, :active_dims]
                                           + (1 - t_next) * reference[:, :frozen, :active_dims])
        time_tensor = time_tensor + dt_tensor
    return x


def model_denoiser(model, observation, batch=1):
    """Prefix KV cache once, then a closure running one action-expert step (as stock sample_actions)."""
    import torch
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    with torch.no_grad():
        images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        att_masks = model._prepare_attention_masks_4d(make_att_2d_masks(prefix_pad_masks, prefix_att_masks))
        model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = 'eager'  # noqa: SLF001
        _, cache = model.paligemma_with_expert.forward(
            attention_mask=att_masks, position_ids=torch.cumsum(prefix_pad_masks, dim=1) - 1,
            past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=True)
    if batch > 1:
        cache.batch_repeat_interleave(batch)
        state = state.expand(batch, -1)
        prefix_pad_masks = prefix_pad_masks.expand(batch, -1)
    return lambda x, t: model.denoise_step(state, prefix_pad_masks, cache, x, t)


class _Call:
    def __init__(self):
        self.samples = 1
        self.request = None
        self.report = None
        self.model_actions = None
        self.sample_ms = None
        self.initial_noise = None
        self.bkfs_cfg = None
        self.bkfs_prompt = ''
        self.bkfs_state = None
        self.bkfs_report = None


class X1RtcPolicy:
    """Drop-in policy for ``WebsocketPolicyServer`` (needs ``infer`` and ``metadata``)."""

    def __init__(self, policy, *, action_dims=14, keep=KEEP_REQUESTS, reuse_noise=False, noise_temperature=1.):
        if not np.isfinite(noise_temperature) or noise_temperature <= 0:
            raise ValueError('noise_temperature must be positive and finite')
        self.expo_ranker = None
        self.bkfs_runtime = None
        self.reuse_noise = reuse_noise
        self.noise_temperature = noise_temperature
        self._policy = policy
        self._model = policy._model  # noqa: SLF001
        self._model.requires_grad_(False)  # inference only; guidance differentiates w.r.t. x_t alone
        self._stock = policy._sample_actions  # noqa: SLF001
        policy._sample_actions = self._sample  # noqa: SLF001
        self._action_dims = action_dims
        self._horizon = self._model.config.action_horizon
        self._total_dims = self._model.config.action_dim
        self._keep = keep
        self._store = OrderedDict()
        self._active = threading.local()
        self._lock = threading.Lock()

    @property
    def metadata(self):
        return dict(self._policy.metadata)

    def rtc_metadata(self):
        return dict(supported=True, methods=['inpaint', 'guided'], action_horizon=self._horizon, explicit_blend=True,
                    soft_inpaint=True, partial_dims=True, action_dims=self._action_dims, model_dims=self._total_dims)

    def bkfs_metadata(self):
        if self.bkfs_runtime is None:
            return dict(supported=False)
        return dict(self.bkfs_runtime.metadata())

    def _sample(self, device, observation, **kwargs):
        call = getattr(self._active, 'call', None)
        if call is not None and call.bkfs_cfg is not None:
            _, bkfs_target, bkfs_info = self.bkfs_runtime.resolve_request(
                call.bkfs_cfg, call.bkfs_prompt, call.bkfs_state
            )
            if bkfs_target.mode == 'none':
                call.bkfs_report = bkfs_info
            else:
                import torch
                request = call.request
                previous = None
                if request is not None and request.prev_request_id is not None:
                    with self._lock:
                        previous = self._store.get((request.session, request.prev_request_id))
                noise = kwargs.get('noise')
                if noise is None:
                    noise = self._model.sample_noise((1, self._horizon, self._total_dims), device)
                if self.reuse_noise or self.noise_temperature != 1.:
                    noise = noise * self.noise_temperature
                    if self.reuse_noise:
                        if previous is not None and previous[1] is not None and request is not None:
                            tail = previous[1][:, request.k0:]
                            noise[:, :tail.shape[1]] = tail
                        call.initial_noise = noise.detach().clone()
                started = time.perf_counter()
                reference = None
                mask = None
                if request is not None and previous is not None:
                    reference = torch.from_numpy(
                        build_reference(previous[0], request, self._horizon, self._total_dims)
                    ).to(device)[None]
                    mask = torch.from_numpy(
                        soft_mask(self._horizon, request, self._action_dims, self._total_dims).astype(np.float32)
                    ).to(device)[None]
                denoise = model_denoiser(self._model, observation)
                output, bkfs_report = self.bkfs_runtime.sample(
                    denoise,
                    noise,
                    state_now=call.bkfs_state,
                    bkfs_cfg=call.bkfs_cfg,
                    prompt=call.bkfs_prompt,
                    num_steps=kwargs.get('num_steps', 10),
                    action_dims=self._action_dims,
                    rtc_request=request if previous is not None else None,
                    rtc_reference=reference,
                    rtc_mask=mask,
                )
                call.sample_ms = (time.perf_counter() - started) * 1e3
                call.bkfs_report = bkfs_report
                if request is not None:
                    if previous is None:
                        call.report = dict(
                            applied=False,
                            method=request.method,
                            dims=request.dims,
                            reason=('没有上一块动作（首个请求）' if request.prev_request_id is None
                                    else '上一块动作已过期或不属于本会话'),
                        )
                    else:
                        call.report = dict(
                            applied=True,
                            method=request.method,
                            k0=request.k0,
                            delay=request.delay,
                            execute=request.execute,
                            frozen=frozen_steps(request, self._horizon),
                            dims=request.dims,
                            beta=request.beta if request.method == 'guided' else None,
                        )
                        if request.blend_steps is not None:
                            call.report['blend_steps'] = request.blend_steps
                            call.report['guided_steps' if request.method == 'guided' else 'soft_steps'] = max(
                                0, min(request.blend_steps, self._horizon - request.k0) - call.report['frozen']
                            )
                    call.model_actions = output[0].detach().float().cpu().numpy()
                return output
        if call is not None and call.samples > 1:
            import torch
            with torch.no_grad():
                batch = call.samples
                steps = kwargs.get('num_steps', 10)
                denoise = model_denoiser(self._model, observation, batch)
                noise = self._model.sample_noise((batch, self._horizon, self._total_dims), device)
                request = call.request
                previous = None
                if request is not None and request.prev_request_id is not None:
                    with self._lock:
                        previous = self._store.get((request.session, request.prev_request_id))
                if request is not None and previous is not None:
                    started = time.perf_counter()
                    reference = torch.from_numpy(
                        build_reference(previous[0], request, self._horizon, self._total_dims)
                    ).to(device)[None].expand(batch, -1, -1)
                    mask = torch.from_numpy(
                        soft_mask(self._horizon, request, self._action_dims, self._total_dims).astype(np.float32)
                    ).to(device)[None].expand(batch, -1, -1)
                    x = denoise_loop(denoise, noise, reference, mask, request,
                                     num_steps=steps, action_dims=self._action_dims)
                    call.sample_ms = (time.perf_counter() - started) * 1e3
                    call.report = dict(applied=True, method=request.method, k0=request.k0, delay=request.delay,
                                       execute=request.execute, frozen=frozen_steps(request, self._horizon),
                                       dims=request.dims, beta=None)
                    if request.blend_steps is not None:
                        call.report['blend_steps'] = request.blend_steps
                        call.report['soft_steps'] = max(0, min(request.blend_steps, self._horizon - request.k0)
                                                        - call.report['frozen'])
                else:
                    if request is not None:
                        call.report = dict(applied=False, method=request.method, dims=request.dims, reason=(
                            '没有上一块动作（首个请求）' if request.prev_request_id is None else '上一块动作已过期或不属于本会话'))
                    x = noise
                    t = torch.ones((), device=device, dtype=torch.float32)
                    dt = torch.tensor(-1. / steps, device=device, dtype=torch.float32)
                    for _ in range(steps):
                        x = x + dt * denoise(x, t.expand(batch))
                        t = t + dt
                call.batch_raw = x.detach().float().cpu().numpy()
                call.state = observation.state[0].detach().float().cpu().numpy()
                if request is not None:
                    # Nominal candidate 0 is immutable on the left arm (dims 0..6), so storing x[0]
                    # gives the next grasp chunk an exact left-arm reference while right arm stays free.
                    call.model_actions = call.batch_raw[0]
                return x[:1]
        if call is None or call.request is None:
            return self._stock(device, observation, **kwargs)
        request = call.request
        with self._lock:
            previous = (self._store.get((request.session, request.prev_request_id))
                        if request.prev_request_id is not None else None)
        if self.reuse_noise or self.noise_temperature != 1.:
            noise = kwargs.get('noise')
            if noise is None:
                noise = self._model.sample_noise((1, self._horizon, self._total_dims), device)
            noise = noise * self.noise_temperature
            if self.reuse_noise:
                if previous is not None and previous[1] is not None:
                    # Both arrays already include temperature. Retain all latent dimensions.
                    tail = previous[1][:, request.k0:]
                    noise[:, :tail.shape[1]] = tail
                call.initial_noise = noise.detach().clone()
            kwargs['noise'] = noise
        if previous is None:
            call.report = dict(applied=False, method=request.method, reason=(
                '没有上一块动作（首个请求）' if request.prev_request_id is None else '上一块动作已过期或不属于本会话'))
            output = self._stock(device, observation, **kwargs)
        else:
            import torch
            started = time.perf_counter()
            reference = torch.from_numpy(build_reference(previous[0], request, self._horizon, self._total_dims)).to(device)[None]
            mask = torch.from_numpy(soft_mask(self._horizon, request, self._action_dims,
                                              self._total_dims).astype(np.float32)).to(device)[None]
            noise = kwargs.get('noise')
            if noise is None:
                noise = self._model.sample_noise((1, self._horizon, self._total_dims), device)
            output = denoise_loop(model_denoiser(self._model, observation), noise, reference, mask, request,
                                  num_steps=kwargs.get('num_steps', 10), action_dims=self._action_dims)
            call.sample_ms = (time.perf_counter() - started) * 1e3
            call.report = dict(applied=True, method=request.method, k0=request.k0, delay=request.delay,
                               execute=request.execute, frozen=frozen_steps(request, self._horizon),
                               beta=request.beta if request.method == 'guided' else None)
            if request.blend_steps is not None:
                call.report['blend_steps'] = request.blend_steps
                call.report['guided_steps' if request.method == 'guided' else 'soft_steps'] = max(0, min(request.blend_steps, self._horizon - request.k0)
                                                  - call.report['frozen'])
        call.model_actions = output[0].detach().float().cpu().numpy()
        return output

    def infer(self, obs, *, noise=None):
        started, cpu_started = time.perf_counter(), time.thread_time()
        obs = dict(obs)
        raw = obs.pop('rtc', None)
        raw_bkfs = obs.pop('bkfs', None)
        call = _Call()
        rank_expo = obs.pop('expo_rank', False)
        call.samples = obs.pop('expo_samples', 1)
        prompt_text = str(obs.get('prompt', ''))
        for prefix in ('Advantage: positive. ', 'Advantage: negative. '):
            if prompt_text.startswith(prefix):
                prompt_text = prompt_text[len(prefix):]
                break
        if isinstance(raw_bkfs, dict) and str(raw_bkfs.get('mode', 'off')).strip() not in ('', 'off'):
            if self.bkfs_runtime is None:
                raise ValueError('当前策略服务未加载 BKFS 运行时，请重启支持 BKFS 的策略服务')
            if call.samples > 1 or rank_expo:
                raise ValueError('BKFS 与 EXPO 不可同时启用')
            if 'state' not in obs:
                raise ValueError('BKFS 需要 14 维当前关节状态 state')
            call.bkfs_cfg = dict(raw_bkfs)
            call.bkfs_prompt = str(obs.get('prompt', ''))
            call.bkfs_state = np.asarray(obs['state'], dtype=np.float64)
        if rank_expo and (self.expo_ranker is None or call.samples == 1 or
                          not prompt_text.startswith('[both arms] grasp the soda water')):
            raise ValueError('EXPO ranking requires the loaded Stage B editor and a dual-arm grasp_soda_and_cup prompt')
        if type(call.samples) is not int or call.samples not in (1, 4, 8):
            raise ValueError('expo_samples must be 1, 4 or 8')
        left_only_rtc = (
            isinstance(raw, dict)
            and raw.get('dims') == 7
            and raw.get('method', 'inpaint') == 'inpaint'
        )
        if call.samples > 1 and (noise is not None or (raw is not None and not left_only_rtc)):
            raise ValueError('EXPO requires independent unreferenced right-arm samples')
        if raw is not None:
            try:
                call.request = parse_request(raw, self._horizon)
            except ValueError as exc:
                call.report = dict(applied=False, reason='rtc 请求无效：' + str(exc))
        self._active.call = call
        try:
            result = self._policy.infer(obs, noise=noise)
        finally:
            self._active.call = None
        if call.samples > 1:
            result['expo_candidates'] = np.stack([
                self._policy._output_transform(dict(state=call.state.copy(), actions=a.copy()))['actions']
                for a in call.batch_raw])
            if rank_expo:
                explore_scale = float(obs.get('expo_explore_scale', 0.0))
                result['expo_bank'] = self.expo_ranker.rank(
                    obs, result['expo_candidates'], explore_scale=explore_scale
                )
        total_ms = (time.perf_counter() - started) * 1e3
        model_ms = float(result.get('policy_timing', {}).get('infer_ms', 0.))
        result['stage_ms'] = dict(total=total_ms, model=model_ms, transforms=max(0., total_ms - model_ms),
                                  cpu=(time.thread_time() - cpu_started) * 1e3)
        if call.bkfs_report is not None:
            result['bkfs'] = dict(call.bkfs_report)
        if call.request is not None:
            if call.report is None:
                call.report = dict(applied=False, reason='模型未走 RTC 采样')
            result['rtc'] = dict(call.report, request_id=call.request.request_id, sample_ms=call.sample_ms)
            if call.model_actions is not None:
                with self._lock:
                    self._store[(call.request.session, call.request.request_id)] = (call.model_actions, call.initial_noise)
                    while len(self._store) > self._keep:
                        self._store.popitem(last=False)
        elif call.report is not None:
            result['rtc'] = call.report
        return result
