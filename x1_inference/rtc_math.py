"""Pure-numpy parts of Real-Time Chunking (Black et al. 2025, "Real-Time Execution of Action
Chunking Flow Policies"): request validation, the guidance weight mask and coefficient.

Conventions (openpi): x_t = t*noise + (1-t)*actions, t=1 is pure noise and t=0 is clean data,
model velocity v = noise - actions, clean estimate  A_hat = x_t - t*v.

Timeline (one step = 1/fps, all indices are chunk-relative to the chunk's own observation):
  H   action horizon of the model
  d   delay: steps that are already committed/executing while the new chunk is being computed
  s   execute horizon: steps between consecutive inference launches (d <= s <= H - d is required
      for one-inference-in-flight operation)
  k0  how many steps the previous chunk had advanced when the new observation was taken, so the
      reference trajectory for the new chunk is  Y[i] = prev[k0 + i]  for  i < H - k0.
"""
from dataclasses import dataclass

import numpy as np

METHODS = ('inpaint', 'guided')
MAX_BETA = 50.


@dataclass(frozen=True)
class RtcRequest:
    session: str
    request_id: int
    prev_request_id: int | None
    k0: int
    delay: int
    execute: int
    method: str
    beta: float
    blend_steps: int | None = None
    dims: int | None = None


def parse_request(raw, horizon):
    """Validate an untrusted request dict; raises ValueError with a readable reason."""
    if not isinstance(raw, dict):
        raise ValueError('rtc 请求必须是对象')

    def integer(name, low, high, *, optional=False):
        value = raw.get(name)
        if value is None and optional:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f'rtc.{name} 必须是整数')
        if not low <= int(value) <= high:
            raise ValueError(f'rtc.{name} 必须在 [{low}, {high}] 内')
        return int(value)

    session = raw.get('session')
    if not isinstance(session, str) or not 1 <= len(session) <= 64:
        raise ValueError('rtc.session 必须是 1–64 字符的字符串')
    method = raw.get('method', 'inpaint')
    if method not in METHODS:
        raise ValueError(f'rtc.method 必须是 {METHODS}')
    beta = raw.get('beta', 5.)
    if isinstance(beta, bool) or not isinstance(beta, (int, float, np.floating)) or not 0 < float(beta) <= MAX_BETA:
        raise ValueError(f'rtc.beta 必须在 (0, {MAX_BETA}] 内')
    return RtcRequest(session=session,
                      request_id=integer('request_id', 0, 2**53),
                      prev_request_id=integer('prev_request_id', 0, 2**53, optional=True),
                      k0=integer('k0', 0, horizon), delay=integer('delay', 0, horizon),
                      execute=integer('execute', 1, horizon), method=method, beta=float(beta),
                      blend_steps=integer('blend_steps', 0, horizon, optional=True),
                      dims=integer('dims', 1, 14, optional=True))


def available_steps(horizon, k0):
    """Length of the previous chunk's tail that can serve as reference."""
    return max(0, horizon - k0)


def frozen_steps(request, horizon):
    """Steps replaced hard by the reference (inpainting) / given weight 1 (guidance)."""
    return min(request.delay, available_steps(horizon, request.k0))


def soft_mask(horizon, request, action_dims, total_dims):
    """Weight W[i, j] of the reference trajectory, shape (horizon, total_dims).

    The weight is 1 for i < d and decays to the configured blend endpoint (H - s by default).
    It is zero after the blend, where no reference exists, and on padded model dimensions.
    """
    d, s = request.delay, request.execute
    end = horizon - s if request.blend_steps is None else request.blend_steps
    weights = np.zeros(horizon, dtype=np.float64)
    for i in range(horizon):
        if i < d:
            weights[i] = 1.
        elif i < end:
            c = (end - i) / (end - d + 1)
            weights[i] = c * np.expm1(c) / np.expm1(1.)
    weights[available_steps(horizon, request.k0):] = 0.
    active_dims = action_dims if request.dims is None else min(action_dims, request.dims)
    mask = np.zeros((horizon, total_dims), dtype=np.float64)
    mask[:, :active_dims] = weights[:, None]
    return mask


def guidance_coefficient(t, beta):
    """ΠGDM guidance weight min(beta, (1-τ)/(τ r_τ²)) rewritten for openpi time (τ = 1 - t).

    With r² = t²/(t²+(1-t)²) this equals (t²+(1-t)²)/(t(1-t)); it diverges at both ends so the
    cap beta decides, and is smallest (2) at t = 0.5.
    """
    t = float(np.clip(t, 1e-6, 1 - 1e-6))
    return min(beta, (t * t + (1 - t) ** 2) / (t * (1 - t)))


def build_reference(prev, request, horizon, total_dims):
    """Reference Y (horizon, total_dims) from the previous model-space chunk, zero where unknown."""
    prev = np.asarray(prev, dtype=np.float32)
    if prev.shape != (horizon, total_dims):
        raise ValueError(f'上一块动作形状应为 {(horizon, total_dims)}，实际为 {prev.shape}')
    reference = np.zeros((horizon, total_dims), dtype=np.float32)
    count = available_steps(horizon, request.k0)
    reference[:count] = prev[request.k0:request.k0 + count]
    return reference


def window_report(delay_steps, execute_steps, horizon):
    """Feasibility of one-inference-in-flight chunking: returns (ok, message)."""
    if delay_steps > execute_steps:
        return False, f'推理延迟 {delay_steps} 步超过执行间隔 {execute_steps} 步，会出现多个推理同时在途'
    if delay_steps + execute_steps > horizon:
        return False, f'延迟 {delay_steps} + 间隔 {execute_steps} 步 > 动作窗 {horizon} 步，旧动作会提前用完'
    return True, ''
