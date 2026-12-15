"""RECAP return targets, 201-bin HL-Gauss distributional projection, N-step advantages, and binarization.

Pure NumPy/stdlib math so both local unit tests and remote 8-GPU PyTorch workers share one single source of truth.
"""
from __future__ import annotations

import math
import numpy as np

NUM_BINS = 201
V_MIN = -1.0
V_MAX = 0.0
SIGMA_RATIO = 0.75
ADVANTAGE_HORIZON = 50
SUBOPTIMAL_TERMINAL_PENALTY = 0.25

ADV_POS_PREFIX = 'Advantage: positive. '
ADV_NEG_PREFIX = 'Advantage: negative. '

STAGES = ('grasp_soda_and_cup', 'pour_soda_water', 'place_soda_and_cup')

# Fallback stage durations (in frames @ 30 Hz) when a stage has too few successful samples.
DEFAULT_STAGE_TMAX = {
    'grasp_soda_and_cup': 390.0,  # 13 s
    'pour_soda_water': 780.0,     # 26 s
    'place_soda_and_cup': 360.0,  # 12 s
}


def strip_advantage_prefix(prompt: str) -> str:
    text = str(prompt or '').strip()
    for prefix in (ADV_POS_PREFIX, ADV_NEG_PREFIX):
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def format_advantage_prompt(prompt: str, indicator: int) -> str:
    """Format a task/stage prompt with RECAP advantage conditioning (+1 pos, -1 neg, 0 uncond)."""
    base = strip_advantage_prefix(prompt)
    if indicator > 0:
        return ADV_POS_PREFIX + base
    if indicator < 0:
        return ADV_NEG_PREFIX + base
    return base


def stage_from_prompt(prompt: str) -> str:
    """Map any pouring soda water stage prompt string to its canonical stage name."""
    low = strip_advantage_prefix(prompt).lower()
    if 'grasp the soda water' in low:
        return 'grasp_soda_and_cup'
    if 'lift both and pour' in low or ('pour the soda water' in low and 'using both arms' not in low):
        return 'pour_soda_water'
    if 'place the cup on the tray' in low or 'put the soda water back' in low:
        return 'place_soda_and_cup'
    return 'unknown'


def bin_edges(num_bins: int = NUM_BINS, vmin: float = V_MIN, vmax: float = V_MAX) -> np.ndarray:
    """Return `num_bins + 1` bin boundary points spanning `[vmin, vmax]`."""
    return np.linspace(vmin, vmax, num_bins + 1, dtype=np.float64)


def bin_centers(num_bins: int = NUM_BINS, vmin: float = V_MIN, vmax: float = V_MAX) -> np.ndarray:
    """Return `num_bins` bin midpoints spanning `(vmin, vmax)`."""
    edges = bin_edges(num_bins, vmin, vmax)
    return 0.5 * (edges[:-1] + edges[1:])


def _erf_vec(x: np.ndarray) -> np.ndarray:
    try:
        from scipy.special import erf
        return erf(x)
    except ImportError:
        return np.vectorize(math.erf, otypes=[np.float64])(x)


def hl_gauss_targets(
    values: np.ndarray,
    *,
    num_bins: int = NUM_BINS,
    vmin: float = V_MIN,
    vmax: float = V_MAX,
    sigma_ratio: float = SIGMA_RATIO,
) -> np.ndarray:
    """Project scalar targets in `[vmin, vmax]` onto `num_bins` HL-Gauss categorical probabilities.

    Follows Farebrother et al. ("Stop Regressing") and RLinf RECAP:
    exact Gaussian CDF mass integrated over each bin, normalized to sum to 1.
    """
    vals = np.clip(np.asarray(values, dtype=np.float64), vmin, vmax)
    edges = bin_edges(num_bins, vmin, vmax)
    bin_width = (vmax - vmin) / num_bins
    sigma = sigma_ratio * bin_width
    denom = math.sqrt(2.0) * sigma
    # Broadcast: vals[..., None] vs edges[None, ...]
    cdf = 0.5 * (1.0 + _erf_vec((edges - vals[..., None]) / denom))
    probs = np.maximum(cdf[..., 1:] - cdf[..., :-1], 0.0)
    total = np.sum(probs, axis=-1, keepdims=True)
    probs = np.where(total > 1e-12, probs / np.maximum(total, 1e-12), 1.0 / num_bins)
    return probs.astype(np.float32)


def expected_value_from_logits(
    logits: np.ndarray,
    *,
    num_bins: int = NUM_BINS,
    vmin: float = V_MIN,
    vmax: float = V_MAX,
) -> np.ndarray:
    """Convert raw categorical logits `[..., num_bins]` into expected scalar value in `[vmin, vmax]`."""
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x)
    probs = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    centers = bin_centers(num_bins, vmin, vmax)
    return np.sum(probs * centers, axis=-1).astype(np.float32)


def compute_stage_scales(
    success_lengths_by_stage: dict[str, list[int]],
    *,
    quantile: float = 0.95,
    min_frames: float = 90.0,
) -> dict[str, float]:
    """Compute per-stage characteristic max duration T_max(stage) from successful segments."""
    scales = {}
    for stage in STAGES:
        lengths = [int(x) for x in success_lengths_by_stage.get(stage, []) if int(x) > 0]
        if len(lengths) >= 3:
            t_max = float(np.quantile(lengths, quantile))
        elif lengths:
            t_max = float(max(lengths))
        else:
            t_max = DEFAULT_STAGE_TMAX[stage]
        scales[stage] = max(float(min_frames), t_max)
    return scales


def compute_segment_returns(
    length: int,
    quality: str,
    t_max: float,
    *,
    suboptimal_penalty: float = SUBOPTIMAL_TERMINAL_PENALTY,
) -> np.ndarray:
    """Compute per-frame normalized return targets R_t in [-1, 0] for one stage segment.

    - `success`:    R_t = -clip((L - 1 - t) / T_max, 0, 1)  (reaches 0.0 at stage completion)
    - `suboptimal`: R_t = -clip((L - 1 - t) / T_max + suboptimal_penalty, 0, 1)
    - `failure`:    R_t = -1.0 throughout (pi*0.6 RECAP failure penalty)
    """
    if length <= 0:
        return np.zeros((0,), dtype=np.float32)
    t_max = max(1.0, float(t_max))
    if quality == 'failure':
        return np.full((length,), -1.0, dtype=np.float32)
    remaining = np.arange(length - 1, -1, -1, dtype=np.float64) / t_max
    if quality == 'suboptimal':
        remaining = remaining + float(suboptimal_penalty)
    return (-np.clip(remaining, 0.0, 1.0)).astype(np.float32)


def compute_segment_advantages(
    values: np.ndarray,
    quality: str,
    t_max: float,
    *,
    horizon: int = ADVANTAGE_HORIZON,
    suboptimal_penalty: float = SUBOPTIMAL_TERMINAL_PENALTY,
) -> np.ndarray:
    """Compute N-step bootstrapped advantage A_t = sum_{k=0}^{N-1} r_{t+k} + V(t+N) - V(t).

    Matches pi*0.6 / RLinf RECAP with N = action_horizon (50 frames = 1.67 s at 30 Hz).
    """
    v = np.asarray(values, dtype=np.float64)
    length = len(v)
    if length == 0:
        return np.zeros((0,), dtype=np.float32)
    t_max = max(1.0, float(t_max))
    terminal_v = 0.0 if quality == 'success' else (-float(suboptimal_penalty) if quality == 'suboptimal' else -1.0)
    adv = np.zeros(length, dtype=np.float64)
    for t in range(length):
        t_next = t + horizon
        if t_next >= length:
            k = (length - 1) - t
            step_return = -float(k) / t_max
            boot = terminal_v
        else:
            step_return = -float(horizon) / t_max
            boot = v[t_next]
        adv[t] = step_return + boot - v[t]
    return adv.astype(np.float32)


def binarize_advantages(
    advantages: np.ndarray,
    stages: list[str] | np.ndarray,
    qualities: list[str] | np.ndarray,
    source_types: list[str] | np.ndarray,
    is_interventions: np.ndarray,
    *,
    pos_fraction: float = 0.40,
    demo_mode: str = 'always_positive',
    suboptimal_mode: str = 'threshold',
) -> tuple[np.ndarray, dict[str, float], dict]:
    """Binarize continuous N-step advantages into RECAP indicators (+1 positive / -1 negative).

    Priority rules aligned with pi*0.6 + RLinf RECAP + YAM RECAP:
      1. Human interventions (`is_intervention == True`): ALWAYS +1
      2. `quality == 'failure'`:                          ALWAYS -1
      3. `source_type == 'demo'`:                         +1 when demo_mode == 'always_positive', else thresholded
      4. `quality == 'suboptimal'`:                       -1 when suboptimal_mode == 'always_negative', else thresholded
      5. Autonomous / EXPO `success` rollouts:            +1 iff A_t > epsilon_stage else -1

    Per-stage threshold `epsilon_stage` is calibrated on rollout frames (non-demo, non-intervention) at
    quantile `1 - pos_fraction` (default top 40% positive) so positive conditioning selectively favors
    crisp, fast, successful execution over hesitant or failing trajectories.
    """
    adv = np.asarray(advantages, dtype=np.float64)
    n = len(adv)
    stages_arr = np.asarray(stages, dtype=object)
    qual_arr = np.asarray(qualities, dtype=object)
    src_arr = np.asarray(source_types, dtype=object)
    interv = np.asarray(is_interventions, dtype=bool)
    if not (len(stages_arr) == len(qual_arr) == len(src_arr) == len(interv) == n):
        raise ValueError('Input arrays must have matching lengths')

    q_cut = float(np.clip(1.0 - pos_fraction, 0.05, 0.95))
    thresholds: dict[str, float] = {}
    unique_stages = sorted(set(stages_arr.tolist()))
    for st in unique_stages:
        mask_st = stages_arr == st
        # Calibrate threshold primarily on autonomous/EXPO rollout frames for that stage;
        # fall back to all frames of that stage if no autonomous rollouts exist.
        rollout_mask = mask_st & (src_arr != 'demo') & (~interv)
        pool = adv[rollout_mask] if np.sum(rollout_mask) >= 30 else adv[mask_st]
        thresholds[st] = float(np.quantile(pool, q_cut)) if len(pool) > 0 else 0.0

    indicators = np.full(n, -1, dtype=np.int8)
    for st in unique_stages:
        mask_st = stages_arr == st
        indicators[mask_st] = np.where(adv[mask_st] > thresholds[st], 1, -1).astype(np.int8)

    # Apply priority rules in exact precedence order
    if demo_mode == 'always_positive':
        indicators[src_arr == 'demo'] = 1
    if suboptimal_mode == 'always_negative':
        indicators[qual_arr == 'suboptimal'] = -1
    indicators[qual_arr == 'failure'] = -1
    indicators[interv] = 1

    # Compute rich diagnostic stats
    stats = {
        'total_frames': int(n),
        'positive_frames': int(np.sum(indicators > 0)),
        'negative_frames': int(np.sum(indicators < 0)),
        'positive_ratio': round(float(np.mean(indicators > 0)) if n else 0.0, 4),
        'pos_fraction_target': float(pos_fraction),
        'demo_mode': demo_mode,
        'suboptimal_mode': suboptimal_mode,
        'thresholds_by_stage': {k: round(v, 5) for k, v in thresholds.items()},
        'by_stage': {},
        'by_source': {},
        'by_quality': {},
    }
    for st in unique_stages:
        m = stages_arr == st
        stats['by_stage'][st] = {
            'frames': int(np.sum(m)),
            'pos_ratio': round(float(np.mean(indicators[m] > 0)), 4),
            'adv_mean': round(float(np.mean(adv[m])), 5),
        }
    for src in sorted(set(src_arr.tolist())):
        m = src_arr == src
        stats['by_source'][src] = {
            'frames': int(np.sum(m)),
            'pos_ratio': round(float(np.mean(indicators[m] > 0)), 4),
        }
    for qual in sorted(set(qual_arr.tolist())):
        m = qual_arr == qual
        stats['by_quality'][qual] = {
            'frames': int(np.sum(m)),
            'pos_ratio': round(float(np.mean(indicators[m] > 0)), 4),
        }
    if np.any(interv):
        stats['intervention_frames'] = int(np.sum(interv))
        stats['intervention_pos_ratio'] = round(float(np.mean(indicators[interv] > 0)), 4)

    return indicators, thresholds, stats
