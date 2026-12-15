"""NumPy controller-side verification and selection. The nominal left arm is immutable."""

import numpy as np

from x1_inference.chunk_trajectory import condition_chunk
from x1_inference.core import (
    PredictionRejected,
    validate_actions,
    validate_execution_chunk,
)

C = 10
# J1-J3 reach up to 0.05 rad; J4-J6 wrist orientation capped at 0.02 rad to prevent cup tipping; gripper <= 0.30.
MAX_EDIT_BETA = np.array([0.05, 0.05, 0.05, 0.02, 0.02, 0.02, 0.30], dtype=float)


def select_window(
    nominal,
    candidates,
    bank,
    first,
    state,
    arm_models,
    settings,
    sides,
    baseline=None,
    *,
    beta_scale=1.0,
    continuity_ref=None,
    pos_penalty=0.6,
    vel_penalty=0.05,
):
    """Return a conditioned block; retain the conditioned nominal timeline outside the right window."""
    beta_scale = float(beta_scale)
    if not (0.0 <= beta_scale <= 1.0):
        raise ValueError("beta_scale must be in [0, 1]")
    nominal = np.asarray(nominal, dtype=float)
    if baseline is None:
        baseline = (
            condition_chunk(nominal, 14, None, free_start=first)[0]
            if settings["condition_chunks"]
            else nominal
        )
    fallback = {"selected": None, "first_row": first, "reason": "no_valid_candidate"}
    if nominal.shape != (50, 14) or not 0 <= first <= len(baseline) - C:
        return baseline, dict(fallback, reason="outside_window")
    candidates = np.asarray(candidates, dtype=float)
    if candidates.ndim != 3 or not isinstance(bank, dict):
        return baseline, dict(fallback, reason="invalid_bank")
    scores = np.asarray(bank.get("scores"), dtype=float)
    edited = np.asarray(bank.get("edited"), dtype=float)
    n = len(candidates)
    if (
        n not in (4, 8)
        or candidates.shape != (n, 50, 14)
        or scores.shape != (41, 2 * n)
        or edited.shape != (41, n, C, 7)
        or not np.isfinite(scores[first]).all()
        or not np.array_equal(nominal, candidates[0])
    ):
        return baseline, dict(fallback, reason="invalid_bank")

    raw_scores = scores[first]
    penalties = np.zeros(2 * n, dtype=float)
    pos_pen = max(0.0, float(pos_penalty))
    vel_pen = max(0.0, float(vel_penalty))
    if continuity_ref is not None and (pos_pen > 0.0 or vel_pen > 0.0):
        ref_pos = np.asarray(continuity_ref["pos"], dtype=float)
        ref_vel = np.asarray(continuity_ref["vel"], dtype=float)
        fps = float(continuity_ref.get("fps", settings.get("fps", 30.0)))
        end = first + C
        span = min(3, C - 1)
        for k in range(2 * n):
            original = candidates[k % n, first:end, 7:]
            right = original if k < n else edited[first, k - n]
            if not np.isfinite(right).all():
                continue
            if k >= n and beta_scale < 1.0:
                right = original + (right - original) * beta_scale
            pos_err = float(np.max(np.abs(right[0, :6] - ref_pos)))
            cand_vel = (right[span, :6] - right[0, :6]) * (fps / span)
            vel_err = float(np.max(np.abs(cand_vel - ref_vel)))
            penalties[k] = pos_pen * pos_err + vel_pen * vel_err

    adjusted_scores = raw_scores - penalties
    rejected = []
    for k in np.argsort(-adjusted_scores, kind="stable"):
        k = int(k)
        end = first + C
        original = candidates[k % n, first:end, 7:]
        right = original if k < n else edited[first, k - n]
        if (
            np.any(np.abs(right - original) > MAX_EDIT_BETA + 1e-6)
            or not np.isfinite(right).all()
        ):
            rejected.append([k, "invalid edit"])
            continue
        if k >= n and beta_scale < 1.0:
            right = original + (right - original) * beta_scale
            right[:, 6] = np.clip(right[:, 6], 0.0, 1.0)
        trial = nominal.copy()
        trial[first:end, 7:] = right
        try:
            conditioned = (
                condition_chunk(trial, 14, None, free_start=first)[0]
                if settings["condition_chunks"]
                else trial
            )
            if len(conditioned) < end:
                raise PredictionRejected("编辑窗口被截断")
            # Spline fitting couples rows. Copy only the ten edited right-arm
            # rows back into the nominal conditioned plan before seam validation.
            result = baseline.copy()
            result[first:end, 7:] = conditioned[first:end, 7:]
            # Include both seams, including the return to the nominal right-arm tail.
            edge = result[max(0, first - 1) : min(end + 1, len(result)), 7:13]
            if np.max(np.abs(np.diff(edge, axis=0))) > 0.1 + 1e-9:
                raise PredictionRejected("编辑接缝超过 0.1 rad")
            checked = validate_actions(
                result[first:],
                14,
                arm_models,
                gripper_tolerance=settings["gripper_tolerance"],
                joint_limit_inset=settings["joint_limit_inset"],
                joint_limit_tolerance=settings["joint_limit_tolerance"],
            )
            validate_execution_chunk(
                checked, state, sides, 14, None, arm_models, settings, execute_steps=len(checked)
            )
        except PredictionRejected as exc:
            rejected.append([k, str(exc)])
            continue
        decision = {
            "selected": k,
            "edited": k >= n,
            "first_row": first,
            "score": float(raw_scores[k]),
            "scores": raw_scores.tolist(),
            "rejected": rejected,
        }
        if continuity_ref is not None:
            decision["continuity_penalty"] = float(penalties[k])
            decision["adjusted_score"] = float(adjusted_scores[k])
            decision["penalties"] = penalties.tolist()
        return result, decision
    return baseline, dict(fallback, rejected=rejected)
