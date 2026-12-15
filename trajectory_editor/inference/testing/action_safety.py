"""TEST motion checks and diagnostics, isolated from ROS and Qt.

Algorithm and limits are retained verbatim from inference_gui.py. Bounds derived
from parcel_flip_v2 are diagnostic support, not the latest model's true support.
"""
from __future__ import annotations

import numpy as np
from runtime_contracts import ARM_IDX, GRIP_IDX, DIMENSION_NAMES, RolloutConfig

# Exact observed action support from all 156,024 frames in the 222-episode
# parcel_flip_v2 training set. These bounds are diagnostic only: they never
# clip, replace, or permit an action that the mechanical safety layer rejects.
TRAIN_ACTION_MIN = np.array(
    [
        -1.1677125692367554,
        -0.0024085543118417263,
        -2.48547101020813,
        -0.876088559627533,
        -0.07625343650579453,
        -0.7497585415840149,
        0.0,
        -0.8778482675552368,
        -0.0019896754529327154,
        -2.4574410915374756,
        -1.2278391122817993,
        -0.3915122449398041,
        -1.4576466083526611,
        0.00019999999494757503,
    ],
    dtype=float,
)
TRAIN_ACTION_MAX = np.array(
    [
        1.0679320096969604,
        2.5744516849517822,
        -0.3400948643684387,
        0.616450309753418,
        1.2407370805740356,
        1.20956552028656,
        0.0017000000225380063,
        1.3258743286132812,
        2.577153205871582,
        -0.13557717204093933,
        1.7675124406814575,
        1.2609293460845947,
        1.4059674739837646,
        0.09759999811649323,
    ],
    dtype=float,
)
TRAIN_ACTION_SUPPORT_SOURCE = "parcel_flip_v2:222_episodes:156024_frames"

# Manufacturer arm limits used by the successful rollout script.
SINGLE_LO = np.array([-2.618, 0.0, -2.967, -1.745, -1.22, -2.0944], dtype=float)
SINGLE_HI = np.array([2.618, 3.14, 0.0, 1.745, 1.22, 2.0944], dtype=float)
JOINT_LIMIT_MARGIN = 0.05

def bounded_transition(start: np.ndarray, target: np.ndarray, cfg: RolloutConfig) -> np.ndarray:
    """Interpolate from the measured pose to a saved endpoint without exceeding slew caps."""
    start = np.asarray(start, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    delta = target - start
    joint_steps = int(np.ceil(np.max(np.abs(delta[ARM_IDX])) / max(cfg.max_joint_step, 1e-9)))
    grip_steps = int(np.ceil(np.max(np.abs(delta[GRIP_IDX])) / max(cfg.max_gripper_step, 1e-9)))
    steps = max(1, joint_steps, grip_steps)
    result = np.stack([start + delta * (i / steps) for i in range(1, steps + 1)], axis=0)
    result[:, 6] = np.clip(result[:, 6], 0.0, 0.08)
    result[:, 13] = np.clip(result[:, 13], 0.0, 0.08)
    return result


def action_distribution_diagnostic(actions: np.ndarray) -> dict[str, object]:
    """Describe the worst excursion outside observed training action support."""
    below = actions < TRAIN_ACTION_MIN[None, :]
    above = actions > TRAIN_ACTION_MAX[None, :]
    count = int(np.count_nonzero(below) + np.count_nonzero(above))
    result: dict[str, object] = {
        "training_distribution_exceeded": bool(count),
        "training_distribution_violation_count": count,
        "training_distribution_source": TRAIN_ACTION_SUPPORT_SOURCE,
    }
    if not count:
        return result

    low_amount = np.where(
        below, TRAIN_ACTION_MIN[None, :] - actions, -np.inf
    )
    high_amount = np.where(
        above, actions - TRAIN_ACTION_MAX[None, :], -np.inf
    )
    if float(np.max(low_amount)) >= float(np.max(high_amount)):
        action_index, dimension_index = np.unravel_index(
            int(np.argmax(low_amount)), low_amount.shape
        )
        boundary = "below"
        violation = float(low_amount[action_index, dimension_index])
    else:
        action_index, dimension_index = np.unravel_index(
            int(np.argmax(high_amount)), high_amount.shape
        )
        boundary = "above"
        violation = float(high_amount[action_index, dimension_index])

    result.update(
        {
            "training_distribution_action_index": int(action_index + 1),
            "training_distribution_dimension_index": int(dimension_index),
            "training_distribution_dimension": DIMENSION_NAMES[dimension_index],
            "training_distribution_boundary": boundary,
            "training_distribution_target": float(actions[action_index, dimension_index]),
            "training_distribution_min": float(TRAIN_ACTION_MIN[dimension_index]),
            "training_distribution_max": float(TRAIN_ACTION_MAX[dimension_index]),
            "training_distribution_violation": violation,
        }
    )
    return result


def sanitize_actions(
    raw_actions: np.ndarray,
    current: np.ndarray,
    cfg: RolloutConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    actions = np.asarray(raw_actions, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 14:
        raise RuntimeError(f"Bad action shape: {actions.shape}")
    if actions.shape[0] < cfg.exec_steps:
        raise RuntimeError(
            f"Policy returned only {actions.shape[0]} actions; need {cfg.exec_steps}"
        )
    if not np.isfinite(actions).all():
        raise RuntimeError("NaN/Inf action received")

    distribution = action_distribution_diagnostic(actions[: cfg.exec_steps])
    actions = actions.copy()
    actions[:, 6] = np.clip(actions[:, 6], 0.0, 0.08)
    actions[:, 13] = np.clip(actions[:, 13], 0.0, 0.08)

    current_safe = current.astype(np.float64).copy()
    current_safe[6] = np.clip(current_safe[6], 0.0, 0.08)
    current_safe[13] = np.clip(current_safe[13], 0.0, 0.08)

    raw_seq = np.vstack([current_safe, actions[: cfg.exec_steps]])
    raw_jumps = np.diff(raw_seq, axis=0)
    raw_max_joint = float(np.max(np.abs(raw_jumps[:, ARM_IDX])))
    raw_max_gripper = float(np.max(np.abs(raw_jumps[:, GRIP_IDX])))

    if raw_max_joint > cfg.hard_raw_joint_jump:
        raise RuntimeError(
            f"Raw policy discontinuity {raw_max_joint:.4f} rad exceeds hard abort "
            f"{cfg.hard_raw_joint_jump:.4f} rad"
        )

    published = actions.copy()
    prev = current_safe.copy()
    for i in range(cfg.exec_steps):
        target = published[i].copy()
        delta = target - prev
        target[ARM_IDX] = prev[ARM_IDX] + np.clip(
            delta[ARM_IDX], -cfg.max_joint_step, cfg.max_joint_step
        )
        target[GRIP_IDX] = prev[GRIP_IDX] + np.clip(
            delta[GRIP_IDX], -cfg.max_gripper_step, cfg.max_gripper_step
        )
        target[6] = np.clip(target[6], 0.0, 0.08)
        target[13] = np.clip(target[13], 0.0, 0.08)
        published[i] = target
        prev = target

    lo = np.tile(SINGLE_LO, 2) - JOINT_LIMIT_MARGIN
    hi = np.tile(SINGLE_HI, 2) + JOINT_LIMIT_MARGIN
    arm_values = published[: cfg.exec_steps, ARM_IDX]
    below = arm_values < lo
    above = arm_values > hi
    if np.any(below) or np.any(above):
        # Report the worst violation without weakening or clipping the safety stop.
        # The structured key=value suffix is consumed by the real-time debug monitor.
        low_amount = np.where(below, lo[None, :] - arm_values, -np.inf)
        high_amount = np.where(above, arm_values - hi[None, :], -np.inf)
        if float(np.max(low_amount)) >= float(np.max(high_amount)):
            action_index, arm_column = np.unravel_index(
                int(np.argmax(low_amount)), low_amount.shape
            )
            boundary = "below"
            violation = float(low_amount[action_index, arm_column])
        else:
            action_index, arm_column = np.unravel_index(
                int(np.argmax(high_amount)), high_amount.shape
            )
            boundary = "above"
            violation = float(high_amount[action_index, arm_column])

        full_index = int(ARM_IDX[arm_column])
        side = "left" if full_index < 7 else "right"
        joint = full_index + 1 if full_index < 7 else full_index - 6
        target = float(arm_values[action_index, arm_column])
        raw_target = float(actions[action_index, full_index])
        current_value = float(current_safe[full_index])
        allowed_min = float(lo[arm_column])
        allowed_max = float(hi[arm_column])
        count = int(np.count_nonzero(below) + np.count_nonzero(above))
        diagnostic_class = (
            "model_distribution_and_mechanical_limit"
            if distribution["training_distribution_exceeded"]
            else "mechanical_limit_only"
        )
        distribution_suffix = ""
        if distribution["training_distribution_exceeded"]:
            distribution_suffix = (
                f" distribution_dimension="
                f"{str(distribution['training_distribution_dimension']).replace(' ', '_')}"
                f" distribution_boundary={distribution['training_distribution_boundary']}"
                f" distribution_target={float(distribution['training_distribution_target']):.6f}"
                f" training_min={float(distribution['training_distribution_min']):.6f}"
                f" training_max={float(distribution['training_distribution_max']):.6f}"
                f" distribution_violation="
                f"{float(distribution['training_distribution_violation']):.6f}"
                f" distribution_violation_count="
                f"{int(distribution['training_distribution_violation_count'])}"
            )
        raise RuntimeError(
            "Published joint target outside allowed range: "
            f"boundary={boundary} side={side} joint=J{joint} "
            f"action_index={action_index + 1} current={current_value:.6f} "
            f"raw_target={raw_target:.6f} published_target={target:.6f} "
            f"allowed_min={allowed_min:.6f} allowed_max={allowed_max:.6f} "
            f"violation={violation:.6f} violation_count={count} "
            f"diagnostic_class={diagnostic_class}{distribution_suffix}"
        )

    smooth_seq = np.vstack([current_safe, published[: cfg.exec_steps]])
    smooth_jumps = np.diff(smooth_seq, axis=0)
    smooth_max_joint = float(np.max(np.abs(smooth_jumps[:, ARM_IDX])))
    smooth_max_gripper = float(np.max(np.abs(smooth_jumps[:, GRIP_IDX])))

    return published, {
        "raw_max_joint_step": raw_max_joint,
        "published_max_joint_step": smooth_max_joint,
        "raw_max_gripper_step": raw_max_gripper,
        "published_max_gripper_step": smooth_max_gripper,
        **distribution,
    }
