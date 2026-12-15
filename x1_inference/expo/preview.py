"""Preview one recorded EXPO decision. Reads only the saved candidate draw and local weights."""

import argparse
import json
from pathlib import Path

import numpy as np

from x1_inference.chunk_trajectory import condition_chunk
from x1_inference.core import models, validate_actions

from .selection import select_window

OUTPUT = Path(__file__).resolve().parents[2] / "outputs/expo_ft_assessment"


def preview(path, enabled):
    settings = json.loads((OUTPUT.parent / "pi05_p0_field/stage_b_30000_revised.json").read_text())
    arm_models = models()
    with np.load(path, allow_pickle=False) as d:
        candidates = d["candidates"]
        first = int(d["indices"][0])
        state = d["state"]
        prepared = condition_chunk(candidates[0], 14, None, free_start=first)[0]
        decision = {"selected": 0, "first_row": first}
        if enabled:
            from .ranking import Ranker

            obs = {"state": state, "images": {name: d[name] for name in ("right", "front")}}
            bank = Ranker(OUTPUT / "offline_model", "cpu").rank(obs, candidates)
            prepared, decision = select_window(
                candidates[0],
                candidates,
                bank,
                first,
                state,
                arm_models,
                settings,
                ("left", "right"),
                prepared,
            )
        prefix = validate_actions(
            prepared[first:],
            14,
            arm_models,
            gripper_tolerance=settings["gripper_tolerance"],
            joint_limit_inset=settings["joint_limit_inset"],
            joint_limit_tolerance=settings["joint_limit_tolerance"],
        )
        executed = np.asarray(d["indices"]) - first
        indices = executed[(executed < len(prefix)) & (executed < 10)]
        if not len(indices):
            raise ValueError("Recorded execution window was truncated")
        labels = json.loads((OUTPUT / "reward_replay.json").read_text())
        return {
            "window": path.stem,
            "expo": enabled,
            "decision": decision,
            "rows": len(indices),
            "recorded_outcome": labels.get(path.stem.split("-")[0]),
            "close": bool((prefix[indices, 13] < 0.6).any()),
            "min_opening": float(prefix[indices, 13].min()),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", type=Path)
    parser.add_argument("--expo", action="store_true")
    args = parser.parse_args()
    print(json.dumps(preview(args.window, args.expo), ensure_ascii=False))
