"""Normalization statistics for pi05_x1_stage_soda_water (H=50); same method as compute_x1_norms.py; never starts training."""
import json, sys
import numpy as np
import pyarrow.parquet as pq
from openpi.shared import normalize
from x1_config import ROOT, STAGE_REPO_ID, STAGE_DATA, make_config

NAME, REPO, DATA = ("pi05_x1_stage_soda_water", STAGE_REPO_ID, STAGE_DATA)
config = make_config(NAME, REPO, steps=30_000); horizon = config.model.action_horizon
expected_frames, expected_episodes = int(sys.argv[1]), int(sys.argv[2])
stats = {k: normalize.RunningStats() for k in ["state", "actions"]}; frames = 0; episodes = 0
for path in sorted((DATA / "data").rglob("*.parquet")):
    table = pq.read_table(path, columns=["observation.state", "action"])
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    for start in range(0, len(states), 2048):
        stop = min(start + 2048, len(states))
        indices = np.minimum(np.arange(start, stop)[:, None] + np.arange(horizon)[None, :], len(actions) - 1)
        stats["state"].update(states[start:stop]); stats["actions"].update(actions[indices])
    frames += len(states); episodes += 1
assert (frames, episodes) == (expected_frames, expected_episodes), (frames, episodes)
target = config.assets_dirs / REPO
normalize.save(target, {k: v.get_statistics() for k, v in stats.items()})
result = {"config": NAME, "action_horizon": horizon, "frames": frames, "episodes": episodes,
          "path": str(target / "norm_stats.json"), "training_started": False}
(ROOT / ("records/stage_norms/norms_" + NAME + ".json")).write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2), flush=True)
