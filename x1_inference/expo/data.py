"""Read recorded telemetry and demonstrations. No device dependencies."""

import json
from pathlib import Path

import numpy as np

from .reward import detect

DEMOS = Path("~/x1_data/lerobot_stage_soda_water")
ROLLOUTS = Path("~/x1_data/rollouts")
REVIEWS = Path.home() / "x1_rollout_editor/replays"


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def demo(path, tasks):
    import pyarrow.parquet as pq

    rows = pq.read_table(
        path, columns=["timestamp", "frame_index", "action", "observation.state", "task_index"]
    )
    prompts = [tasks[i] for i in rows["task_index"].to_pylist()]
    ix = np.flatnonzero(["grasp the soda water" in p.lower() for p in prompts])
    t = np.array(rows["timestamp"])[ix].astype(float)
    state = np.stack(rows["observation.state"].to_pylist())[ix]
    actions = np.stack(rows["action"].to_pylist())[ix]
    return {
        "name": path.stem,
        "time": t,
        "state": state,
        "action": actions,
        "frames": np.array(rows["frame_index"])[ix],
        "prompts": [prompts[i] for i in ix],
        "outcome": detect(t, state[:, 7:]),
        "label": True,
    }


def rollout(path, review):
    meta = json.loads((path / "rollout.json").read_text())
    events = read_jsonl(path / "events.jsonl")
    grasp = next(s for s in review["segments"] if s["stage"] == "grasp_soda_and_cup")
    t0, t1 = grasp["start_ns"], grasp["end_ns"]
    streams = {k: [] for k in ("arm_state/right", "gripper_state/right")}
    with (path / "samples.jsonl").open() as stream:
        for line in stream:
            if not any(key in line[:130] for key in streams):
                continue
            sample = json.loads(line)["sample"]
            ts = sample["aligned_timestamp_ns"]
            if t0 - 250_000_000 <= ts <= t1 and sample["stream"] in streams:
                streams[sample["stream"]].append((ts, sample["position"]))
    times = np.arange(t0, t1, round(1e9 / 30), dtype=np.int64)
    arrays = []
    for items in streams.values():
        items.sort()
        ts = np.array([v[0] for v in items])
        pos = np.array([v[1] for v in items], dtype=float)
        idx = np.searchsorted(ts, times, "right") - 1
        arr = pos[idx]
        arr[(idx < 0) | (times - ts[idx] > 250_000_000)] = np.nan
        arrays.append(arr)
    right = np.column_stack((arrays[0], arrays[1] / meta["collection_config"]["x1_gripper_full_open"]))
    relative = (times - t0) / 1e9
    return {
        "name": path.name.split("_")[2],
        "time": relative,
        "t0": t0,
        "events": events,
        "path": path,
        "right": right,
        "outcome": detect(relative, right),
        "label": grasp["quality"] == "success",
    }


def episodes():
    tasks = {e["task_index"]: e["task"] for e in read_jsonl(DEMOS / "meta/tasks.jsonl")}
    for path in sorted(DEMOS.glob("data/*/*.parquet")):
        yield demo(path, tasks)
    for p in sorted(REVIEWS.glob("*/annotations.json")):
        name = p.parent.name.removeprefix("Rollout_").rsplit("_", 1)[0]
        yield rollout(ROLLOUTS / name, json.loads(p.read_text()))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = {e["name"]: dict(**e["outcome"].record(e["time"]), label=e["label"]) for e in episodes()}
    args.output.write_text(json.dumps(results, indent=2) + "\n")
