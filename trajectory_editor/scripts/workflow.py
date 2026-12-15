#!/usr/bin/env python3
"""Unified entrypoints for collection, conversion, training and robot evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = {
    "collect": ("shell", "gui/bimanual_collection_gui.sh"),
    "infer": ("shell", "gui/bimanual_inference_gui.sh"),
    "convert": ("model", "scripts/convert_mcap_to_lerobot.py"),
    "norm": ("model", "scripts/compute_bimanual_norm_stats.py"),
    "train-lora": ("model", "scripts/train_bimanual_lora.py"),
    "review-correction": ("model", "scripts/review_correction.py"),
    "convert-corrections": ("model", "scripts/convert_corrections_to_lerobot.py"),
    "train-corrections": ("model", "scripts/train_bimanual_corrections.py"),
    "check-labels": ("model", "scripts/check_bimanual_labels.py"),
    "feedback-editor": ("shell", "gui/run_feedback_editor.sh"),
    "feedback-data": ("model", "scripts/feedback_editor_data.py"),
}


def load_profile(name: str) -> tuple[str, dict]:
    profiles = json.loads((ROOT / "config/workflow.json").read_text())["profiles"]
    if name == "auto":
        name = "remote" if Path("/path/to/remote-openpi/.venv/bin/python").is_file() else "local"
    return name, profiles[name]


def entry_environment(profile: dict) -> dict[str, str]:
    env = dict(os.environ)
    openpi = env.get("OPENPI_ROOT") or str(ROOT / "vendor/openpi")
    env["OPENPI_ROOT"] = openpi
    env["BIMANUAL_PI_OPENPI_ROOT"] = openpi
    env["BIMANUAL_PI_PROJECT_ROOT"] = str(ROOT)
    for key, field in {
        "BIMANUAL_PI_DATA_ROOT": "raw_data_root",
        "PARCEL_CORRECTION_ROOT": "correction_root",
        "HF_LEROBOT_HOME": "lerobot_home",
        "BIMANUAL_PI_CHECKPOINT_ROOT": "checkpoint_root",
        "BIMANUAL_PI_DEFAULT_CHECKPOINT": "default_checkpoint",
    }.items():
        if key == "HF_LEROBOT_HOME" and env.get(key):
            continue
        env[key] = profile[field] if field == "default_checkpoint" else str(ROOT / profile[field])
    env.pop("LEROBOT_HOME", None)
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONFAULTHANDLER", "1")
    roots = [ROOT / "src", ROOT / "data_conversion/.deps", Path(openpi) / "src",
             Path(openpi) / "packages/openpi-client/src"]
    env["PYTHONPATH"] = os.pathsep.join(
        [*(str(path) for path in roots), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])]
    )
    return env


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"--list", "--help", "-h"}:
        print("Usage: python3 scripts/workflow.py [--profile local|remote] [--print-command] <command> [arguments]")
        for name, (_, relative) in ENTRIES.items():
            print(f"  {name:20s} {relative}")
        print("Environment overrides: BIMANUAL_PI_MODEL_PYTHON, OPENPI_ROOT, HF_LEROBOT_HOME.")
        return 0
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--profile", choices=("auto", "local", "remote"), default="auto")
    parser.add_argument("--print-command", action="store_true")
    parser.add_argument("command", choices=tuple(ENTRIES))
    args, tail = parser.parse_known_args(argv)
    name, profile = load_profile(args.profile)
    env = entry_environment(profile)
    kind, relative = ENTRIES[args.command]
    target = ROOT / relative
    if not target.is_file():
        raise SystemExit(f"Missing entrypoint: {target}")
    python = env.get("BIMANUAL_PI_MODEL_PYTHON", profile["model_python"])
    command = ["bash", str(target), *tail] if kind == "shell" else [
        python, "-S", str(ROOT / "scripts/model_python.py"), str(target), *tail]
    if args.print_command:
        print(f"profile={name}\nOPENPI_ROOT={env['OPENPI_ROOT']}\nHF_LEROBOT_HOME={env['HF_LEROBOT_HOME']}")
        print(shlex.join(command))
        return 0
    if args.command.startswith("train-") and not any(flag in tail for flag in ("--help", "-h")):
        required = ("--repo-id", "--base-checkpoint", "--assets-base-dir", "--checkpoint-base-dir", "--exp-name")
        missing = [flag for flag in required
                   if not any(value == flag or value.startswith(flag + "=") for value in tail)]
        if missing:
            raise SystemExit("Explicit bimanual-training paths required: " + ", ".join(missing))
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
