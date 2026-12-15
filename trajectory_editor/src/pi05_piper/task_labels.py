"""Shared task labels for bimanual collection, conversion and GUI selection."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile

CATALOG_PATH = Path(__file__).resolve().parents[2] / "config" / "tasks.json"


def load_tasks(path: Path = CATALOG_PATH) -> list[dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    tasks = payload.get("tasks", [])
    seen = set()
    prompts = set()
    for task in tasks:
        task_id = task.get("id", "")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", task_id) or task_id in seen:
            raise ValueError(f"Invalid or duplicate task id: {task_id!r}")
        if not isinstance(task.get("prompt"), str) or not task["prompt"].strip():
            raise ValueError(f"Task {task_id!r} has no prompt")
        if task["prompt"].strip() in prompts:
            raise ValueError("Different tasks must use distinct prompts")
        seen.add(task_id)
        prompts.add(task["prompt"].strip())
    if not tasks:
        raise ValueError("At least one task is required")
    return tasks


def add_task(task_id: str, prompt: str, path: Path = CATALOG_PATH) -> None:
    task_id, prompt = task_id.strip(), prompt.strip()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", task_id) or not prompt:
        raise ValueError("Use a lowercase task id (a-z, 0-9, underscore, hyphen) and a non-empty prompt")
    tasks = load_tasks(path)
    if any(task["id"] == task_id for task in tasks):
        raise ValueError("Task id already exists; use a new id for a changed recipe")
    if any(task["prompt"].strip() == prompt for task in tasks):
        raise ValueError("Prompt already belongs to another task; use a distinct recipe instruction")
    tasks.append({"id": task_id, "name": task_id, "prompt": prompt})
    fd, temporary = tempfile.mkstemp(prefix=".tasks-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"schema_version": 1, "tasks": tasks}, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def episode_prompt(episode: Path, tasks: list[dict[str, str]] | None = None) -> str:
    """Read the recorded instruction, never silently replace all labels by test."""
    metadata_path = episode / "episode.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    prompt = metadata.get("policy_prompt") or metadata.get("instruction")
    if not prompt:
        catalog = {task["id"]: task["prompt"] for task in (tasks if tasks is not None else load_tasks())}
        prompt = catalog.get(metadata.get("task"))
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Episode has no valid recorded task prompt: {metadata_path}")
    return prompt.strip()
