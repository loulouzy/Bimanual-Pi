"""Piper/OpenPI adaptation of RLinf's human-intervention chunk filtering.

Reference: RLinf/rlinf/data/datasets/dagger/dataset.py,
RollingLeRobotDataset._append_valid_indices_for_store, Apache-2.0,
commit 763be20c8c103b25f3f2459266abd0f6f247b8af.
Unlike upstream, unmasked OpenPI loss requires FULL (not padded) chunks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

RLINF_COMMIT = "763be20c8c103b25f3f2459266abd0f6f247b8af"


def expert_window_starts(flags, horizon):
    flags = np.asarray(flags).reshape(-1)
    if horizon < 1 or not np.isin(flags, [0, 1]).all():
        raise ValueError("Expected binary intervention flags and positive horizon")
    # Equivalent to upstream's all(intervene_flag[t:t+H]), without its
    # out-of-episode padding allowance. Prefix sums avoid O(frames * H) RAM.
    failures = np.concatenate(([0], np.cumsum(flags == 0)))
    return np.flatnonzero((failures[horizon:] - failures[:-horizon]) == 0)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_sha256(session):
    return file_sha256(Path(session) / "audit.jsonl")


def review_session(session, success, note):
    session = Path(session).resolve()
    meta = json.loads((session / "session.json").read_text())
    if meta.get("bag_finalized") is not True:
        raise ValueError("Cannot approve an unfinalized recording")
    review = {"schema_version": 1, "success": bool(success), "note": note,
              "audit_sha256": audit_sha256(session)}
    # Do not silently replace an operator's existing judgement.
    with (session / "review.json").open("x") as handle:
        json.dump(review, handle, indent=2, ensure_ascii=False)
    return review


def approved_session(session):
    session = Path(session)
    meta = json.loads((session / "session.json").read_text())
    if meta.get("bag_finalized") is not True:
        raise ValueError(f"Unfinalized bag: {session}")
    review = json.loads((session / "review.json").read_text())
    if review.get("schema_version") != 1 or review.get("audit_sha256") != audit_sha256(session):
        raise ValueError(f"Review missing or stale: {session}")
    return review.get("success") is True
