"""Offline feedback contracts: no ROS, model, optimizer or network."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from pi05_piper.feedback.bundle import (AnnotationStore, ReplayBundle, contained, export_feedback,
                                       new_segment, validate_segments, atomic_json)
from pi05_piper.feedback.demo import create_demo
from pi05_piper.feedback.prepare import read_audit


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("feedback-template")/"demo"
    create_demo(root)
    return root


@pytest.fixture
def bundle(template, tmp_path):
    target = tmp_path/"replay"
    shutil.copytree(template, target)
    return ReplayBundle(target)


def test_demo_is_clearly_non_training_and_causal(bundle):
    assert bundle.manifest["demo_only"] is True
    assert bundle.duration == 12
    assert bundle.frame_at(.125) == 2
    assert bundle.frame_at(-10) == 0
    assert bundle.frame_at(999) == 239
    assert np.all(bundle.data["image_time_ns"] <= bundle.times[:, None])
    assert bundle.image_path(0).is_file()


def test_annotations_are_revisioned_and_optimistic_locked(bundle):
    store = AnnotationStore(bundle)
    initial = store.load()
    first = new_segment(*bundle.interval(10, 20), "excellent", "稳定抓取")
    saved = store.save([first], initial["revision"])
    with pytest.raises(ValueError, match="另一窗口"):
        store.save([first], 0)
    store.save([], saved["revision"])
    assert json.loads((bundle.root/"annotation_history/revision_000001.json").read_text())["segments"] == [first]
    assert store.load()["segments"] == []


def test_overlapping_invalid_and_unknown_labels_rejected(bundle):
    first = new_segment(*bundle.interval(0, 5), "bad")
    overlap = new_segment(*bundle.interval(5, 10), "excellent")
    with pytest.raises(ValueError, match="重叠"):
        validate_segments(bundle, [first, overlap])
    adjacent = new_segment(*bundle.interval(6, 10), "excellent")
    validate_segments(bundle, [first, adjacent])
    with pytest.raises(ValueError):
        validate_segments(bundle, [new_segment(bundle.origin-1, bundle.end)])
    with pytest.raises(ValueError, match="未知"):
        validate_segments(bundle, [new_segment(*bundle.interval(0, 10), "negative_reward")])


def test_export_keeps_autonomous_quality_splits_sources_and_excludes_reset(bundle, tmp_path):
    store = AnnotationStore(bundle)
    labels = store.save([new_segment(*bundle.interval(80, 190), "excellent", "局部优秀但含复位")], 0)
    result = export_feedback(bundle, labels, tmp_path/"export")
    assert result["complete"] and not result["training_ready"] and result["demo_only"]
    assert [f["source"] for f in result["fragments"]] == ["model", "human", "model"]
    assert [f["frames"] for f in result["fragments"]] == [20, 55, 16]
    assert len(result["excluded"]) == 20
    rows = [json.loads(line) for line in (tmp_path/"export/transitions.jsonl").read_text().splitlines()]
    assert all(row["reward"] is None and row["terminal"] is None for row in rows)
    assert sum(row["transition_censored"] for row in rows) == 3
    assert all((tmp_path/"export"/p).is_file() for row in rows for p in row["images"].values())
    assert all(row["source"] != "reset" for row in rows)
    assert result["fragments"][0]["full_50_step_window_count"] == 0
    with pytest.raises(ValueError, match="新的目录"):
        export_feedback(bundle, labels, tmp_path/"export")


def test_bad_and_unknown_annotations_are_not_negative_imitation_targets(bundle, tmp_path):
    labels = AnnotationStore(bundle).save([
        new_segment(*bundle.interval(0, 5), "bad"), new_segment(*bundle.interval(10, 15), "uncertain")], 0)
    result = export_feedback(bundle, labels, tmp_path/"export")
    assert [f["quality"] for f in result["fragments"]] == ["bad", "uncertain"]
    assert all(f["suggested_use"] == "quality_feedback" for f in result["fragments"])


def test_replay_rejects_tampering_and_path_escape(bundle):
    with pytest.raises(ValueError):
        contained(bundle.root, "../outside")
    with (bundle.root/"trajectory.npz").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        ReplayBundle(bundle.root)


def test_image_tampering_keeps_export_incomplete(bundle, tmp_path):
    labels = AnnotationStore(bundle).save([new_segment(*bundle.interval(0, 10), "bad")], 0)
    bundle.image_path(0).write_bytes(b"changed")
    with pytest.raises(ValueError, match="画面已被修改"):
        export_feedback(bundle, labels, tmp_path/"export")
    assert not json.loads((tmp_path/"export/feedback.json").read_text())["complete"]


def test_missing_approval_does_not_block_review_but_partial_recording_does(tmp_path):
    (tmp_path/"session.json").write_text('{"bag_finalized": false}')
    with pytest.raises(ValueError, match="关闭"):
        read_audit(tmp_path)


def test_empty_export_is_rejected(bundle, tmp_path):
    with pytest.raises(ValueError, match="至少一个"):
        export_feedback(bundle, AnnotationStore(bundle).load(), tmp_path/"export")
    assert not (tmp_path/"export").exists()


def test_stale_observations_and_same_source_generation_changes_split_export(bundle, tmp_path):
    from pi05_piper.hgdagger import file_sha256
    data = {key: value.copy() for key, value in bundle.data.items()}
    data["image_index"][20:25] = 0
    data["image_time_ns"][20:25] = bundle.origin
    data["valid"][20:25] = False
    data["generation"][35:40] = 99
    np.savez_compressed(bundle.root/"trajectory.npz", **data)
    manifest = dict(bundle.manifest)
    manifest["arrays_sha256"] = file_sha256(bundle.root/"trajectory.npz")
    atomic_json(bundle.root/"bundle.json", manifest)
    replay = ReplayBundle(bundle.root)
    labels = AnnotationStore(replay).save([new_segment(*replay.interval(10, 39), "bad")], 0)
    result = export_feedback(replay, labels, tmp_path/"export")
    assert [f["frames"] for f in result["fragments"]] == [10, 10, 5]
    assert len(result["excluded"]) == 5
    assert all(row["reason"] == "stale_or_missing_camera" for row in result["excluded"])
