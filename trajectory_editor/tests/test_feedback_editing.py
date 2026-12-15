"""Timestamp-linked picture/action cuts; no robot, policy or ROS imports."""
import copy
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from pi05_piper.feedback.bundle import AnnotationStore, ReplayBundle, export_feedback, new_segment
from pi05_piper.feedback.demo import create_demo
from pi05_piper.feedback.editing import (clips, empty_edit, presentation, split_at, split_range,
    remove_range, trim_clip, export_rollout, validate_edit, freeze_prefix)
from pi05_piper.hgdagger import file_sha256


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("cut-template")/"demo"
    create_demo(root)
    return root


@pytest.fixture
def bundle(template, tmp_path):
    shutil.copytree(template, tmp_path/"replay")
    return ReplayBundle(tmp_path/"replay")


def test_split_does_not_require_labels_and_picture_action_share_boundaries(bundle):
    edit = split_at(bundle, empty_edit(bundle), bundle.times[20])
    assert [(c["first"], c["stop"]) for c in clips(bundle, edit)] == [(0, 20), (20, 240)]
    mapped = presentation(bundle, edit)
    np.testing.assert_array_equal(mapped["indices"], np.arange(240))
    assert mapped["clip_index"][19] == 0 and mapped["clip_index"][20] == 1
    assert mapped["end_ns"] == 12_000_000_000
    with pytest.raises(ValueError): split_at(bundle, edit, bundle.times[20])


def test_delete_keeps_exact_action_rows_and_compacts_review_clock(bundle):
    edit = remove_range(bundle, empty_edit(bundle), *bundle.interval(20, 39))
    mapped = presentation(bundle, edit)
    assert len(mapped["indices"]) == 220 and mapped["end_ns"] == 11_000_000_000
    assert mapped["indices"][19:21].tolist() == [19, 40]
    assert mapped["time_ns"][20] == 1_000_000_000
    assert bundle.data["action"].shape == (240, 14)
    assert bundle.image_path(30).exists()


def test_range_split_trim_and_deletion_merging(bundle):
    edit = split_range(bundle, empty_edit(bundle), *bundle.interval(20, 39))
    assert len(clips(bundle, edit)) == 3
    edit = trim_clip(bundle, edit, int(bundle.times[20]), *bundle.interval(25, 30))
    assert [(c["first"], c["stop"]) for c in clips(bundle, edit)] == [(0, 20), (25, 31), (40, 240)]
    edit = remove_range(bundle, edit, *bundle.interval(20, 39))
    assert edit["deleted"] == [list(bundle.interval(20, 39))]
    with pytest.raises(ValueError): remove_range(bundle, edit, *bundle.interval(20, 39))


def test_edit_validation_rejects_bad_boundaries_and_overlap(bundle):
    original = empty_edit(bundle)
    for invalid in ({**original, "cuts": [bundle.origin]}, {**original, "cuts": [True]},
                    {**original, "deleted": [[bundle.origin, bundle.end+1]]},
                    {**original, "deleted": [[bundle.origin, int(bundle.times[4])],
                                               [int(bundle.times[3]), int(bundle.times[8])]]}):
        with pytest.raises(ValueError): validate_edit(bundle, invalid)


def test_revision_history_and_old_annotations_are_backward_compatible(bundle):
    store = AnnotationStore(bundle)
    edit = split_at(bundle, empty_edit(bundle), bundle.times[20])
    first = store.save([], 0, edit=edit)
    with pytest.raises(ValueError, match="另一窗口"): store.save([], 0, edit=empty_edit(bundle))
    store.save([], first["revision"])
    assert store.load()["edit"] == edit
    old = json.loads((bundle.root/"annotation_history/revision_000001.json").read_text())
    assert old["edit"] == edit
    legacy = {"schema_version": 1, "bundle_sha256": bundle.fingerprint, "revision": 0, "segments": []}
    store.path.write_text(json.dumps(legacy))
    assert store.load()["edit"]["deleted"] == []


def test_feedback_export_excludes_deleted_samples_and_censors_every_cut(bundle, tmp_path):
    annotations = AnnotationStore(bundle).load()
    annotations["segments"] = [new_segment(*bundle.interval(0, 60), "excellent")]
    annotations["edit"] = remove_range(bundle, empty_edit(bundle), *bundle.interval(20, 39))
    result = export_feedback(bundle, annotations, tmp_path/"feedback")
    assert [c["frames"] for c in result["fragments"]] == [20, 21]
    rows = [json.loads(line) for line in (tmp_path/"feedback/transitions.jsonl").read_text().splitlines()]
    assert not any(20 <= row["frame_index"] < 40 for row in rows)
    assert rows[19]["next_frame_index"] is None and rows[19]["transition_censored"]
    annotations["edit"] = split_at(bundle, empty_edit(bundle), bundle.times[20])
    result = export_feedback(bundle, annotations, tmp_path/"adjacent")
    assert [c["frames"] for c in result["fragments"]] == [20, 41]


def test_exported_rollout_is_standalone_reopenable_and_never_executable(bundle, tmp_path):
    before = file_sha256(bundle.root/"trajectory.npz")
    annotations = AnnotationStore(bundle).load()
    annotations["edit"] = remove_range(bundle, empty_edit(bundle), *bundle.interval(20, 39))
    annotations["segments"] = [new_segment(*bundle.interval(0, 60), "bad", "test")]
    result = export_rollout(bundle, annotations, tmp_path/"edited", video=False)
    replay = ReplayBundle(tmp_path/"edited")
    assert result["complete"] and not result["training_ready"] and not result["robot_execution_ready"]
    assert len(result["clips"]) == 2 and result["duration_ns"] == 11_000_000_000
    assert len(replay.times) == 220 and replay.data["break_before"][20]
    assert not np.any((replay.times >= bundle.times[20]) & (replay.times < bundle.times[40]))
    np.testing.assert_array_equal(replay.data["action"][20], bundle.data["action"][40])
    np.testing.assert_array_equal(replay.data["state"][20], bundle.data["state"][40])
    assert replay.image_path(20) != bundle.image_path(40)
    assert file_sha256(replay.image_path(20)) == file_sha256(bundle.image_path(40))
    assert len(AnnotationStore(replay).load()["segments"]) == 2
    assert presentation(replay, empty_edit(replay))["end_ns"] == 11_000_000_000
    assert file_sha256(bundle.root/"trajectory.npz") == before


def test_short_and_single_step_clips_export_without_fabricating_actions(bundle, tmp_path):
    annotations = AnnotationStore(bundle).load()
    annotations["edit"] = remove_range(bundle, empty_edit(bundle), int(bundle.times[1]), bundle.end)
    result = export_rollout(bundle, annotations, tmp_path/"single", video=False)
    assert result["clips"][0]["frames"] == 1
    replay = ReplayBundle(tmp_path/"single")
    assert replay.data["action"].shape == (1, 14)
    assert presentation(replay, empty_edit(replay))["end_ns"] == 50_000_000


def test_all_deleted_and_output_overlap_are_rejected(bundle, tmp_path):
    annotations = AnnotationStore(bundle).load()
    with pytest.raises(ValueError, match="全新目录"):
        export_rollout(bundle, annotations, bundle.root/"nested", video=False)
    annotations["edit"] = remove_range(bundle, empty_edit(bundle), bundle.origin, bundle.end)
    assert len(presentation(bundle, annotations["edit"])["indices"]) == 0
    with pytest.raises(ValueError, match="全部内容"):
        export_rollout(bundle, annotations, tmp_path/"empty", video=False)
    assert not (tmp_path/"empty").exists()


def test_tampered_image_cannot_be_marked_complete(bundle, tmp_path):
    bundle.image_path(0).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="画面已被修改"):
        export_rollout(bundle, AnnotationStore(bundle).load(), tmp_path/"bad", video=False)
    assert json.loads((tmp_path/"bad/cut_rollout.json").read_text())["complete"] is False


def test_missing_actions_are_not_replaced_by_measurement(bundle, tmp_path):
    bundle.data["action_available"][:3] = False
    bundle.data["action"][:3] = np.nan
    bundle.data["source"] = bundle.data["source"].astype("U16")
    bundle.data["source"][:3] = "observation"
    result = export_rollout(bundle, AnnotationStore(bundle).load(), tmp_path/"observation", video=False)
    replay = ReplayBundle(tmp_path/"observation")
    assert np.isnan(replay.data["action"][:3]).all()
    assert not replay.data["action_available"][:3].any()
    assert not result["training_ready"]


def test_live_append_keeps_timestamp_cuts_and_export_snapshot_stable(tmp_path):
    from pi05_piper.feedback.live import LiveRecorder, LiveReplay
    from test_feedback_live import images, wait_rows
    recorder = LiveRecorder(tmp_path, "live cut test", "not_a_model")
    base = 1_800_000_000_000_000_000
    try:
        for i in range(4):
            tick = base+i*50_000_000
            recorder.submit(tick, np.zeros(14), np.ones(14)*i, images(tick))
        wait_rows(recorder, 4)
        replay = LiveReplay(recorder.root)
        edit = remove_range(replay, empty_edit(replay), *replay.interval(1, 1))
        annotations = AnnotationStore(replay).save([], 0, edit=edit)
        last, end = int(replay.times[-1]), replay.end
        for i in range(4, 7):
            tick = base+i*50_000_000
            recorder.submit(tick, np.zeros(14), np.ones(14)*i, images(tick))
        wait_rows(recorder, 7)
        replay.refresh()
        assert len(presentation(replay, edit)["indices"]) == 6
        snapshot = freeze_prefix(replay, last, end)
        result = export_rollout(snapshot, annotations, tmp_path/"live_export", video=False)
        data = ReplayBundle(tmp_path/"live_export")
        assert len(data.times) == 3 and int(data.times[-1]) == last
        assert result["capture_status"] == "recording" and result["snapshot_end_ns"] == end
        assert recorder.metadata["status"] == "recording"
        assert len(replay.times) == 7
    finally:
        recorder.close()


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg required")
def test_real_mp4_has_explicit_picture_action_timestamp_mapping(bundle, tmp_path):
    annotations = AnnotationStore(bundle).load()
    annotations["edit"] = remove_range(bundle, empty_edit(bundle), int(bundle.times[5]), bundle.end)
    result = export_rollout(bundle, annotations, tmp_path/"video", camera="right")
    video = tmp_path/"video"/result["video"]["path"]
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "stream=width,height,nb_frames", "-of", "json", str(video)]))
    assert info["streams"][0]["width"] == 640 and info["streams"][0]["height"] == 400
    assert int(info["streams"][0]["nb_frames"]) == 8
    with np.load(tmp_path/"video/video_frame_map.npz", allow_pickle=False) as archive:
        assert len(archive["video_time_ns"]) == 8
        np.testing.assert_array_equal(archive["ros_time_ns"], bundle.times[archive["source_frame_index"]])
    assert result["video"]["preview_resampled"]
