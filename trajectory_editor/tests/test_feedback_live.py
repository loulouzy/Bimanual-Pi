"""Live capture / concurrent annotation tests without ROS or physical commands."""
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from pi05_piper.feedback.bundle import AnnotationStore, export_feedback, new_segment
from pi05_piper.feedback.live import LiveRecorder, LiveReplay, capture_before_publish


def images(stamp):
    message = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(
        sec=stamp//1_000_000_000, nanosec=stamp%1_000_000_000)),
        height=24, width=32, encoding="rgb8", step=96, data=bytes([40, 80, 120])*24*32)
    return {key: message for key in ("front", "left", "right")}


def wait_rows(recorder, count):
    deadline = time.monotonic()+3
    while recorder.metadata["committed_rows"] < count and time.monotonic() < deadline:
        time.sleep(.01)
    assert recorder.metadata["committed_rows"] >= count, recorder.error


def test_skill_context_survives_live_replay_and_export_without_crossing_invocations(tmp_path):
    recorder = LiveRecorder(tmp_path, "composed task", "checkpoint")
    base = 1_800_000_000_000_000_000
    recorder.attach_skill_plan({"name": "mock plan"}, {"skills": []}, "run_a", "/mock/run")
    for invocation, prompt, start in (("left_attempt", "pour left", 0), ("right_attempt", "pour right", 3)):
        recorder.set_skill_context({"run_id": "run_a", "step_id": "step_"+invocation,
            "invocation_id": invocation, "skill_id": invocation, "cycle": 1, "prompt": prompt})
        for i in range(start, start+3):
            stamp = base+i*50_000_000
            assert recorder.submit(stamp, np.zeros(14), np.zeros(14), images(stamp))
    assert recorder.close()
    replay = LiveReplay(recorder.root)
    assert replay.data["skill_invocation_id"].tolist() == ["left_attempt"]*3+["right_attempt"]*3
    labels = AnnotationStore(replay).save([new_segment(*replay.interval(0, 5), "excellent")], 0)
    result = export_feedback(replay, labels, tmp_path/"skill_export")
    assert result["skill_run_id"] == "run_a" and result["skill_plan"]["name"] == "mock plan"
    assert [f["frames"] for f in result["fragments"]] == [3, 3]
    assert [f["prompt"] for f in result["fragments"]] == ["pour left", "pour right"]
    rows = [json.loads(line) for line in (tmp_path/"skill_export/transitions.jsonl").read_text().splitlines()]
    assert rows[2]["next_state"] is None and rows[2]["transition_censored"]
    assert rows[3]["skill_context"]["skill_invocation_id"] == "right_attempt"


def test_read_mark_and_export_while_writer_still_recording(tmp_path):
    recorder = LiveRecorder(tmp_path, "test", "original_checkpoint")
    base = 1_800_000_000_000_000_000
    try:
        for i in range(3):
            assert recorder.submit(base+i*50_000_000, np.zeros(14), np.ones(14)*.02,
                images(base+i*50_000_000))
        wait_rows(recorder, 3)
        replay = LiveReplay(recorder.root)
        assert len(replay.times) == 3 and replay.metadata["status"] == "recording"
        store = AnnotationStore(replay)
        labels = store.save([new_segment(*replay.interval(0, 1), "excellent", "标注正在录制的历史部分")], 0)
        fingerprint = replay.fingerprint
        recorder.submit(base+200_000_000, np.zeros(14), np.ones(14)*.04, images(base+200_000_000), "human", 1)
        wait_rows(recorder, 4)
        assert replay.refresh() and len(replay.times) == 4
        assert replay.fingerprint == fingerprint
        assert store.load()["segments"] == labels["segments"]
        exported = export_feedback(replay, labels, tmp_path/"export")
        assert exported["complete"] and exported["fragments"][0]["quality"] == "excellent"
        assert recorder.metadata["status"] == "recording"
    finally:
        assert recorder.close()
    assert not replay.refresh()
    assert replay.metadata["status"] == "stopped"


def test_partial_tail_is_not_treated_as_a_frame(tmp_path):
    recorder = LiveRecorder(tmp_path, "test", "checkpoint")
    base = 1_800_000_000_000_000_000
    for i in range(2):
        recorder.submit(base+i*100_000_000, np.zeros(14), np.zeros(14), images(base))
    assert recorder.close()
    with (recorder.root/"frames.jsonl").open("ab") as handle:
        handle.write(b'{"unfinished":')
    replay = LiveReplay(recorder.root)
    assert len(replay.times) == 2


def test_video_keeps_recording_during_no_command_period(tmp_path):
    now = time.time_ns()
    node = SimpleNamespace(lock=threading.RLock(), images=images(now), state=lambda: np.zeros(14),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=time.time_ns())))
    recorder = LiveRecorder(tmp_path, "test", "checkpoint", observe_node=node)
    try:
        wait_rows(recorder, 2)
    finally:
        assert recorder.close()
    replay = LiveReplay(recorder.root)
    assert len(replay.times) >= 2
    assert not replay.data["action_available"].any()
    assert np.isnan(replay.data["action"]).all()
    assert set(replay.data["source"]) == {"observation"}


def test_missing_images_are_explicitly_invalid_not_future_substituted(tmp_path):
    recorder = LiveRecorder(tmp_path, "test", "checkpoint")
    base = 1_800_000_000_000_000_000
    recorder.submit(base, np.zeros(14), np.zeros(14), images(base+1_000_000_000))
    recorder.submit(base+100_000_000, np.zeros(14), np.zeros(14), {})
    assert recorder.close()
    replay = LiveReplay(recorder.root)
    assert not replay.data["valid"].any()
    assert replay.image_path(0) is None


def test_bounded_queue_reports_drops_without_blocking_or_commands(tmp_path):
    recorder = LiveRecorder(tmp_path, "test", "checkpoint", queue_size=1)
    base = 1_800_000_000_000_000_000
    for i in range(500):
        recorder.submit(base+i, np.zeros(14), np.zeros(14), {})
    assert recorder.close()
    meta = json.loads((recorder.root/"live.json").read_text())
    assert meta["dropped_commands"] > 0 and not meta["complete"]


def test_snapshot_is_read_only_and_keeps_actual_state():
    counters = {"publish": 0}
    node = SimpleNamespace(lock=threading.RLock(), images=images(10), state=lambda: np.arange(14),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=20)))
    stamp, state, frames = capture_before_publish(node)
    assert stamp == 20 and len(frames) == 3
    np.testing.assert_array_equal(state, np.arange(14))
    assert counters["publish"] == 0


def test_clock_reset_is_reported_not_silently_stitched(tmp_path):
    recorder = LiveRecorder(tmp_path, "test", "checkpoint")
    recorder.submit(100, np.zeros(14), np.zeros(14), {})
    assert not recorder.submit(90, np.zeros(14), np.zeros(14), {})
    assert not recorder.close()
    meta = json.loads((recorder.root/"live.json").read_text())
    assert meta["status"] == "recording_error" and not meta["complete"]


def test_passive_takeover_hook_cannot_publish_extra_commands(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"inference/testing"))
    from takeover_runtime import TakeoverRuntime
    from takeover_control import ControlGate, Mode
    events = []
    class Runtime(TakeoverRuntime):
        def _check_runtime(self):
            pass
    runtime = Runtime()
    runtime.node = SimpleNamespace(lock=threading.RLock(), images=images(10), state=lambda: np.zeros(14),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=20)),
        arms_fresh=lambda age: True, publish_target=lambda *args: events.append("publish"))
    runtime.cfg = SimpleNamespace(arm_age_limit=.5, command_speed=20, gripper_effort=.5)
    runtime.stop_event = threading.Event()
    runtime.control = ControlGate()
    runtime.recorder = None
    runtime.trajectory = []
    runtime.feedback_recorder = SimpleNamespace(submit=lambda *args: events.append("record") or True)
    runtime._publish(Mode.MODEL, 0, np.ones(14)*.01)
    assert events == ["publish", "record"]
    assert len(runtime.trajectory) == 1
