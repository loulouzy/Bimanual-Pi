"""Offline visual QA and optional read-only real-rollout cut/export smoke test."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"gui"), str(ROOT/"src")]
import numpy as np
from PyQt5.QtWidgets import QApplication
from feedback_editor import FeedbackEditor
from pi05_piper.feedback.bundle import AnnotationStore, ReplayBundle
from pi05_piper.feedback.demo import create_demo
from pi05_piper.feedback.editing import empty_edit, split_range, remove_range, export_rollout, freeze_prefix
from pi05_piper.feedback.live import LiveReplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-rollout", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    create_demo(args.output/"demo")
    app = QApplication.instance() or QApplication([])
    window = FeedbackEditor(args.output)
    window.open_bundle(args.output/"demo")
    window.show()
    window.resize(1480, 1020)
    app.processEvents()
    window.set_selection(40, 79)
    window.split_rollout_range()
    window.delete_rollout_range()
    window.select_rollout_clip(window.cut_clips[-1]["start_ns"], 100)
    app.processEvents()
    window.grab().save(str(args.output/"linked_cuts_wide.png"))
    window.resize(1050, 760)
    app.processEvents()
    window.grab().save(str(args.output/"linked_cuts_compact.png"))
    print("Qt preview sizes:", window.width(), window.height(), flush=True)
    window.dirty = window.form_dirty = False
    window.close()
    window.deleteLater()
    app.processEvents()
    if args.real_rollout:
        path = args.real_rollout.resolve()
        source = LiveReplay(path) if (path/"live.json").exists() else ReplayBundle(path)
        tracked = [p for p in (path/"frames.jsonl", path/"annotations.json", path/"trajectory.npz") if p.exists()]
        from pi05_piper.hgdagger import file_sha256
        before = {str(p): file_sha256(p) for p in tracked}
        stop = min(30, len(source.times))
        endpoint = int(source.times[stop]) if stop < len(source.times) else source.end
        frozen = freeze_prefix(source, int(source.times[stop-1]), endpoint)
        annotations = {"schema_version": 1, "bundle_sha256": frozen.fingerprint, "revision": 0,
                       "segments": [], "edit": empty_edit(frozen)}
        start, end = frozen.interval(5, min(10, stop-2))
        annotations["edit"] = remove_range(frozen, annotations["edit"], start, end)
        result = export_rollout(frozen, annotations, args.output/"real_cut_snapshot", progress=print)
        replay = ReplayBundle(args.output/"real_cut_snapshot")
        expected = (frozen.times < start) | (frozen.times >= end)
        np.testing.assert_array_equal(replay.data["ros_time_ns"], frozen.times[expected])
        np.testing.assert_allclose(replay.data["action"], frozen.data["action"][expected], equal_nan=True)
        after = {str(p): file_sha256(p) for p in tracked}
        if source.metadata.get("status") != "recording":
            assert before == after, "Read-only QA changed source data"
        print(json.dumps({"real_source_samples": len(source.times), "snapshot_samples": stop,
            "retained_samples": len(replay.times), "clips": len(result["clips"]),
            "video": result["video"]["path"], "source_unchanged": before == after}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
