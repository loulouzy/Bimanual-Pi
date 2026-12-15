"""Synthetic actual ROS2 MCAP -> streaming replay -> labels -> standalone export."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np
from mcap_ros2.writer import Writer

from pi05_piper.feedback.bundle import AnnotationStore, ReplayBundle, export_feedback, new_segment
from pi05_piper.feedback.prepare import prepare_session

HEADER = """
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""
IMAGE = "std_msgs/Header header\nuint32 height\nuint32 width\nstring encoding\nuint8 is_bigendian\nuint32 step\nuint8[] data\n"+HEADER


def main():
    with tempfile.TemporaryDirectory(prefix="feedback-editor-e2e-") as directory:
        root = Path(directory)
        session = root/"session_recorded"
        (session/"bag").mkdir(parents=True)
        base = 1_800_000_000_000_000_000
        rows = [{"event": "session_start", "ros_time_ns": base-2, "prompt": "双臂操作测试",
                 "checkpoint": "synthetic_checkpoint", "action_representation": "absolute_published_target_14d"},
                {"event": "control_boundary", "ros_time_ns": base-1, "source": "model", "generation": 0}]
        with Writer(str(session/"bag/bag_0.mcap")) as writer:
            schema = writer.register_msgdef("sensor_msgs/msg/Image", IMAGE)
            for frame in range(120):
                tick = base+frame*50_000_000
                source, generation = ("model", 0) if frame < 40 else ("human", 1) if frame < 80 else ("reset", 2)
                if frame in (40, 80):
                    rows.append({"event": "control_boundary", "ros_time_ns": tick-1, "source": source, "generation": generation})
                state = [float(frame)/1000]*14
                action = [float(frame)/1000+.02]*14
                rows.append({"event": "command", "ros_time_ns": tick, "source": source, "generation": generation,
                    "sequence": frame+1, "paired_publish_succeeded": True, "state_at_publish": state, "action": action})
                if frame%2 == 0:
                    image = {"header": {"stamp": {"sec": tick//1_000_000_000, "nanosec": tick%1_000_000_000}, "frame_id": "test"},
                        "height": 48, "width": 64, "encoding": "rgb8", "step": 64*3, "is_bigendian": 0,
                        "data": bytes([frame, 80, 120])*64*48}
                    for camera in ("f", "l", "r"):
                        writer.write_message(f"/camera_{camera}/color/image_raw", schema, image, log_time=tick)
        rows.append({"event": "session_end", "ros_time_ns": base+6_000_000_000, "bag_finalized": True})
        (session/"audit.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        (session/"session.json").write_text(json.dumps({"bag_finalized": True, "prompt": "双臂操作测试", "checkpoint": "synthetic_checkpoint"}))
        output = root/"replay"
        prepare_session(session, output)
        replay = ReplayBundle(output)
        assert len(replay.times) == 120 and replay.data["valid"].all()
        assert len(replay.manifest["images"]["front"]) == 60
        assert np.all(replay.data["image_time_ns"] <= replay.times[:, None])
        np.testing.assert_allclose(replay.data["action"]-replay.data["state"], .02, atol=1e-7)
        labels = AnnotationStore(replay).save([new_segment(*replay.interval(10, 30), "excellent", "优秀自主执行"),
            new_segment(*replay.interval(35, 90), "bad", "错误区间与控制权切换")], 0)
        exported = export_feedback(replay, labels, root/"export")
        assert exported["complete"] and not exported["training_ready"]
        assert len(exported["fragments"]) == 3
        assert len(exported["excluded"]) == 11
        assert exported["fragments"][0]["source"] == "model"
        assert exported["fragments"][0]["quality"] == "excellent"
        data = [json.loads(line) for line in (root/"export/transitions.jsonl").read_text().splitlines()]
        assert all(row["source"] != "reset" and row["reward"] is None for row in data)
        assert all((root/"export"/path).exists() for row in data for path in row["images"].values())
        print("PASS: actual MCAP decode, causal image alignment, measured-state/issued-action distinction")
        print("PASS: autonomous excellent + model/human bad intervals, reset excluded, control changes split")
        print("PASS: standalone images+NPZ+JSONL archive; no fabricated rewards, optimizer or robot commands")


if __name__ == "__main__":
    main()
