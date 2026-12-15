"""Old collection MCAP: review even if verified action commands are missing."""
import json
from pathlib import Path
import tempfile

import numpy as np
from mcap_ros2.writer import Writer

from pi05_piper.feedback.bundle import AnnotationStore, ReplayBundle, export_feedback, new_segment
from pi05_piper.feedback.legacy import prepare_episode
from check_feedback_editor_e2e import HEADER, IMAGE

JOINT = "std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort\n"+HEADER


def main():
    with tempfile.TemporaryDirectory(prefix="feedback-legacy-") as temporary:
        root = Path(temporary)
        episode = root/"episode_old"
        (episode/"bag").mkdir(parents=True)
        base = 1_800_000_000_000_000_000
        with Writer(str(episode/"bag/bag_0.mcap")) as writer:
            joint = writer.register_msgdef("sensor_msgs/msg/JointState", JOINT)
            image_schema = writer.register_msgdef("sensor_msgs/msg/Image", IMAGE)
            for i in range(60):
                stamp = base+i*50_000_000
                header = {"stamp": {"sec": stamp//1_000_000_000, "nanosec": stamp%1_000_000_000}, "frame_id": "test"}
                message = {"header": header, "name": [], "position": [i*.001]*7, "velocity": [], "effort": []}
                for side in ("left", "right"):
                    writer.write_message(f"/puppet/joint_{side}", joint, message, log_time=stamp)
                if i%2 == 0:
                    image = {"header": header, "height": 24, "width": 32, "encoding": "rgb8", "is_bigendian": 0,
                        "step": 96, "data": bytes([60, 80, 90])*24*32}
                    for side in ("f", "l", "r"):
                        writer.write_message(f"/camera_{side}/color/image_raw", image_schema, image, log_time=stamp)
        (episode/"episode.json").write_text(json.dumps({"status": "recorded", "policy_prompt": "Pour right"}))
        (episode/"validation.json").write_text(json.dumps({"status": "fail", "conversion_ready": False}))
        prepare_episode(episode, root/"replay")
        replay = ReplayBundle(root/"replay")
        assert len(replay.times) == 60 and not replay.data["action_available"].any()
        assert np.isnan(replay.data["action"]).all()
        assert replay.image_path(5).exists()
        annotations = AnnotationStore(replay).save([new_segment(*replay.interval(5, 50), "excellent")], 0)
        descriptor = export_feedback(replay, annotations, root/"export")
        assert descriptor["fragments"][0]["suggested_use"] == "review_only_missing_action"
        rows = [json.loads(line) for line in (root/"export/transitions.jsonl").read_text().splitlines()]
        assert all(row["action"] is None for row in rows)
        print("PASS: old episode.json + actual MCAP opens, cameras/state retained, missing actions NOT fabricated")


if __name__ == "__main__":
    main()
