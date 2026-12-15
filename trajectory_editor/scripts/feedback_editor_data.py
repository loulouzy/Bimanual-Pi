#!/usr/bin/env python3
"""Prepare offline editor replay data, create a demo or export segment labels."""
import argparse
import json
from pathlib import Path

from pi05_piper.feedback.bundle import AnnotationStore, ReplayBundle, export_feedback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Read a finalized Harness recording; never start ROS")
    prepare.add_argument("--session", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--max-camera-age-ms", default=120, type=float)
    demo = commands.add_parser("demo", help="Synthetic watermarked data; not for training")
    demo.add_argument("--output", required=True, type=Path)
    export = commands.add_parser("export", help="Neutral data archive; not RL training")
    export.add_argument("--bundle", required=True, type=Path)
    export.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if (args.session/"episode.json").exists():
            from pi05_piper.feedback.legacy import prepare_episode
            prepare_episode(args.session, args.output, args.max_camera_age_ms)
        else:
            from pi05_piper.feedback.prepare import prepare_session
            prepare_session(args.session, args.output, args.max_camera_age_ms)
    elif args.command == "demo":
        from pi05_piper.feedback.demo import create_demo
        create_demo(args.output)
        print("演示素材已创建，仅用于界面体验，不是机器人数据")
    else:
        if (args.bundle/"live.json").exists():
            from pi05_piper.feedback.live import LiveReplay
            bundle = LiveReplay(args.bundle)
        else:
            bundle = ReplayBundle(args.bundle)
        result = export_feedback(bundle, AnnotationStore(bundle).load(), args.output)
        print(json.dumps({"fragments": len(result["fragments"]), "excluded": len(result["excluded"]),
                          "training_ready": result["training_ready"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
