#!/usr/bin/env python3
"""Read a saved editor project and export linked picture/action cuts; no ROS."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from pi05_piper.feedback.bundle import AnnotationStore, ReplayBundle
from pi05_piper.feedback.editing import export_rollout, freeze_prefix
from pi05_piper.feedback.live import LiveReplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", choices=("front", "left", "right"), default="front")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--revision", type=int)
    parser.add_argument("--last-ns", type=int)
    parser.add_argument("--end-ns", type=int)
    args = parser.parse_args()
    bundle = LiveReplay(args.bundle) if (args.bundle/"live.json").is_file() else ReplayBundle(args.bundle)
    annotations = AnnotationStore(bundle).load()
    if args.revision is not None and annotations["revision"] != args.revision:
        raise ValueError("剪辑工程已被另一窗口修改，请保存并重新导出")
    if args.last_ns is not None or args.end_ns is not None:
        if args.last_ns is None or args.end_ns is None:
            raise ValueError("快照必须同时指定最后采样和终点")
        bundle = freeze_prefix(bundle, args.last_ns, args.end_ns)
    result = export_rollout(bundle, annotations, args.output,
        camera=args.camera, video=not args.no_video, progress=lambda message: print(message, flush=True))
    print(f"已完成：{len(result['clips'])} 块，{result['duration_ns']/1e9:.3f}s；{args.output}", flush=True)


if __name__ == "__main__":
    main()
