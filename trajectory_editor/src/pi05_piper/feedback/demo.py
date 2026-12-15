"""Clearly watermarked synthetic replay; never real robot or trainable evidence."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pi05_piper.feedback.bundle import CAMERAS, atomic_json
from pi05_piper.hgdagger import file_sha256


def create_demo(output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("演示输出目录已存在，请换一个新目录")
    output.mkdir(parents=True)
    count, fps = 240, 20
    origin = 1_800_000_000_000_000_000
    times = origin+np.arange(count, dtype=np.int64)*50_000_000
    state = np.stack([.18*np.sin(np.arange(count)/32+j/3) for j in range(14)], axis=1).astype(np.float32)
    state[:, [6, 13]] = .025
    action = state.copy()
    action[:, [0, 7]] += .03
    source = np.asarray(["model"]*count, dtype="U8")
    source[100:155], source[155:175] = "human", "reset"
    generation = np.zeros(count, dtype=np.int64)
    generation[100:155], generation[155:175], generation[175:] = 1, 2, 3
    manifest = {"schema_version": 1, "kind": "robot_feedback_replay", "complete": False,
        "demo_only": True, "source": "synthetic_demo_not_robot_data", "prompt": "演示：双臂取杯与放置（非真实轨迹）",
        "checkpoint": "DEMO_ONLY_NO_MODEL", "max_camera_age_ms": 120,
        "action_representation": "absolute_published_target_14d", "arrays": "trajectory.npz",
        "end_time_ns": int(times[-1])+50_000_000, "images": {}, "image_sha256": {}}
    for c, camera in enumerate(CAMERAS):
        paths = []
        for frame in range(count//2):
            image = Image.new("RGB", (640, 400), "#17212d")
            draw = ImageDraw.Draw(image)
            draw.rectangle((35, 110, 605, 360), fill="#293644", outline="#566675", width=2)
            phase = frame/(count/2-1)
            for side, base, color in ((0, (105, 325), "#47c8c0"), (1, (535, 325), "#c697ff")):
                x = int(base[0]+(1 if side == 0 else -1)*(110+35*math.sin(phase*6+c)))
                y = int(225+25*math.cos(phase*8+side))
                draw.line([base, (base[0], 220), (x, y)], fill=color, width=13)
                draw.ellipse((x-9, y-9, x+9, y+9), fill=color)
            draw.rectangle((295, 230, 333, 287), fill="#b7d9e1", outline="white", width=2)
            draw.rectangle((0, 0, 640, 65), fill="#ad4d37")
            draw.text((20, 15), "SYNTHETIC DEMO / NOT ROBOT DATA", fill="white", stroke_width=1)
            draw.text((20, 42), f"{camera.upper()}   {frame/10:05.1f}s", fill="white")
            relative = f"images/{camera}/{frame:05d}.jpg"
            destination = output/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            image.save(destination, quality=85)
            manifest["image_sha256"][relative] = file_sha256(destination)
            paths.append(relative)
        manifest["images"][camera] = paths
    indices = np.repeat((np.arange(count)//2)[:, None], 3, axis=1)
    image_times = np.repeat((origin+(np.arange(count)//2)*100_000_000)[:, None], 3, axis=1)
    np.savez_compressed(output/"trajectory.npz", ros_time_ns=times, state=state, action=action,
        source=source, generation=generation, sequence=np.arange(1, count+1),
        valid=np.ones(count, dtype=bool), image_index=indices, image_time_ns=image_times)
    manifest.update(complete=True, arrays_sha256=file_sha256(output/"trajectory.npz"), total_commands=count,
                    valid_commands=count)
    atomic_json(output/"bundle.json", manifest)
    return manifest
