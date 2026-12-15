"""Prepare recorded MCAP + audit sessions for the offline editor, in two passes.

Raw image payloads are never retained for the entire recording in RAM. The
first pass indexes timestamps, the second compresses referenced camera frames.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from pi05_piper.feedback.bundle import CAMERAS, ReplayBundle, atomic_json
from pi05_piper.hgdagger import file_sha256
from pi05_piper.parcel_conversion.mcap_io import ImageSpec, decode_raw_image, find_mcap, message_timestamp_ns
from pi05_piper.parcel_conversion.schema import CAMERA_TOPICS


def read_audit(session):
    session = Path(session)
    meta = json.loads((session/"session.json").read_text())
    if meta.get("bag_finalized") is not True:
        raise ValueError("录制尚未正常关闭，不能导入")
    rows = [json.loads(line) for line in (session/"audit.jsonl").read_text().splitlines() if line]
    if (not rows or rows[0].get("event") != "session_start" or rows[-1].get("event") != "session_end"
            or rows[-1].get("bag_finalized") is not True
            or rows[0].get("action_representation") != "absolute_published_target_14d"):
        raise ValueError("不是完整的 Harness 指令录制，或动作约定不兼容")
    if not rows[0].get("prompt", "").strip() or not rows[0].get("checkpoint"):
        raise ValueError("录制缺少任务或 checkpoint 信息")
    if rows[0]["checkpoint"] != meta.get("checkpoint") or rows[0]["prompt"] != meta.get("prompt"):
        raise ValueError("会话元数据与 audit 不一致")
    active, previous, commands = None, -1, []
    for row in rows:
        stamp = row["ros_time_ns"]
        if not isinstance(stamp, int) or stamp <= 0 or stamp < previous:
            raise ValueError("录制时钟倒退或无效")
        previous = stamp
        if row.get("event") == "control_boundary":
            active = (row["source"], row["generation"])
        elif row.get("event") == "command":
            if active != (row.get("source"), row.get("generation")):
                raise ValueError("指令与控制权日志不匹配")
            if row["source"] not in ("model", "human", "reset") or row.get("paired_publish_succeeded") is not True:
                raise ValueError("存在未确认成功发布的指令")
            if commands and (stamp <= commands[-1]["ros_time_ns"] or row["sequence"] <= commands[-1]["sequence"]):
                raise ValueError("指令时间或序号没有严格递增")
            for key in ("state_at_publish", "action"):
                values = np.asarray(row[key], dtype=float)
                if values.shape != (14,) or not np.isfinite(values).all():
                    raise ValueError(f"无效的 14 维指令/反馈字段：{key}")
            commands.append(row)
    if len(commands) < 2:
        raise ValueError("至少需要两个实际执行指令")
    return meta, rows, commands


def iter_images(path):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    topic_camera = {topic: key.rsplit(".", 1)[-1] for key, topic in CAMERA_TOPICS.items()}
    with Path(path).open("rb") as handle:
        reader = make_reader(handle, decoder_factories=[DecoderFactory()])
        for _, channel, message, decoded in reader.iter_decoded_messages(topics=list(topic_camera), log_time_order=True):
            yield topic_camera[channel.topic], message_timestamp_ns(message, decoded), decoded


def prepare_session(session, output, max_camera_age_ms=120, progress=print):
    session, output = Path(session).resolve(), Path(output).resolve()
    if output.exists() or output == session or output in session.parents:
        raise ValueError("请选择新的回放目录，不能覆盖录制或已有素材")
    if not 0 < max_camera_age_ms <= 1000:
        raise ValueError("相机对齐允许误差必须在 0～1000ms 内")
    meta, audit, commands = read_audit(session)
    bag = find_mcap(session)
    bag_stat = (bag.stat().st_size, bag.stat().st_mtime_ns)
    output.mkdir(parents=True)
    manifest = {"schema_version": 1, "kind": "robot_feedback_replay", "complete": False,
        "demo_only": False, "source": str(session), "prompt": meta["prompt"], "checkpoint": meta["checkpoint"],
        "action_representation": "absolute_published_target_14d", "state_representation": "measured_at_command_publication",
        "audit_sha256": file_sha256(session/"audit.jsonl"), "max_camera_age_ms": max_camera_age_ms,
        "arrays": "trajectory.npz", "images": {}, "image_sha256": {}}
    atomic_json(output/"bundle.json", manifest)
    progress("扫描相机时间戳（第 1/2 遍；不将完整视频载入内存）")
    camera_stamps = {camera: [] for camera in CAMERAS}
    for camera, stamp, _message in iter_images(bag):
        camera_stamps[camera].append(stamp)
    if any(not stamps for stamps in camera_stamps.values()):
        raise ValueError("录制缺少三相机中的某一路，回放包保持不完整")
    times = np.asarray([row["ros_time_ns"] for row in commands], dtype=np.int64)
    indices = np.full((len(times), 3), -1, dtype=np.int64)
    image_times = np.zeros((len(times), 3), dtype=np.int64)
    requested = {}
    for column, camera in enumerate(CAMERAS):
        stamps = np.unique(camera_stamps[camera])
        positions = np.searchsorted(stamps, times, side="right")-1
        exists = positions >= 0
        selected = np.zeros(len(times), dtype=np.int64)
        selected[exists] = stamps[positions[exists]]
        # Keep even stale images for honest review, but mark them unusable.
        wanted = sorted(set(int(stamp) for stamp in selected[exists]))
        requested[camera] = set(wanted)
        mapping = {stamp: index for index, stamp in enumerate(wanted)}
        indices[exists, column] = [mapping[int(stamp)] for stamp in selected[exists]]
        image_times[:, column] = selected
        manifest["images"][camera] = [f"images/{camera}/{stamp}.jpg" for stamp in wanted]
    progress("压缩关联画面（第 2/2 遍）")
    for camera, stamp, message in iter_images(bag):
        if stamp not in requested[camera]:
            continue
        spec = ImageSpec(int(message.height), int(message.width), str(message.encoding).lower(), int(message.step))
        array = decode_raw_image(bytes(message.data), spec)
        relative = f"images/{camera}/{stamp}.jpg"
        destination = output/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(destination, quality=92)
        manifest["image_sha256"][relative] = file_sha256(destination)
        requested[camera].remove(stamp)
    if any(requested.values()):
        raise ValueError("第二遍扫描中缺少画面，源录制可能发生变化")
    valid = np.all((image_times > 0) & (times[:, None]-image_times <= int(max_camera_age_ms*1e6)), axis=1)
    np.savez_compressed(output/"trajectory.npz", ros_time_ns=times,
        state=np.asarray([row["state_at_publish"] for row in commands], dtype=np.float32),
        action=np.asarray([row["action"] for row in commands], dtype=np.float32),
        source=np.asarray([row["source"] for row in commands], dtype="U8"),
        generation=np.asarray([row["generation"] for row in commands], dtype=np.int64),
        sequence=np.asarray([row["sequence"] for row in commands], dtype=np.int64),
        image_index=indices, image_time_ns=image_times, valid=valid)
    manifest["arrays_sha256"] = file_sha256(output/"trajectory.npz")
    manifest["bag_sha256"] = file_sha256(bag)
    if ((bag.stat().st_size, bag.stat().st_mtime_ns) != bag_stat
            or file_sha256(session/"audit.jsonl") != manifest["audit_sha256"]):
        raise ValueError("导入过程中源录制发生变化，回放包保持不完整")
    step = max(1, int(np.median(np.diff(times))))
    manifest["end_time_ns"] = min(int(times[-1])+step, int(audit[-1]["ros_time_ns"]))
    if manifest["end_time_ns"] <= int(times[-1]):
        manifest["end_time_ns"] = int(times[-1])+1
    manifest["complete"] = True
    manifest["valid_commands"] = int(valid.sum())
    manifest["total_commands"] = len(times)
    atomic_json(output/"bundle.json", manifest)
    ReplayBundle(output)
    progress(f"准备完成：{len(times)} 个动作，{valid.sum()} 个相机对齐有效动作")
    return manifest
