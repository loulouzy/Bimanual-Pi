"""Read existing collection episodes without fabricating missing commands."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from pi05_piper.feedback.bundle import CAMERAS, ReplayBundle, atomic_json
from pi05_piper.feedback.prepare import iter_images
from pi05_piper.hgdagger import file_sha256
from pi05_piper.parcel_conversion.mcap_io import (ImageSpec, decode_raw_image, find_mcap,
    message_timestamp_ns, sort_and_deduplicate)
from pi05_piper.parcel_conversion.schema import JOINT_TOPICS


def prepare_episode(episode, output, max_camera_age_ms=120, progress=print, fps=20):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    episode, output = Path(episode).resolve(), Path(output).resolve()
    if not 0 < max_camera_age_ms <= 1000 or fps <= 0:
        raise ValueError("相机对齐误差和回放采样率必须为正值")
    if output.exists() or output == episode or output in episode.parents:
        raise ValueError("请选择新的回放目录，不覆盖采集数据")
    meta = json.loads((episode/"episode.json").read_text())
    if meta.get("status") != "recorded":
        raise ValueError("该采集未正常录制结束，请检查 episode.json 和 recorder.log")
    bag = find_mcap(episode)
    validation = json.loads((episode/"validation.json").read_text()) if (episode/"validation.json").exists() else {}
    joint_data = {side: ([], []) for side in ("left", "right")}
    command_data = {side: ([], []) for side in ("left", "right")}
    topics = {topic: (joint_data, side) for side, topic in JOINT_TOPICS.items()}
    topics.update({f"/bimanual/demonstration/command_{side}": (command_data, side) for side in ("left", "right")})
    progress("读取旧采集的双臂反馈与可用指令（不会用反馈补造动作）")
    with bag.open("rb") as handle:
        reader = make_reader(handle, decoder_factories=[DecoderFactory()])
        for _, channel, message, decoded in reader.iter_decoded_messages(topics=list(topics)):
            positions = np.asarray(decoded.position[:7], dtype=float)
            if positions.shape != (7,) or not np.isfinite(positions).all():
                continue
            target, side = topics[channel.topic]
            target[side][0].append(message_timestamp_ns(message, decoded))
            target[side][1].append(positions)
    for side in ("left", "right"):
        if len(joint_data[side][0]) < 2:
            raise ValueError(f"缺少 {side} 关节反馈；该条不能生成双臂轨迹")
        joint_data[side] = sort_and_deduplicate(*joint_data[side])
        if command_data[side][0]:
            command_data[side] = sort_and_deduplicate(*command_data[side])
    start = max(int(joint_data[side][0][0]) for side in ("left", "right"))
    end = min(int(joint_data[side][0][-1]) for side in ("left", "right"))
    if end <= start:
        raise ValueError("双臂反馈没有共同时间范围")
    times = start+np.rint(np.arange(int((end-start)*fps//1e9)+1)*1e9/fps).astype(np.int64)
    states, state_valid = [], np.ones(len(times), dtype=bool)
    actions, action_valid = [], np.ones(len(times), dtype=bool)
    for side in ("left", "right"):
        stamps, values = joint_data[side]
        values = np.asarray(values)
        index = np.searchsorted(stamps, times, side="right")-1
        state_valid &= (index >= 0) & (times-stamps[index.clip(0)] <= 100_000_000)
        states.append(values[index.clip(0)])
        stamps, values = command_data[side]
        if not len(stamps):
            actions.append(np.full((len(times), 7), np.nan))
            action_valid[:] = False
        else:
            stamps, values = np.asarray(stamps), np.asarray(values)
            index = np.searchsorted(stamps, times, side="right")-1
            known = (index >= 0) & (times-stamps[index.clip(0)] <= 500_000_000)
            action_valid &= known
            selected = values[index.clip(0)].copy()
            selected[~known] = np.nan
            actions.append(selected)
    times = times[state_valid]
    state = np.concatenate(states, axis=1)[state_valid].astype(np.float32)
    action = np.concatenate(actions, axis=1)[state_valid].astype(np.float32)
    action_valid = action_valid[state_valid]
    # A command topic name is not sufficient proof of training compatibility.
    # Respect the collection pipeline's provenance / coverage assessment.
    if validation.get("conversion_ready") is not True or not validation.get("has_demonstration_commands"):
        action_valid[:] = False
    intervals = validation.get("action_segments", {}).get("usable_intervals_ns", [])
    if validation.get("requires_segmented_conversion"):
        retained = np.zeros(len(times), dtype=bool)
        for interval in intervals:
            if isinstance(interval, dict):
                a, b = interval.get("start_ns"), interval.get("end_ns")
            else:
                a, b = interval[:2]
            if a is not None and b is not None:
                retained |= (times >= int(a)) & (times < int(b))
        action_valid &= retained
    action[~action_valid] = np.nan
    if len(times) < 2:
        raise ValueError("有效双臂反馈不足两帧")
    output.mkdir(parents=True)
    manifest = {"schema_version": 1, "kind": "robot_feedback_replay", "complete": False,
        "source": str(episode), "source_kind": "collection_episode", "demo_only": False,
        "prompt": meta.get("policy_prompt") or meta.get("instruction") or meta.get("task", "unknown"),
        "checkpoint": "human_demonstration_no_policy", "arrays": "trajectory.npz", "max_camera_age_ms": max_camera_age_ms,
        "action_representation": "absolute_published_target_14d", "images": {}, "image_sha256": {},
        "collection_validation": validation.get("status", "not_run"),
        "action_warning": "只读回放：缺少双臂已验证指令或采集校验未通过，动作不能用于策略训练" if not action_valid.all() else "",
        "episode_sha256": file_sha256(episode/"episode.json")}
    atomic_json(output/"bundle.json", manifest)
    progress("索引旧录制相机画面")
    camera_times = {camera: [] for camera in CAMERAS}
    for camera, stamp, _ in iter_images(bag):
        camera_times[camera].append(stamp)
    indices = np.full((len(times), 3), -1, dtype=np.int64)
    image_times = np.zeros((len(times), 3), dtype=np.int64)
    requested = {}
    for column, camera in enumerate(CAMERAS):
        stamps = np.unique(camera_times[camera])
        if len(stamps) == 0:
            requested[camera] = set()
            manifest["images"][camera] = []
            continue
        positions = np.searchsorted(stamps, times, side="right")-1
        exists = positions >= 0
        selected = stamps[positions[exists]]
        wanted = sorted(set(int(t) for t in selected))
        mapping = {stamp: i for i, stamp in enumerate(wanted)}
        indices[exists, column] = [mapping[int(t)] for t in selected]
        image_times[exists, column] = selected
        manifest["images"][camera] = [f"images/{camera}/{stamp}.jpg" for stamp in wanted]
        requested[camera] = set(wanted)
    progress("生成旧采集回放画面")
    for camera, stamp, message in iter_images(bag):
        if stamp not in requested[camera]:
            continue
        spec = ImageSpec(message.height, message.width, message.encoding.lower(), message.step)
        rgb = decode_raw_image(bytes(message.data), spec)
        relative = f"images/{camera}/{stamp}.jpg"
        destination = output/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(destination, quality=92)
        manifest["image_sha256"][relative] = file_sha256(destination)
        requested[camera].remove(stamp)
    if any(requested.values()):
        raise ValueError("旧采集画面索引不完整")
    valid = np.all((image_times > 0) & (times[:, None]-image_times <= int(max_camera_age_ms*1e6)), axis=1)
    np.savez_compressed(output/"trajectory.npz", ros_time_ns=times, state=state, action=action,
        source=np.asarray(["demonstration"]*len(times)), generation=np.zeros(len(times), dtype=np.int64),
        sequence=np.arange(len(times), dtype=np.int64), action_available=action_valid,
        image_index=indices, image_time_ns=image_times, valid=valid)
    manifest.update(arrays_sha256=file_sha256(output/"trajectory.npz"), complete=True,
        end_time_ns=int(times[-1])+round(1e9/fps), total_commands=len(times), valid_commands=int(valid.sum()),
        verified_action_frames=int(action_valid.sum()), bag_sha256=file_sha256(bag))
    atomic_json(output/"bundle.json", manifest)
    ReplayBundle(output)
    progress(f"旧采集导入完成：{len(times)} 个观察，{action_valid.sum()} 个已验证双臂动作")
    return manifest
