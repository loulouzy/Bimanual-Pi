"""Non-destructive, ROS-timestamp based linked picture/action edit decisions.

Cuts are source-time boundaries, not row numbers (live rows can be reindexed).
Splices are review artifacts, never executable robot trajectories.
"""
from __future__ import annotations
import copy
import math
from pathlib import Path
import shutil
import subprocess
import uuid

import numpy as np


def empty_edit(bundle):
    return {"schema_version": 1, "origin_ns": int(bundle.origin), "observed_end_ns": int(bundle.end),
            "cuts": [], "deleted": []}


def validate_edit(bundle, edit):
    if not isinstance(edit, dict) or edit.get("schema_version") != 1:
        raise ValueError("剪辑工程版本无效")
    extent = edit.get("observed_end_ns", bundle.end)
    lower = min(bundle.origin, edit.get("origin_ns", bundle.origin)) if hasattr(bundle, "refresh") else bundle.origin
    if type(lower) is not int or type(extent) is not int or extent <= lower:
        raise ValueError("剪辑工程时长无效")
    limit = max(bundle.end, extent) if hasattr(bundle, "refresh") else bundle.end
    cuts = edit.get("cuts")
    deleted = edit.get("deleted")
    if (not isinstance(cuts, list) or any(type(t) is not int or not lower < t < limit for t in cuts)
            or cuts != sorted(set(cuts)) or not isinstance(deleted, list)):
        raise ValueError("无效的分割点")
    previous = lower
    for interval in deleted:
        if (not isinstance(interval, list) or len(interval) != 2 or any(type(t) is not int for t in interval)
                or not lower <= interval[0] < interval[1] <= limit or interval[0] < previous):
            raise ValueError("无效或重叠的删除区间")
        previous = interval[1]


def clips(bundle, edit):
    validate_edit(bundle, edit)
    inherited = (bundle.times[np.flatnonzero(bundle.data["break_before"])[1:]].tolist()
                 if "break_before" in bundle.data else [])
    if "sample_duration_ns" in bundle.data:
        ends = bundle.times+bundle.data["sample_duration_ns"]
        inherited.extend(ends[:-1][ends[:-1] < bundle.times[1:]].tolist())
    boundaries = sorted({bundle.origin, bundle.end, *inherited, *[t for t in edit["cuts"] if bundle.origin < t < bundle.end],
        *[max(bundle.origin, min(bundle.end, t)) for interval in edit["deleted"] for t in interval]})
    result = []
    for a, b in zip(boundaries, boundaries[1:]):
        if any(start <= a < end for start, end in edit["deleted"]):
            continue
        first, stop = np.searchsorted(bundle.times, [a, b])
        if stop > first:
            result.append({"start_ns": int(bundle.times[first]), "end_ns": int(b), "first": int(first), "stop": int(stop)})
    return result


def split_at(bundle, edit, stamp):
    stamp = int(stamp)
    if not any(c["start_ns"] < stamp < c["end_ns"] for c in clips(bundle, edit)):
        raise ValueError("请把播放头移到保留块内部；边界或已删除区间不能再次分割")
    result = copy.deepcopy(edit)
    result["observed_end_ns"] = max(bundle.end, result["observed_end_ns"])
    result["cuts"] = sorted(set([*result["cuts"], stamp]))
    return result


def split_range(bundle, edit, start, end):
    result = copy.deepcopy(edit)
    changed = False
    for stamp in (int(start), int(end)):
        if any(c["start_ns"] < stamp < c["end_ns"] for c in clips(bundle, result)):
            result = split_at(bundle, result, stamp)
            changed = True
    if not changed:
        raise ValueError("选区已经落在分块边界上，无需重复分割")
    return result


def remove_range(bundle, edit, start, end):
    start, end = int(start), int(end)
    if not bundle.origin <= start < end <= bundle.end:
        raise ValueError("删除范围必须在当前已录制范围内")
    if not any(c["start_ns"] < end and start < c["end_ns"] for c in clips(bundle, edit)):
        raise ValueError("这个区间已经删除")
    result = copy.deepcopy(edit)
    merged = []
    for a, b in sorted([*result["deleted"], [start, end]]):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    result["deleted"] = merged
    result["observed_end_ns"] = max(bundle.end, result["observed_end_ns"])
    return result


def trim_clip(bundle, edit, clip_start, start, end):
    clip = next((c for c in clips(bundle, edit) if c["start_ns"] == clip_start), None)
    if clip is None:
        raise ValueError("请先点击画面或动作轨道选中一个块")
    start, end = max(int(start), clip["start_ns"]), min(int(end), clip["end_ns"])
    if start >= end:
        raise ValueError("裁边选区与所选块不相交")
    result = copy.deepcopy(edit)
    if start > clip["start_ns"]:
        result = remove_range(bundle, result, clip["start_ns"], start)
    if end < clip["end_ns"]:
        result = remove_range(bundle, result, end, clip["end_ns"])
    if result == edit:
        raise ValueError("选区包含整个块，无需裁边")
    return result


def presentation(bundle, edit):
    """Exact compact review clock; original timestamps and sample rates survive."""
    source_indices, durations, groups = [], [], []
    source_ends = (bundle.times + bundle.data["sample_duration_ns"] if "sample_duration_ns" in bundle.data
                   else np.append(bundle.times[1:], bundle.end))
    for group, clip in enumerate(clips(bundle, edit)):
        indices = np.arange(clip["first"], clip["stop"], dtype=np.int64)
        ends = np.minimum(source_ends[indices], clip["end_ns"])
        source_indices.extend(indices.tolist())
        durations.extend((ends-bundle.times[indices]).tolist())
        groups.extend([group]*len(indices))
    duration = np.asarray(durations, dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(duration)))
    return {"indices": np.asarray(source_indices, dtype=np.int64), "time_ns": starts[:-1],
            "duration_ns": duration, "end_ns": int(starts[-1]), "clip_index": np.asarray(groups, dtype=np.int32)}


def effective_segments(bundle, annotations):
    """Intersect labels with kept blocks, never create transitions across cuts."""
    edit = annotations.get("edit", empty_edit(bundle))
    result = []
    for segment in annotations["segments"]:
        for clip in clips(bundle, edit):
            start, end = max(segment["start_ns"], clip["start_ns"]), min(segment["end_ns"], clip["end_ns"])
            if start < end and np.any((bundle.times >= start) & (bundle.times < end)):
                result.append({**segment, "start_ns": start, "end_ns": end})
    return result


def freeze_prefix(bundle, last_ns, end_ns):
    """Freeze a visible prefix for background export while capture continues."""
    last_ns, end_ns = int(last_ns), int(end_ns)
    if (not bundle.origin <= last_ns < end_ns or last_ns > int(bundle.times[-1])
            or (not hasattr(bundle, "refresh") and end_ns > bundle.end)):
        raise ValueError("无效的导出快照边界")
    selected = bundle.times <= last_ns
    if not np.any(selected):
        raise ValueError("快照中没有已保存采样")
    result = copy.copy(bundle)
    result.data = {key: value[selected].copy() for key, value in bundle.data.items()}
    result.times = result.data["ros_time_ns"]
    result.origin, result.end = int(result.times[0]), end_ns
    result.seconds = (result.times-result.origin)/1e9
    result.duration = (result.end-result.origin)/1e9
    result.manifest = copy.deepcopy(bundle.manifest)
    result.metadata = {**getattr(bundle, "metadata", {}), "snapshot_last_ns": last_ns, "snapshot_end_ns": end_ns}
    return result


def export_rollout(bundle, annotations, output, *, camera="front", video=True, fps=30, progress=None):
    """New standalone replay + per-clip arrays + mapped MP4 review preview.

    MP4 is resampled for viewing; exact nanosecond actions remain in NPZ. The
    frame map makes this distinction explicit. Missing actions remain NaN.
    """
    from .bundle import atomic_json, CAMERAS, contained, ReplayBundle
    from pi05_piper.hgdagger import file_sha256
    edit = annotations.get("edit", empty_edit(bundle))
    if annotations.get("bundle_sha256") != bundle.fingerprint:
        raise ValueError("剪辑工程与源回放不匹配")
    mapping = presentation(bundle, edit)
    if not len(mapping["indices"]):
        raise ValueError("全部内容已删除，不能导出空 rollout；请撤销后再导出")
    if camera not in CAMERAS or not 1 <= fps <= 60:
        raise ValueError("无效的预览视角或帧率")
    if video and shutil.which("ffmpeg") is None:
        raise ValueError("缺少 ffmpeg，无法导出 MP4；可以先导出不含视频的数据包")
    output = Path(output).resolve()
    if output.exists() or output == bundle.root or output in bundle.root.parents or bundle.root in output.parents:
        raise ValueError("请导出到源回放之外的全新目录，不覆盖任何已有数据")
    output.mkdir(parents=True)
    descriptor = {"schema_version": 1, "kind": "robot_edited_rollout", "complete": False,
        "source_bundle_sha256": bundle.fingerprint, "source_root": str(bundle.root),
        "annotation_revision": annotations["revision"], "edit": edit, "training_ready": False,
        "capture_status": getattr(bundle, "metadata", {}).get("status"),
        "snapshot_last_ns": getattr(bundle, "metadata", {}).get("snapshot_last_ns", int(bundle.times[-1])),
        "snapshot_end_ns": int(bundle.end),
        "capture_dropped_samples": getattr(bundle, "metadata", {}).get("dropped_commands", 0),
        "robot_execution_ready": False, "demo_only": bundle.manifest.get("demo_only", False),
        "duration_ns": mapping["end_ns"], "clips": [], "video": None,
        "warning": "剪辑拼接不是物理连续轨迹；不可直接发送给机器人，也不是已就绪的训练集。"}
    atomic_json(output/"cut_rollout.json", descriptor)
    indices = mapping["indices"]
    arrays = {key: value[indices].copy() for key, value in bundle.data.items()}
    arrays.update(source_frame_index=indices, edited_time_ns=mapping["time_ns"],
        sample_duration_ns=mapping["duration_ns"], edit_clip_index=mapping["clip_index"])
    # Mark source/generation/gap and edit boundaries, including adjacent cuts.
    breaks = np.ones(len(indices), bool)
    if len(indices) > 1:
        breaks[1:] = ((np.diff(indices) != 1) | (np.diff(mapping["clip_index"]) != 0)
            | (np.diff(arrays["ros_time_ns"]) > 100_000_000)
            | (arrays["source"][1:] != arrays["source"][:-1])
            | (arrays["generation"][1:] != arrays["generation"][:-1])
            | (arrays["action_available"][1:] != arrays["action_available"][:-1]))
    if "break_before" in arrays:
        breaks |= arrays["break_before"]
    arrays["break_before"] = breaks
    manifest = {**bundle.manifest, "kind": "robot_feedback_replay", "complete": False, "schema_version": 1,
        "source": "edited_rollout", "source_bundle_sha256": bundle.fingerprint, "training_ready": False,
        "robot_execution_ready": False, "arrays": "trajectory.npz", "images": {c: [] for c in CAMERAS},
        "image_sha256": {}, "end_time_ns": int(arrays["ros_time_ns"][-1]+arrays["sample_duration_ns"][-1]),
        "edit_project": edit}
    for column, name in enumerate(CAMERAS):
        copied = {}
        for position, source_index in enumerate(indices):
            image = bundle.image_path(int(source_index), name)
            if image is None:
                continue
            if image not in copied:
                relative_source = str(image.relative_to(bundle.root))
                expected = bundle.manifest.get("image_sha256", {}).get(relative_source)
                if expected is None or file_sha256(image) != expected:
                    raise ValueError("源画面已被修改，导出中止，未完成目录不会被标记可用")
                relative = f"images/{name}/{len(copied):08d}.jpg"
                destination = contained(output, relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(image, destination)
                copied[image] = len(manifest["images"][name])
                manifest["images"][name].append(relative)
                copied_hash = file_sha256(destination)
                if copied_hash != expected:
                    raise ValueError("源画面在复制过程中发生变化，不能完成导出")
                manifest["image_sha256"][relative] = copied_hash
            arrays["image_index"][position, column] = copied[image]
        if progress:
            progress(f"已打包 {name} 画面（{len(copied)} 张）")
    np.savez_compressed(output/"trajectory.npz", **arrays)
    manifest.update(arrays_sha256=file_sha256(output/"trajectory.npz"), total_commands=len(indices),
        valid_commands=int(arrays["valid"].sum()))
    for group, clip in enumerate(clips(bundle, edit)):
        selected = mapping["clip_index"] == group
        relative = f"clips/clip_{group:05d}.npz"
        (output/"clips").mkdir(exist_ok=True)
        np.savez_compressed(output/relative, **{key: value[selected] for key, value in arrays.items()})
        descriptor["clips"].append({**clip, "arrays": relative, "arrays_sha256": file_sha256(output/relative),
            "frames": int(selected.sum()), "edited_start_ns": int(mapping["time_ns"][selected][0]),
            "edited_end_ns": int((mapping["time_ns"]+mapping["duration_ns"])[selected][-1])})
    if video:
        _write_video(bundle, output, arrays, mapping, camera, fps, descriptor, progress)
    manifest["complete"] = True
    atomic_json(output/"bundle.json", manifest)
    # Each edited replay has its own identity. Retain label ROS times, not an
    # artificial adjacency between actions on opposite sides of a splice.
    exported_annotations = {**annotations, "bundle_sha256": file_sha256(output/"bundle.json"),
        "revision": 0, "segments": effective_segments(bundle, annotations), "edit": empty_edit(bundle)}
    # Clip intersections can duplicate a label ID; give each exported piece a
    # new ID while retaining the original annotation reference.
    exported_annotations["segments"] = [{**row, "source_segment_id": row["id"], "id": uuid.uuid4().hex}
                                         for row in exported_annotations["segments"]]
    atomic_json(output/"annotations.json", exported_annotations)
    descriptor["arrays_sha256"] = manifest["arrays_sha256"]
    try:
        # Exercise the same contracts the desktop reader will use.
        from .bundle import AnnotationStore
        AnnotationStore(ReplayBundle(output)).load()
    except Exception:
        manifest["complete"] = False
        atomic_json(output/"bundle.json", manifest)
        raise
    descriptor["complete"] = True
    atomic_json(output/"cut_rollout.json", descriptor)
    return descriptor


def _write_video(bundle, output, arrays, mapping, camera, fps, descriptor, progress):
    from PIL import Image, ImageDraw, ImageOps
    from .bundle import CAMERAS
    from pi05_piper.hgdagger import file_sha256
    count = math.ceil(mapping["end_ns"]*fps/1e9)
    video_times = np.rint(np.arange(count)*1e9/fps).astype(np.int64)
    rows = np.searchsorted(mapping["time_ns"], video_times, side="right")-1
    rows = np.clip(rows, 0, len(mapping["indices"])-1)
    np.savez_compressed(output/"video_frame_map.npz", video_time_ns=video_times, edited_row_index=rows,
        source_frame_index=mapping["indices"][rows], ros_time_ns=arrays["ros_time_ns"][rows])
    name = f"preview_{camera}.mp4"
    with (output/"ffmpeg.log").open("x") as log:
        process = subprocess.Popen(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "640x400", "-framerate", str(fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output/name)], stdin=subprocess.PIPE, stderr=log)
        last_path, last_image = object(), None
        try:
            for i, row in enumerate(rows):
                image_index = int(arrays["image_index"][row, CAMERAS.index(camera)])
                path = output/f"images/{camera}/{image_index:08d}.jpg" if image_index >= 0 else None
                if path != last_path:
                    if path is None:
                        image = Image.new("RGB", (640, 400), "#18202a")
                        ImageDraw.Draw(image).text((30, 180), "MISSING CAMERA / NO SYNTHETIC ACTION", fill="white")
                    else:
                        with Image.open(path) as opened:
                            image = ImageOps.pad(opened.convert("RGB"), (640, 400), color="#080c12")
                    last_image, last_path = image.tobytes(), path
                process.stdin.write(last_image)
                if progress and i % max(1, fps*2) == 0:
                    progress(f"正在导出联动视频 {i+1}/{count}")
            process.stdin.close()
            code = process.wait(timeout=60)
            if code:
                raise RuntimeError("ffmpeg 导出失败，请查看输出目录中的 ffmpeg.log")
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
    descriptor["video"] = {"path": name, "camera": camera, "fps": fps, "frames": count,
        "sha256": file_sha256(output/name), "frame_map": "video_frame_map.npz",
        "frame_map_sha256": file_sha256(output/"video_frame_map.npz"),
        "preview_resampled": True, "max_duration_rounding_ns": math.ceil(1e9/fps)}
