"""Immutable replay bundles, versioned interval labels and neutral data exports.

Quality labels are human judgements, NOT calibrated RL rewards. No robot,
policy, optimizer or model dependency belongs in this module.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile
import uuid

import numpy as np

from pi05_piper.hgdagger import file_sha256

QUALITIES = {"excellent": "优秀", "good": "正常", "bad": "错误", "uncertain": "无法判断"}
QUALITIES.update(success="成功", suboptimal="次优", failure="失败")
CAMERAS = ("front", "left", "right")


def contained(root, name):
    path = (Path(root) / name).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Bundle path escapes its directory")
    return path


def atomic_json(path, data):
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix=".feedback-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


class ReplayBundle:
    def __init__(self, root):
        self.root = Path(root).resolve()
        path = self.root / "bundle.json"
        self.manifest = json.loads(path.read_text())
        if (self.manifest.get("schema_version") != 1 or self.manifest.get("kind") != "robot_feedback_replay"
                or self.manifest.get("complete") is not True):
            raise ValueError("Not a complete robot feedback replay bundle")
        self.fingerprint = file_sha256(path)
        array_path = contained(self.root, self.manifest["arrays"])
        if file_sha256(array_path) != self.manifest["arrays_sha256"]:
            raise ValueError("Replay arrays have changed since preparation")
        with np.load(array_path, allow_pickle=False) as archive:
            self.data = {key: archive[key] for key in archive.files}
        self.times = self.data["ros_time_ns"]
        count = len(self.times)
        minimum = 1 if self.manifest.get("source") == "edited_rollout" else 2
        if count < minimum or self.times.dtype.kind not in "iu" or np.any(np.diff(self.times) <= 0):
            raise ValueError("At least two strictly increasing command timestamps required")
        self.data.setdefault("action_available", np.ones(count, dtype=bool))
        for name in ("state", "action"):
            values = self.data[name]
            check = values if name == "state" else values[self.data["action_available"]]
            contract = self.manifest.get("signal_contract", {})
            width = 16 if contract.get("kind") == "explicit_joint_deg_cartesian_mm_xyzw_v1" else 14
            x1 = contract.get("kind") == "x1_joint_rad_gripper_ratio_v1"
            if x1:
                sides = contract.get("arm_order")
                if sides not in (["left"], ["right"], ["left", "right"]):
                    raise ValueError("Invalid X1 arm order")
                width = 7*len(sides)
                expected_names = [f"{s}_{n}" for s in sides for n in ("j1", "j2", "j3", "j4", "j5", "j6", "gripper")]
                if (contract.get(name+"_names") != expected_names or
                        contract.get(name+"_units") != (["rad"]*6+["ratio_0_closed_1_open"])*len(sides)):
                    raise ValueError("X1 requires explicit joint radians and normalized gripper units")
            if (width == 16 or x1) and (len(contract.get(name+"_names", [])) != width or
                                len(contract.get(name+"_units", [])) != width):
                raise ValueError("Explicit 16D/X1 signal contracts require explicit names and units")
            if values.shape != (count, width) or not np.isfinite(check).all():
                raise ValueError(f"Invalid {name}: verified values must be finite Nx{width}")
        for name in ("source", "generation", "sequence", "valid"):
            if self.data[name].shape != (count,):
                raise ValueError(f"Invalid per-command field: {name}")
        if not set(self.data["source"].tolist()) <= {"model", "human", "reset", "demonstration", "observation"}:
            raise ValueError("Unsupported command source")
        for name in ("image_index", "image_time_ns"):
            if self.data[name].shape != (count, 3):
                raise ValueError(f"Invalid per-camera field: {name}")
        stamps = self.data["image_time_ns"]
        if np.any(stamps > self.times[:, None]):
            raise ValueError("Replay contains future images")
        age_limit = int(self.manifest["max_camera_age_ms"] * 1e6)
        required = self.manifest.get("required_cameras", list(CAMERAS))
        if not required or not set(required) <= set(CAMERAS):
            raise ValueError("Invalid required cameras")
        columns = [CAMERAS.index(camera) for camera in required]
        expected_valid = np.all((stamps[:, columns] > 0) & (self.times[:, None]-stamps[:, columns] <= age_limit), axis=1)
        if self.manifest.get("timing_verified") is False:
            expected_valid[:] = False
        if not np.array_equal(self.data["valid"], expected_valid):
            raise ValueError("Replay validity mask disagrees with camera timestamps")
        for column, camera in enumerate(CAMERAS):
            paths = self.manifest["images"][camera]
            indices = self.data["image_index"][:, column]
            if np.any(indices < -1) or np.any(indices >= len(paths)):
                raise ValueError("Invalid image index")
            if not np.array_equal(indices < 0, stamps[:, column] <= 0):
                raise ValueError("Missing image indices disagree with timestamps")
            for image in paths:
                if not contained(self.root, image).is_file():
                    raise ValueError(f"Missing replay image: {image}")
        self.origin = int(self.times[0])
        self.end = int(self.manifest["end_time_ns"])
        if self.end <= int(self.times[-1]):
            raise ValueError("Invalid replay endpoint")
        if "sample_duration_ns" in self.data:
            durations = self.data["sample_duration_ns"]
            if (durations.shape != (count,) or durations.dtype.kind not in "iu" or np.any(durations <= 0)
                    or np.any(self.times+durations > np.append(self.times[1:], self.end))):
                raise ValueError("Invalid edited sample durations")
            expected = np.concatenate(([0], np.cumsum(durations)))[:-1]
            if not np.array_equal(self.data.get("edited_time_ns"), expected):
                raise ValueError("Edited clock disagrees with sample durations")
            boundary = self.data.get("break_before")
            if boundary is None or boundary.shape != (count,) or boundary.dtype.kind != "b" or not boundary[0]:
                raise ValueError("Edited replay requires explicit splice boundaries")
        self.seconds = (self.times-self.origin) / 1e9
        self.duration = (self.end-self.origin) / 1e9

    def image_path(self, index, camera="front"):
        column = CAMERAS.index(camera)
        image_index = int(self.data["image_index"][index, column])
        if image_index < 0:
            return None
        return contained(self.root, self.manifest["images"][camera][image_index])

    def frame_at(self, seconds):
        return int(np.searchsorted(self.seconds, seconds, side="right").clip(1, len(self.times))-1)

    def interval(self, first, last):
        first, last = sorted((int(first), int(last)))
        return int(self.times[first]), int(self.times[last+1]) if last+1 < len(self.times) else self.end


def validate_segments(bundle, segments):
    previous_end = bundle.origin
    seen = set()
    for segment in sorted(segments, key=lambda row: row["start_ns"]):
        start, end = segment["start_ns"], segment["end_ns"]
        if (not isinstance(start, int) or not isinstance(end, int) or
                not bundle.origin <= start < end <= bundle.end):
            raise ValueError("片段超出录制范围，或起止时间无效")
        if start < previous_end:
            raise ValueError("标注区间重叠：请调整边界，不要给同一动作重复打标签")
        if segment.get("quality") not in QUALITIES:
            raise ValueError("未知质量标签")
        if not isinstance(segment.get("note", ""), str):
            raise ValueError("备注必须为文字")
        if not segment.get("id") or segment["id"] in seen:
            raise ValueError("重复或缺少片段 ID")
        if not np.any((bundle.times >= start) & (bundle.times < end)):
            raise ValueError("片段中没有实际执行的动作")
        seen.add(segment["id"])
        previous_end = end


def new_segment(start, end, quality="uncertain", note="", stage=""):
    return {"id": uuid.uuid4().hex, "start_ns": int(start), "end_ns": int(end),
            "quality": quality, "note": note, "stage": stage}


class AnnotationStore:
    def __init__(self, bundle):
        self.bundle = bundle
        self.path = bundle.root / "annotations.json"

    def load(self):
        from .editing import empty_edit, validate_edit
        if not self.path.exists():
            return {"schema_version": 1, "bundle_sha256": self.bundle.fingerprint, "revision": 0,
                    "segments": [], "edit": empty_edit(self.bundle)}
        data = json.loads(self.path.read_text())
        if data.get("schema_version") != 1 or data.get("bundle_sha256") != self.bundle.fingerprint:
            raise ValueError("标注与回放数据版本不匹配")
        validate_segments(self.bundle, data["segments"])
        data.setdefault("edit", empty_edit(self.bundle))
        validate_edit(self.bundle, data["edit"])
        return data

    @contextmanager
    def _lock(self):
        with (self.bundle.root/".annotations.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def save(self, segments, expected_revision, *, edit=None):
        from .editing import validate_edit
        validate_segments(self.bundle, segments)
        with self._lock():
            previous = self.load()
            if previous["revision"] != expected_revision:
                raise ValueError("另一窗口已修改标注，请重新打开素材后再编辑")
            current_edit = previous["edit"] if edit is None else edit
            validate_edit(self.bundle, current_edit)
            history = self.bundle.root/"annotation_history"
            history.mkdir(exist_ok=True)
            if self.path.exists():
                backup = history / f"revision_{previous['revision']:06d}.json"
                with backup.open("x", encoding="utf-8") as handle:
                    json.dump(previous, handle, ensure_ascii=False, indent=2)
            data = {**previous, "revision": expected_revision+1,
                    "segments": sorted(segments, key=lambda row: row["start_ns"]), "edit": current_edit}
            atomic_json(self.path, data)
            return data


def export_feedback(bundle, annotations, output):
    """Export variable-length labelled transitions; do not invent dense rewards.

    Every label can yield multiple fragments, split at control changes, gaps,
    stale observations and RESET. Short fragments remain available for a future
    masked training loader; no padding or HG-DAgger impersonation is performed.
    """
    validate_segments(bundle, annotations["segments"])
    from .editing import effective_segments
    segments = effective_segments(bundle, annotations)
    if annotations.get("bundle_sha256") != bundle.fingerprint:
        raise ValueError("Annotations refer to another replay bundle")
    if not annotations["segments"]:
        raise ValueError("请先添加至少一个片段标注")
    if not segments:
        raise ValueError("已标注的内容全部被剪掉，请撤销删除或重新标注保留块")
    output = Path(output).resolve()
    if output.exists() or output == bundle.root or output in bundle.root.parents:
        raise ValueError("导出必须使用新的目录，不覆盖已有数据")
    output.mkdir(parents=True)
    descriptor = {"schema_version": 1, "complete": False, "kind": "robot_segment_feedback",
        "bundle_sha256": bundle.fingerprint, "annotation_revision": annotations["revision"],
        "source": bundle.manifest["source"], "prompt": bundle.manifest["prompt"],
        "checkpoint": bundle.manifest["checkpoint"], "demo_only": bundle.manifest.get("demo_only", False),
        "edit": annotations.get("edit"),
        "capture_status": getattr(bundle, "metadata", {}).get("status"),
        "capture_dropped_samples": getattr(bundle, "metadata", {}).get("dropped_commands", 0),
        "training_ready": False, "quality_is_reward": False,
        "skill_plan": bundle.manifest.get("skill_plan"), "skill_catalog": bundle.manifest.get("skill_catalog"),
        "skill_run_id": bundle.manifest.get("skill_run_id"),
        "action_representation": bundle.manifest.get("action_representation", "absolute_published_target_14d"),
        "signal_contract": bundle.manifest.get("signal_contract"),
        "time_basis": bundle.manifest.get("time_basis", "ros_time_ns"),
        "timing_verified": bundle.manifest.get("timing_verified"), "fragments": [], "excluded": [],
        "notes": "Neutral feedback archive, not a trained reward model or an RL/LeRobot dataset"}
    atomic_json(output/"feedback.json", descriptor)
    image_map = {}
    import shutil
    with (output/"transitions.jsonl").open("x", encoding="utf-8") as handle:
        for segment in sorted(segments, key=lambda row: row["start_ns"]):
            indices = np.flatnonzero((bundle.times >= segment["start_ns"]) & (bundle.times < segment["end_ns"]))
            runs, pending = [], []
            for i in indices:
                i = int(i)
                source = str(bundle.data["source"][i])
                usable = source != "reset" and bool(bundle.data["valid"][i])
                if pending:
                    prev = pending[-1]
                    boundary = (i != prev+1 or source != bundle.data["source"][prev]
                        or bundle.data["generation"][i] != bundle.data["generation"][prev]
                        or bundle.times[i]-bundle.times[prev] > 100_000_000
                        or (bundle.data["action_available"][i] and bundle.data["action_available"][prev]
                            and bundle.data["sequence"][i] != bundle.data["sequence"][prev]+1)
                        or bundle.data["action_available"][i] != bundle.data["action_available"][prev])
                    if "skill_invocation_id" in bundle.data:
                        boundary = boundary or bundle.data["skill_invocation_id"][i] != bundle.data["skill_invocation_id"][prev]
                    if boundary or not usable:
                        runs.append(pending)
                        pending = []
                if usable:
                    pending.append(i)
                else:
                    descriptor["excluded"].append({"frame": i, "segment_id": segment["id"],
                        "reason": "reset" if source == "reset" else
                            "unverified_timing" if bundle.manifest.get("timing_verified") is False else "stale_or_missing_camera"})
            if pending:
                runs.append(pending)
            for run in runs:
                fragment_id = f"fragment_{len(descriptor['fragments']):05d}"
                relative = fragment_id+".npz"
                np.savez_compressed(output/relative, **{key: value[run] for key, value in bundle.data.items()})
                source = str(bundle.data["source"][run[0]])
                actions_known = bool(np.all(bundle.data["action_available"][run]))
                skill_context = ({key: (int(bundle.data[key][run[0]]) if key == "skill_cycle" else str(bundle.data[key][run[0]]))
                    for key in ("skill_id", "skill_step_id", "skill_invocation_id", "skill_prompt", "skill_cycle")}
                    if "skill_invocation_id" in bundle.data else {})
                descriptor["fragments"].append({**segment, "fragment_id": fragment_id,
                    "skill_context": skill_context, "prompt": skill_context.get("skill_prompt") or descriptor["prompt"],
                    "frames": len(run), "start_ns": int(bundle.times[run[0]]), "last_ns": int(bundle.times[run[-1]]),
                    "source": source, "arrays": relative, "arrays_sha256": file_sha256(output/relative),
                    "action_available": actions_known,
                    "full_50_step_window_count": max(0, len(run)-49) if actions_known else 0,
                    "suggested_use": ("review_only_missing_action" if not actions_known else
                        "positive_sft_candidate" if segment["quality"] == "excellent" else "quality_feedback")})
                for position, i in enumerate(run):
                    images = {}
                    for camera in CAMERAS:
                        path = bundle.image_path(i, camera)
                        if path is None:
                            images[camera] = None
                            continue
                        if path not in image_map:
                            expected = bundle.manifest.get("image_sha256", {}).get(str(path.relative_to(bundle.root)))
                            if expected is None or file_sha256(path) != expected:
                                raise ValueError("回放画面已被修改，不能导出未核验数据")
                            name = f"images/{camera}/{path.name}"
                            dest = output/name
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(path, dest)
                            image_map[path] = name
                        images[camera] = image_map[path]
                    nxt = run[position+1] if position+1 < len(run) else None
                    handle.write(json.dumps({"fragment_id": fragment_id, "frame_index": i,
                        "ros_time_ns": int(bundle.times[i]), "state": bundle.data["state"][i].tolist(),
                        "action": bundle.data["action"][i].tolist() if actions_known else None, "images": images,
                        "action_available": actions_known,
                        "image_time_ns": bundle.data["image_time_ns"][i].tolist(),
                        "source": source, "quality": segment["quality"], "stage": segment.get("stage", ""),
                        "skill_context": skill_context, "prompt": skill_context.get("skill_prompt") or descriptor["prompt"],
                        "note": segment.get("note", ""), "reward": None, "terminal": None,
                        "next_frame_index": nxt,
                        "next_state": bundle.data["state"][nxt].tolist() if nxt is not None else None,
                        "transition_censored": nxt is None}, ensure_ascii=False, allow_nan=False)+"\n")
    descriptor["image_sha256"] = {name: file_sha256(output/name) for name in image_map.values()}
    descriptor["transitions_sha256"] = file_sha256(output/"transitions.jsonl")
    descriptor["complete"] = True
    atomic_json(output/"feedback.json", descriptor)
    return descriptor
