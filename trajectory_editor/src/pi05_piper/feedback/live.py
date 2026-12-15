"""Passive append-only inference capture; compression never runs in motion loop.

The editor reads committed JSONL rows while the writer is still recording.
Rows are committed only AFTER all referenced image files exist. Nothing here
publishes commands or imports ROS, Qt, model servers, or optimizers.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import copy
import json
from pathlib import Path
import queue
import threading
import time
import uuid

import numpy as np
from PIL import Image

from pi05_piper.feedback.bundle import CAMERAS, ReplayBundle, atomic_json, contained
from pi05_piper.hgdagger import file_sha256
from pi05_piper.parcel_conversion.mcap_io import ImageSpec, decode_raw_image


class LiveRecorder:
    def __init__(self, workspace, prompt, checkpoint, *, queue_size=64, max_camera_age_ms=120, observe_node=None):
        self.workspace = Path(workspace)
        self.root = self.workspace/"live"/("inference_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        self.root.mkdir(parents=True, exist_ok=False)
        self.metadata = {"schema_version": 1, "kind": "robot_feedback_live", "session_id": uuid.uuid4().hex,
            "prompt": prompt, "checkpoint": checkpoint, "source": str(self.root), "status": "recording",
            "max_camera_age_ms": max_camera_age_ms, "committed_rows": 0, "dropped_commands": 0,
            "heartbeat": time.time(), "complete": False}
        self.queue = queue.Queue(maxsize=queue_size)
        self.lock = threading.RLock()
        self.skill_context = {}
        self.closing = threading.Event()
        self.sequence, self.command_sequence, self.error, self.end_status = 0, 0, None, "stopped"
        self._producer_times = {}
        self._write_status()
        atomic_json(self.workspace/"latest_live.json", {"path": str(self.root), "session_id": self.metadata["session_id"]})
        self.thread = threading.Thread(target=self._worker, daemon=True, name="feedback-compression")
        self.thread.start()
        self.sampler = None
        if observe_node is not None:
            def observe():
                while not self.closing.wait(.1):
                    try:
                        stamp, state, images = capture_before_publish(observe_node)
                        self.submit(stamp, state, None, images, "observation")
                    except Exception:
                        # No fabricated feedback when streams are not ready.
                        continue
            self.sampler = threading.Thread(target=observe, daemon=True, name="feedback-video-sampler")
            self.sampler.start()

    def _write_status(self):
        if self.error:
            self.metadata.update(status="recording_error", error=self.error, complete=False)
        self.metadata["heartbeat"] = time.time()
        with self.lock:
            atomic_json(self.root/"live.json", self.metadata)

    def attach_skill_plan(self, plan, catalog, run_id, run_path):
        with self.lock:
            self.metadata.update(skill_plan=copy.deepcopy(plan), skill_catalog=copy.deepcopy(catalog),
                                 skill_run_id=run_id, skill_run_path=str(run_path))

    def set_skill_context(self, context):
        with self.lock:
            self.skill_context = copy.deepcopy(context)

    def submit(self, timestamp, state, action, images, source="model", generation=0):
        """Nonblocking; images are references to immutable ROS Image messages."""
        if self.closing.is_set() or self.error:
            return False
        with self.lock:
            producer = "observation" if action is None else "command"
            if int(timestamp) <= self._producer_times.get(producer, -1):
                self.error = "ROS clock moved backwards; recording is not a continuous training trajectory"
                return False
            self._producer_times[producer] = int(timestamp)
            self.sequence += 1
            if action is not None:
                self.command_sequence += 1
            sequence = self.command_sequence if action is not None else -1
            capture_sequence = self.sequence
            skill_context = copy.deepcopy(self.skill_context)
        record = {"ros_time_ns": int(timestamp), "sequence": sequence, "capture_sequence": capture_sequence,
            "state": np.asarray(state, dtype=float).tolist(),
            "action": np.asarray(action, dtype=float).tolist() if action is not None else None,
            "source": source, "generation": int(generation), "skill_context": skill_context}
        try:
            self.queue.put_nowait((record, dict(images)))
            return True
        except queue.Full:
            self.metadata["dropped_commands"] += 1
            return False

    def _worker(self):
        saved = {}
        last_status = time.monotonic()
        try:
            with (self.root/"frames.jsonl").open("x", encoding="utf-8", buffering=1) as handle:
                while not self.closing.is_set() or not self.queue.empty():
                    try:
                        row, images = self.queue.get(timeout=.2)
                    except queue.Empty:
                        if time.monotonic()-last_status > .5:
                            self._write_status()
                            last_status = time.monotonic()
                        continue
                    stamp = row["ros_time_ns"]
                    for key in ("state", "action"):
                        if key == "action" and row[key] is None:
                            continue
                        if np.asarray(row[key]).shape != (14,) or not np.isfinite(row[key]).all():
                            raise ValueError("Capture requires finite 14D state and action")
                    row.update(images={}, image_time_ns={}, image_sha256={})
                    for camera in CAMERAS:
                        message = images.get(camera)
                        image_stamp = 0
                        if message is not None:
                            image_stamp = int(message.header.stamp.sec)*1_000_000_000+int(message.header.stamp.nanosec)
                        if image_stamp <= 0 or image_stamp > stamp:
                            row["image_time_ns"][camera] = 0
                            row["images"][camera] = None
                            continue
                        key = (camera, image_stamp)
                        if key not in saved:
                            spec = ImageSpec(message.height, message.width, message.encoding.lower(), message.step)
                            array = decode_raw_image(bytes(message.data), spec)
                            relative = f"images/{camera}/{image_stamp}.jpg"
                            destination = self.root/relative
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(array).save(destination, quality=92)
                            saved[key] = relative, file_sha256(destination)
                        relative, digest = saved[key]
                        row["images"][camera] = relative
                        row["image_time_ns"][camera] = image_stamp
                        row["image_sha256"][relative] = digest
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
                    self.metadata["committed_rows"] += 1
                    if time.monotonic()-last_status > .5:
                        self._write_status()
                        last_status = time.monotonic()
            self.metadata["status"] = self.end_status
            self.metadata["complete"] = self.metadata["dropped_commands"] == 0
            self._write_status()
        except BaseException as exc:
            self.error = str(exc)
            self.metadata.update(status="recording_error", error=self.error, complete=False)
            try:
                self._write_status()
            except Exception:
                pass

    def close(self, status="stopped", timeout=2):
        self.end_status = status
        self.closing.set()
        self.thread.join(timeout)
        return not self.thread.is_alive() and self.error is None


def capture_before_publish(node):
    """Read-only snapshot BEFORE publication, with no image conversion or I/O."""
    with node.lock:
        state = node.state().copy()
        images = dict(node.images)
        timestamp = int(node.get_clock().now().nanoseconds)
    return timestamp, state, images


def submit_after_publish(recorder, snapshot, action, source="model", generation=0):
    if recorder is not None and snapshot is not None:
        timestamp, state, images = snapshot
        return recorder.submit(timestamp, state, action, images, source, generation)
    return True


class LiveReplay(ReplayBundle):
    """Growing replay with a stable annotation identity and partial-line handling."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.offset = 0
        self.rows = []
        self.refresh()

    def refresh(self):
        metadata = json.loads((self.root/"live.json").read_text())
        if metadata.get("kind") != "robot_feedback_live" or metadata.get("schema_version") != 1:
            raise ValueError("Not a live inference recording")
        self.fingerprint = hashlib.sha256(metadata["session_id"].encode()).hexdigest()
        path = self.root/"frames.jsonl"
        added = []
        if path.exists():
            with path.open("rb") as handle:
                handle.seek(self.offset)
                for raw in handle:
                    if not raw.endswith(b"\n"):
                        break
                    row = json.loads(raw)
                    added.append(row)
                    self.offset += len(raw)
        self.metadata = metadata
        if not added and hasattr(self, "times"):
            return False
        for row in added:
            if not isinstance(row["ros_time_ns"], int) or row["ros_time_ns"] <= 0:
                raise ValueError("Invalid live timestamp")
            for name in ("state", "action"):
                if name == "action" and row[name] is None:
                    continue
                if np.asarray(row[name]).shape != (14,) or not np.isfinite(row[name]).all():
                    raise ValueError("Invalid live action/state")
            if row["source"] not in ("model", "human", "reset", "observation"):
                raise ValueError("Invalid live control source")
            self.rows.append(row)
        # Camera sampling and publication are separate passive producers. Sort
        # by their actual acquisition/publication timestamps, never shift clocks.
        self.rows.sort(key=lambda row: (row["ros_time_ns"], row["action"] is None))
        command_times = np.asarray([row["ros_time_ns"] for row in self.rows if row["action"] is not None], dtype=np.int64)
        visible = []
        for row in self.rows:
            if row["action"] is None and len(command_times):
                pos = int(np.searchsorted(command_times, row["ros_time_ns"]))
                distance = min(abs(int(command_times[i])-row["ros_time_ns"])
                               for i in {max(0, pos-1), min(len(command_times)-1, pos)})
                if distance <= 60_000_000:
                    continue
            if visible and visible[-1]["ros_time_ns"] == row["ros_time_ns"]:
                continue
            visible.append(row)
        if len(visible) < 2:
            raise ValueError("等待推理开始：尚未收到两个已保存动作")
        n = len(visible)
        self.times = np.asarray([row["ros_time_ns"] for row in visible], dtype=np.int64)
        indices = np.full((n, 3), -1, dtype=np.int64)
        stamps = np.zeros((n, 3), dtype=np.int64)
        manifest = {**metadata, "images": {camera: [] for camera in CAMERAS}, "image_sha256": {}}
        for column, camera in enumerate(CAMERAS):
            catalog = {}
            for i, row in enumerate(visible):
                relative = row["images"].get(camera)
                if relative:
                    if relative not in catalog:
                        if not contained(self.root, relative).is_file():
                            raise ValueError("Live row references an uncommitted image")
                        catalog[relative] = len(catalog)
                        manifest["images"][camera].append(relative)
                    indices[i, column] = catalog[relative]
                    stamps[i, column] = row["image_time_ns"][camera]
                manifest["image_sha256"].update(row["image_sha256"])
        if np.any(stamps > self.times[:, None]):
            raise ValueError("Live stream contains future images")
        valid = np.all((stamps > 0) & (self.times[:, None]-stamps <= int(metadata["max_camera_age_ms"]*1e6)), axis=1)
        self.data = {"ros_time_ns": self.times, "image_index": indices, "image_time_ns": stamps,
            "valid": valid, "action_available": np.asarray([row["action"] is not None for row in visible], dtype=bool),
            **{name: np.asarray([row[name] if row[name] is not None else [np.nan]*14 for row in visible], dtype=np.float32)
               for name in ("state", "action")},
            **{name: np.asarray([row[name] for row in visible]) for name in ("source", "generation", "sequence")}}
        for field, key in (("skill_id", "skill_id"), ("skill_step_id", "step_id"),
                           ("skill_invocation_id", "invocation_id"), ("skill_prompt", "prompt")):
            self.data[field] = np.asarray([row.get("skill_context", {}).get(key, "") for row in visible], dtype=str)
        self.data["skill_cycle"] = np.asarray([row.get("skill_context", {}).get("cycle", 0) for row in visible], dtype=np.int32)
        self.manifest = manifest
        self.origin = int(self.times[0])
        self.end = int(self.times[-1])+max(1, int(np.median(np.diff(self.times))))
        self.seconds = (self.times-self.origin)/1e9
        self.duration = (self.end-self.origin)/1e9
        return True
