"""Versioned serial skill plans and observable execution, without ROS or Qt.

This module never publishes, starts processes, evaluates code, or trains models.
Physical adapters must hold their existing authority gate before advancing a run.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
import uuid


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", value)


def load_catalog(root):
    root = Path(root)
    catalog = json.loads((root/"config/robot_skills.json").read_text())
    if catalog.get("schema_version") != 1:
        raise ValueError("Unsupported skill catalog")
    seen = set()
    for skill in catalog["skills"]:
        key = (skill["id"], skill["version"])
        if not _identifier(key[0]) or key in seen or skill["kind"] not in ("operator_check", "policy"):
            raise ValueError("Invalid/duplicate skill or unsupported executable kind")
        if not isinstance(key[1], int) or isinstance(key[1], bool) or key[1] < 1:
            raise ValueError("Skill version must be positive")
        if skill["kind"] == "policy" and (not skill.get("prompt", "").strip() or not skill.get("checkpoint")):
            raise ValueError("Policy skill needs a pinned prompt and checkpoint")
        if skill.get("resources") != (["left_arm", "right_arm"] if skill["kind"] == "policy" else []):
            raise ValueError("Current 14D policy skills reserve BOTH arms; parallelism is unsupported")
        seen.add(key)
    return catalog


def find_skill(catalog, skill_id, version):
    if not _identifier(skill_id) or type(version) is not int or version < 1:
        raise ValueError("Invalid skill id/version")
    for skill in catalog["skills"]:
        if (skill["id"], skill["version"]) == (skill_id, version):
            return skill
    raise ValueError(f"Unknown skill/version: {skill_id}@{version}")


def new_step(skill):
    return {"id": "step_"+uuid.uuid4().hex[:12], "skill_id": skill["id"],
        "skill_version": skill["version"], "timeout_s": 120.0,
        "chunk_budget": 4, "max_retries": 0, "note": ""}


def default_plan(catalog):
    ids = ("scene_ready", "pour_left", "scene_ready", "pour_right", "task_review")
    return {"schema_version": 1, "kind": "robot_serial_skill_plan",
        "name": "双侧倾倒 · 人工逐步验收", "catalog_sha256": digest(catalog), "cycles": 1,
        "steps": [new_step(next(s for s in catalog["skills"] if s["id"] == name)) for name in ids]}


def validate_plan(plan, catalog):
    if plan.get("schema_version") != 1 or plan.get("kind") != "robot_serial_skill_plan":
        raise ValueError("Unsupported skill plan")
    if set(plan) - {"schema_version", "kind", "name", "catalog_sha256", "cycles", "steps"}:
        raise ValueError("Unknown plan fields; executable code/parallel graphs are not accepted")
    if plan.get("catalog_sha256") != digest(catalog):
        raise ValueError("Skill catalog changed; explicitly rebuild/review this plan")
    if not isinstance(plan.get("name"), str) or not plan["name"].strip():
        raise ValueError("Plan needs a name")
    cycles = plan.get("cycles")
    if type(cycles) is not int or not 1 <= cycles <= 20:
        raise ValueError("Cycles must be 1..20 (no unlimited autonomous retry)")
    if not isinstance(plan.get("steps"), list) or not 1 <= len(plan["steps"]) <= 100:
        raise ValueError("A plan needs 1..100 serial steps")
    ids, scene = set(), False
    for step in plan["steps"]:
        if set(step) != {"id", "skill_id", "skill_version", "timeout_s", "chunk_budget", "max_retries", "note"}:
            raise ValueError("Step fields must match the skill interface; arbitrary overrides are forbidden")
        if not _identifier(step["id"]) or step["id"] in ids:
            raise ValueError("Duplicate/invalid step id")
        ids.add(step["id"])
        skill = find_skill(catalog, step["skill_id"], step["skill_version"])
        timeout = step["timeout_s"]
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not 1 <= timeout <= 600:
            raise ValueError("Step timeout must be finite, 1..600 seconds")
        if type(step["chunk_budget"]) is not int or not 1 <= step["chunk_budget"] <= 50:
            raise ValueError("Chunk budget must be 1..50; it is NOT a success condition")
        if type(step["max_retries"]) is not int or not 0 <= step["max_retries"] <= 2:
            raise ValueError("Retries must be 0..2 and require explicit restaging")
        if not isinstance(step["note"], str):
            raise ValueError("Step note must be text")
        if skill["kind"] == "policy":
            if not scene:
                raise ValueError("每个策略技能前需要“现场就绪检查”，不能假设上一动作已恢复场景")
            scene = False
        elif skill["id"] == "scene_ready":
            scene = True
    if plan["steps"][0]["skill_id"] != "scene_ready":
        raise ValueError("Every cycle must begin with scene_ready; arm homing is not scene reset")
    if plan["steps"][-1]["skill_id"] != "task_review":
        raise ValueError("End with task_review so finished commands are not mistaken for task success")
    return copy.deepcopy(plan)


def robot_issues(plan, catalog, root, checkpoint=None):
    validate_plan(plan, catalog)
    root, issues, paths = Path(root), [], set()
    for step in plan["steps"]:
        skill = find_skill(catalog, step["skill_id"], step["skill_version"])
        if skill["kind"] != "policy":
            continue
        path = (root/skill["checkpoint"]).resolve()
        paths.add(path)
        meta = path/"params/_METADATA"
        verification = skill.get("verification", {})
        receipt_path = root/verification.get("receipt", "__missing_receipt__")
        try:
            receipt = json.loads(receipt_path.read_text())
            expected = {"skill_id": skill["id"], "skill_version": skill["version"],
                "prompt": skill["prompt"], "checkpoint": str(path),
                "checkpoint_metadata_sha256": file_digest(meta)}
            if verification.get("status") != "verified" or receipt.get("accepted") is not True:
                raise ValueError("not accepted")
            if any(receipt.get(k) != v for k, v in expected.items()) or not receipt.get("operator") or not receipt.get("evidence"):
                raise ValueError("receipt is not bound to this skill/prompt/checkpoint")
            evidence = (root/receipt["evidence"]).resolve()
            if not evidence.is_file() or file_digest(evidence) != receipt.get("evidence_sha256"):
                raise ValueError("acceptance evidence missing/changed")
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            issues.append(f"{skill['name']}：缺少与当前技能/模型绑定的实机验收记录")
    if len(paths) != 1:
        issues.append("首版必须使用同一个 checkpoint，不支持执行中热切换模型")
    if checkpoint is not None and paths != {Path(checkpoint).resolve()}:
        issues.append("Harness 选中的 checkpoint 与技能计划不一致")
    return list(dict.fromkeys(issues))


def register_acceptance(root, skill_id, evidence, operator, note):
    """Record an operator's EXPLICIT acceptance, not automatic skill verification.

    Only call after the operator requested registration following real tests.
    The catalog hash changes, invalidating old plans until explicitly rebuilt.
    """
    root, evidence = Path(root).resolve(), Path(evidence).resolve()
    if not operator.strip() or not note.strip() or not evidence.is_file():
        raise ValueError("Existing real-test evidence, operator and acceptance notes are required")
    catalog = load_catalog(root)
    skill = next(s for s in catalog["skills"] if s["id"] == skill_id)
    if skill["kind"] != "policy":
        raise ValueError("Only policy skills require robot acceptance registration")
    checkpoint = (root/skill["checkpoint"]).resolve()
    receipt = {"schema_version": 1, "accepted": True, "kind": "operator_skill_acceptance",
        "skill_id": skill["id"], "skill_version": skill["version"], "prompt": skill["prompt"],
        "checkpoint": str(checkpoint), "checkpoint_metadata_sha256": file_digest(checkpoint/"params/_METADATA"),
        "operator": operator.strip(), "note": note.strip(), "time": time.time(),
        "evidence": str(evidence), "evidence_sha256": file_digest(evidence),
        "automatic_validation": False}
    relative = Path("config/skill_acceptance")/(skill_id+"_"+uuid.uuid4().hex+".json")
    write_json(root/relative, receipt)
    write_json(root/"config/skill_acceptance"/("catalog_before_"+uuid.uuid4().hex+".json"), catalog)
    skill["verification"] = {"status": "verified", "receipt": str(relative)}
    write_json(root/"config/robot_skills.json", catalog)
    return root/relative


class TaskRun:
    """Event-driven, finite, serial executor. Adapters implement physical work.

    Preview and robot runs have separate provenance. A step never succeeds from
    elapsed time/chunk counts. Confirmation is bound to its invocation token.
    """
    def __init__(self, plan, catalog, output_root, *, mode="preview", project_root=None,
                 checkpoint=None, on_enter=None, clock=time.monotonic, stamp=None):
        if mode not in ("preview", "robot"):
            raise ValueError("Unsupported execution mode")
        self.plan = validate_plan(plan, catalog)
        self.catalog = copy.deepcopy(catalog)
        if mode == "robot":
            issues = robot_issues(plan, catalog, project_root, checkpoint)
            if issues:
                raise ValueError("\n".join(issues))
        self.mode, self.clock, self.stamp, self.on_enter = mode, clock, stamp, on_enter
        self.lock = threading.RLock()
        self.run_id = uuid.uuid4().hex
        self.root = Path(output_root)/(mode+"_"+self.run_id)
        self.root.mkdir(parents=True, exist_ok=False)
        self.status, self.index, self.cycle = "idle", 0, 1
        self.invocation_id, self.reason, self.chunks, self.retries = "", "", 0, 0
        self.deadline = None
        self.results = []
        self.feedback_path = None
        self.started = clock()
        write_json(self.root/"plan.json", self.plan)
        write_json(self.root/"catalog.json", self.catalog)
        self.event("created")

    @property
    def step(self):
        return self.plan["steps"][self.index]

    @property
    def skill(self):
        return find_skill(self.catalog, self.step["skill_id"], self.step["skill_version"])

    def snapshot(self):
        with self.lock:
            return {"schema_version": 1, "run_id": self.run_id, "mode": self.mode,
                "plan_sha256": digest(self.plan), "catalog_sha256": digest(self.catalog),
                "status": self.status, "reason": self.reason, "step_id": self.step["id"],
                "step_index": self.index, "skill_id": self.skill["id"], "skill_name": self.skill["name"],
                "invocation_id": self.invocation_id, "cycle": self.cycle, "cycles": self.plan["cycles"],
                "chunks": self.chunks, "retries": self.retries, "max_retries": self.step["max_retries"],
                "deadline_remaining_s": max(0, self.deadline-self.clock()) if self.deadline else None,
                "demo_only": self.mode == "preview", "training_ready": False,
                "physical_success": (self.status == "succeeded") if self.mode == "robot" and self.status in
                    ("succeeded", "failed", "cancelled", "timed_out") else None,
                "feedback_path": self.feedback_path,
                "result_count": len(self.results),
                "results": copy.deepcopy([r for r in self.results if r["cycle"] == self.cycle])}

    def event(self, name, **details):
        summary = self.snapshot()
        payload = {**{key: value for key, value in summary.items() if key != "results"}, "event": name, "time": time.time(),
            "elapsed_s": self.clock()-self.started, **details}
        if self.stamp:
            payload["ros_time_ns"] = int(self.stamp())
        # Log failures propagate: physical adapter must stop/hold, never continue.
        with (self.root/"events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False)+"\n")
        write_json(self.root/"run.json", self.snapshot())

    def start(self):
        with self.lock:
            if self.status != "idle":
                raise RuntimeError("Run already started")
            self._enter()

    def _enter(self):
        self.invocation_id = uuid.uuid4().hex
        self.chunks, self.reason = 0, ""
        self.deadline = self.clock()+self.step["timeout_s"]
        self.status = "awaiting_verification" if self.skill["kind"] == "operator_check" else "executing"
        self.event("step_entered", prompt=self.skill.get("prompt"), resources=self.skill["resources"])
        if self.on_enter:
            try:
                self.on_enter(self)
            except BaseException as exc:
                self.status, self.reason = "failed", str(exc)
                self.event("adapter_failed")
                raise

    def check_timeout(self):
        with self.lock:
            if self.status in ("executing", "awaiting_verification", "correcting") and self.clock() >= self.deadline:
                self.status, self.reason = "timed_out", "步骤超时，必须停止；不会按时间认定成功"
                self.event("timeout")
                return True
            return False

    def request_verification(self, reason="budget_reached"):
        with self.lock:
            if self.status not in ("executing", "correcting"):
                raise RuntimeError("Step is not executing")
            self.status, self.reason = "awaiting_verification", reason
            self.event("verification_requested")

    def chunk_done(self):
        with self.lock:
            if self.status != "executing":
                return False
            self.chunks += 1
            self.event("chunk_finished")
            return self.chunks >= self.step["chunk_budget"]

    def confirm(self, success, reason, invocation_id):
        with self.lock:
            if self.check_timeout():
                raise RuntimeError("Step timed out")
            if self.status != "awaiting_verification" or invocation_id != self.invocation_id:
                raise RuntimeError("Stale outcome or step is not awaiting verification")
            if type(success) is not bool or not reason.strip():
                raise ValueError("Explicit success/failure and observed evidence required")
            self.results.append({"cycle": self.cycle, "step_id": self.step["id"],
                "invocation_id": self.invocation_id, "success": success, "reason": reason,
                "mode": self.mode})
            self.event("operator_outcome", success=success, evidence=reason)
            if not success:
                self.status, self.reason = "failed", reason
                self.event("step_failed")
                return
            self.event("step_succeeded")
            if self.index+1 == len(self.plan["steps"]):
                if self.cycle == self.plan["cycles"]:
                    self.status, self.deadline = "succeeded", None
                    self.event("run_succeeded")
                    return
                self.cycle += 1
                self.index = 0
            else:
                self.index += 1
            self.retries = 0
            self._enter()

    def retry(self, reason):
        with self.lock:
            if self.status != "failed" or self.retries >= self.step["max_retries"] or not reason.strip():
                raise RuntimeError("Retry unavailable; requires explicit restaging and remaining budget")
            self.retries += 1
            self.event("operator_restaged", evidence=reason)
            self._enter()

    def cancel(self, reason="operator_cancelled"):
        with self.lock:
            if self.status not in ("succeeded", "cancelled", "timed_out"):
                self.status, self.reason, self.deadline = "cancelled", reason, None
                self.event("cancelled")

    def mark(self, event, **fields):
        with self.lock:
            self.event(event, **fields)
