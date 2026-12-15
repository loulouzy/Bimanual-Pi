"""Serial skill contracts; fake acceptance evidence is ONLY under pytest tmp_path."""
import copy
import json
from pathlib import Path

import pytest

from pi05_piper.skills import (TaskRun, default_plan, digest, load_catalog,
    register_acceptance, robot_issues, validate_plan, write_json)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def catalog():
    return load_catalog(ROOT)


def verified_project(tmp_path):
    root = tmp_path/"fake_project"
    catalog = load_catalog(ROOT)
    write_json(root/"config/robot_skills.json", catalog)
    checkpoint = root/catalog["skills"][1]["checkpoint"]
    write_json(checkpoint/"params/_METADATA", {"synthetic_test_only": True})
    evidence = root/"FAKE_TEST_EVIDENCE.json"
    write_json(evidence, {"synthetic": True, "not_a_robot_acceptance": True})
    for name in ("pour_left", "pour_right"):
        register_acceptance(root, name, evidence, "pytest mock", "Synthetic fixture; not real skill validation")
    return root, load_catalog(root), checkpoint


def test_default_plan_is_pinned_and_pending_skills_cannot_run_robot(catalog, tmp_path):
    plan = default_plan(catalog)
    validate_plan(plan, catalog)
    assert len(robot_issues(plan, catalog, ROOT)) == 2
    with pytest.raises(ValueError, match="验收"):
        TaskRun(plan, catalog, tmp_path, mode="robot", project_root=ROOT)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("field,value", [("cycles", 0), ("cycles", 21), ("cycles", True), ("catalog_sha256", "changed")])
def test_invalid_plan_fields_rejected(catalog, field, value):
    plan = default_plan(catalog)
    plan[field] = value
    with pytest.raises(ValueError):
        validate_plan(plan, catalog)


@pytest.mark.parametrize("field,value", [("timeout_s", float("nan")), ("timeout_s", 0),
    ("chunk_budget", True), ("max_retries", 3), ("shell", "echo unsafe")])
def test_invalid_step_overrides_rejected(catalog, field, value):
    plan = default_plan(catalog)
    plan["steps"][1][field] = value
    with pytest.raises(ValueError):
        validate_plan(plan, catalog)


def test_missing_scene_handoff_and_final_review_rejected(catalog):
    plan = default_plan(catalog)
    del plan["steps"][2]
    with pytest.raises(ValueError, match="现场"):
        validate_plan(plan, catalog)
    plan = default_plan(catalog)
    plan["steps"].pop()
    with pytest.raises(ValueError, match="task_review"):
        validate_plan(plan, catalog)


def test_registration_is_bound_to_evidence_checkpoint_and_catalog(tmp_path):
    root, catalog, checkpoint = verified_project(tmp_path)
    plan = default_plan(catalog)
    assert robot_issues(plan, catalog, root, checkpoint) == []
    assert robot_issues(plan, catalog, root, root/"wrong_checkpoint")
    (root/"FAKE_TEST_EVIDENCE.json").write_text("changed")
    assert len(robot_issues(plan, catalog, root)) == 2
    changed = copy.deepcopy(catalog)
    changed["skills"][1]["prompt"] = "another task"
    with pytest.raises(ValueError, match="catalog"):
        validate_plan(plan, changed)


def test_preview_completion_is_not_physical_success_and_run_is_frozen(catalog, tmp_path):
    plan = default_plan(catalog)
    run = TaskRun(plan, catalog, tmp_path)
    plan["steps"][1]["chunk_budget"] = 49
    assert run.plan["steps"][1]["chunk_budget"] == 4
    run.start()
    while run.status != "succeeded":
        if run.status == "executing":
            for _ in range(run.step["chunk_budget"]):
                run.chunk_done()
            assert run.status == "executing"
            run.request_verification()
        run.confirm(True, "synthetic test", run.invocation_id)
    s = json.loads((run.root/"run.json").read_text())
    assert s["physical_success"] is None and s["demo_only"] and not s["training_ready"]
    assert s["plan_sha256"] == digest(json.loads((run.root/"plan.json").read_text()))
    assert len(s["results"]) == 5


def test_stale_outcome_timeout_and_cancel_do_not_advance(catalog, tmp_path):
    clock = [10.0]
    run = TaskRun(default_plan(catalog), catalog, tmp_path, clock=lambda: clock[0])
    run.start()
    stale = run.invocation_id
    run.confirm(True, "scene checked", stale)
    run.request_verification()
    with pytest.raises(RuntimeError, match="Stale"):
        run.confirm(True, "late dialog", stale)
    assert run.index == 1
    clock[0] += 121
    assert run.check_timeout() and run.status == "timed_out"
    with pytest.raises(RuntimeError):
        run.confirm(True, "too late", run.invocation_id)
    assert run.index == 1
    other = TaskRun(default_plan(catalog), catalog, tmp_path)
    other.start()
    other.cancel()
    with pytest.raises(RuntimeError):
        other.confirm(True, "cancelled", other.invocation_id)


def test_retries_are_explicit_bounded_and_use_new_invocation(catalog, tmp_path):
    plan = default_plan(catalog)
    plan["steps"][0]["max_retries"] = 1
    run = TaskRun(plan, catalog, tmp_path)
    run.start()
    old = run.invocation_id
    run.confirm(False, "scene not ready", old)
    run.retry("operator restaged")
    assert run.retries == 1 and run.invocation_id != old
    run.confirm(False, "still unsafe", run.invocation_id)
    with pytest.raises(RuntimeError, match="Retry"):
        run.retry("again")


def test_multiple_cycles_require_new_scene_confirmation(catalog, tmp_path):
    plan = default_plan(catalog)
    plan["cycles"] = 2
    run = TaskRun(plan, catalog, tmp_path)
    run.start()
    for _ in range(5):
        if run.status == "executing":
            run.request_verification()
        run.confirm(True, "mock evidence", run.invocation_id)
    assert run.cycle == 2 and run.index == 0 and run.status == "awaiting_verification"
