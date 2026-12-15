"""TEST takeover lifecycle and guarded paired publication.

Mixin contract: the host supplies node, bridge, cfg, stop_event, dry_run,
recorder, trajectory, and emit_log(). Robot and signals are duck-typed; this
module imports neither ROS nor Qt. The host retains the model execution loop.
"""
from __future__ import annotations

import threading
import time
from dataclasses import replace
import numpy as np

from runtime_contracts import ARM_IDX, GRIP_IDX
from takeover_control import ControlGate, Mode, StaleControlResult
from action_safety import sanitize_actions


class TakeoverRuntime:
    def _initialize_takeover_runtime(self):
        self.control = ControlGate(self._control_boundary)
        self.model_generation = 0
        self.ready = threading.Event()
        self.manual_thread = None
        self._next_owner_check = 0.0
        self.client = None

    def _control_boundary(self, previous, mode, generation, reason):
        if self.recorder is not None:
            try:
                self.recorder.transition(previous, mode, generation, reason)
            except BaseException:
                self.recorder.failed = True
                self.stop_event.set()
                self.node.hold_current(self.cfg.command_speed, self.cfg.gripper_effort)
                if self.client is not None:
                    self.client.abort()
                raise
        self.emit_log(f"Control {previous.value} -> {mode.value}; generation={generation}; {reason}")

    def _check_model(self):
        if self.stop_event.is_set():
            raise InterruptedError("Stop requested")
        if not self.dry_run:
            self.control.check(Mode.MODEL, self.model_generation)

    def _check_runtime(self):
        if getattr(self, "harness", None) is not None and hasattr(self.harness, "tick"):
            self.harness.tick()  # Also enforce deadlines before every physical publish.
        if self.recorder:
            self.recorder.ensure_alive()
        now = time.monotonic()
        if now >= self._next_owner_check:
            self.node.check_command_owners(1)
            if self.control.ticket()[0] in (Mode.HUMAN, Mode.RESET):
                self.node.check_master_owners()
            self._next_owner_check = now + 0.5

    def _publish(self, source, generation, target):
        def send():
            if self.stop_event.is_set():
                raise InterruptedError("Stop requested")
            self._check_runtime()
            if not self.node.arms_fresh(self.cfg.arm_age_limit):
                raise RuntimeError("Arm feedback stale at publication")
            stamp_ns = self.node.get_clock().now().nanoseconds
            current = self.node.state()
            passive_snapshot = None
            if getattr(self, "feedback_recorder", None) is not None:
                from pi05_piper.feedback.live import capture_before_publish
                passive_snapshot = capture_before_publish(self.node)
            self.node.publish_target(target, self.cfg.command_speed, self.cfg.gripper_effort)
            if passive_snapshot is not None:
                from pi05_piper.feedback.live import submit_after_publish
                accepted = submit_after_publish(self.feedback_recorder, passive_snapshot, target, source.value, generation)
                if not accepted and not getattr(self, "_feedback_warning_sent", False):
                    self._feedback_warning_sent = True
                    self.emit_log("边录边标录制丢帧或错误：检查 live.json；机器人控制逻辑未改变")
            if self.recorder:
                self.recorder.command(source, generation, stamp_ns, current, target)
            self.trajectory.append(target)
        self.control.execute(source, generation, send)

    def request_takeover(self):
        if not self.ready.is_set() or self.stop_event.is_set():
            raise RuntimeError("Wait until the physical rollout is running")
        if self.manual_thread is not None and self.manual_thread.is_alive():
            raise RuntimeError("Manual control thread is still active")
        ticket = self.control.ticket()
        if ticket[0] not in (Mode.MODEL, Mode.HOLD):
            raise RuntimeError("Control is already manual or stopped")
        generation = self.control.transition(Mode.HOLD, "operator_takeover", expected=ticket)
        if getattr(self, "harness", None) is not None:
            self.harness.on_human_takeover()
        self.manual_thread = threading.Thread(target=self._manual_loop, args=(generation,), daemon=True)
        self.manual_thread.start()

    def request_model(self):
        if getattr(self, "harness", None) is not None:
            self.harness.check_resume()
        ticket = self.control.ticket()
        if ticket[0] not in (Mode.HUMAN, Mode.RESET, Mode.HOLD):
            raise RuntimeError("No manual takeover to return")
        # Invalidate manual targets first, then verify fresh observations.
        generation = self.control.transition(Mode.HOLD, "operator_return", expected=ticket)
        self.control.execute(Mode.HOLD, generation, lambda: self.node.hold_current(
            self.cfg.command_speed, self.cfg.gripper_effort))
        if not self.node.observation_ready(min(0.5, self.cfg.observation_age_limit)):
            raise RuntimeError("Return remains in HOLD: all cameras and joints must be fresh")
        self.control.transition(Mode.MODEL, "fresh_observation_replan", expected=(Mode.HOLD, generation))
        if getattr(self, "harness", None) is not None:
            self.harness.on_resume()
        self.bridge.rollout_state.emit("running", "Model control returned; fresh replan, old chunks discarded")

    def request_stop(self):
        self.stop_event.set()
        try:
            if self.control.ticket()[0] != Mode.STOPPED:
                self.control.transition(Mode.STOPPED, "operator_stop")
        finally:
            self.node.hold_current(self.cfg.command_speed, self.cfg.gripper_effort)
            if self.client is not None:
                self.client.abort()

    def request_reset_mode(self, enabled):
        ticket = self.control.ticket()
        if ticket[0] not in (Mode.HUMAN, Mode.RESET):
            return
        self.control.transition(Mode.RESET if enabled else Mode.HUMAN,
                                "manual_reset_excluded" if enabled else "correction_resumed",
                                expected=ticket)

    def _manual_loop(self, generation):
        try:
            self.control.execute(Mode.HOLD, generation, lambda: self.node.hold_current(
                self.cfg.command_speed, self.cfg.gripper_effort))
            master = self.node.master_state()
            self.node.check_master_owners()
            current = self.node.state()
            joint_gap = float(np.max(np.abs(master[ARM_IDX] - current[ARM_IDX])))
            grip_gap = float(np.max(np.abs(master[GRIP_IDX] - current[GRIP_IDX])))
            if joint_gap > 0.15 or grip_gap > 0.01:
                raise RuntimeError(f"Takeover remains in HOLD: align masters to followers first; joint gap={joint_gap:.3f}rad, grip gap={grip_gap:.3f}m")
            generation = self.control.transition(Mode.HUMAN, "masters_aligned", expected=(Mode.HOLD, generation))
            self.bridge.rollout_state.emit("human", "Human correction active; F8 returns model control")
            cfg = replace(self.cfg, exec_steps=1,
                          max_joint_step=min(self.cfg.max_joint_step, 0.03),
                          max_gripper_step=min(self.cfg.max_gripper_step, 0.003))
            deadline = time.monotonic() + 120.0
            while not self.stop_event.is_set():
                source, generation = self.control.ticket()
                if source not in (Mode.HUMAN, Mode.RESET):
                    return
                if time.monotonic() > deadline:
                    raise RuntimeError("Manual correction time limit reached; remaining in HOLD")
                if not self.node.observation_ready(min(0.5, self.cfg.observation_age_limit)):
                    raise RuntimeError("Manual correction paused: camera or joint stream stale")
                # Reuse the same raw-jump, slew and mechanical checks as model actions.
                target, _metrics = sanitize_actions(self.node.master_state()[None, :], self.node.state(), cfg)
                try:
                    self._publish(source, generation, target[0])
                except StaleControlResult:
                    continue
                self.stop_event.wait(1.0 / self.cfg.rate_hz)
        except StaleControlResult:
            return
        except BaseException as exc:
            ticket = self.control.ticket()
            if ticket[0] in (Mode.HUMAN, Mode.RESET, Mode.HOLD) and ticket[1] == generation:
                try:
                    hold = self.control.transition(Mode.HOLD, "manual_error", expected=ticket)
                    self.control.execute(Mode.HOLD, hold, lambda: self.node.hold_current(
                        self.cfg.command_speed, self.cfg.gripper_effort))
                except Exception:
                    self.node.hold_current(self.cfg.command_speed, self.cfg.gripper_effort)
                self.bridge.rollout_state.emit("hold", str(exc))
                self.bridge.worker_error.emit("Manual control held", str(exc))
