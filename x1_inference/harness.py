"""Stage harness for live inference: the 3-stage soda-water StageTracker plus alarms, override, and audit trail.

The policy (fast brain) is memoryless; the harness keeps the task state. It is fed the measured 14-d state at
the control rate by a sampler thread in the controller, supplies the prompt for every policy request, and raises
alarms when a stage runs far longer than in the demonstrations. A slow-brain VLM monitor can later post its own
alarms / suggestions through ``external_alarm`` without touching the control loop.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from .cup_grasp import CupGrasp
from .stage_tracker import R_GRIP, STAGES, StageTracker

# Seconds (~1.5x the longest demonstration across 40 real pouring soda water recordings).
STAGE_TIMEOUT_S = dict(grasp_soda_and_cup=30., pour_soda_water=55., place_soda_and_cup=30.)
RIGHT_GRASP_TIMEOUT_S = 18.
RIGHT_OPEN = 0.60


def arm_from_prompt(prompt):
    return 'one' if 'one arm' in str(prompt or '').lower() else 'both'


def _strip_advantage_prefix(prompt):
    text = str(prompt or '')
    for prefix in ('Advantage: positive. ', 'Advantage: negative. '):
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


class StageHarness:
    def __init__(self, arm='both', fps=30, *, fine=False, timeouts=None, right_grasp_timeout_s=RIGHT_GRASP_TIMEOUT_S,
                 on_event=None, single_stage=False, pour_top_timeout_s=0., cup_grasp_assist=False,
                 require_right_grasp_s=0., pour_relaxed_timeout=False):
        self.tracker = StageTracker(arm=arm, fps=fps, fine=fine, pour_top_timeout_s=pour_top_timeout_s,
                                    pour_relaxed_timeout=pour_relaxed_timeout,
                                    require_right_grasp_s=require_right_grasp_s)
        self.timeouts = dict(STAGE_TIMEOUT_S, **(timeouts or {}))
        self.right_grasp_timeout_s = right_grasp_timeout_s
        self.on_event = on_event or (lambda kind, **data: None)
        self.lock = threading.Lock()
        self.alarms = []             # active alarms: dict(code, message, stage, since)
        self._raised = set()         # codes already raised in the current stage (each fires once per stage)
        self.samples = 0
        self.last_state = None
        self.finished = False
        self.single_stage = single_stage
        self.stage_held = False
        self.prompt_reset = 0
        self.cup = CupGrasp() if cup_grasp_assist and arm == 'both' else None

    # ---- feed ---------------------------------------------------------------------------------
    def feed(self, state, *, stamp=None):
        state = np.asarray(state, dtype=float)
        with self.lock:
            if self.single_stage and self.finished:
                return None, []
            if self.stage_held:
                self.samples += 1
                self.last_state = state
                self.tracker.tick += 1
                return None, []
            transition = self.tracker.update(state, advance=not self.single_stage)
            self.samples += 1
            self.last_state = state
            if transition is not None:
                if self.cup is not None:
                    self.cup = CupGrasp()
                self._raised.clear()
                self.alarms = [a for a in self.alarms if a['code'].startswith('external')]
            seconds = self.tracker.seconds_in_stage()
            stage = self.tracker.stage
            new = []
            if transition and transition[3] == 'pour_top_timeout':
                self.prompt_reset += 1  # discard the expired pour plan immediately
                new.append(dict(code='pour_top_timeout', message='倒苏打水 L_J6 在峰值附近停留超时，已切换放回提示词'))
            limit = self.timeouts.get(stage)
            if limit and seconds > limit and 'timeout' not in self._raised:
                new.append(dict(code='timeout', message=f'阶段 {stage} 已持续 {seconds:.0f} s，超过 {limit:.0f} s（示教最长约 2/3）'))
            if (self.tracker.arm == 'both' and stage == 'grasp_soda_and_cup'
                    and seconds > self.right_grasp_timeout_s
                    and state[R_GRIP] > RIGHT_OPEN and 'right_grasp' not in self._raised):
                new.append(dict(code='right_grasp', message=f'抓取阶段已 {seconds:.0f} s 右夹爪仍张开：右手可能没抓到杯子，'
                                                            '请检查杯子位置和升降高度'))
            if self.tracker.arm == 'both' and stage == 'grasp_soda_and_cup':
                if self.cup is not None and stamp is not None:
                    new.extend(a for a in self.cup.observe(state, stamp) if a['code'] not in self._raised)
                for alarm in new:
                    alarm['advisory_only'] = True
            for alarm in new:
                self._raised.add(alarm['code'])
                alarm.update(stage=stage, since=time.time())
                self.alarms.append(alarm)
            if stage == 'place_soda_and_cup' and self.tracker.both_released:
                self.finished = True
            if self.single_stage and transition is not None:
                self.finished = True
        if transition is not None and not self.single_stage:
            self.on_event('stage_transition', tick=transition[0], from_stage=transition[1], to_stage=transition[2],
                          reason=transition[3], prompt=self.prompt())
        for alarm in new:
            self.on_event('stage_alarm', **alarm)
        return transition, new

    # ---- outputs ------------------------------------------------------------------------------
    @property
    def stage(self):
        with self.lock:
            return self.tracker.stage

    def prompt(self):
        with self.lock:
            return self.tracker.prompt()

    def cup_plan(self, rid, prompt, gripper):
        with self.lock:
            if (self.cup is not None and self.tracker.stage == 'grasp_soda_and_cup'
                    and _strip_advantage_prefix(prompt) == self.tracker.prompt()):
                self.cup.plan(rid, gripper)

    def discard_cup_plan(self):
        with self.lock:
            if self.cup is not None:
                self.cup.clear_plans()

    def cup_command(self, rid, target, state, stamp):
        with self.lock:
            if self.cup is None or self.tracker.stage != 'grasp_soda_and_cup':
                return target, None
            return self.cup.command(rid, target, state, stamp)

    def scheduling_state(self):
        with self.lock:
            return self.tracker.prompt(), self.tracker.stage, self.prompt_reset

    def snapshot(self):
        with self.lock:
            t = self.tracker
            return dict(arm=t.arm, stage=t.stage, stage_index=STAGES.index(t.stage), detail=t.detail(),
                        seconds_in_stage=t.seconds_in_stage(),
                        left_grasped=t.left_grasped, right_grasped=t.right_grasped,
                        left_released=t.left_released, right_released=t.right_released,
                        prompt=t.prompt(), alarms=[dict(a) for a in self.alarms], samples=self.samples,
                        history=[list(h) for h in t.history[-8:]], finished=self.finished,
                        single_stage=self.single_stage)

    # ---- operator / slow brain ----------------------------------------------------------------
    def set_stage_hold(self, held):
        with self.lock:
            self.stage_held = bool(held)

    def finish_single_stage(self, reason='单阶段完成'):
        with self.lock:
            self.stage_held = False
            self.finished = True
            record = (self.tracker.tick, self.tracker.stage, self.tracker.stage, reason)
            self.tracker.history.append(record)
            self.prompt_reset += 1
            self._raised.clear()
            self.alarms = []
        self.on_event('stage_override', tick=record[0], from_stage=record[1], to_stage=record[2],
                      reason=reason, prompt=self.prompt())

    def override(self, stage, reason='人工切换'):
        if stage not in STAGES:
            raise ValueError('未知阶段：' + str(stage))
        with self.lock:
            self.stage_held = False
            record = self.tracker._go(stage, reason)
            if self.cup is not None:
                self.cup = CupGrasp()
            self.prompt_reset += 1
            self._raised.clear()
            self.alarms = []
        self.on_event('stage_override', tick=record[0], from_stage=record[1], to_stage=stage, reason=reason,
                      prompt=self.prompt())

    def step(self, delta):
        if self.single_stage:
            raise ValueError('单阶段运行期间不能切换阶段')
        index = STAGES.index(self.tracker.stage) + delta
        self.override(STAGES[max(0, min(len(STAGES) - 1, index))], '人工' + ('下一阶段' if delta > 0 else '上一阶段'))

    def external_alarm(self, code, message):
        with self.lock:
            alarm = dict(code='external_' + code, message=message, stage=self.tracker.stage, since=time.time())
            self.alarms = [a for a in self.alarms if a['code'] != alarm['code']] + [alarm]
        self.on_event('stage_alarm', **alarm)

    def acknowledge(self):
        with self.lock:
            self.alarms = []

    def set_pour_relaxed_timeout(self, enabled):
        with self.lock:
            self.tracker.pour_relaxed_timeout = bool(enabled)
