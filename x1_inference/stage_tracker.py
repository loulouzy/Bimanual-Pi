"""Online (causal) stage tracker for the dual-arm X1 pouring soda water task: the core of the inference harness.

It sees only the past and present robot state (measured 14-d `observation.state`, 30 Hz) and decides which
stage the task is in, so the memoryless policy can be given the matching per-frame stage prompt.

Calibrated empirically on measured 14-d `observation.state` across 40 real dual-arm pouring soda water
demonstrations (achieving 99.17% mean frame agreement and 40/40 completion):
  - L_GRIP open: 0.65..0.99, hold on can/glass: 0.21..0.38, release: 0.46..1.00
  - R_GRIP open: 0.75..0.99, gentle hold on deformable cup: 0.24..0.46, release: 0.76..0.99
  - L_J6 pour peak: +1.45..+1.73 rad
  - R_J1 during pour & cup placement over center tray: +0.31..+0.57 rad
  - L_J1 during soda container return to left side: -0.09..+0.23 rad

Stages and the causal events that end them (indices: L_J1=0, L_J6=5, L_GRIP=6; R_J1=7, R_GRIP=13):

  grasp_soda_and_cup  causal two-latch barrier: both the left gripper (opened > 0.55 and settled
                      closed in [0.15, 0.45)) AND the right gripper (opened > 0.60 and settled gently
                      closed in [0.15, 0.50)) have latched onto their containers, in either order.
  pour_soda_water     left wrist roll L_J6 reaches >= POUR_MIN_PEAK (0.80 rad) and returns upright
                      below POUR_END_FRACTION (0.30) * peak (or optional pour_top_timeout_s).
  place_soda_and_cup  (final) tracks cup release on the tray (R_GRIP > 0.60, R_J1 >= 0.15) and soda
                      container release on the left (L_GRIP > 0.44, L_J1 >= -0.18).

No hardware, no I/O: feed ``update(state)`` once per control step.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

L_J1, L_J3, L_J6, L_GRIP = 0, 2, 5, 6
R_J1, R_GRIP = 7, 13
STAGES = ('grasp_soda_and_cup', 'pour_soda_water', 'place_soda_and_cup')

L_GRASP_OPEN, L_GRASP_CLOSED = 0.55, 0.45
R_GRASP_OPEN, R_GRASP_CLOSED = 0.60, 0.50
GRIP_EMPTY = 0.15                     # closing below this is an empty-gripper reset, not holding a container
GRIP_SETTLE_S, GRIP_SETTLE_PTP = 0.12, 0.05

POUR_MIN_PEAK = 0.80
POUR_RELAXED_HIGH_J6 = 1.10
POUR_END_FRACTION = 0.30

R_RELEASE_OPEN = 0.60
L_RELEASE_OPEN = 0.44
PLACE_CUP_MIN_R_J1 = 0.15
PLACE_SODA_MIN_L_J1 = -0.18


@dataclass
class StageTracker:
    arm: str = 'both'
    fps: int = 30
    fine: bool = False
    stage: str = 'grasp_soda_and_cup'
    tick: int = 0
    history: list = field(default_factory=list)   # (tick, from, to, reason)

    pour_top_timeout_s: float = 0.
    pour_relaxed_timeout: bool = False
    require_right_grasp_s: float = 0.

    def __post_init__(self):
        if self.stage not in STAGES:
            raise ValueError('未知阶段：' + str(self.stage))
        settle_len = max(2, round(GRIP_SETTLE_S * self.fps))
        self._pour_window = deque(maxlen=max(1, round(self.pour_top_timeout_s * self.fps) + 1))
        self._pour_high_ticks = 0
        self._left_opened = False
        self._left_latched = False
        self._left_settle = deque(maxlen=settle_len)
        self._right_opened = False
        self._right_latched = False
        self._right_closed_ticks = 0
        self._right_settle = deque(maxlen=settle_len)
        self._right_steady = deque(maxlen=max(2, round(0.4 * self.fps)))
        self._peak = -np.inf
        self._right_released = False
        self._left_released = False
        self._stage_tick = 0

    # ---- public -----------------------------------------------------------------------------
    @property
    def left_grasped(self):
        return self._left_latched

    @property
    def right_grasped(self):
        return self._right_latched

    @property
    def left_released(self):
        return self._left_released

    @property
    def right_released(self):
        return self._right_released

    @property
    def both_released(self):
        return self._left_released and self._right_released

    def detail(self):
        return None

    def prompt(self):
        from x1_data_collection.stage_prompts import stage_prompt
        return stage_prompt(self.arm, self.stage, self.detail(), task='soda_water')

    def seconds_in_stage(self):
        return (self.tick - self._stage_tick) / self.fps

    def update(self, state, *, advance=True):
        """Advance one control step with the measured 14-d state. Returns a detected transition, optionally applying it."""
        state = np.asarray(state, dtype=float)
        l_j1, l_j6, l_grip = state[L_J1], state[L_J6], state[L_GRIP]
        r_j1 = state[R_J1] if len(state) > R_J1 else 0.0
        r_grip = state[R_GRIP] if len(state) > R_GRIP else 0.0
        transition = None

        if self.stage == 'grasp_soda_and_cup':
            # Left arm latch (soda water container)
            if l_grip > L_GRASP_OPEN:
                self._left_opened = True
                self._left_latched = False
                self._left_settle.clear()
            elif l_grip < GRIP_EMPTY:
                self._left_latched = False
                self._left_settle.clear()
            elif self._left_opened and l_grip < L_GRASP_CLOSED:
                self._left_settle.append(l_grip)
                if (len(self._left_settle) == self._left_settle.maxlen
                        and float(np.ptp(self._left_settle)) < GRIP_SETTLE_PTP):
                    self._left_latched = True
            else:
                self._left_settle.clear()

            # Right arm latch (deformable plastic cup, gentle hold aperture)
            if r_grip > R_GRASP_OPEN:
                self._right_opened = True
                self._right_latched = False
                self._right_closed_ticks = 0
                self._right_settle.clear()
                self._right_steady.clear()
            elif r_grip < GRIP_EMPTY:
                self._right_latched = False
                self._right_closed_ticks = 0
                self._right_settle.clear()
                self._right_steady.clear()
            elif self._right_opened and r_grip < R_GRASP_CLOSED:
                self._right_closed_ticks += 1
                self._right_settle.append(r_grip)
                if len(state) >= 13:
                    self._right_steady.append(state[7:13].copy())
                min_ticks = round(self.require_right_grasp_s * self.fps) if self.require_right_grasp_s > 0 else 0
                steady_ok = (
                    self.require_right_grasp_s <= 0
                    or (len(self._right_steady) == self._right_steady.maxlen
                        and float(np.max(np.ptp(self._right_steady, axis=0))) < 0.025)
                )
                if (len(self._right_settle) == self._right_settle.maxlen
                        and float(np.ptp(self._right_settle)) < GRIP_SETTLE_PTP
                        and self._right_closed_ticks >= min_ticks
                        and steady_ok):
                    self._right_latched = True
            else:
                self._right_closed_ticks = 0
                self._right_settle.clear()
                self._right_steady.clear()

            if self._left_latched and self._right_latched:
                transition = self._go('pour_soda_water', 'both containers grasped', advance=advance)

        elif self.stage == 'pour_soda_water':
            self._peak = max(self._peak, l_j6)
            if self._peak >= POUR_MIN_PEAK and l_j6 < POUR_END_FRACTION * self._peak:
                transition = self._go('place_soda_and_cup', f'L_J6 back from {self._peak:.2f} rad', advance=advance)
            elif advance and self.pour_top_timeout_s:
                if self.pour_relaxed_timeout:
                    if l_j6 >= POUR_RELAXED_HIGH_J6:
                        self._pour_high_ticks += 1
                    if self._pour_high_ticks >= round(self.pour_top_timeout_s * self.fps):
                        transition = self._go('place_soda_and_cup', 'pour_top_timeout')
                else:
                    self._pour_window.append(l_j6)
                    if (len(self._pour_window) == self._pour_window.maxlen
                            and min(self._pour_window) >= max(POUR_MIN_PEAK, self._peak - .1)):
                        transition = self._go('place_soda_and_cup', 'pour_top_timeout')

        elif self.stage == 'place_soda_and_cup':
            if r_grip > R_RELEASE_OPEN and r_j1 >= PLACE_CUP_MIN_R_J1:
                self._right_released = True
            if l_grip > L_RELEASE_OPEN and l_j1 >= PLACE_SODA_MIN_L_J1:
                self._left_released = True

        self.tick += 1
        return transition

    # ---- internal ---------------------------------------------------------------------------
    def _go(self, stage, reason, *, advance=True):
        record = (self.tick, self.stage, stage, reason)
        if advance:
            if stage == 'grasp_soda_and_cup':
                self._left_opened = False
                self._left_latched = False
                self._left_settle.clear()
                self._right_opened = False
                self._right_latched = False
                self._right_closed_ticks = 0
                self._right_settle.clear()
                self._right_steady.clear()
            if stage == 'pour_soda_water':
                self._peak = -np.inf
                self._pour_window.clear()
                self._pour_high_ticks = 0
            if stage == 'place_soda_and_cup':
                self._right_released = False
                self._left_released = False
            self.history.append(record)
            self.stage, self._stage_tick = stage, self.tick
        return record
