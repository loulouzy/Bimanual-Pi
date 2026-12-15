"""Client side of Real-Time Chunking: scheduling only. No I/O, no hardware, time is an integer tick.

One tick is one control step (1/fps). A chunk's row ``i`` is intended for tick ``obs_tick + i``, where
``obs_tick`` is the tick of the chunk's observation stamp. A chunk arriving at tick ``g`` therefore
starts at row ``g - obs_tick`` (the rows before it elapsed while the model was thinking) and the robot
keeps following the previous chunk until then. At most one inference is in flight, which needs
``d <= s <= H - d`` (see ``rtc_math.window_report``); when the window is too small the pipeline
degrades by holding (underrun) instead of executing anything stale.

When live execution starts without a prior trajectory, the schedule instead starts at row zero.
The controller still uses the observation stamp to enforce freshness.
"""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .rtc_math import window_report

MAX_DELAY_SAMPLES = 20
EXECUTION_TTL_MARGIN_S = .05
# Revised-mode stage handoff: keep executing the old stage's buffered rows (grippers held) while the
# first chunk of the new stage is in flight. 0.35 s expired under ~260 ms policy latency, which
# stopped the arm and then jumped straight onto the new chunk (no bridge, 0.2 rad single step).
STAGE_TAIL_S = .60


def configured_method(settings, capability):
    method = settings.get('rtc_method', 'inpaint')
    if method == 'auto':
        return 'inpaint'
    return method


@dataclass
class Chunk:
    request_id: int
    actions: np.ndarray        # [rows, dimension] decoded absolute targets (gripper already clipped)
    stamp_ns: int              # observation stamp, used by the SDK worker's freshness check
    obs_tick: int              # timeline origin (row zero), normally the observation tick
    arrival_tick: int
    first_row: int             # first executable row (arrival index)
    valid_rows: int            # rows [first_row, valid_rows) passed validation
    raw_actions: np.ndarray | None = None  # untouched response for SDK-rejection diagnostics
    first_sample: int | None = None  # first SDK send of a freshly anchored, upsampled chunk
    tracking: object | None = None
    referenceable: bool = True


@dataclass
class StageTail:
    deadline: float
    grippers: np.ndarray

    def continue_with(self, row):
        row = row.copy()
        row[6::7] = self.grippers
        return row


class DelayEstimator:
    """p90 of observation-stamp -> response age, in whole steps (+margin)."""

    def __init__(self, fps, margin=1, window=MAX_DELAY_SAMPLES):
        self.fps, self.margin = fps, margin
        self.ages = deque(maxlen=window)

    def add(self, age_s):
        if 0 <= age_s < 60:
            self.ages.append(float(age_s))

    def base_steps(self):
        """Measured delay in whole steps, without safety margin."""
        if not self.ages:
            return None
        return max(1, math.ceil(float(np.percentile(self.ages, 90)) * self.fps - 1e-9))

    def steps(self):
        """Delay used to freeze steps of the reference: measured + margin (freezing more is the safe side)."""
        base = self.base_steps()
        return None if base is None else base + self.margin


class RtcPipeline:
    def __init__(self, horizon, fps, *, min_execute=5, margin=1, method='inpaint', beta=5.,
                 observation_ttl_s=None, immediate=False, blend_steps=None):
        if method not in ('inpaint', 'guided', 'none'):
            raise ValueError('RTC 方法必须是 inpaint、guided 或 none')
        self.horizon, self.fps = horizon, fps
        self.usable_horizon = horizon if observation_ttl_s is None else min(
            horizon, max(0, math.floor((observation_ttl_s - EXECUTION_TTL_MARGIN_S) * fps)))
        self.min_execute, self.method, self.beta = int(min_execute), method, float(beta)
        self.immediate, self.blend_steps = immediate, blend_steps
        self.estimator = DelayEstimator(fps, margin)
        self.current = None
        self.last_launch_tick = 0
        self.started = False
        self.in_underrun = False
        self.stats = dict(switches=0, rejected=0, dropped=0, resets=0, underruns=0, underrun_ticks=0,
                          rows=0, overruns=0, not_applied=0)

    # ---- parameters -------------------------------------------------------------------------
    def delay_steps(self):
        return self.estimator.steps()

    def execute_steps(self):
        # The cycle must not be shorter than the real delay (one inference in flight); the margin
        # only widens the frozen prefix and must not stretch the cycle (it cost ~10% duty).
        delay = self.estimator.base_steps() or 0
        if self.immediate:
            return max(1, min(self.horizon, delay))
        # Start early if the configured interval would otherwise exhaust the fresh tail.
        # If the window cannot fit two delays, run as soon as the single request finishes.
        latest = max(delay, self.usable_horizon - max(delay, 1))
        return max(1, min(self.horizon, latest, max(self.min_execute, delay)))

    def window(self):
        delay = self.estimator.base_steps()
        return (True, '') if delay is None else window_report(delay, self.execute_steps(), self.usable_horizon)

    def validated_rows(self, first_row):
        """How many rows from ``first_row`` are worth validating: those that may run before a successor."""
        reach = self.execute_steps() + (self.delay_steps() or 0) + 2
        return max(0, min(self.usable_horizon - first_row, reach))

    # ---- requests ---------------------------------------------------------------------------
    def build_request(self, session, request_id, obs_tick, *, launch_tick=None, allow_reference=True):
        delay, execute = self.delay_steps(), self.execute_steps()
        request = dict(session=session, request_id=request_id, k0=0, delay=0, execute=execute, method=self.method)
        if self.method == 'guided':
            request['beta'] = self.beta
            if self.blend_steps is not None:
                request['blend_steps'] = self.blend_steps
        reference = self.current
        if allow_reference and self.method != 'none' and reference is not None and reference.referenceable and delay is not None and (
                launch_tick is None or self.row_for(launch_tick) is not None):
            k0 = obs_tick - reference.obs_tick
            first = reference.first_row if self.method == 'inpaint' and self.blend_steps is not None else 0
            if first <= k0 < reference.valid_rows:
                available = reference.valid_rows - k0
                if self.method == 'guided' or self.blend_steps is not None:
                    if self.blend_steps is not None:
                        request['blend_steps'] = min(self.blend_steps, available)
                    elif available < min(self.horizon - execute, self.horizon - k0):
                        # Legacy implicit guidance cannot express a shorter soft window.
                        return request, delay, execute
                request.update(prev_request_id=reference.request_id, k0=k0, delay=min(delay, available))
        return request, delay, execute

    def due(self, tick, inflight):
        if inflight:
            return False
        if self.method == 'none' and self.current is not None:
            remaining = self.current.valid_rows - (tick - self.current.obs_tick)
            if remaining <= (self.delay_steps() or 1) + 1:
                return True
        if self.immediate:
            return True
        if self.row_for(tick) is None:
            return True                      # nothing left to execute: ask immediately
        return tick >= self.last_launch_tick + self.execute_steps()

    def mark_launched(self, tick):
        self.last_launch_tick = tick

    # ---- execution --------------------------------------------------------------------------
    def row_for(self, tick):
        chunk = self.current
        if chunk is None:
            return None
        index = tick - chunk.obs_tick
        if chunk.first_row <= index < chunk.valid_rows:
            return chunk, index
        return None

    def install(self, chunk):
        self.current, self.started = chunk, True
        self.stats['switches'] += 1

    def reset(self):
        """Drop everything in progress (SDK rejection or activation): nothing stale may run."""
        if self.current is not None:
            self.stats['resets'] += 1
        self.current = None
        self.started = False
        self.in_underrun = False

    def note_row(self, tick):
        """Account one tick; returns 'underrun_start', 'underrun_end' or None."""
        if self.row_for(tick) is not None:
            self.stats['rows'] += 1
            if self.in_underrun:
                self.in_underrun = False
                return 'underrun_end'
            return None
        if not self.started:
            return None                       # still waiting for the very first chunk
        self.stats['underrun_ticks'] += 1
        if not self.in_underrun:
            self.in_underrun = True
            self.stats['underruns'] += 1
            return 'underrun_start'
        return None

    def status(self, tick=None):
        delay, execute = self.estimator.base_steps(), self.execute_steps()   # measured, without the freeze margin
        ok, message = self.window()
        remaining = None
        if tick is not None and self.current is not None:
            remaining = max(0, self.current.valid_rows - (tick - self.current.obs_tick))
        return dict(method=self.method, horizon=self.horizon, usable_horizon=self.usable_horizon,
                    immediate=self.immediate, blend_steps=self.blend_steps,
                    delay_steps=delay, execute_steps=execute, window_ok=ok,
                    window_message=message, buffer_rows=remaining, **self.stats)


def handover_jump(previous_row, new_row, sides, dimension, policy_side):
    """Largest joint change between the last target sent and the first row of an incoming chunk."""
    offsets = {'left': 0, 'right': 7} if dimension == 14 else {policy_side: 0}
    largest = 0.
    for side in sides:
        offset = offsets[side]
        delta = np.abs(np.asarray(new_row[offset:offset + 6]) - np.asarray(previous_row[offset:offset + 6]))
        largest = max(largest, float(delta.max()))
    return largest
