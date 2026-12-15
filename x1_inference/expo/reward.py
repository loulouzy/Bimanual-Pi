"""Offline grasp reward; terminal events label a replay, never change motion."""

from dataclasses import asdict, dataclass

import numpy as np

from x1_inference.cup_grasp import POSE_MAX, POSE_MIN


@dataclass
class Outcome:
    start: int | None
    end: int
    reason: str

    @property
    def success(self):
        return self.reason == "held_in_pose"

    def record(self, time):
        return dict(
            **asdict(self),
            success=self.success,
            elapsed_s=None if self.start is None else float(time[self.end] - time[self.start]),
        )


class GraspReward:
    """One outcome per grasp_soda_and_cup episode. The clock uses feedback timestamps in seconds."""

    def __init__(
        self,
        timeout=12.0,
        hold=1.0,
        *,
        open_threshold=0.68,
        grip_range=(0.20, 0.48),
        pose_margin=0.015,
    ):
        self.timeout = timeout
        self.hold = hold
        self.open_threshold = open_threshold
        self.grip_range = grip_range
        self.pose_margin = pose_margin
        self.start = self.held = self.last = self.reason = None
        self._hold_times = []
        self._hold_poses = []

    def _clear_hold(self):
        self.held = None
        self._hold_times.clear()
        self._hold_poses.clear()

    def observe(self, t, sample):
        if self.reason or (self.last is not None and t <= self.last):
            return None
        if self.last is not None and t - self.last > 0.25:
            self._clear_hold()
        self.last = t
        sample = np.asarray(sample, dtype=float)
        finite = bool(np.isfinite(sample).all())
        if self.start is None:
            if finite and sample[-1] >= self.open_threshold:
                self.start = t
            return None
        if t - self.start > self.timeout:
            self.reason = "timeout"
        else:
            pose, grip = sample[:-1], sample[-1]
            lo, hi = self.grip_range
            if finite and lo <= grip <= hi:
                if self.held is None:
                    self.held = t
                self._hold_times.append(float(t))
                self._hold_poses.append(pose.copy())
                if t - self.held >= self.hold - 1e-8:
                    # Evaluate the median pose over the latest continuous hold window
                    # so single-frame boundary jitter does not reset a stable grasp.
                    cutoff = t - self.hold - 1e-8
                    keep = 0
                    while keep + 1 < len(self._hold_times) and self._hold_times[keep + 1] <= cutoff:
                        keep += 1
                    if keep > 0:
                        del self._hold_times[:keep]
                        del self._hold_poses[:keep]
                        self.held = self._hold_times[0]
                    med = np.median(self._hold_poses, axis=0)
                    if np.all((med >= POSE_MIN - self.pose_margin) & (med <= POSE_MAX + self.pose_margin)):
                        self.reason = "held_in_pose"
            else:
                self._clear_hold()
        return self.reason

    def finish(self):
        if self.reason is None:
            self.reason = "no_open" if self.start is None else "stage_ended"
            return self.reason
        return None


def detect(
    time,
    right,
    *,
    timeout=12.0,
    hold=1.0,
    open_threshold=0.68,
    grip_range=(0.20, 0.48),
    pose_margin=0.015,
):
    """Use measured opening and six measured joints; gaps invalidate a continuous hold."""
    time = np.asarray(time)
    right = np.asarray(right)
    if (
        len(time) == 0
        or right.shape != (len(time), 7)
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("Expected strictly increasing timestamps and [T,7] measurements")
    detector = GraspReward(
        timeout,
        hold,
        open_threshold=open_threshold,
        grip_range=grip_range,
        pose_margin=pose_margin,
    )
    start = None
    for i, (stamp, sample) in enumerate(zip(time, right)):
        reason = detector.observe(stamp, sample)
        if start is None and detector.start is not None:
            start = i
        if reason:
            return Outcome(start, i, reason)
    return Outcome(start, len(time) - 1, detector.finish())
