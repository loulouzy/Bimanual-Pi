"""RPC cadence estimation and continuous reference correction, without I/O."""
from collections import deque
import math
import numpy as np
from .kinematics import vector


class CommandCadence:
    """Choose request cadence from acknowledged, serial RPCs; never queue work."""
    def __init__(self, maximum_hz, *, adaptive=False, initial_hz=50., utilization=.8):
        self.maximum_hz = float(maximum_hz)
        self.adaptive, self.utilization = adaptive, utilization
        self.requested_hz = min(self.maximum_hz, initial_hz) if adaptive else self.maximum_hz
        self.samples = deque(maxlen=60)
        self.rpc_p80_s = None

    @property
    def period(self):
        return 1 / self.requested_hz

    def observe(self, duration):
        if not math.isfinite(duration) or duration <= 0:
            return
        self.samples.append(duration)
        self.rpc_p80_s = float(np.quantile(self.samples, .8))
        if self.adaptive and len(self.samples) >= 8:
            capacity = self.utilization / self.rpc_p80_s
            target = float(np.clip(capacity, min(20., self.maximum_hz), self.maximum_hz))
            self.requested_hz += .15 * (target-self.requested_hz)


class ReferenceBlend:
    """Fade only a changed reference offset, leaving incoming motion unfiltered.

    The quintic has zero first/second derivatives at both endpoints. Starting
    at last_command - new_reference makes the first rebased command unchanged.
    """
    def __init__(self, residual, started_at, duration):
        self.residual = vector(residual).copy()
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('correction duration must be positive')
        self.started_at, self.duration = started_at, duration

    def active(self, now):
        return now < self.started_at + self.duration

    def offset(self, now):
        s = float(np.clip((now-self.started_at)/self.duration, 0., 1.))
        return self.residual * (1 - 10*s**3 + 15*s**4 - 6*s**5)
