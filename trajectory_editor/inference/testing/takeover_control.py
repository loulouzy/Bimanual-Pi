"""Thread-safe authority gate; contains no ROS or hardware calls."""
from __future__ import annotations

import threading
from enum import Enum


class Mode(str, Enum):
    MODEL = "model"
    HOLD = "hold"
    HUMAN = "human"
    RESET = "reset"
    STOPPED = "stopped"


class StaleControlResult(InterruptedError):
    """A control change invalidated a queued command or an inference result."""


class ControlGate:
    def __init__(self, on_transition=None):
        self.lock = threading.RLock()
        self.mode = Mode.MODEL
        self.generation = 0
        self.on_transition = on_transition

    def ticket(self):
        with self.lock:
            return self.mode, self.generation

    def check(self, owner, generation):
        with self.lock:
            if self.mode != owner or self.generation != generation:
                raise StaleControlResult("Control authority changed; discard old result/chunk")

    def transition(self, mode, reason, *, expected=None):
        with self.lock:
            if self.mode == Mode.STOPPED:
                raise StaleControlResult("Session stopped")
            if expected is not None and self.ticket() != expected:
                raise StaleControlResult("A newer control transition superseded this request")
            previous = self.mode
            # Invalidate first, even when writing the boundary log fails.
            self.generation += 1
            self.mode = mode
            try:
                if self.on_transition:
                    self.on_transition(previous, mode, self.generation, reason)
            except BaseException:
                self.mode = Mode.STOPPED
                raise
            return self.generation

    def execute(self, owner, generation, callback):
        # A transition cannot occur between authority checking and paired publish.
        with self.lock:
            self.check(owner, generation)
            return callback()
