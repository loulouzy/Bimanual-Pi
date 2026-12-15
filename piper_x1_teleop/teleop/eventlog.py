"""Nonblocking diagnostic trace; this is not a synchronized training dataset."""
from __future__ import annotations
from datetime import datetime
import json
from pathlib import Path
import queue
import threading
import time
from uuid import uuid4


class EventLog:
    def __init__(self, directory: str):
        root = Path(directory).expanduser()
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[1] / root
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / f'teleop-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.jsonl'
        self.stream = self.path.open('x', encoding='utf-8')
        self.queue = queue.Queue(maxsize=5000)
        self.stop = threading.Event()
        self.dropped = 0
        self.error = None
        self.thread = threading.Thread(target=self._run, name='event-log', daemon=True)
        self.thread.start()

    def log(self, event, **data):
        try:
            self.queue.put_nowait({'event': event, 'wall_time_ns': time.time_ns(),
                                   'monotonic_s': time.monotonic(), **data})
        except queue.Full:
            self.dropped += 1

    def _run(self):
        try:
            while not self.stop.is_set() or not self.queue.empty():
                try:
                    item = self.queue.get(timeout=.1)
                except queue.Empty:
                    continue
                self.stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
            self.stream.flush()
        except (OSError, ValueError, TypeError) as exc:
            self.error = str(exc)
        finally:
            self.stream.close()

    def close(self):
        self.stop.set()
        self.thread.join()
