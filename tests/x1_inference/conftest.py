"""Tests never read physical lift hardware; use the existing SDK's pinned planner."""
from pathlib import Path
import sys
import time
import pytest

# GUI and SDK share Python 3.12. Append (not prepend) the SDK optional planner
# dependency for tests, without changing production GUI dependency loading.
sys.path.append(str(Path(__file__).resolve().parents[2]/'piper_x1_teleop/.venv/lib/python3.12/site-packages'))


@pytest.fixture(autouse=True)
def synthetic_lift_telemetry():
    from unittest.mock import patch
    with patch('x1_inference.height.read_lift_snapshot',lambda config:dict(status='ok',position_m=.304,
        read_at_ns=time.time_ns(),robot_address=config.get('robot_address','test'),source='synthetic test')):
        yield
