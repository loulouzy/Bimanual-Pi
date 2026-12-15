"""No physical SDK telemetry in synthetic collection tests."""
import time
import pytest

@pytest.fixture(autouse=True)
def synthetic_lift_telemetry():
    from unittest.mock import patch
    with patch('x1_data_collection.collector.collection_lift_snapshot',lambda *args:dict(status='ok',position_m=.304,
        read_at_ns=time.time_ns(),source='synthetic test')):
        yield
