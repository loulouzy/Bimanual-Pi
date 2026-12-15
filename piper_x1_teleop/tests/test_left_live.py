"""Left-only session routing checks; no physical robot is accessed."""
from dataclasses import asdict
from pathlib import Path
import time
from types import SimpleNamespace

import pytest
from teleop.config import Config, load_config
from teleop.robot import X1Robot, DemoRobot
from teleop.runtime import Runtime

BASE = Path(__file__).resolve().parents[1]


def test_left_live_reuses_previous_policy_and_pins_the_left_adapter():
    left = asdict(load_config(BASE / 'config.left-live.json'))
    right = asdict(load_config(BASE / 'config.right-live.json'))
    changed = {'side', 'leader_can_interface', 'leader_can_serial', 'log_directory', 'rate_hz',
               'adaptive_command_rate', 'feedback_rate_hz', 'continuous_resync', 'command_rpc_timeout_s'}
    for field in right.keys() - changed:
        assert left[field] == right[field]
    assert left['side'] == 'left'
    assert left['leader_can_interface'] == 'can1'
    assert left['leader_can_serial'] == '0000000000000001'
    assert left['rate_hz'] == left['feedback_rate_hz'] == 100
    assert left['adaptive_command_rate'] and left['continuous_resync']
    assert left['command_rpc_timeout_s'] == .38


def test_left_backend_rejects_other_arm_before_an_rpc():
    sent = []
    r = X1Robot('unused', .3, gripper_side='left', controlled_side='left')
    stub = SimpleNamespace(set_joint_positions=lambda msg, **kw:
                           (sent.append(list(msg.positions)) or SimpleNamespace(is_success=True)))
    r.left_arm = stub
    r.right_arm = SimpleNamespace(set_joint_positions=lambda *a, **kw: pytest.fail('right RPC'))
    for side in ('right', 'typo'):
        with pytest.raises(ValueError, match='arm side'):
            r.send_joints(side, [0.]*6)
    assert sent == []
    r.send_joints('left', [0.]*6)
    assert sent == [[0.]*6]
    with pytest.raises(ValueError, match='gripper side'):
        X1Robot('unused', .3, gripper_side='right', controlled_side='left')


def test_wrong_can_serial_fails_before_backend_connect(tmp_path, monkeypatch):
    monkeypatch.setattr('teleop.runtime.adapter_serial', lambda interface: 'WRONG')
    class Backend(DemoRobot):
        connects = 0
        def connect(self): self.connects += 1
    backend = Backend()
    cfg = Config(side='left', leader_can_interface='can1', leader_can_serial='EXPECTED', log_directory=str(tmp_path))
    r = Runtime(cfg, backend=backend)
    r.connect()
    try:
        deadline = time.monotonic()+2
        while r.snapshot()['state'] != '故障' and time.monotonic()<deadline:
            time.sleep(.005)
        assert r.snapshot()['state'] == '故障'
        assert '序列号不匹配' in r.snapshot()['reason']
        assert backend.connects == 0
    finally:
        r.close()
        assert r.closed_event.wait(3)
