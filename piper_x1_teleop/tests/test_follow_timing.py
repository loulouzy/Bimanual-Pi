import threading
import time
import numpy as np
from teleop.config import Config
from teleop.robot import DemoRobot
from teleop.runtime import Runtime


def wait_for(predicate, timeout=4):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if predicate():return
        time.sleep(.005)
    raise AssertionError('timeout')


def test_slow_gripper_does_not_block_arm_and_pause_fences_both(tmp_path):
    entered=threading.Event();release=threading.Event()
    class Backend(DemoRobot):
        grip_calls=0
        def send_gripper_ratio(self, ratio):
            self.grip_calls+=1;entered.set();release.wait(2)
    b=Backend();r=Runtime(Config(log_directory=str(tmp_path)),demo=True,backend=b)
    r.connect()
    try:
        wait_for(lambda:r.snapshot()['feedback'] is not None and r.snapshot()['feedback'].source_advanced_at is not None and r.snapshot()['leader'] is not None)
        r._on_gripper(.035,time.monotonic());r.align_and_follow()
        assert entered.wait(1)
        count=b.commands;time.sleep(.18)
        assert b.commands>=count+5
        r.pause();time.sleep(.08)
        assert r.snapshot()['state']=='暂停中'
        count=b.commands;time.sleep(.06);assert b.commands==count
        release.set();wait_for(lambda:r.snapshot()['state']=='暂停')
        count=b.commands;grips=b.grip_calls;time.sleep(.15)
        assert b.commands==count and b.grip_calls==grips
    finally:
        release.set();r.close();assert r.closed_event.wait(4)


def test_arm_period_does_not_add_rpc_time(tmp_path):
    class Backend(DemoRobot):
        stamps=[]
        def send_joints(self,side,joints):
            time.sleep(.012)
            super().send_joints(side,joints)
            self.stamps.append(time.monotonic())
    b=Backend();r=Runtime(Config(rate_hz=30,log_directory=str(tmp_path)),demo=True,backend=b)
    r.connect()
    try:
        wait_for(lambda:r.snapshot()['feedback'] is not None and r.snapshot()['feedback'].source_advanced_at is not None and r.snapshot()['leader'] is not None)
        r.align_and_follow();wait_for(lambda:len(b.stamps)>=30)
        intervals=np.diff(b.stamps[3:])
        assert np.median(intervals)<.041  # Old period + 12ms RPC was >=45ms.
    finally:r.close();assert r.closed_event.wait(4)


def test_overrun_does_not_add_a_second_full_period(tmp_path):
    class Backend(DemoRobot):
        def __init__(self):
            super().__init__()
            self.stamps=[]
        def send_joints(self,side,joints):
            time.sleep(.02)  # Exceeds the requested 10ms period.
            super().send_joints(side,joints)
            self.stamps.append(time.monotonic())
    b=Backend();r=Runtime(Config(rate_hz=100,log_directory=str(tmp_path)),demo=True,backend=b)
    r.connect()
    try:
        wait_for(lambda:r.snapshot()['feedback'] is not None and r.snapshot()['feedback'].source_advanced_at is not None and r.snapshot()['leader'] is not None)
        r.align_and_follow();wait_for(lambda:len(b.stamps)>=25)
        intervals=np.diff(b.stamps[3:])
        assert .019 < np.median(intervals) < .027  # Previously 20ms RPC + 10ms extra sleep.
    finally:r.close();assert r.closed_event.wait(4)
