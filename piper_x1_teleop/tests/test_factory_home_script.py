import math
import sys
import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import Mock, patch
import importlib.util
from pathlib import Path
from types import ModuleType
_script_dir = Path(__file__).resolve().parents[1]/'robot_scripts'
_control = ModuleType('control_robot')
_control.acquire_process_lock = lambda: None
_control.arm_controller = lambda robot,side: getattr(robot,side+'_arm')
_control.require_success = lambda result,name: None
_control.get_manipulator_mode_or_unset = lambda robot,timeout: robot.robot_control.get_manipulator_control_mode(timeout=timeout).mode
_spec = importlib.util.spec_from_file_location('factory_home_script',_script_dir/'arms_factory_home.py')
m = importlib.util.module_from_spec(_spec)
with patch.dict(sys.modules, {'control_robot':_control}), patch.object(sys,'path',[str(_script_dir)]+sys.path):
    _spec.loader.exec_module(m)

class HomeGripperTests(unittest.TestCase):
    def robot(self, follow=True):
        def gripper():
            obj=SimpleNamespace(value=0.)
            obj.get_position=Mock(side_effect=lambda **kw:SimpleNamespace(position=obj.value))
            obj.set_position=Mock(side_effect=lambda p,**kw:setattr(obj,'value',p.position) if follow else None)
            return obj
        lift=SimpleNamespace(value=.2)
        lift.get_lift_position=Mock(side_effect=lambda **kw:SimpleNamespace(position=lift.value))
        lift.set_lift_position=Mock(side_effect=lambda p,**kw:setattr(lift,'value',p.position))
        return SimpleNamespace(left_gripper=gripper(),right_gripper=gripper(),lift=lift)
    def test_lift_moves_to_screenshot_height(self):
        r=self.robot();m.move_lift_to_height(r)
        self.assertAlmostEqual(r.lift.value,.304)
        self.assertAlmostEqual(r.lift.set_lift_position.call_args[0][0].position,.304)
    def test_lift_already_at_height_sends_no_command(self):
        r=self.robot();r.lift.value=.3037;m.move_lift_to_height(r)
        r.lift.set_lift_position.assert_not_called()
    def test_lift_timeout_prevents_homing(self):
        r=self.robot();r.lift.set_lift_position=Mock(return_value=None)
        with patch.object(m.time,'monotonic',side_effect=[0,1,61]),patch.object(m.time,'sleep'):
            with self.assertRaisesRegex(RuntimeError,'未开始双臂回零'):m.move_lift_to_height(r)
    def test_full_open_uses_hardware_config_limit_and_checks_feedback(self):
        r=self.robot();m.open_grippers(r)
        for s in m.SIDES:
            g=getattr(r,s+'_gripper')
            self.assertAlmostEqual(g.value,1.53)
            self.assertAlmostEqual(g.set_position.call_args[0][0].position,1.53)
            self.assertGreaterEqual(g.get_position.call_count,2)
    def test_timeout_reports_no_arm_homing(self):
        r=self.robot(False)
        with patch.object(m.time,'monotonic',side_effect=[0,1,9]),patch.object(m.time,'sleep'):
            with self.assertRaisesRegex(RuntimeError,'未开始双臂回零'):m.open_grippers(r)
    def test_invalid_feedback_sends_no_gripper_commands(self):
        r=self.robot();r.right_gripper.value=math.nan
        with self.assertRaisesRegex(RuntimeError,'反馈无效'):m.open_grippers(r)
        r.left_gripper.set_position.assert_not_called();r.right_gripper.set_position.assert_not_called()
    def test_check_mode_is_read_only(self):
        r=self.robot();r.get_robot_model=lambda:'quanta_x1'
        r.left_arm=SimpleNamespace(get_joint_states=lambda **kw:SimpleNamespace(position=[0]*6))
        r.right_arm=SimpleNamespace(get_joint_states=lambda **kw:SimpleNamespace(position=[0]*6))
        lock=SimpleNamespace(close=Mock())
        with patch.object(sys,'argv',['arms_factory_home.py','--check']),patch.object(m,'connect',return_value=r),patch.object(m,'acquire_process_lock',return_value=lock):m.main()
        r.left_gripper.set_position.assert_not_called();r.right_gripper.set_position.assert_not_called();r.lift.set_lift_position.assert_not_called();lock.close.assert_called_once()

    def test_ros_check_bypasses_broken_sdk_getters_and_sends_no_motion(self):
        r=self.robot();r.get_robot_model=lambda:'quanta_x1'
        for side in m.SIDES:
            setattr(r,side+'_arm',SimpleNamespace(get_joint_states=Mock(side_effect=AssertionError('SDK joint cache unavailable'))))
            getattr(r,side+'_gripper').get_position=Mock(side_effect=AssertionError('SDK gripper getter unavailable'))
        r.lift.get_lift_position=Mock(side_effect=AssertionError('must read real ROS lift'))
        values={'left_arm':[0.]*6,'right_arm':[0.]*6,'left_gripper':[.2],'right_gripper':[.3],'lift':[.304]}
        feedback=SimpleNamespace(read=lambda key:values if key is None else values[key],close=Mock())
        lock=SimpleNamespace(close=Mock())
        with patch.object(sys,'argv',['arms_factory_home.py','--check','--feedback','ros']),patch.object(m,'connect',return_value=r),patch.object(m,'HomeFeedback',return_value=feedback),patch.object(m,'acquire_process_lock',return_value=lock):m.main()
        r.left_gripper.set_position.assert_not_called();r.right_gripper.set_position.assert_not_called();r.lift.set_lift_position.assert_not_called()
        feedback.close.assert_called_once();lock.close.assert_called_once()
    def test_interrupt_returns_nonzero_and_releases_lock(self):
        lock=SimpleNamespace(close=Mock())
        with patch.object(sys,'argv',['arms_factory_home.py']),patch.object(m,'acquire_process_lock',return_value=lock),patch.object(m,'connect',side_effect=KeyboardInterrupt):
            with self.assertRaises(SystemExit) as cm:m.main()
        self.assertEqual(cm.exception.code,130)
        lock.close.assert_called_once()

    def test_grippers_open_before_first_homing_step(self):
        r=self.robot();r.get_robot_model=lambda:'quanta_x1'
        sends=[]
        def arm():
            return SimpleNamespace(get_joint_states=lambda **kw:SimpleNamespace(position=[0]*6),set_joint_positions=Mock())
        r.left_arm=arm();r.right_arm=arm()
        r.system=SimpleNamespace(set_work_mode=Mock(return_value=None))
        mode=m.ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS
        r.robot_control=SimpleNamespace(get_manipulator_control_mode=lambda **kw:SimpleNamespace(mode=mode))
        def send(robot,targets):
            sends.append((r.left_gripper.value,r.right_gripper.value,r.lift.value))
        lock=SimpleNamespace(close=Mock())
        with patch.object(sys,'argv',['arms_factory_home.py']),patch.object(m,'connect',return_value=r),patch.object(m,'acquire_process_lock',return_value=lock),patch.object(m,'send_joints',side_effect=send):m.main()
        self.assertEqual(sends[0],(0.,0.,.2))
        self.assertTrue(all(pair==(1.53,1.53,.304) for pair in sends[1:]))

if __name__=='__main__':unittest.main()
