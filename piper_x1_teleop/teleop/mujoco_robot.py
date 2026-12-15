"""MuJoCo position-controlled X1 arm backend; never opens an X1 SDK channel."""
from __future__ import annotations

from contextlib import nullcontext
import threading
import time
import numpy as np
from .kinematics import ArmModel, MODELS, vector
from .mujoco_model import build_scene, build_dual_scene
from .robot import JointFeedback


class MujocoRobot:
    simulated = True

    def __init__(self, side, *, show_viewer=True):
        if side not in ('left', 'right'):
            raise ValueError('side must be left or right')
        self.side = side
        self.show_viewer = show_viewer
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.model = self.data = self.viewer = self.thread = None
        self.active = False
        self.error = None
        self.source_timestamp_ns = None
        self.commands = 0

    def connect(self):
        try:
            import mujoco
        except ImportError as exc:
            raise RuntimeError('MuJoCo 未安装；请按 README 安装 mujoco 依赖') from exc
        self.mujoco = mujoco
        xml, assets = self._build_scene()
        self.model = mujoco.MjModel.from_xml_string(xml, assets)
        self.data = mujoco.MjData(self.model)
        self._bind_arm()
        # X1 factory arm home: horizontal folded links, all six joints at zero.
        initial = np.zeros(6)
        self.arm.validate(initial)
        self.data.qpos[self.qpos_indices] = initial
        self.data.ctrl[self.actuator_ids] = initial
        mujoco.mj_forward(self.model, self.data)
        self.source_timestamp_ns = time.time_ns()
        if self.show_viewer:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data,
                                                       show_left_ui=False, show_right_ui=False)
            with self.viewer.lock():
                self.viewer.cam.lookat[:] = [0, 0, .6]
                self.viewer.cam.distance = 1.7
                self.viewer.cam.azimuth = 130
                self.viewer.cam.elevation = -15
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._step_loop, name='mujoco-physics', daemon=True)
        self.thread.start()

    def _build_scene(self):
        return build_scene(self.side)

    def _bind_arm(self):
        self.arm = ArmModel(MODELS / 'ex001_robot.urdf', f'{self.side}_arm_joint', True)
        self.joint_ids = [self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_JOINT,
                                              f'{self.side}_arm_joint{i}') for i in range(1, 7)]
        self.actuator_ids = [self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_ACTUATOR,
                                                 f'{self.side}_arm_joint{i}_servo') for i in range(1, 7)]
        if -1 in self.joint_ids or -1 in self.actuator_ids:
            raise RuntimeError('MuJoCo 模型关节或执行器不完整')
        self.qpos_indices = [int(self.model.jnt_qposadr[i]) for i in self.joint_ids]

    def _check(self):
        if self.error:
            raise RuntimeError(self.error)
        if self.model is None or self.data is None or self.stop_event.is_set():
            raise RuntimeError('MuJoCo 模拟器未运行')

    def _step_loop(self):
        step = float(self.model.opt.timestep)
        deadline = time.monotonic()
        next_render = deadline
        try:
            while not self.stop_event.is_set():
                with self.lock:
                    if self.viewer is not None and not self.viewer.is_running():
                        raise RuntimeError('MuJoCo 窗口已关闭')
                    with self.viewer.lock() if self.viewer is not None else nullcontext():
                        self.mujoco.mj_step(self.model, self.data)
                        if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
                            raise RuntimeError('MuJoCo 状态不是有限值')
                        self.source_timestamp_ns = time.time_ns()
                    if self.viewer is not None and time.monotonic() >= next_render:
                        self.viewer.sync()
                        next_render = time.monotonic() + 1 / 30
                deadline += step
                now = time.monotonic()
                if now > deadline + 0.1:
                    deadline = now
                self.stop_event.wait(max(0., deadline - now))
        except Exception as exc:
            with self.lock:
                self.error = f'MuJoCo 模拟中断: {exc}'
            self.stop_event.set()

    def read_joints(self, side):
        with self.lock:
            self._check()
            if side != self.side:
                raise ValueError('MuJoCo 执行侧与模型不一致')
            return JointFeedback(self.data.qpos[self.qpos_indices].copy(), self.source_timestamp_ns)

    def activate(self, should_continue=lambda: True):
        with self.lock:
            self._check()
            if not should_continue():
                raise RuntimeError('activation cancelled')
            self.active = True

    def send_joints(self, side, joints):
        q = self.arm.validate(joints)
        with self.lock:
            self._check()
            if side != self.side or not self.active:
                raise RuntimeError('MuJoCo 执行侧不匹配或尚未开始跟随')
            with self.viewer.lock() if self.viewer is not None else nullcontext():
                self.data.ctrl[self.actuator_ids] = q
            self.commands += 1

    def send_gripper(self, opening_m):
        if not np.isfinite(opening_m):
            raise ValueError('invalid gripper opening')
        with self.lock:
            self._check()
            if not self.active:
                raise RuntimeError('MuJoCo 尚未开始跟随')
            with self.viewer.lock() if self.viewer is not None else nullcontext():
                for finger, sign in (('left', 1), ('right', -1)):
                    name = f'{self.side}_arm_gripper_{finger}_joint_servo'
                    idx = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                    self.data.ctrl[idx] = np.clip(sign * opening_m / 2, *self.model.actuator_ctrlrange[idx])

    def send_gripper_ratio(self, ratio):
        if not np.isfinite(ratio):
            raise ValueError('invalid gripper ratio')
        ratio = float(np.clip(ratio, 0., 1.))
        with self.lock:
            self._check()
            if not self.active:
                raise RuntimeError('MuJoCo 尚未开始跟随')
            with self.viewer.lock() if self.viewer is not None else nullcontext():
                for finger in ('left', 'right'):
                    idx = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_ACTUATOR,
                                                f'{self.side}_arm_gripper_{finger}_joint_servo')
                    lower, upper = self.model.actuator_ctrlrange[idx]
                    self.data.ctrl[idx] = ratio * (upper if finger == 'left' else lower)

    def read_gripper(self):
        with self.lock:
            self._check()
            positions = []
            for finger in ('left', 'right'):
                idx = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_JOINT,
                                            f'{self.side}_arm_gripper_{finger}_joint')
                positions.append(self.data.qpos[self.model.jnt_qposadr[idx]])
            return float(positions[0] - positions[1])

    def close(self):
        self.stop_event.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                raise RuntimeError('MuJoCo 线程未能退出')
        if self.viewer is not None:
            handle = self.viewer
            handle.close()
            # MuJoCo 3.16 close() requests exit but returns before the GLFW
            # render thread has destroyed its C++ Simulate. Exiting Python at
            # that moment can segfault. The pinned version exposes the weak
            # reference as _sim; wait for destruction before releasing data.
            sim_ref = getattr(handle, '_sim', None)
            if sim_ref is None:
                raise RuntimeError('无法确认 MuJoCo viewer 已完全退出')
            deadline = time.monotonic() + 5
            while sim_ref() is not None and time.monotonic() < deadline:
                time.sleep(.01)
            if sim_ref() is not None:
                raise RuntimeError('MuJoCo viewer 退出超时')
            self.viewer = None
        self.active = False


class DualMujocoWorld(MujocoRobot):
    """One physics/render worker shared by two independently controlled ports."""
    def __init__(self, *, show_viewer=True):
        super().__init__('left', show_viewer=show_viewer)

    def _build_scene(self):
        return build_dual_scene()

    def connect(self):
        super().connect()
        if self.viewer is not None:
            with self.lock, self.viewer.lock():
                self.viewer.cam.lookat[:] = [.23, 0, .9]
                self.viewer.cam.distance = 2.2
                self.viewer.cam.azimuth = 160


class MujocoArmPort:
    """Runtime-compatible arm endpoint; closing one port preserves the other."""
    simulated = True
    _bind_arm = MujocoRobot._bind_arm
    read_joints = MujocoRobot.read_joints
    activate = MujocoRobot.activate
    send_joints = MujocoRobot.send_joints
    send_gripper = MujocoRobot.send_gripper
    send_gripper_ratio = MujocoRobot.send_gripper_ratio
    read_gripper = MujocoRobot.read_gripper

    def __init__(self, world, side):
        if side not in ('left', 'right'):
            raise ValueError('invalid arm side')
        self.world, self.side, self.lock = world, side, world.lock
        self.active = self.connected = False
        self.commands = 0

    @property
    def model(self): return self.world.model

    @property
    def data(self): return self.world.data

    @property
    def mujoco(self): return self.world.mujoco

    @property
    def viewer(self): return self.world.viewer

    @property
    def source_timestamp_ns(self): return self.world.source_timestamp_ns

    def connect(self):
        with self.lock:
            self.world._check()
            self._bind_arm()
            self.connected = True

    def _check(self):
        self.world._check()
        if not self.connected:
            raise RuntimeError('MuJoCo 执行侧未连接')

    def close(self):
        with self.lock:
            self.active = self.connected = False
