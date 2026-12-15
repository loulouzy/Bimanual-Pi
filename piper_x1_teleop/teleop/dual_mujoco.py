"""Dual passive Piper inputs and one shared MuJoCo scene. No live output path."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import json
import os
import threading
import time

from .can_reader import PassiveCANReader, adapter_serial
from .config import load_config
from .mujoco_robot import DualMujocoWorld, MujocoArmPort
from .runtime import Runtime

SIDES = ('left', 'right')


@dataclass(frozen=True)
class DualConfig:
    configs: dict
    serials: dict


def load_dual_config(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8'))
    base = load_config(path.parent / data['base_config'])
    if not base.simulation_only:
        raise ValueError('双臂 MuJoCo 必须使用 simulation_only 配置')
    if set(data['arms']) != set(SIDES):
        raise ValueError('必须同时配置 left 和 right')
    configs, serials = {}, {}
    for side in SIDES:
        arm = data['arms'][side]
        if not isinstance(arm['serial'], str) or not arm['serial'].strip():
            raise ValueError('必须配置 CAN 适配器序列号')
        configs[side] = replace(base, side=side, leader_can_interface=arm['interface'],
                                log_directory=str(path.parent / 'logs' / f'dual-{side}'))
        serials[side] = arm['serial']
        if not configs[side].leader_can_interface:
            raise ValueError('必须配置 CAN 接口')
    if configs['left'].leader_can_interface == configs['right'].leader_can_interface:
        raise ValueError('左右主臂不能使用同一 CAN 接口')
    if serials['left'] == serials['right']:
        raise ValueError('左右主臂不能使用同一适配器序列号')
    return DualConfig(configs, serials)


def verify_adapters(config):
    for side in SIDES:
        interface = config.configs[side].leader_can_interface
        actual = adapter_serial(interface)
        if actual != config.serials[side]:
            raise RuntimeError(f'{side} / {interface} 序列号不匹配：{actual}；请核对接线或双臂配置')
        flags = int((Path('/sys/class/net') / interface / 'flags').read_text().strip(), 16)
        if not flags & 1:
            raise RuntimeError(f'{interface} 尚未启用，请先按 README 启用 CAN')


class DualSession:
    def __init__(self, config, *, show_viewer=True, reader_factory=PassiveCANReader,
                 verify_devices=True):
        if set(config.configs) != set(SIDES) or any(not c.simulation_only for c in config.configs.values()):
            raise ValueError('双臂入口仅允许 simulation_only 配置')
        if len({c.leader_can_interface for c in config.configs.values()}) != 2:
            raise ValueError('左右 CAN 接口必须不同')
        self.config, self.reader_factory, self.verify_devices = config, reader_factory, verify_devices
        self.world = DualMujocoWorld(show_viewer=show_viewer)
        self.runtimes = {}
        self.pending = set()
        self.errors = {}
        self.closing = False
        self.closed_event = threading.Event()
        self.close_error = ''

    def connect(self):
        if self.runtimes or self.closing:
            raise RuntimeError('请先断开旧会话')
        try:
            if self.verify_devices:
                verify_adapters(self.config)
            self.world.connect()
            for side in SIDES:
                runtime = Runtime(self.config.configs[side],
                                  backend=MujocoArmPort(self.world, side),
                                  reader_factory=self.reader_factory)
                self.runtimes[side] = runtime
                runtime.connect()
        except Exception:
            self.close()
            raise

    def request_follow(self):
        if self.closing:
            raise RuntimeError('正在断开，请等待')
        for side, runtime in self.runtimes.items():
            if runtime.snapshot()['state'] in ('只读', '连接中', '暂停'):
                self.pending.add(side)
                self.errors.pop(side, None)

    def tick(self):
        """Called by the UI: arm each side once, only after fresh input arrives."""
        for side in tuple(self.pending):
            runtime = self.runtimes[side]
            with runtime.lock:
                if runtime.state in ('故障', '停止中', '未连接', '断开中', '关闭失败'):
                    self.pending.discard(side)
                    continue
                if runtime.state not in ('只读', '暂停'):
                    continue
                try:
                    runtime._fresh_locked(time.monotonic(), require_source=True)
                except RuntimeError:
                    continue  # Waiting does not create or refresh any input sample.
                self.pending.discard(side)
                try:
                    runtime.align_and_follow()
                except Exception as exc:
                    self.errors[side] = f'启动失败：{exc}'
                    runtime.pause(self.errors[side])

    def pause(self):
        self.pending.clear()
        for runtime in self.runtimes.values():
            runtime.pause()

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.pending.clear()
        for runtime in self.runtimes.values():
            runtime.close()
        def finish():
            try:
                for runtime in self.runtimes.values():
                    while not runtime.closed_event.wait(.05):
                        if runtime.snapshot()['state'] == '关闭失败':
                            raise RuntimeError(runtime.snapshot()['reason'])
                self.world.close()
            except Exception as exc:
                self.close_error = str(exc)
            else:
                self.closed_event.set()
        threading.Thread(target=finish, name='dual-close', daemon=True).start()

    def status(self):
        now = time.monotonic()
        result = {'mode': 'dual-mujoco-only', 'pid': os.getpid(), 'wall_time_ns': time.time_ns(),
                  'monotonic_s': now, 'arms': {}}
        for side, runtime in self.runtimes.items():
            snap = runtime.snapshot()
            leader, grip = snap['leader'], snap['gripper']
            info = {key: snap[key] for key in ('state', 'reason', 'leader_hz', 'feedback_hz',
                                              'command_hz', 'log_path', 'log_dropped')}
            info.update(interface=runtime.config.leader_can_interface,
                        pending_follow=side in self.pending,
                        leader_sequence=leader.sequence if leader else None,
                        leader_age_s=now-leader.received_at if leader else None,
                        leader_joints=list(leader.joints) if leader else None,
                        feedback_joints=snap['feedback'].joints.tolist() if snap['feedback'] else None,
                        last_command=snap['last_command'].tolist() if snap['last_command'] is not None else None,
                        gripper_opening_m=grip[0] if grip else None,
                        gripper_age_s=now-grip[1] if grip else None,
                        gripper_feedback_m=snap['gripper_feedback'],
                        command_count=runtime.backend.commands)
            result['arms'][side] = info
        return result
