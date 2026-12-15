"""Small Tk monitor and single-arm teleoperation control panel."""
from __future__ import annotations
from dataclasses import replace
import math
import time
import tkinter as tk
from tkinter import ttk, messagebox
import queue
from .homing import HomeJob
from .can_reader import discover_can
from .runtime import Runtime
from .mujoco_robot import MujocoRobot
from .robot import DemoRobot, X1Robot

TRAJECTORY_MODES = {'原模式（直接跟随）': 'legacy', 'Ruckig（在线平滑）': 'ruckig'}


def degrees(values):
    if values is None:
        return '—'
    return '  '.join(f'{math.degrees(float(v)):7.1f}' for v in values)


class App:
    def __init__(self, root, config, demo=False, sim_viewer=True, default_mujoco=False, fixed_side=None,
                 live_compare=False):
        if fixed_side not in (None, 'left', 'right') or (fixed_side is not None and config.side != fixed_side):
            raise ValueError('fixed side must match configuration')
        self.fixed_side = fixed_side
        self.live_compare = live_compare
        self.root, self.config, self.demo = root, config, demo
        self.sim_viewer = sim_viewer
        self.runtime = None
        self.exiting = False
        self.home_busy = False
        self.home_job = None
        self.auto_start_cancelled = False
        root.title('Piper → Quanta X1 · 单臂遥操作')
        root.geometry('1000x830')
        root.minsize(800, 650)
        self.side = tk.StringVar(value=config.side)
        self.address = tk.StringVar(value=config.robot_address)
        self.interface = tk.StringVar(value=config.leader_can_interface)
        self.source = tk.StringVar(value='模拟主臂' if demo else '真实 Piper')
        self.output = tk.StringVar(value='理想模拟' if demo and not default_mujoco else 'MuJoCo 仿真')
        self.trajectory_mode = tk.StringVar(value=next(label for label, mode in TRAJECTORY_MODES.items()
                                                     if mode == config.trajectory_mode))
        self.state = tk.StringVar(value='未连接')
        self.info = tk.StringVar(value='连接后点“开始主从跟随”；初始连接只读。'
                                 if live_compare or config.mapping_mode == 'absolute' else
                                 '先连接，再对齐参考姿态；初始连接只读。')
        self.metrics = tk.StringVar(value='等待数据')
        self.leader_text = tk.StringVar(value='—')
        self.feedback_text = tk.StringVar(value='—')
        self.target_text = tk.StringVar(value='—')
        self.command_text = tk.StringVar(value='—')
        self.interfaces = {}

        outer = ttk.Frame(root, padding=18)
        outer.pack(fill='both', expand=True)
        title = ttk.Label(outer, text='Piper → Quanta X1', font=('Sans', 17, 'bold'))
        title.pack(anchor='w')
        ttk.Label(outer, text=('固定零位映射 · 后三轴动态姿态补偿 · 单臂验证'
                              if live_compare or config.mapping_mode == 'absolute' else
                              '前三轴相对映射 · 后三轴动态姿态补偿 · 单臂验证')).pack(anchor='w', pady=(2, 12))
        settings = ttk.LabelFrame(outer, text='连接设置', padding=10)
        settings.pack(fill='x')
        settings.columnconfigure(3, weight=1)
        ttk.Label(settings, text='主臂输入').grid(row=0, column=0, sticky='w')
        self.source_control = ttk.Combobox(settings, textvariable=self.source,
                                           values=('真实 Piper', '模拟主臂'), state='readonly', width=14)
        self.source_control.grid(row=0, column=1, padx=(6, 20), sticky='w')
        ttk.Label(settings, text='执行端').grid(row=0, column=2, sticky='w')
        self.output_control = ttk.Combobox(settings, textvariable=self.output,
                                           values=('MuJoCo 仿真', 'Bimanual-π实机', '理想模拟'), state='readonly')
        self.output_control.grid(row=0, column=3, padx=(6, 0), sticky='ew')
        self.source_control.bind('<<ComboboxSelected>>', lambda event: self.source_changed())
        ttk.Label(settings, text='执行侧').grid(row=1, column=0, pady=(10, 0), sticky='w')
        self.side_control = ttk.Combobox(settings, textvariable=self.side, values=('left', 'right'), state='readonly', width=9)
        self.side_control.grid(row=1, column=1, pady=(10, 0), padx=(6, 20), sticky='w')
        ttk.Label(settings, text='Bimanual-π地址').grid(row=1, column=2, pady=(10, 0), sticky='w')
        self.address_control = ttk.Entry(settings, textvariable=self.address)
        self.address_control.grid(row=1, column=3, padx=(6, 0), pady=(10, 0), sticky='ew')
        ttk.Label(settings, text='Piper 主臂').grid(row=2, column=0, pady=(10, 0), sticky='w')
        self.can_control = ttk.Combobox(settings, textvariable=self.interface, width=18)
        self.can_control.grid(row=2, column=1, pady=(10, 0), padx=(6, 20), sticky='w')
        ttk.Button(settings, text='刷新接口', command=self.refresh_can).grid(row=2, column=2, pady=(10, 0), sticky='w')
        self.can_detail = tk.StringVar(value='选择前请核对 USB 位置；旧 can_left/can_right 通常是从臂。')
        ttk.Label(settings, textvariable=self.can_detail, wraplength=460).grid(row=2, column=3, padx=6, pady=(10, 0), sticky='w')
        self.can_control.bind('<<ComboboxSelected>>', lambda event: self.update_can_detail())
        ttk.Label(settings, text='关节轨迹').grid(row=3, column=0, pady=(10, 0), sticky='w')
        self.trajectory_control = ttk.Combobox(settings, textvariable=self.trajectory_mode,
                                              values=tuple(TRAJECTORY_MODES), state='readonly', width=22)
        self.trajectory_control.grid(row=3, column=1, pady=(10, 0), padx=(6, 20), sticky='w')
        self.trajectory_detail = tk.StringVar()
        ttk.Label(settings, textvariable=self.trajectory_detail, wraplength=560).grid(
            row=3, column=2, columnspan=2, pady=(10, 0), sticky='w')
        self.trajectory_control.bind('<<ComboboxSelected>>', lambda event: self.update_trajectory_detail())
        self.update_trajectory_detail()
        self.refresh_can()

        self.manual_frame = ttk.LabelFrame(outer, text='模拟主臂关节（相对参考中心，°）', padding=8)
        self.manual_vars = [tk.DoubleVar(value=0) for _ in range(6)]
        self.manual_labels = [tk.StringVar(value=f'J{i+1}: +0.0°') for i in range(6)]
        for i in range(6):
            cell = ttk.Frame(self.manual_frame)
            cell.grid(row=i // 3, column=i % 3, sticky='ew', padx=4, pady=3)
            self.manual_frame.columnconfigure(i % 3, weight=1)
            ttk.Label(cell, textvariable=self.manual_labels[i], width=12).pack(side='left')
            extent = 15 if i < 3 else 30
            ttk.Scale(cell, from_=-extent, to=extent, variable=self.manual_vars[i],
                      command=lambda value: self.manual_changed()).pack(side='left', fill='x', expand=True)

        self.actions = ttk.Frame(outer)
        self.actions.pack(fill='x', pady=12)
        self.connect_btn = ttk.Button(self.actions, text='连接（预览）', command=self.connect)
        self.align_btn = ttk.Button(self.actions, text='对齐参考', command=lambda: self.invoke('align'))
        self.follow_btn = ttk.Button(self.actions, text='开始跟随', command=lambda: self.invoke('follow'))
        self.pause_btn = ttk.Button(self.actions, text='暂停发送', command=lambda: self.invoke('pause'))
        self.disconnect_btn = ttk.Button(self.actions, text='断开', command=self.disconnect)
        for button in (self.connect_btn, self.align_btn, self.follow_btn, self.pause_btn, self.disconnect_btn):
            button.pack(side='left', padx=(0, 8))
        self.update_trajectory_detail()
        ttk.Label(self.actions, textvariable=self.state, font=('Sans', 11, 'bold')).pack(side='right')
        self.home_btn = ttk.Button(outer, text='厂家归位：双臂零位 · 夹爪全开 · 升降 0.304 m', command=self.factory_home)
        self.home_btn.pack(fill='x', pady=(0, 6))
        self.home_stop_btn = ttk.Button(outer, text='中断归位', command=self.stop_home, state='disabled')
        self.home_stop_btn.pack(anchor='w')
        self.source_changed()

        status = ttk.LabelFrame(outer, text='实时状态（角度：°）', padding=10)
        status.pack(fill='both', expand=True)
        status.columnconfigure(1, weight=1)
        for row, (label, variable) in enumerate([
            ('Piper 主臂', self.leader_text), ('X1 反馈', self.feedback_text),
            ('补偿目标', self.target_text), ('最终下发', self.command_text),
        ]):
            ttk.Label(status, text=label, width=12).grid(row=row, column=0, sticky='w', pady=7)
            ttk.Label(status, textvariable=variable, font=('Monospace', 11)).grid(row=row, column=1, sticky='w')
        ttk.Separator(status).grid(row=4, column=0, columnspan=2, sticky='ew', pady=8)
        ttk.Label(status, textvariable=self.metrics, wraplength=770).grid(row=5, column=0, columnspan=2, sticky='w')
        ttk.Label(outer, textvariable=self.info, wraplength=840, foreground='#9c3d15').pack(fill='x', pady=(10, 0))
        root.protocol('WM_DELETE_WINDOW', self.exit)
        self.refresh()

    def refresh_can(self):
        self.interfaces = dict(discover_can())
        self.can_control['values'] = tuple(self.interfaces)
        self.update_can_detail()

    def update_can_detail(self):
        if self.source.get() == '模拟主臂':
            self.can_detail.set('使用合成主臂输入，不连接 CAN。')
        else:
            path = self.interfaces.get(self.interface.get())
            self.can_detail.set(path or '选择前请核对 USB 位置；旧 can_left/can_right 通常是从臂。')

    def source_changed(self):
        self.update_can_detail()
        if self.source.get() == '模拟主臂':
            self.manual_frame.pack(fill='x', pady=(10, 0), before=self.actions)
        else:
            self.manual_frame.pack_forget()

    def update_trajectory_detail(self):
        mode = TRAJECTORY_MODES[self.trajectory_mode.get()]
        absolute = self.live_compare or self.config.mapping_mode == 'absolute'
        if hasattr(self, 'align_btn'):
            if absolute:
                self.align_btn.pack_forget()
            elif not self.align_btn.winfo_manager():
                self.align_btn.pack(side='left', padx=(0,8), before=self.follow_btn)
            self.follow_btn.configure(text='开始主从跟随' if absolute else '开始跟随')
        if mode == 'legacy':
            self.trajectory_detail.set('固定零位映射；启动时平滑追上主臂，到位后直接跟随。切换模式需先断开再连接。'
                                       if absolute else '原模式；切换模式需先断开，再连接、对齐、开始跟随。')
        else:
            cfg = self.config
            values = lambda xs: '/'.join(f'{x:g}' for x in xs) if len(set(xs)) > 1 else f'{xs[0]:g}'
            self.trajectory_detail.set(
                ('固定零位映射，启动时平滑追上主臂；' if absolute else '')+
                f'六轴 v={values(cfg.trajectory_max_speed_rad_s)} rad/s；'
                f'a={values(cfg.trajectory_max_accel_rad_s2)} rad/s²；'
                f'j={values(cfg.trajectory_max_jerk_rad_s3)} rad/s³；'
                f'同步余量 {cfg.trajectory_sync_margin_s*1000:g} ms（实验参数）')

    def manual_changed(self):
        offsets = [value.get() for value in self.manual_vars]
        for i, value in enumerate(offsets):
            self.manual_labels[i].set(f'J{i+1}: {value:+.1f}°')
        if self.runtime is not None and self.runtime.demo:
            self.runtime.set_simulated_offsets([math.radians(value) for value in offsets])

    def connect(self):
        if self.home_busy:
            return
        try:
            if self.runtime is not None and not self.runtime.closed_event.is_set():
                raise RuntimeError('请等待上一连接完全断开')
            mode = TRAJECTORY_MODES[self.trajectory_mode.get()]
            overrides = dict(side=self.side.get(), robot_address=self.address.get().strip(),
                             leader_can_interface=self.interface.get().strip(), trajectory_mode=mode)
            if mode == 'ruckig':
                overrides['direct_joint_targets'] = True
            if self.live_compare:
                overrides['log_directory'] = f'logs/live-compare-{self.side.get()}-{mode}'
                overrides['mapping_mode'] = 'absolute'
                overrides['gripper_direct_targets'] = mode == 'ruckig'
            cfg = replace(self.config, **overrides)
            if self.fixed_side is not None and cfg.side != self.fixed_side:
                raise RuntimeError('本次测试已固定执行侧，请使用对应侧启动器')
            simulated_leader = self.source.get() == '模拟主臂'
            if self.output.get() == 'Bimanual-π实机':
                if simulated_leader:
                    raise RuntimeError('模拟主臂不能驱动Bimanual-π实机')
                backend = X1Robot(cfg.robot_address, cfg.rpc_timeout_s, cfg.feedback_ssh_host,
                                  cfg.side if cfg.enable_live_gripper else None, controlled_side=cfg.side,
                                  feedback_timeout_s=cfg.feedback_timeout_s, feedback_rate_hz=cfg.feedback_rate_hz or cfg.rate_hz,
                                  command_rpc_timeout_s=cfg.command_rpc_timeout_s,
                                  gripper_direct_targets=cfg.gripper_direct_targets)
            elif self.output.get() == 'MuJoCo 仿真':
                backend = MujocoRobot(cfg.side, show_viewer=self.sim_viewer)
            elif self.output.get() == '理想模拟':
                backend = DemoRobot()
            else:
                raise RuntimeError('请选择执行端')
            self.runtime = Runtime(cfg, demo=simulated_leader, backend=backend,
                                   simulated_leader_mode='manual' if simulated_leader else 'sine')
            if simulated_leader:
                self.runtime.set_simulated_offsets([math.radians(v.get()) for v in self.manual_vars])
            self.runtime.connect()
            self.info.set('正在连接并启动预览。')
        except Exception as exc:
            self.info.set(str(exc))

    def invoke(self, name):
        try:
            if self.runtime is None:
                raise RuntimeError('请先连接')
            getattr(self.runtime, name)()
            if name == 'align':
                self.info.set('参考姿态已记录，等待补偿预览。')
            elif name == 'follow':
                self.info.set('正在启动执行端并检查数据。')
            elif name == 'pause':
                self.info.set('正在停止发送，等待在途命令结束。')
        except Exception as exc:
            self.info.set(str(exc))

    def disconnect(self):
        if self.runtime:
            self.runtime.close()
            self.info.set('正在断开；已停止发送新目标。')

    def factory_home(self):
        if self.home_busy or self.output.get() != 'Bimanual-π实机':
            return
        if not self.config.feedback_ssh_host:
            self.info.set('请配置归位脚本所在的 SSH 主机 feedback_ssh_host')
            return
        if not messagebox.askokcancel('确认厂家归位',
                '将先停止本界面遥操，然后：\n1. 两侧夹爪全开\n2. 升降至 0.304 m\n3. 双臂归零\n\n不受执行侧选择限制。请确认路径清空，其他控制程序已停止。\n完成后保持停止。', parent=self.root):
            return
        self.home_busy = True
        self.auto_start_cancelled = True
        self.home_job = None
        self.home_window = tk.Toplevel(self.root)
        self.home_window.title('厂家归位执行日志')
        self.home_text = tk.Text(self.home_window, width=95, height=22)
        self.home_text.pack(fill='both', expand=True)
        self.home_window.protocol('WM_DELETE_WINDOW', self.home_window.withdraw)
        self.info.set('等待遥操完全断开后开始归位')
        if self.runtime:
            self.runtime.close()
        self.root.after(50, self._home_after_disconnect)

    def _home_after_disconnect(self):
        if not self.home_busy:
            return
        if self.runtime and not self.runtime.closed_event.is_set():
            if self.runtime.snapshot()['state'] == '关闭失败':
                self.home_busy = False
                self.info.set('遥操关闭失败，未执行归位')
                return
            self.root.after(50, self._home_after_disconnect)
            return
        try:
            self.home_job = HomeJob(self.config.feedback_ssh_host, self.address.get().strip())
            self.info.set('正在执行厂家归位；进度见日志窗口')
            self.root.after(100, self._poll_home)
        except Exception as exc:
            self.home_busy = False
            self.info.set('归位启动失败：'+str(exc))

    def _poll_home(self):
        try:
            while True:
                kind, value = self.home_job.events.get_nowait()
                if kind == 'done':
                    self.home_busy = False
                    self.info.set('归位完成；保持停止，重新连接并对齐后可继续遥操' if value == 0 else
                                  f'归位退出，代码 {value}；请查看日志并确认机器人状态')
                    return
                self.home_text.insert('end', value+'\n')
                self.home_text.see('end')
        except queue.Empty:
            pass
        self.root.after(100, self._poll_home)

    def stop_home(self):
        if self.home_job:
            try:
                self.home_job.stop()
                self.info.set('已请求中断归位，等待远端退出；这不是硬件急停')
            except Exception as exc:
                self.info.set('中断请求失败：'+str(exc))
        else:
            self.home_busy = False
            self.info.set('已取消归位启动')

    def refresh(self):
        if self.exiting:
            return
        snap = self.runtime.snapshot() if self.runtime else None
        state = snap['state'] if snap else '未连接'
        self.state.set(state + ' · ' + self.output.get())
        active = state not in ('未连接',)
        self.connect_btn.configure(state='disabled' if active or self.home_busy else 'normal')
        self.home_btn.configure(state='normal' if self.output.get() == 'Bimanual-π实机' and not self.home_busy else 'disabled')
        self.home_stop_btn.configure(state='normal' if self.home_busy else 'disabled')
        self.align_btn.configure(state='normal' if state in ('只读', '暂停') else 'disabled')
        self.follow_btn.configure(state='normal' if state == '已对齐' and snap and snap['preview'] is not None else 'disabled')
        if snap and snap['mapping_mode'] == 'absolute' and state in ('只读', '暂停'):
            self.follow_btn.configure(state='disabled' if snap['follow_waiting'] else 'normal')
        self.pause_btn.configure(state='normal' if state in ('已对齐', '准备跟随', '跟随', '通信暂停中', '等待通信') or snap and snap['follow_waiting'] else 'disabled')
        self.disconnect_btn.configure(state='normal' if active and state != '断开中' else 'disabled')
        self.side_control.configure(state='disabled' if active or self.fixed_side is not None else 'readonly')
        self.source_control.configure(state='disabled' if active else 'readonly')
        self.output_control.configure(state='disabled' if active else 'readonly')
        self.trajectory_control.configure(state='disabled' if active or self.home_busy else 'readonly')
        self.address_control.configure(state='normal' if not active and self.output.get() == 'Bimanual-π实机' else 'disabled')
        self.can_control.configure(state='normal' if not active and self.source.get() == '真实 Piper' else 'disabled')
        if snap and not self.home_busy:
            leader, feedback, preview = snap['leader'], snap['feedback'], snap['preview']
            now = time.monotonic()
            self.leader_text.set(degrees(leader.joints if leader else None))
            self.feedback_text.set(degrees(feedback.joints if feedback else None))
            self.target_text.set(degrees(preview.target if preview else None))
            self.command_text.set(degrees(snap['last_command']))
            leader_age = f'{(now-leader.received_at)*1000:.0f} ms' if leader else '—'
            feedback_age = f'{(now-feedback.received_at)*1000:.0f} ms' if feedback else '—'
            latency = f'{feedback.latency_s*1000:.1f} ms' if feedback else '—'
            source_age = f'{(now-feedback.source_advanced_at)*1000:.0f} ms' if feedback and feedback.source_advanced_at is not None else '未确认'
            solve_error = f'{math.degrees(preview.solve_error_rad):.2f}°' if preview else '—'
            sent_error = f'{math.degrees(snap["post_limit_error"]):.2f}°' if snap['post_limit_error'] is not None else '—'
            command_rpc = (f'{snap["last_command_rpc_s"]*1000:.1f} ms' if snap.get('last_command_rpc_s') is not None else '—')
            if snap.get('last_command_rpc_error'):
                command_rpc += '（失败／未获确认）'
            self.metrics.set(f'主臂数据年龄 {leader_age}    反馈响应年龄 {feedback_age}    源时间戳更新 {source_age}    反馈读取 {latency}\n'
                             f'补偿姿态误差 {solve_error}    最终目标姿态误差 {sent_error}    '
                             f'诊断日志丢弃 {snap["log_dropped"]} 条\n'
                             f'主臂 {snap["leader_hz"]:.1f} Hz    反馈 {snap["feedback_hz"]:.1f} Hz    '
                             f'下发 {snap["command_hz"]:.1f} Hz')
            if self.config.adaptive_command_rate:
                self.metrics.set(self.metrics.get() + f'    通信自适应请求 {snap["requested_command_hz"]:.1f} Hz（上限 {self.config.rate_hz:.0f} Hz）')
            self.metrics.set(self.metrics.get()+f'\n关节下发 RPC：{command_rpc}')
            self.metrics.set(self.metrics.get()+f'\n主臂接收：{snap["leader_input_status"]}')
            self.metrics.set(self.metrics.get() + ('    轨迹：Ruckig 在线平滑' if snap['trajectory_mode'] == 'ruckig'
                                                   else '    轨迹：原模式'))
            if snap['mapping_mode'] == 'absolute':
                self.metrics.set(self.metrics.get() + (' · 正在接近主臂姿态' if snap['acquiring'] else ' · 固定零位映射'))
            gripper = snap['gripper']
            grip_feedback = snap['gripper_feedback']
            grip_input = (f'{gripper[0]*1000:.1f} mm / {min(100., gripper[0]/self.config.leader_gripper_full_open_m*100):.0f}%'
                          f'（{(now-gripper[1])*1000:.0f} ms 前）') if gripper else '等待数据'
            grip_actual = f'{grip_feedback*1000:.1f} mm' if grip_feedback is not None else '—'
            label = '仿真开合行程'
            if self.output.get() == 'Bimanual-π实机':
                label = '实机开度'
                grip_actual = f'{grip_feedback*100:.0f}%' if grip_feedback is not None else '—'
            self.metrics.set(self.metrics.get() + f'\n夹爪：主臂 {grip_input}    {label} {grip_actual}')
            if snap['gripper_feedback_error']:
                self.metrics.set(self.metrics.get() + '    ' + snap['gripper_feedback_error'])
            if snap['reason'] and state != '未连接':
                self.info.set(snap['reason'])
            elif snap['log_error']:
                self.info.set(f'诊断日志写入失败：{snap["log_error"]}')
        self.root.after(100, self.refresh)

    def exit(self):
        if self.home_busy:
            self.stop_home()
            return
        self.exiting = True
        if self.runtime:
            self.runtime.close()
            self._wait_close()
        else:
            self.root.destroy()

    def _wait_close(self):
        if self.runtime.closed_event.is_set():
            self.root.destroy()
        elif self.runtime.snapshot()['state'] == '关闭失败':
            self.exiting = False
            self.info.set(self.runtime.snapshot()['reason'])
            self.refresh()
        else:
            self.root.after(50, self._wait_close)
