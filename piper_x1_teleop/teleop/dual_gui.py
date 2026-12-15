"""Two-arm simulation monitor; intentionally provides no hardware output selector."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk

from .dual_mujoco import SIDES, DualSession, load_dual_config
from .gui import degrees


class DualApp:
    def __init__(self, root, config, *, show_viewer=True, status_path=None):
        self.root, self.config, self.show_viewer = root, config, show_viewer
        self.status_path = status_path
        self.session = None
        self.exiting = False
        self.next_status = 0.
        self.info = tk.StringVar(value='连接后可开始双臂跟随；各侧收到新鲜输入后独立对齐。')
        self.fields = {}
        root.title('双 Piper → Quanta X1 · MuJoCo 双臂跟随')
        root.geometry('1240x690')
        root.minsize(1080, 620)
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='双 Piper → Quanta X1 · MuJoCo', font=('Sans', 17, 'bold')).pack(anchor='w')
        ttk.Label(frame, text='前三轴相对映射 · 后三轴动态姿态补偿 · 100 Hz 直接跟随 · 双夹爪比例控制').pack(anchor='w', pady=8)
        actions = ttk.Frame(frame)
        actions.pack(fill='x', pady=8)
        self.connect_btn = ttk.Button(actions, text='连接双主臂（预览）', command=self.connect)
        self.follow_btn = ttk.Button(actions, text='开始双臂跟随', command=self.follow)
        self.pause_btn = ttk.Button(actions, text='暂停双臂', command=self.pause)
        self.disconnect_btn = ttk.Button(actions, text='断开', command=self.disconnect)
        for button in (self.connect_btn, self.follow_btn, self.pause_btn, self.disconnect_btn):
            button.pack(side='left', padx=(0, 10))
        columns = ttk.Frame(frame)
        columns.pack(fill='both', expand=True)
        for index, side in enumerate(SIDES):
            cfg = config.configs[side]
            column = ttk.LabelFrame(columns, text=('左臂' if side == 'left' else '右臂') + f' · {cfg.leader_can_interface}', padding=12)
            column.grid(row=0, column=index, sticky='nsew', padx=(0, 8))
            columns.columnconfigure(index, weight=1)
            self.fields[side] = {}
            ttk.Label(column, text=f'适配器 {config.serials[side]}').pack(anchor='w')
            for key, label in (('state', '状态'), ('leader', 'Piper 主臂（°）'),
                               ('feedback', 'X1 仿真反馈（°）'), ('command', '最终目标（°）'),
                               ('metrics', '频率与新鲜度'), ('gripper', '夹爪'), ('reason', '提示')):
                ttk.Label(column, text=label).pack(anchor='w', pady=(9, 3))
                variable = tk.StringVar(value='—')
                self.fields[side][key] = variable
                ttk.Label(column, textvariable=variable, wraplength=555,
                          font=('Monospace', 10) if key in ('leader', 'feedback', 'command') else ('Sans', 10)).pack(anchor='w')
        columns.rowconfigure(0, weight=1)
        ttk.Label(frame, textvariable=self.info, foreground='#9c3d15', wraplength=1150).pack(fill='x', pady=(10, 0))
        root.protocol('WM_DELETE_WINDOW', self.exit)
        root.after(50, self.refresh)

    def connect(self):
        try:
            if self.session is not None and not self.session.closed_event.is_set():
                raise RuntimeError('请先断开并等待旧会话退出')
            self.session = DualSession(self.config, show_viewer=self.show_viewer)
            self.session.connect()
            self.info.set('已连接双主臂，当前仅预览；点击开始双臂跟随。')
            return True
        except Exception as exc:
            self.info.set(str(exc))
            return False

    def follow(self):
        if self.session is None or self.session.closed_event.is_set():
            if not self.connect():
                return
        if self.session is None:
            return
        try:
            self.session.request_follow()
            self.info.set('等待各自主臂的新鲜输入；收到后自动对齐并跟随。先分别移动左右主臂核对对应关系。')
        except Exception as exc:
            self.info.set(str(exc))

    def pause(self):
        if self.session:
            self.session.pause()
            self.info.set('正在暂停双臂；再次开始将按当前姿态重新对齐。')

    def disconnect(self):
        if self.session:
            self.session.close()
            self.info.set('正在断开两路输入并关闭共享仿真窗口。')

    def refresh(self):
        if self.exiting:
            return
        session = self.session
        connected = session is not None and not session.closing
        self.connect_btn.configure(state='normal' if session is None or session.closed_event.is_set() else 'disabled')
        self.follow_btn.configure(state='normal' if connected else 'disabled')
        self.pause_btn.configure(state='normal' if connected else 'disabled')
        self.disconnect_btn.configure(state='normal' if connected else 'disabled')
        if session:
            session.tick()
            now = time.monotonic()
            for side, runtime in session.runtimes.items():
                snap = runtime.snapshot()
                f = self.fields[side]
                leader, feedback, grip = snap['leader'], snap['feedback'], snap['gripper']
                f['state'].set(snap['state'] + (' · 等待输入后启动' if side in session.pending else ''))
                f['leader'].set(degrees(leader.joints if leader else None))
                f['feedback'].set(degrees(feedback.joints if feedback else None))
                f['command'].set(degrees(snap['last_command']))
                age = f'{(now-leader.received_at)*1000:.0f} ms' if leader else '未收到'
                f['metrics'].set(f'主臂 {snap["leader_hz"]:.1f} Hz / 反馈 {snap["feedback_hz"]:.1f} Hz / 下发 {snap["command_hz"]:.1f} Hz\n主臂数据年龄 {age}')
                cfg = runtime.config
                opening = (f'{grip[0]*1000:.1f} mm / {min(100,grip[0]/cfg.leader_gripper_full_open_m*100):.0f}%'
                           f'（{(now-grip[1])*1000:.0f} ms 前）') if grip else '未收到'
                actual = f'{snap["gripper_feedback"]*1000:.1f} mm' if snap['gripper_feedback'] is not None else '—'
                f['gripper'].set(f'主臂 {opening}\n仿真开合行程 {actual}')
                f['reason'].set(session.errors.get(side) or snap['reason'] or '等待主臂数据')
            if session.close_error:
                self.info.set('关闭失败：'+session.close_error)
            if self.status_path and now >= self.next_status:
                try:
                    self.status_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = self.status_path.with_suffix('.tmp')
                    temporary.write_text(json.dumps(session.status(), ensure_ascii=False, indent=2))
                    temporary.replace(self.status_path)
                except OSError as exc:
                    self.info.set(f'状态文件写入失败：{exc}')
                self.next_status = now + .25
        self.root.after(50, self.refresh)

    def exit(self):
        self.exiting = True
        if self.session:
            self.session.close()
            self._wait_close()
        else:
            self.root.destroy()

    def _wait_close(self):
        if self.session.closed_event.is_set():
            self.root.destroy()
        elif self.session.close_error:
            self.exiting = False
            self.info.set('关闭失败：'+self.session.close_error)
            self.root.after(50, self.refresh)
        else:
            self.root.after(50, self._wait_close)


def main():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='双 Piper 主臂 → MuJoCo 双臂仿真')
    parser.add_argument('--config', type=Path, default=base / 'config.dual-mujoco.json')
    parser.add_argument('--autostart', action='store_true', help='连接后等待各侧新鲜输入并开始仿真跟随')
    args = parser.parse_args()
    root = tk.Tk()
    app = DualApp(root, load_dual_config(args.config), status_path=base / 'logs' / 'dual-mujoco-status.json')
    root.after(100, app.follow if args.autostart else app.connect)
    root.mainloop()


if __name__ == '__main__':
    main()
