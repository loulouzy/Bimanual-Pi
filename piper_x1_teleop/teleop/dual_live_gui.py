"""Live two-arm panel. Connecting never starts following automatically."""
import argparse
import json
import queue
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import time

from .dual_live import SIDES, DualLiveSession, load_dual_live_config
from .gui import TRAJECTORY_MODES, degrees
from .homing import HomeJob
from .arm_pairing import (ARM_PAIRINGS, leader_side_for, pairing_label,
                          read_arm_pairing, save_arm_pairing, MOTION_DIRECTIONS,
                          motion_direction_label, validate_motion_direction, save_motion_direction)


class DualLiveApp:
    def __init__(self, root, config_path, *, mode='ruckig', session_factory=DualLiveSession):
        self.root, self.config_path, self.session_factory = root, Path(config_path), session_factory
        self.session = None
        self.exiting = False
        self.next_status = 0.
        self.was_waiting = False
        self.home_busy = False
        self.home_job = None
        self.home_stop_requested = False
        self.mode = tk.StringVar(value=next(k for k,v in TRAJECTORY_MODES.items() if v == mode))
        self._pairing_mode = read_arm_pairing(self.config_path) if self.config_path.exists() else 'same_side'
        self.pairing = tk.StringVar(value=pairing_label(self._pairing_mode))
        saved=json.loads(self.config_path.read_text()) if self.config_path.exists() else {}
        self._direction_mode=validate_motion_direction(saved.get('motion_direction','native'))
        self.direction=tk.StringVar(value=motion_direction_label(self._direction_mode))
        self.arm_panels = {}
        self.info = tk.StringVar(value='连接后仅预览。开始双臂跟随会等待左右两侧新鲜输入；暂停可取消等待。')
        self.fields, self.side_buttons = {}, {}
        root.title('双 Piper → Quanta X1 · 双臂实机控制')
        root.geometry('1320x850')
        root.minsize(1100, 760)
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='双 Piper → Quanta X1', font=('Sans', 17, 'bold')).pack(anchor='w')
        ttk.Label(frame, text='固定零位映射 · 启动平滑接合 · 左右独立跟随与夹爪控制').pack(anchor='w', pady=(4,10))
        settings = ttk.Frame(frame)
        settings.pack(fill='x', pady=6)
        ttk.Label(settings, text='关节轨迹').pack(side='left')
        self.mode_control = ttk.Combobox(settings, values=tuple(TRAJECTORY_MODES), textvariable=self.mode,
                                         state='readonly', width=24)
        self.mode_control.pack(side='left', padx=10)
        self.policy_text = tk.StringVar(value='通信超时等待恢复后自动平滑继续；暂停可取消。保护或规划故障停止双臂。')
        ttk.Label(settings, textvariable=self.policy_text).pack(side='left')
        pairing_row = ttk.Frame(frame)
        pairing_row.pack(fill='x', pady=(2,6))
        ttk.Label(pairing_row, text='主从对应').pack(side='left')
        self.pairing_control = ttk.Combobox(pairing_row, values=tuple(ARM_PAIRINGS),
                                           textvariable=self.pairing, state='readonly', width=31)
        self.pairing_control.pack(side='left', padx=10)
        self.pairing_control.bind('<<ComboboxSelected>>', self.change_pairing)
        self.route_text = tk.StringVar()
        ttk.Label(pairing_row, textvariable=self.route_text, wraplength=800).pack(side='left')
        direction_row=ttk.Frame(frame)
        direction_row.pack(fill='x',pady=(0,6))
        ttk.Label(direction_row,text='运动方向').pack(side='left')
        self.direction_control=ttk.Combobox(direction_row,values=tuple(MOTION_DIRECTIONS),
                                          textvariable=self.direction,state='readonly',width=35)
        self.direction_control.pack(side='left',padx=10)
        self.direction_control.bind('<<ComboboxSelected>>',self.change_direction)
        ttk.Label(direction_row,text='仅反转左右方向；前三轴和腕部姿态一致变换，夹爪开合不反转。').pack(side='left')
        actions = ttk.Frame(frame)
        actions.pack(fill='x', pady=8)
        self.connect_btn = ttk.Button(actions, text='连接双臂（预览）', command=self.connect)
        self.follow_btn = ttk.Button(actions, text='开始双臂跟随', command=self.follow)
        self.pause_btn = ttk.Button(actions, text='暂停双臂／取消等待', command=self.pause)
        self.disconnect_btn = ttk.Button(actions, text='断开', command=self.disconnect)
        for button in (self.connect_btn,self.follow_btn,self.pause_btn,self.disconnect_btn):
            button.pack(side='left', padx=(0,10))
        self.home_btn = ttk.Button(actions, text='双臂归零（厂家归位）', command=self.factory_home)
        self.home_stop_btn = ttk.Button(actions, text='中断归零', command=self.stop_home, state='disabled')
        self.home_btn.pack(side='left', padx=(0,10))
        self.home_stop_btn.pack(side='left')
        ttk.Label(frame, text='厂家归位：两侧夹爪全开 · 升降至 0.304 m · 双臂零位；完成后保持停止。').pack(anchor='w', pady=(0,8))
        columns = ttk.Frame(frame)
        columns.pack(fill='both', expand=True)
        for index, side in enumerate(SIDES):
            col = ttk.LabelFrame(columns, padding=12)
            self.arm_panels[side] = col
            col.grid(row=0, column=index, sticky='nsew', padx=(0,8))
            columns.columnconfigure(index, weight=1)
            self.fields[side] = {}
            for key, label in (('state','状态'),('leader','Piper 主臂（°）'),('feedback','X1 真实反馈（°）'),
                               ('command','最后确认目标（°）'),('metrics','频率、数据年龄与 RPC'),
                               ('gripper','夹爪'),('reason','提示')):
                ttk.Label(col,text=label).pack(anchor='w', pady=(8,3))
                variable = tk.StringVar(value='—')
                self.fields[side][key] = variable
                ttk.Label(col,textvariable=variable,wraplength=590,
                          font=('Monospace',10) if key in ('leader','feedback','command') else ('Sans',10)).pack(anchor='w')
            controls = ttk.Frame(col)
            controls.pack(anchor='w', pady=12)
            start = ttk.Button(controls,text='开始本侧',command=lambda s=side:self.follow((s,)))
            pause = ttk.Button(controls,text='暂停本侧',command=lambda s=side:self.pause((s,)))
            start.pack(side='left',padx=(0,10)); pause.pack(side='left')
            self.side_buttons[side] = (start,pause)
        columns.rowconfigure(0,weight=1)
        ttk.Label(frame,textvariable=self.info,foreground='#9c3d15',wraplength=1250).pack(fill='x',pady=(8,0))
        self._update_pairing_labels()
        root.protocol('WM_DELETE_WINDOW',self.exit)
        root.after(50,self.refresh)

    def _update_pairing_labels(self, cfg=None):
        arms = json.loads(self.config_path.read_text()).get('arms', {}) if self.config_path.exists() else {}
        for side in SIDES:
            leader = leader_side_for(side, self._pairing_mode)
            interface = (cfg.configs[side].leader_can_interface if cfg is not None else
                         arms.get(leader, {}).get('interface', '未配置'))
            self.arm_panels[side].configure(text=f'机器人{"左" if side=="left" else "右"}臂 ← '
                                                f'Piper {"左" if leader=="left" else "右"}主臂 · {interface}')
        self.route_text.set('此选项只决定控制哪只臂；运动仍左右反向时，请启用下方方向补偿。夹爪一起换臂。')

    def change_direction(self,event=None):
        if (self.home_busy or self.exiting or
                (self.session is not None and not self.session.closed_event.is_set())):
            self.direction.set(motion_direction_label(self._direction_mode))
            self.info.set('请完全断开后再切换运动方向。')
            return
        try:
            mode=MOTION_DIRECTIONS[self.direction.get()]
            load_dual_live_config(self.config_path,TRAJECTORY_MODES[self.mode.get()],
                                 arm_pairing=self._pairing_mode,motion_direction=mode)
            save_motion_direction(self.config_path,mode)
            self._direction_mode=mode
            self.info.set('已保存 '+motion_direction_label(mode)+'；连接后仍需手动开始跟随。')
        except Exception as exc:
            self.direction.set(motion_direction_label(self._direction_mode))
            self.info.set('运动方向切换失败：'+str(exc))

    def change_pairing(self, event=None):
        if (self.home_busy or self.exiting or
                (self.session is not None and not self.session.closed_event.is_set())):
            self.pairing.set(pairing_label(self._pairing_mode))
            self.info.set('请先断开双臂并等待完成，再切换主从对应模式。')
            return
        try:
            mode = ARM_PAIRINGS[self.pairing.get()]
            cfg = load_dual_live_config(self.config_path, TRAJECTORY_MODES[self.mode.get()], arm_pairing=mode,
                                        motion_direction=self._direction_mode)
            save_arm_pairing(self.config_path, mode)
            self._pairing_mode = mode
            self._update_pairing_labels(cfg)
            self.info.set('已保存 '+pairing_label(mode)+'；连接后仅预览，点击开始才会跟随。')
        except Exception as exc:
            self.pairing.set(pairing_label(self._pairing_mode))
            self.info.set('切换主从对应失败：'+str(exc))

    def connect(self):
        if self.home_busy or self.exiting:
            return
        try:
            if self.session is not None and not self.session.closed_event.is_set():
                raise RuntimeError('请等待上一会话完全断开')
            cfg = load_dual_live_config(self.config_path,TRAJECTORY_MODES[self.mode.get()],
                                        arm_pairing=self._pairing_mode,motion_direction=self._direction_mode)
            self._update_pairing_labels(cfg)
            margin = cfg.configs['left'].trajectory_sync_margin_s
            self.policy_text.set((f'Ruckig 同步余量 {margin*1000:g} ms · 轨迹复用／边界预检；' if TRAJECTORY_MODES[self.mode.get()] == 'ruckig' else '')+
                                 '通信超时等待恢复后自动继续；暂停可取消。保护或规划故障停止双臂。')
            self.session = self.session_factory(cfg)
            self.session.connect()
            self.info.set('正在只读连接双臂；准备好后点开始，等待所选两侧的新鲜主臂和真实反馈。')
        except Exception as exc:
            self.info.set(str(exc))
            if self.session is not None:
                self.session.close()

    def follow(self, sides=SIDES):
        if self.home_busy or self.exiting:
            return
        try:
            if self.session is None:
                raise RuntimeError('请先连接双臂')
            self.session.request_follow(sides)
            self.info.set('等待所选侧的新鲜主臂与真实反馈，收到后启动平滑跟随；可点暂停取消。')
        except Exception as exc:
            self.info.set(str(exc))

    def pause(self,sides=SIDES):
        if self.home_busy:
            return
        if self.session is not None:
            self.session.pause(sides)
            self.info.set('已取消所选侧的启动等待，正在停止发送并等待在途命令结束。')

    def disconnect(self):
        if self.home_busy:
            return
        if self.session is not None:
            self.session.close()
            self.info.set('正在断开双臂，等待在途命令和输入线程退出。')

    def factory_home(self):
        if self.home_busy or self.exiting:
            return
        try:
            cfg = (self.session.config if self.session is not None else
                   load_dual_live_config(self.config_path,TRAJECTORY_MODES[self.mode.get()])).configs['left']
            if not cfg.feedback_ssh_host:
                raise ValueError('请配置归位脚本所在的 SSH 主机 feedback_ssh_host')
        except Exception as exc:
            self.info.set('无法准备归零：'+str(exc))
            return
        if not messagebox.askokcancel('确认双臂厂家归位',
                '将先停止并完全断开本窗口的双臂遥操，取消自动恢复跟随，然后：\n'
                '1. 两侧夹爪全开\n2. 升降至 0.304 m\n3. 双臂归零\n\n'
                '请确认路径清空，其他控制程序已停止。\n完成后保持停止，不自动继续跟随。',parent=self.root):
            return
        self.home_busy = True
        self.home_stop_requested = False
        self.home_job = None
        self.home_config = cfg
        self.was_waiting = False
        self.home_window = tk.Toplevel(self.root)
        self.home_window.title('双臂厂家归位执行日志')
        self.home_text = tk.Text(self.home_window, width=95, height=22)
        self.home_text.pack(fill='both',expand=True)
        self.home_window.protocol('WM_DELETE_WINDOW',self.home_window.withdraw)
        self.info.set('正在停止双臂遥操；等待所有在途命令与共享连接完全关闭后归零。')
        if self.session is not None:
            self.session.close()
        self.root.after(50,self._home_after_disconnect)

    def _home_after_disconnect(self):
        if not self.home_busy or self.exiting or self.home_job is not None:
            return
        if self.session is not None and not self.session.closed_event.is_set():
            if self.session.close_error:
                self.home_busy = False
                self.info.set('双臂遥操关闭失败，未执行归零：'+self.session.close_error)
                return
            self.root.after(50,self._home_after_disconnect)
            return
        try:
            self.home_job = HomeJob(self.home_config.feedback_ssh_host,self.home_config.robot_address)
            self.info.set('正在执行双臂厂家归位；进度见日志窗口，可点“中断归零”。')
            self.root.after(100,self._poll_home)
        except Exception as exc:
            self.home_busy = False
            self.info.set('归零启动失败：'+str(exc))

    def _poll_home(self):
        if not self.home_busy or self.home_job is None:
            return
        try:
            while True:
                kind,value = self.home_job.events.get_nowait()
                if kind == 'done':
                    self.home_busy = False
                    self.info.set('双臂归零完成；保持停止，重新连接后可手动开始跟随。' if value == 0 and not self.home_stop_requested else
                                  f'归零进程已退出，代码 {value}；保持停止，请检查日志及机器人状态。')
                    return
                self.home_text.insert('end',value+'\n')
                self.home_text.see('end')
        except queue.Empty:
            pass
        self.root.after(100,self._poll_home)

    def stop_home(self):
        if not self.home_busy:
            return
        if self.home_job is None:
            self.home_busy = False
            self.info.set('已取消归零启动；双臂遥操保持断开。')
        else:
            try:
                self.home_job.stop()
                self.home_stop_requested = True
                self.info.set('已请求中断归零，等待远端退出；这不是硬件急停。')
            except Exception as exc:
                self.info.set('中断归零请求失败：'+str(exc))

    def refresh(self):
        if self.exiting:
            return
        session = self.session
        closed = session is None or session.closed_event.is_set()
        connected = not closed and not session.closing and not self.home_busy
        self.connect_btn.configure(state='normal' if closed and not self.home_busy else 'disabled')
        self.mode_control.configure(state='readonly' if closed and not self.home_busy else 'disabled')
        self.pairing_control.configure(state='readonly' if closed and not self.home_busy else 'disabled')
        self.direction_control.configure(state='readonly' if closed and not self.home_busy else 'disabled')
        self.home_btn.configure(state='disabled' if self.home_busy else 'normal')
        self.home_stop_btn.configure(state='normal' if self.home_busy else 'disabled')
        self.disconnect_btn.configure(state='normal' if connected else 'disabled')
        self.pause_btn.configure(state='normal' if connected else 'disabled')
        can_start_all = connected
        if session is not None:
            status = session.status()
            for side, snap in status['arms'].items():
                f = self.fields[side]
                f['state'].set(snap['state']+(' · 等待所选侧输入' if snap['pending_follow'] else
                                           ' · 平滑接合中' if snap['acquiring'] else ''))
                for key, source in (('leader','leader_joints'),('feedback','feedback_joints'),('command','last_command')):
                    f[key].set(degrees(snap[source]))
                age = lambda seconds: '未收到' if seconds is None else f'{seconds*1000:.0f} ms'
                rpc = '—' if snap['last_command_rpc_s'] is None else f'{snap["last_command_rpc_s"]*1000:.1f} ms'
                if snap['last_command_rpc_error']:
                    rpc += '（失败／未获确认）'
                f['metrics'].set(f'主臂 {snap["leader_hz"]:.1f} Hz · 反馈 {snap["feedback_hz"]:.1f} Hz · 下发 {snap["command_hz"]:.1f} Hz\n'
                    f'主臂年龄 {age(snap["leader_age_s"])} · 反馈源年龄 {age(snap["feedback_age_s"])}\n'
                    f'关节 RPC {rpc}\n{snap["leader_input_status"]}')
                opening = '未收到' if snap['gripper_opening_m'] is None else f'{snap["gripper_opening_m"]*1000:.1f} mm'
                actual = '—' if snap['gripper_feedback'] is None else f'{snap["gripper_feedback"]*100:.0f}%'
                f['gripper'].set(f'主臂 {opening} · 实机开度 {actual}'+
                                 ('\n'+snap['gripper_feedback_error'] if snap['gripper_feedback_error'] else ''))
                f['reason'].set((snap['reason'] or '固定零位映射；等待操作')[:420])
                can_start = connected and not status['failure_reason'] and not snap['pending_follow'] and snap['state'] in ('只读','暂停','连接中')
                self.side_buttons[side][0].configure(state='normal' if can_start else 'disabled')
                self.side_buttons[side][1].configure(state='normal' if connected else 'disabled')
                can_start_all = can_start_all and can_start
            if status['failure_reason'] and not self.home_busy and not closed:
                self.info.set(status['failure_reason'][:500])
            elif status.get('wait_reason') and not self.home_busy and not closed:
                self.info.set(status['wait_reason'][:360]+'；恢复后自动继续，暂停可取消。')
                self.was_waiting = True
            elif self.was_waiting:
                self.was_waiting = False
                self.info.set('通信已恢复；已启动的侧自动平滑接合，已暂停的侧保持暂停。')
            if session.close_error and not self.home_busy:
                self.info.set('关闭失败：'+session.close_error)
            now = time.monotonic()
            if now >= self.next_status:
                path = self.config_path.parent/'logs'/'dual-live-status.json'
                try:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    tmp = path.with_suffix('.tmp')
                    status['homing'] = dict(busy=self.home_busy, stop_requested=self.home_stop_requested)
                    tmp.write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
                    tmp.replace(path)
                except OSError as exc:
                    self.info.set('状态文件写入失败：'+str(exc))
                self.next_status = now+.25
        else:
            for start,pause in self.side_buttons.values():
                start.configure(state='disabled');pause.configure(state='disabled')
        self.follow_btn.configure(state='normal' if can_start_all else 'disabled')
        self.root.after(100,self.refresh)

    def exit(self):
        if self.exiting:
            return
        self.exiting = True
        if self.home_busy:
            self.stop_home()
        if self.session is not None:
            self.session.close()
        self._wait_close()

    def _wait_close(self):
        if self.home_busy:
            self.root.after(50,self._wait_close)
        elif self.session is None or self.session.closed_event.is_set():
            self.root.destroy()
        elif self.session.close_error:
            self.exiting = False
            self.info.set('关闭失败：'+self.session.close_error)
            self.root.after(100,self.refresh)
        else:
            self.root.after(50,self._wait_close)


def main():
    parser = argparse.ArgumentParser(description='双 Piper → X1 双臂实机控制，打开后仅只读连接')
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'config.dual-live.json')
    parser.add_argument('--mode',choices=('legacy','ruckig'),default='ruckig')
    args = parser.parse_args()
    root = tk.Tk()
    app = DualLiveApp(root,args.config,mode=args.mode)
    root.after(100,app.connect)
    root.mainloop()


if __name__ == '__main__':
    main()
