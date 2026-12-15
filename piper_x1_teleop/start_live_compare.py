"""Open a single live comparison panel; motion starts only from its buttons."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import tkinter as tk
from teleop.config import load_config
from teleop.gui import App


def comparison_config(side, mode, base=None):
    base = base or Path(__file__).resolve().parent
    wired = base / f'config.{side}-live-wired.json'
    cfg = load_config(wired if wired.exists() else base / f'config.{side}-live.json')
    serials = {'left': '0000000000000001', 'right': '0000000000000002'}
    if cfg.side != side or cfg.leader_can_serial not in ('', serials[side]):
        raise ValueError('对比启动器需要对应侧且序列号匹配的主臂配置')
    return replace(cfg, trajectory_mode=mode, mapping_mode='absolute',
                   gripper_direct_targets=mode == 'ruckig', leader_can_serial=serials[side],
                   log_directory=f'logs/live-compare-{side}-{mode}')


def main():
    parser = argparse.ArgumentParser(description='Piper → X1 真机原模式 / Ruckig 对比（打开后只读）')
    parser.add_argument('--side', choices=('left', 'right'), default='left')
    parser.add_argument('--mode', choices=('legacy', 'ruckig'), default='legacy')
    args = parser.parse_args()
    cfg = comparison_config(args.side, args.mode)
    root = tk.Tk()
    app = App(root, cfg, fixed_side=args.side, live_compare=True)
    app.output.set('Bimanual-π实机')
    root.title(f'Piper → X1 {args.side} · 原模式 / Ruckig 真机对比')
    app.connect()
    status_path = Path(__file__).resolve().parent/'logs'/f'live-compare-{args.side}-status.json'

    def monitor():
        if app.exiting:
            return
        if app.runtime is not None:
            snap = app.runtime.snapshot()
            info = {key:snap[key] for key in ('state','reason','trajectory_mode','log_path',
                    'mapping_mode','acquiring','follow_waiting','leader_input_status','leader_rx',
                    'leader_hz','feedback_hz','command_hz','requested_command_hz',
                    'last_command_rpc_s','last_command_rpc_error')}
            now = time.monotonic()
            info.update(pid=os.getpid(), wall_time_ns=time.time_ns(),
                        robot_address=app.runtime.config.robot_address,
                        feedback_ssh_host=app.runtime.config.feedback_ssh_host,
                        leader_age_s=now-snap['leader'].received_at if snap['leader'] else None,
                        feedback_age_s=now-snap['feedback'].received_at if snap['feedback'] else None)
            status_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = status_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
            temporary.replace(status_path)
        root.after(250, monitor)

    root.after(250, monitor)
    root.mainloop()


if __name__ == '__main__':
    main()
