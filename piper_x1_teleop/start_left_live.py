"""Explicit left-only live session. Wait for fresh input, then capture reference."""
import argparse
import json
import os
from pathlib import Path
import time
import tkinter as tk

from teleop.config import load_config
from teleop.gui import App


def main():
    parser = argparse.ArgumentParser(description='Piper 左主臂 → X1 左臂真机跟随')
    parser.add_argument('--preview', action='store_true', help='只连接预览，不自动开始跟随')
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    config = load_config(base / 'config.left-live.json')
    if config.side != 'left' or config.leader_can_serial != '0000000000000001':
        raise ValueError('左臂启动器需要固定的左主臂配置')
    root = tk.Tk()
    app = App(root, config, fixed_side='left')
    app.output.set('Bimanual-π实机')
    root.title('Piper 左主臂 → X1 左臂 · 真机测试')
    app.connect()
    started = args.preview
    status_path = base / 'logs' / 'left-live-status.json'

    def monitor():
        nonlocal started
        if app.exiting:
            return
        runtime = app.runtime
        if runtime is not None:
            snap, now = runtime.snapshot(), time.monotonic()
            leader, feedback = snap['leader'], snap['feedback']
            fresh = (leader is not None and 0 <= now-leader.received_at < config.input_timeout_s and
                     feedback is not None and 0 <= now-feedback.received_at < config.feedback_timeout_s and
                     feedback.source_advanced_at is not None and
                     0 <= now-feedback.source_advanced_at < config.feedback_timeout_s)
            if not started and not app.auto_start_cancelled:
                if snap['state'] in ('只读', '暂停') and fresh:
                    started = True  # An attempted activation is never retried automatically.
                    try:
                        runtime.align_and_follow()
                    except Exception as exc:
                        app.info.set('左臂启动失败：'+str(exc))
                        runtime.pause('左臂启动失败：'+str(exc))
                elif snap['state'] in ('只读', '暂停'):
                    app.info.set('等待左主臂新鲜数据；收到后按固定零位映射平滑接合')
            info = {k: snap[k] for k in ('state', 'reason', 'leader_hz', 'feedback_hz', 'command_hz', 'log_path',
                                        'requested_command_hz','rpc_p80_s','reference_correction_active')}
            info.update(last_command_rpc_s=snap['last_command_rpc_s'],
                        last_command_rpc_error=snap['last_command_rpc_error'])
            info.update(pid=os.getpid(), wall_time_ns=time.time_ns(), side='left',
                        interface=config.leader_can_interface,
                        leader_age_s=now-leader.received_at if leader else None,
                        leader_sequence=leader.sequence if leader else None,
                        feedback_joints=feedback.joints.tolist() if feedback else None,
                        last_command=snap['last_command'].tolist() if snap['last_command'] is not None else None,
                        gripper_feedback=snap['gripper_feedback'],
                        gripper_opening_m=snap['gripper'][0] if snap['gripper'] else None)
            status_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = status_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(info, ensure_ascii=False, indent=2))
            temporary.replace(status_path)
        root.after(100, monitor)

    root.after(100, monitor)
    root.mainloop()


if __name__ == '__main__':
    main()
