"""Explicitly start the right-arm session with an atomic fresh reference."""
import json
import time
import tkinter as tk
from collections import deque
from pathlib import Path
import numpy as np
from teleop.config import load_config
from teleop.gui import App

root=tk.Tk()
app=App(root,load_config(Path(__file__).with_name('config.right-live.json')))
app.output.set('Bimanual-π实机')
app.connect()
history=deque()
started=False
last_sequence=None

def monitor():
    global started,last_sequence
    if app.exiting:return
    r=app.runtime;s=r.snapshot();now=time.monotonic()
    leader=s['leader'];feedback=s['feedback']
    fresh=(leader is not None and now-leader.received_at<app.config.input_timeout_s and feedback is not None
           and feedback.source_advanced_at is not None and now-feedback.source_advanced_at<.2)
    if not started and not app.auto_start_cancelled:
        if not fresh:
            app.info.set('等待新鲜主臂数据；收到后按固定零位映射平滑接合')
        elif s['state'] in ('只读','暂停'):
            try:
                r.align_and_follow()
                started=True
            except Exception as e:
                app.info.set('启动未完成：'+str(e))
                r.pause('启动未完成：'+str(e))
    info={k:s[k] for k in ('state','reason','leader_hz','feedback_hz','command_hz','log_path')}
    Path(__file__).with_name('logs').joinpath('right-live-status.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    root.after(50,monitor)

root.after(50,monitor)
root.mainloop()
