"""Explicit collection-window homing; reuse the controller's existing HomeJob."""
from collections import deque
import fcntl
import os
from pathlib import Path
import queue
import re
import threading

from piper_x1_teleop.teleop.homing import HomeJob
from piper_x1_teleop.robot_scripts.sdk_task_state import wait_sdk_idle

HOME_HEIGHT_M = .304


def failure_message(action, code, lines):
    message = f'{action}进程退出码 {code}；保持停止'
    clean = [re.sub(r'\x1b\[[0-9;]*m', '', line).strip() for line in lines]
    causes = [line.split('RuntimeError:', 1)[1].strip()
              for line in clean if line.startswith('RuntimeError:')]
    if not causes:
        return message + f'，请检查{action}日志'
    cause = causes[-1]
    message += '：' + cause
    if '夹爪' in cause:
        message += '。请检查夹爪标零和机械传动；反馈数值不能代替实际开口检查'
    return message


def wait_previous_sdk(host, should_continue):
    from piper_x1_teleop.teleop.ros_feedback import ROSFeedback
    feedback = ROSFeedback(host)
    try:
        wait_sdk_idle(feedback.read_sdk_task, should_continue=should_continue)
    finally:
        feedback.close()


class CollectionHome:
    def __init__(self, backend="sdk"):
        if backend not in ("sdk","native_ros","recover_sdk"):raise ValueError("未知归位方式")
        self.backend=backend
        self.cancelled = threading.Event()
        self.lock = threading.Lock()
        self.busy = True
        self.job = None
        self.lines = deque(maxlen=120)
        self.message = '正在断开示教，等待在途命令结束…'

    def stop(self):
        self.cancelled.set()
        with self.lock:
            if self.job is not None:self.job.stop()

    def run(self, follow):
        recovery = self.backend == 'recover_sdk'
        action = 'SDK恢复' if recovery else '归零'
        try:
            # Close only this window's worker; never stop an external panel.
            follow.pause()
            follow.close()
            if self.cancelled.is_set():return f'已取消{action}；保持停止'
            _, base = follow.options()
            path = Path(os.environ.get('XDG_RUNTIME_DIR','/tmp'))/f'piper-x1-live-{os.getuid()}.lock'
            with path.open('a') as control_lock:
                try:fcntl.flock(control_lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError(f'独立控制台仍占用控制，请先关闭该窗口；未执行{action}')
                if not recovery:
                    self.message = '等待厂家确认上一SDK会话已退出；尚未请求归零…'
                    wait_previous_sdk(base['feedback_ssh_host'], lambda: not self.cancelled.is_set())
                with self.lock:
                    if self.cancelled.is_set():return f'已取消{action}；保持停止'
                    self.job = HomeJob(base['feedback_ssh_host'],base['robot_address'],**({'backend':self.backend} if self.backend!='sdk' else {}))
                self.message = f'{action}执行中；完成后保持停止'
                while True:
                    try:kind,value = self.job.events.get(timeout=.1)
                    except queue.Empty:continue
                    if kind == 'line':
                        with self.lock:self.lines.append(str(value))
                    elif kind == 'done':
                        if self.cancelled.is_set():return f'{action}已中断；保持停止'
                        if value != 0:
                            with self.lock:message = failure_message(action, value, self.lines)
                            raise RuntimeError(message)
                        return ('SDK恢复完成；保持停止，归零或示教需手动开始' if recovery else '双臂归零完成；保持停止，需手动开始示教')
        finally:
            self.busy = False

    def snapshot(self):
        with self.lock:return dict(busy=self.busy,message=self.message,lines=list(self.lines))
