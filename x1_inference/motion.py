"""SDK isolation and shared ownership lock. Importing this module never opens hardware."""
import fcntl
import json
import os
from pathlib import Path
import select
import subprocess
import threading
import time

from .core import ROOT


class MotionProcess:
    worker_module = 'x1_inference.motion_worker'
    def __init__(self):
        self.process = None
        self.lock_file = None
        self.io_lock = threading.Lock()
        self.lease_stop = threading.Event()
        self.lease_thread = None
        self.lease_error = ''
        self.on_event = None
        self.context = {}
        self.stdout_buffer = b''

    def start(self, config, sides, settings, cancelled):
        if cancelled.is_set():
            raise RuntimeError('已取消实机连接')
        path = Path(os.environ.get('XDG_RUNTIME_DIR', '/tmp')) / f'piper-x1-live-{os.getuid()}.lock'
        self.lock_file = path.open('a')
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock_file.close()
            self.lock_file = None
            raise RuntimeError('数采示教/控制面板正在占用控制，请先断开该会话')
        try:
            self.stdout_buffer = b''
            self.lease_error = ''
            python = ROOT / 'piper_x1_teleop/.venv/bin/python'
            log_path = ROOT / 'x1_inference/logs/motion.log'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open('ab') as log:
                self.process = subprocess.Popen([str(python), '-m', self.worker_module,
                    '--lock-fd', str(self.lock_file.fileno())], cwd=ROOT,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                    text=True, bufsize=1, pass_fds=(self.lock_file.fileno(),))
            self._write(dict(command='connect', config=config, sides=sides, settings=settings))
            self._read(30, cancelled)
            self.lease_stop.clear()
            self.lease_error = ''
            self.lease_thread = threading.Thread(target=self._lease, daemon=True, name='x1-inference-lease')
            self.lease_thread.start()
        except Exception:
            self.close()
            raise

    def _write(self, request):
        with self.io_lock:
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError('实机执行进程已退出')
            self.process.stdin.write(json.dumps(request, allow_nan=False) + '\n')
            self.process.stdin.flush()

    def _read(self, timeout, cancelled):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cancelled.is_set():
                raise RuntimeError('已暂停实机执行')
            if self.lease_error:
                raise RuntimeError(self.lease_error)
            if b'\n' not in self.stdout_buffer:
                if not select.select([self.process.stdout], [], [], .05)[0]:
                    continue
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError('实机进程退出，请查看 motion.log')
                self.stdout_buffer += chunk
            if b'\n' in self.stdout_buffer:
                line, self.stdout_buffer = self.stdout_buffer.split(b'\n', 1)
                response = json.loads(line)
                if response.get('event'):
                    if self.on_event:
                        self.on_event(response)
                    continue
                if response.get('error'):
                    raise RuntimeError(response['error'])
                return response
        raise TimeoutError('实机命令回执超时，已停止发送')

    def _lease(self):
        while not self.lease_stop.is_set():
            try:
                self._write(dict(command='lease', sent_mono=time.monotonic()))
            except Exception as exc:
                if not self.lease_stop.is_set():
                    self.lease_error = '执行进程保活失败：' + str(exc)
                    with self.io_lock:
                        if self.process and not self.process.stdin.closed:
                            self.process.stdin.close()
                return
            self.lease_stop.wait(.1)

    def wait_for_prediction(self, cancelled, *, recovery=False, teleop_right=False):
        self._write(dict(command='wait_prediction', sent_mono=time.monotonic(),
                         recovery=recovery, teleop_right=bool(teleop_right)))
        return self._read(2, cancelled)

    def send(self, target, observation_stamp, cancelled, *, tracking=None, teleop_right=False):
        self._write(dict(command='action', target=target, observation_stamp=observation_stamp,
                         context=dict(self.context), tracking=tracking or {},
                         teleop_right=bool(teleop_right),
                         sent_mono=time.monotonic()))
        return self._read(2, cancelled)

    def close(self):
        self.lease_stop.set()
        if self.lease_thread and self.lease_thread is not threading.current_thread():
            self.lease_thread.join(timeout=2)
        with self.io_lock:
            process = self.process
            if process and process.poll() is None and not process.stdin.closed:
                process.stdin.close()  # EOF tells the child to cancel even during activation/RPC.
        if process:
            try:
                process.wait(timeout=25)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError('实机连接仍在清理，保留控制锁；请稍后重试关闭') from exc
            # An RPC may acknowledge after cancellation. Preserve that telemetry
            # while still refusing all subsequent actions.
            if self.on_event and process.stdout:
                remaining = self.stdout_buffer
                self.stdout_buffer = b''
                while True:
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    remaining += chunk
                for line in remaining.splitlines():
                    response = json.loads(line)
                    if response.get('event'):
                        self.on_event(response)
                    else:
                        self.on_event(dict(event='worker_late_response', response=response,
                                           context=dict(self.context)))
        if self.lock_file:
            self.lock_file.close()
            self.lock_file = None
        self.process = None
