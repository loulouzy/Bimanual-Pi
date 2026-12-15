"""Owned model-service lifecycle and read-only runtime diagnostics."""
import errno
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from urllib.parse import urlparse
from uuid import uuid4

from .checkpoint import checkpoint_available
from .core import ROOT


def local_endpoint(endpoint):
    url = urlparse(endpoint)
    return url.scheme == 'ws' and url.hostname in ('127.0.0.1', 'localhost') and bool(url.port)


def listening(endpoint):
    """True when something already listens on the local endpoint.

    Binding instead of connecting: a bare TCP connect makes the websocket server
    log a failed-handshake traceback on every probe.
    """
    url = urlparse(endpoint)
    host = '127.0.0.1' if url.hostname in (None, 'localhost') else url.hostname
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, url.port))
        return False
    except OSError as exc:
        return exc.errno == errno.EADDRINUSE
    finally:
        probe.close()


def managed_service_units(endpoint):
    """Return the known user services for the local B policy endpoint."""
    try:
        if local_endpoint(endpoint) and urlparse(endpoint).port == 8001:
            return ('x1-inference-stage-b-25000.service', 'x1-inference-stage-b-10000.service')
    except ValueError:
        pass
    return ()


def stop_managed_service(endpoint):
    for unit in managed_service_units(endpoint):
        status = subprocess.run(['systemctl', '--user', 'is-active', '--quiet', unit], timeout=5)
        if status.returncode == 0:
            subprocess.run(['systemctl', '--user', 'stop', unit], check=True, timeout=30)
            return
    raise RuntimeError('8001 端口上没有可由控制台停止的 B 版推理服务')


NETWORK_FILESYSTEMS = ('fuse.sshfs', 'sshfs', 'nfs', 'nfs4', 'cifs', 'smb3', 'smbfs', '9p', 'fuse.rclone')


def network_filesystem(path, mounts='/proc/mounts'):
    """Filesystem type of ``path`` when it is network-backed, else None."""
    try:
        target = str(Path(path).expanduser().resolve())
        best = ('', None)
        for line in Path(mounts).read_text().splitlines():
            fields = line.split()
            if len(fields) < 3:
                continue
            point = fields[1].replace('\\040', ' ')
            if (target == point or target.startswith(point.rstrip('/') + '/')) and len(point) >= len(best[0]):
                best = (point, fields[2])
        return best[1] if best[1] in NETWORK_FILESYSTEMS else None
    except OSError:
        return None


def runtime_environment(settings):
    code = Path(settings['openpi_root']).expanduser()
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(code / 'src'),
        str(code / 'packages/openpi-client/src'), env.get('PYTHONPATH', '')])
    env['JAX_PLATFORMS'] = 'cpu'
    env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    return env


def probe_runtime(settings):
    python = Path(settings['policy_python']).expanduser()
    if not python.is_file():
        return dict(ready=False, reason='OpenPI Python 不存在', python=str(python), missing=['python'])
    script = '''import importlib.util,json,sys
names=['torch','jax','flax','transformers','lerobot','websockets','safetensors','openpi','sentencepiece']
missing=[name for name in names if importlib.util.find_spec(name) is None]
result=dict(python=sys.executable,missing=missing,ready=not missing)
if not missing:
 try:
  from openpi.training import config
  from openpi.policies.policy_config import create_trained_policy
  from openpi.serving.websocket_policy_server import WebsocketPolicyServer
  from transformers.models.siglip import check
  if not check.check_whether_transformers_replace_is_installed_correctly():
   raise RuntimeError('缺少 OpenPI Transformers 补丁')
  import torch
  result['cuda_available']=torch.cuda.is_available()
  result['torch']=torch.__version__
 except Exception as exc:
  result.update(ready=False,import_error=str(exc))
print(json.dumps(result))
'''
    try:
        output = subprocess.run([str(python), '-c', script], cwd=ROOT,
            env=runtime_environment(settings), text=True, capture_output=True, timeout=60)
        if output.returncode:
            raise RuntimeError(output.stderr.strip()[-1600:] or f'Python 退出码 {output.returncode}')
        result = json.loads(output.stdout.strip().splitlines()[-1])
        if result.get('ready') and settings['device'].startswith('cuda') and not result.get('cuda_available'):
            result.update(ready=False, reason='所选环境无法使用 CUDA')
        elif result.get('missing'):
            result['reason'] = '缺少模型依赖：' + ', '.join(result['missing'])
        elif not result.get('ready'):
            result['reason'] = result.get('import_error', 'OpenPI 导入失败')
        else:
            result['reason'] = 'OpenPI 可导入；实际模型加载仍以服务结果为准'
        return result
    except Exception as exc:
        return dict(ready=False, python=str(python), reason=str(exc))


class ModelService:
    def __init__(self, log_root=None):
        self.log_root = Path(log_root or ROOT / 'x1_inference/logs')
        self.process = None
        self.checkpoint = None
        self.instance = None
        self.log_path = None
        self.stage = 'stopped'
        self.detail = '本窗口尚未启动模型服务'
        self.lock = threading.RLock()
        self.runtime = None
        self.timings = {}

    def start(self, settings, checkpoint, cancelled=None):
        with self.lock:
            if self.process and self.process.poll() is None:
                raise ValueError('本窗口的模型服务已在运行，请先停止后再换权重')
            if not local_endpoint(settings['endpoint']):
                raise ValueError('本地加载需要 ws://127.0.0.1:端口；远程服务请直接连接')
            if settings.get('service_mode', 'local') != 'local':
                raise ValueError('当前使用外部模型，请切换为本机加载后再启动本地服务')
            if not checkpoint:
                raise ValueError('请先选择 X1 检查点')
            root = Path(checkpoint).expanduser().resolve()
            if not checkpoint_available(root):
                raise ValueError('请选择完整的 X1 检查点目录')
            python = Path(settings['policy_python']).expanduser()
            code = Path(settings['openpi_root']).expanduser()
            if not python.is_file():
                self.stage, self.detail = 'error', 'OpenPI Python 不存在：' + str(python)
                raise RuntimeError(self.detail + '；请在推理设置中选择完整 OpenPI 环境')
            if not (code / 'src/openpi').is_dir():
                self.stage, self.detail = 'error', 'OpenPI 源码目录不完整：' + str(code)
                raise RuntimeError(self.detail + '；请在推理设置中选择包含 src/openpi 的目录')
            if cancelled is not None and cancelled.is_set():
                self.stage, self.detail = 'stopped', '已取消模型启动'
                raise RuntimeError(self.detail)
            if listening(settings['endpoint']):
                self.stage, self.detail = 'error', '端口已被服务占用，请连接现有服务或更换端口'
                raise RuntimeError(self.detail)
            # Dependency, CUDA and Transformers-patch checks run inside the service
            # process (serve.py) right before loading: one import pass instead of two.
            self.runtime = None
            network = network_filesystem(code)
            self.instance = uuid4().hex
            self.checkpoint = str(root)
            self.log_root.mkdir(parents=True, exist_ok=True)
            self.log_path = self.log_root / f'policy-{time.strftime("%Y%m%d-%H%M%S")}-{self.instance[:6]}.log'
            with self.log_path.open('ab') as log:
                self.process = subprocess.Popen([str(Path(settings['policy_python']).expanduser()), '-u', '-m', 'x1_inference.serve',
                    '--checkpoint', str(root), '--device', settings['device'],
                    '--num-steps', str(int(settings.get('denoise_steps', 10))),
                    '--port', str(urlparse(settings['endpoint']).port), '--instance-id', self.instance],
                    cwd=ROOT, env=runtime_environment(settings), stdout=log, stderr=log)
            self.stage, self.detail = 'starting', '模型服务进程已启动'
            if network:
                self.detail += f'；警告：OpenPI 源码位于网络文件系统（{network}），导入会很慢，建议改用本地副本'

    def snapshot(self):
        # GUI monitor must not wait behind the environment subprocess probe.
        if not self.lock.acquire(blocking=False):
            return dict(stage='checking', detail='正在检查模型环境', alive=False,
                        checkpoint=self.checkpoint, log_path=None, instance=self.instance)
        try:
            alive = self.process is not None and self.process.poll() is None
            tail = ''
            if self.log_path and self.log_path.exists():
                with self.log_path.open('rb') as stream:
                    stream.seek(max(0, self.log_path.stat().st_size - 12000))
                    tail = stream.read().decode('utf-8', errors='replace')
                for line in tail.splitlines():
                    if line.startswith('X1_SERVER_STAGE '):
                        try:
                            event = json.loads(line.split(' ', 1)[1])
                            if alive or event['stage'] == 'error':
                                self.stage, self.detail = event['stage'], event['detail']
                                self.timings = event.get('timings', self.timings)
                        except (ValueError, KeyError):
                            pass
            if self.process and not alive:
                if self.process.returncode:
                    if self.stage != 'error':
                        self.stage = 'error'
                        self.detail = f'模型服务已退出（{self.process.returncode}）'
                else:
                    self.stage = 'stopped'
                    self.detail = f'模型服务已退出（{self.process.returncode}）'
            return dict(stage=self.stage, detail=self.detail, alive=alive,
                checkpoint=self.checkpoint, instance=self.instance, log_path=str(self.log_path) if self.log_path else None,
                tail=tail, pid=self.process.pid if self.process else None, runtime=self.runtime,
                timings=dict(self.timings))
        finally:
            self.lock.release()

    def stop(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            self.stage, self.detail = 'stopped', '本窗口的模型服务已停止'
            self.process = None
            self.timings = {}
