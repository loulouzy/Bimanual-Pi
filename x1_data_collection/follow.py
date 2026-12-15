"""Collection-side controller; no SDK imports in the Qt/system environment."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from piper_x1_teleop.teleop.arm_pairing import validate_arm_pairing, validate_motion_direction


class FollowController:
    def __init__(self, config, config_path, on_action=None):
        self.config = config
        self.config_path = Path(config_path).resolve()
        self.root = Path(__file__).resolve().parents[1]
        self.process = None
        self.control_lock = None
        self.lock = threading.RLock()
        self.send_lock = threading.Lock()
        self.status = {}
        self.error = ''
        self.message = '未启动示教；连接相机不会启动机器人跟随'
        self.requested = ()
        self.closing = False
        self.last_status_at = None
        self.on_action = on_action
        self.ipc_error = ''
        self.active_arm_pairing = None
        self.active_motion_direction = None

    def options(self):
        path = (self.config_path.parent/self.config.get('teleop_config','../piper_x1_teleop/config.dual-live.json')).resolve()
        dual = json.loads(path.read_text())
        base = json.loads((path.parent/dual['base_config']).read_text())
        if base['feedback_ssh_host'] != self.config['ssh_host']:
            raise ValueError('示教与采集的机器人 SSH 主机不一致，请检查采集设置中的示教配置')
        if dual['arms'] != self.config['arms']:
            raise ValueError('示教与采集的 CAN 接口/序列号不一致')
        if abs(base['leader_gripper_full_open_m']-self.config['gripper_full_open_m'])>1e-9:
            raise ValueError('示教与采集的 Piper 夹爪全开标定不一致，请统一 config.json 的 gripper_full_open_m')
        return path,base

    def _release(self):
        if self.control_lock is not None:
            self.control_lock.close()
            self.control_lock = None

    def start(self, sides, mode='ruckig'):
        pairing = validate_arm_pairing(self.config.get('arm_pairing','same_side'))
        direction = validate_motion_direction(self.config.get('motion_direction','native'))
        sides = tuple(sides)
        if not sides or len(set(sides)) != len(sides) or any(s not in ('left','right') for s in sides):
            raise ValueError('请选择有效的示教手臂')
        if mode not in ('legacy','ruckig'):
            raise ValueError('示教轨迹模式无效')
        with self.lock:
            if self.closing:
                raise RuntimeError('请等待示教完全断开')
            if self.process is not None and self.process.poll() is None:
                if self.active_arm_pairing != pairing:
                    raise RuntimeError('主从对应模式已改变，请完全断开示教后重新启动')
                if self.active_motion_direction != direction:
                    raise RuntimeError('运动方向已改变，请完全断开示教后重新启动')
                if self.error:
                    raise RuntimeError('示教会话异常，请先断开示教：'+self.error)
                self._send({'command':'follow','sides':sides})
                self.requested = tuple(s for s in ('left','right') if s in set(self.requested) | set(sides))
                return
            self._release()
            path,_ = self.options()
            python = Path(os.environ.get('PIPER_TELEOP_PYTHON', str(self.root/'piper_x1_teleop/.venv/bin/python')))
            if not python.exists():
                raise RuntimeError('现有 Piper-X1 遥操运行环境不存在')
            lock_path = Path(os.environ.get('XDG_RUNTIME_DIR','/tmp'))/f'piper-x1-live-{os.getuid()}.lock'
            file = lock_path.open('a')
            try:
                fcntl.flock(file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                file.close()
                raise RuntimeError('独立 Piper-X1 控制面板正在占用控制；请先关闭该面板，再在本窗口启动示教跟随')
            self.control_lock = file
            self.status, self.error, self.closing = {}, '', False
            self.ipc_error = ''
            self.last_status_at = None
            self.requested = sides
            self.active_arm_pairing = pairing
            self.active_motion_direction = direction
            self.message = '正在连接示教，等待所选侧新鲜输入后跟随'
            try:
                log_path = Path(__file__).parent/'logs/follow.log'
                log_path.parent.mkdir(parents=True,exist_ok=True)
                with log_path.open('ab') as log:
                    self.process = subprocess.Popen([str(python),'-m','x1_data_collection.follow_worker',
                        '--config',str(path),'--mode',mode,'--arm-pairing',pairing,
                        '--motion-direction',direction,'--lock-fd',str(file.fileno())],
                        cwd=self.root,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,
                        text=True,bufsize=1,pass_fds=(file.fileno(),))
                process = self.process
                threading.Thread(target=self._read,args=(process,),daemon=True,name='collection-follow-status').start()
                self._send({'command':'follow','sides':sides})
            except Exception:
                # If a child exists it still owns the inherited lock until EOF
                # closes its session. Never kill an unknown in-flight command.
                if self.process is not None and self.process.poll() is None:
                    self.process.stdin.close()
                else:
                    self._release()
                raise

    def _send(self, request):
        with self.send_lock:
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError('示教会话尚未启动或已退出')
            try:
                self.process.stdin.write(json.dumps(request)+'\n')
                self.process.stdin.flush()
            except (BrokenPipeError,OSError) as exc:
                raise RuntimeError('示教进程通信已断开') from exc

    def _read(self, process):
        try:
            for line in process.stdout:
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(message,dict) or 'kind' not in message:
                    continue
                if message['kind'] == 'action':
                    with self.lock:
                        current = process is self.process
                    if current and self.on_action is not None:
                        self.on_action(message['data'])
                    continue
                with self.lock:
                    if process is not self.process:
                        return
                    kind = message['kind']
                    if kind == 'status':
                        self.status = message['data']
                        self.last_status_at = time.monotonic()
                        self.error = message.get('close_error') or self.status.get('failure_reason','') or self.ipc_error
                    elif kind in ('error','fatal'):
                        self.error = message['reason']
                        self.ipc_error = self.error
                    elif kind == 'closed':
                        self.message = '示教已完全断开'
            code = process.wait()
            with self.lock:
                if process is self.process:
                    if not self.closing:
                        self.error = self.error or f'示教进程意外退出（{code}）'
                    self.requested = ()
                    self.closing = False
                    self._release()
        except Exception as exc:
            with self.lock:
                self.error = '示教状态流异常：'+str(exc)
            try:
                self._send({'command':'close'})
            except RuntimeError:
                pass

    def pause(self, sides=None):
        if sides is not None:
            sides = tuple(sides)
            if not sides or len(set(sides)) != len(sides) or any(s not in ('left','right') for s in sides):
                raise ValueError('请选择有效的暂停手臂')
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                request = {'command':'pause'}
                if sides is not None:request['sides'] = sides
                self._send(request)
                self.requested = tuple(s for s in self.requested if sides is not None and s not in sides)
                self.message = '已请求暂停示教，取消等待和自动恢复'

    def close(self, timeout=20):
        with self.lock:
            process = self.process
            if process is None or process.poll() is not None:
                self._release()
                return
            self.closing = True
            self.requested = ()
            self._send({'command':'close'})
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('示教尚未完全断开，已保留控制锁；请等待在途请求结束后重试') from exc
        with self.lock:
            self.closing = False
            self._release()

    def snapshot(self):
        with self.lock:
            running = self.process is not None and self.process.poll() is None
            return dict(running=running,closing=self.closing,status=self.status,error=self.error,
                        arm_pairing=self.active_arm_pairing if running else self.config.get('arm_pairing','same_side'),
                        motion_direction=self.active_motion_direction if running else self.config.get('motion_direction','native'),
                        message=self.message,requested=self.requested,
                        status_age_s=time.monotonic()-self.last_status_at if self.last_status_at is not None else None)
