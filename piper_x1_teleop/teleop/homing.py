"""Run the existing robot-side homing script only on explicit GUI request."""
import os
import queue
import shlex
import subprocess
import threading
import time

DEFAULT_SDK_CONTAINER = 'x1-sdk-server'


class HomeJob:
    def __init__(self, host, address, *, backend="sdk", container=None):
        if not host or host.startswith('-') or any(c.isspace() for c in host):
            raise ValueError('归位需要有效 SSH 主机配置')
        if backend not in ('sdk','native_ros','recover_sdk'):raise ValueError('未知归位方式')
        self.backend=backend
        self.write_lock=threading.Lock()
        self.events=queue.Queue()
        sdk_container = container or os.environ.get('X1_SDK_CONTAINER', DEFAULT_SDK_CONTAINER)
        check = """import rclpy,time
from x2robot_msgs.msg import RobotArmState
rclpy.init();n=rclpy.create_node('piper_home_preflight');seen=[]
s=n.create_subscription(RobotArmState,'/robot_state',lambda m:seen.append(m),10)
end=time.monotonic()+5
while not seen and time.monotonic()<end:rclpy.spin_once(n,timeout_sec=.1)
if not seen:raise SystemExit('无法读取机器人保护状态，未执行归位')
m=seen[-1]
if m.robot_state==7 or m.error_msg.strip():raise SystemExit('机器人处于保护或故障状态，未执行归位：'+m.error_msg)
print('机器人状态检查通过',flush=True)
"""
        preflight = f'docker exec {shlex.quote(sdk_container)} bash -lc '+shlex.quote('source /opt/xr/bot/setup.bash; python3 -c '+shlex.quote(check))
        if backend=='recover_sdk':
            command='exec $HOME/robot-homing/recover_sdk.sh --restart-sdk --stdin-heartbeat'
        elif backend=='native_ros':
            command='cd $HOME/robot-homing && exec /usr/bin/python3 native_home_bridge.py --execute'
        else:
            command=preflight+' && cd $HOME/robot-homing && exec ./arms_factory_home.sh --feedback ros --server '+shlex.quote(address)
        self.process=subprocess.Popen(['ssh','-T' if backend in ('native_ros','recover_sdk') else '-tt','-o','BatchMode=yes','-o','ConnectTimeout=5',host,command],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        if backend in ('native_ros','recover_sdk'):threading.Thread(target=self._heartbeat,daemon=True).start()
        threading.Thread(target=self._read,daemon=True).start()

    def _heartbeat(self):
        while self.process.poll() is None:
            try:
                with self.write_lock:
                    self.process.stdin.write('alive\n');self.process.stdin.flush()
            except (BrokenPipeError,OSError,ValueError):return
            time.sleep(.5)

    def _read(self):
        for line in self.process.stdout:
            self.events.put(('line',line.rstrip()))
        self.events.put(('done',self.process.wait()))

    def stop(self):
        # Send terminal Ctrl+C to the remote foreground script; do not assume
        # killing the local SSH client confirms that remote motion stopped.
        if self.process.poll() is None:
            with self.write_lock:
                self.process.stdin.write('cancel\n' if self.backend in ('native_ros','recover_sdk') else '\x03')
                self.process.stdin.flush()
