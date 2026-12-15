"""Launch the bounded recovery worker under local and robot control locks."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
from datetime import datetime
from native_home_bridge import BOOTSTRAP

# The container entrypoint finishes sourcing ROS shortly after docker restart
# returns. Wait for that read-only readiness condition before launching a probe.
BOOTSTRAP = r'''import time
deadline=time.monotonic()+10
while True:
 raw=dict(x.split(b'=',1) for x in open('/proc/1/environ','rb').read().split(b'\0') if b'=' in x)
 if raw.get(b'PYTHONPATH') and raw.get(b'LD_LIBRARY_PATH'):break
 if time.monotonic()>=deadline:raise RuntimeError('ROS environment readiness timed out')
 time.sleep(.2)
''' + BOOTSTRAP


HOST_RUNNER = r'''
import fcntl,json,os,signal,subprocess,sys,threading,time
bootstrap,worker,container,action=sys.argv[1:]
stop=threading.Event();last=[time.monotonic()];current=[None]
def lease():
 try:
  for line in sys.stdin:
   if line.strip()=='alive':last[0]=time.monotonic()
 finally:stop.set()
threading.Thread(target=lease,daemon=True).start()
for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.set())
def alive():return not stop.is_set() and time.monotonic()-last[0]<5
def run(command,leased=True):
 if not alive():raise RuntimeError('连接已中断，未发送后续请求')
 p=subprocess.Popen(command,stdin=subprocess.PIPE if leased else subprocess.DEVNULL)
 current[0]=p;started=time.monotonic()
 try:
  while p.poll() is None:
   if not alive() or time.monotonic()-started>45:
    if p.stdin:p.stdin.close()
    try:p.wait(timeout=3)
    except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=3)
    raise RuntimeError('连接中断或超时，执行结果可能未知；停止后续操作，不自动重发')
   if leased:
    try:p.stdin.write(b'alive\n');p.stdin.flush()
    except BrokenPipeError:pass
   time.sleep(.25)
  return p.returncode
 finally:
  if p.stdin and not p.stdin.closed:p.stdin.close()
  current[0]=None
lock=None
if action!='check':
 lock=open('/tmp/quanta_pico_teleop.lock','a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:
  print('机器人PICO／归位控制锁被占用，未操作任务',flush=True);sys.exit(73)
base=['docker','exec','-i',container,'python3','-u','-c',bootstrap,worker,'--lease']
try:
 flags=[] if action=='check' else ['--recover']
 if action=='recover_exception':flags+=['--recover-exception']
 if action=='restart_sdk':flags+=['--prepare-restart']
 code=run(base+flags)
 if code==42 and action=='restart_sdk':
  if not container or container.startswith('-') or any(c.isspace() for c in container):raise RuntimeError('无效的SDK容器名称，拒绝重启')
  print(json.dumps(dict(event='restart_sdk_once',container=container)),flush=True)
  code=run(['docker','restart','--timeout','5',container],leased=False)
  if code==0:
   print(json.dumps(dict(event='restart_complete',container=container)),flush=True)
   code=run(base+['--verify'])
 sys.exit(code)
except Exception as exc:
 print(json.dumps(dict(event='failed',message=str(exc)),ensure_ascii=False),flush=True);sys.exit(1)
'''


def display(line):
    """Keep console concise; the log retains the entire vendor snapshot."""
    try:
        row = json.loads(line)
    except ValueError:
        print(line, end='', flush=True)
        return
    snapshot = row.get('snapshot')
    if snapshot:
        faults = [k for k, v in snapshot['monitor'].items() if isinstance(v, dict) and v.get('has_error')]
        print(f"{row['event']}: task={snapshot['task']}; SDK={snapshot['sdk']}; "
              f"双臂变化={snapshot['joint_motion_rad']:.6f} rad", flush=True)
        if faults:
            print('厂家监控仍报告异常（未清除）：' + ', '.join(faults), flush=True)
    else:
        print(row.get('message') or json.dumps(row, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description='X1 SDK恢复；默认只读，不发送运动、不启动SDK模式')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true', help='只读检查（默认）')
    group.add_argument('--recover', action='store_true', help='仅结束预期的异常SDK任务')
    group.add_argument('--recover-exception', action='store_true', help='结束异常任务后申请一次原厂异常恢复')
    group.add_argument('--restart-sdk', action='store_true', help='释放异常任务；仅当SDK仍ERROR时重启SDK容器一次并验证')
    parser.add_argument('--host', default=os.environ.get('X1_ROBOT_SSH_HOST', 'robot-host'), help='机器人SSH别名或user@host')
    parser.add_argument('--local', action='store_true', help='在机器人主机上执行，不使用SSH')
    parser.add_argument('--container', default=os.environ.get('X1_SDK_CONTAINER', 'x1-sdk-server'))
    parser.add_argument('--stdin-heartbeat', action='store_true', help='GUI模式：stdin心跳超时、EOF或cancel时停止后续操作')
    args = parser.parse_args()
    input_cancelled = threading.Event()
    input_ready = threading.Event()
    last_input = [time.monotonic()]
    if args.stdin_heartbeat:
        def read_input():
            try:
                for line in sys.stdin:
                    if line.strip() == 'alive':
                        last_input[0] = time.monotonic()
                        input_ready.set()
                    elif line.strip() == 'cancel':
                        input_cancelled.set()
                        return
            finally:
                input_cancelled.set()
                input_ready.set()
        threading.Thread(target=read_input, daemon=True).start()
        if not input_ready.wait(5) or input_cancelled.is_set():
            raise RuntimeError('GUI连接已取消或未提供心跳，未启动SDK恢复')
    if args.host.startswith('-') or any(c.isspace() for c in args.host):
        parser.error('无效SSH地址')
    execute = args.recover or args.recover_exception or args.restart_sdk
    lock = None
    if execute:
        lock = (Path(os.environ.get('XDG_RUNTIME_DIR', '/tmp')) / f'piper-x1-live-{os.getuid()}.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('本机控制会话正在占用机器人，请先断开示教；未强制关闭其他程序')
    source = Path(__file__).with_name('sdk_recovery_worker.py').read_text()
    action = ('restart_sdk' if args.restart_sdk else 'recover_exception' if args.recover_exception
              else 'recover' if args.recover else 'check')
    command = ['timeout', '--signal=INT', '--kill-after=4s', '100s',
               'python3', '-u', '-c', HOST_RUNNER, BOOTSTRAP, source, args.container, action]
    if not args.local:
        command = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
                   '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=2',
                   args.host, shlex.join(command)]
    logdir = Path(__file__).resolve().parents[1] / 'logs' / 'sdk-recovery'
    logdir.mkdir(parents=True, exist_ok=True)
    logfile = logdir / (datetime.now().strftime('%Y%m%d-%H%M%S') + f'-{os.getpid()}.jsonl')
    print('诊断日志：' + str(logfile), flush=True)
    with logfile.open('w') as log:
        log.write(json.dumps({'action': action,
                              'host': 'local' if args.local else args.host}, ensure_ascii=False) + '\n')
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
            heartbeat_stop = threading.Event()
            def heartbeat():
                while child.poll() is None and not heartbeat_stop.is_set():
                    if args.stdin_heartbeat and (input_cancelled.is_set() or time.monotonic()-last_input[0] > 5):
                        # EOF reaches HOST_RUNNER, which cancels its worker and
                        # refuses any subsequent stop/restart/verification phase.
                        child.stdin.close()
                        return
                    try:
                        child.stdin.write('alive\n')
                        child.stdin.flush()
                    except (BrokenPipeError, OSError, ValueError):
                        return
                    heartbeat_stop.wait(.5)
            threading.Thread(target=heartbeat, daemon=True).start()
            try:
                for line in child.stdout:
                    display(line)
                    log.write(line)
                    log.flush()
                code = child.wait()
            finally:
                heartbeat_stop.set()
                if not child.stdin.closed:child.stdin.close()
    if code == 73:
        print('机器人PICO／归位控制锁被占用，未操作任务', file=sys.stderr)
    return code


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('已中断；若请求已发送，结果可能未知。请先运行 --check，勿直接重复恢复。', file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print('恢复失败：' + str(exc), file=sys.stderr)
        raise SystemExit(1)
