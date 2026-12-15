#!/usr/bin/env python3
"""Host launcher: preserve the existing PICO control lock, execute ROS in Docker."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess

BOOTSTRAP = r'''import os,sys
keys={'PATH','PYTHONPATH','LD_LIBRARY_PATH','AMENT_PREFIX_PATH','RMW_IMPLEMENTATION','ROS_DOMAIN_ID',
'ROS_DISTRO','ROS_VERSION','ROS_PYTHON_VERSION','ROS_LOCALHOST_ONLY','CYCLONEDDS_URI',
'FASTRTPS_DEFAULT_PROFILES_FILE','FASTDDS_DEFAULT_PROFILES_FILE','ROS_AUTOMATIC_DISCOVERY_RANGE','ROS_STATIC_PEERS'}
raw=dict(x.split(b'=',1) for x in open('/proc/1/environ','rb').read().split(b'\0') if b'=' in x)
env=os.environ.copy()
for k in keys:
 if k.encode() in raw:env[k]=raw[k.encode()].decode()
if not env.get('PYTHONPATH') or not env.get('LD_LIBRARY_PATH'):raise RuntimeError('ROS environment unavailable')
os.execvpe(sys.executable,[sys.executable,'-u','-c',sys.argv[1],*sys.argv[2:]],env)
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--execute',action='store_true')
    group.add_argument('--recover-sdk',action='store_true')
    parser.add_argument('--container', default=os.environ.get('X1_SDK_CONTAINER', 'x1-sdk-server'))
    args=parser.parse_args()
    with Path('/tmp/quanta_pico_teleop.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('PICO或另一归位进程正在控制机器人，未执行归位')
        worker=Path(__file__).with_name('native_home.py').read_text()
        if args.recover_sdk:
            recovery=Path(__file__).with_name('recover_sdk_task.py').read_text()
            worker=("import sys,types\nm=types.ModuleType('native_home')\nsys.modules['native_home']=m\n"
                    +f"exec({worker!r},m.__dict__)\n"+recovery)
        result=subprocess.run(['docker','exec','-i',args.container,'python3','-u','-c',BOOTSTRAP,
                               worker,*(['--execute'] if args.execute or args.recover_sdk else [])])
        raise SystemExit(result.returncode)

if __name__=='__main__':main()
