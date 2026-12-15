"""The GUI's cancel/EOF must reach the recovery CLI's supervised worker."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time
import pytest


def setup_cli(tmp_path):
    source=Path(__file__).resolve().parents[1]/'robot_scripts'
    scripts=tmp_path/'robot_scripts';scripts.mkdir()
    for name in ('sdk_recovery_cli.py','sdk_recovery_worker.py','native_home_bridge.py'):
        shutil.copy2(source/name,scripts/name)
    docker=tmp_path/'docker'
    docker.write_text('''#!/usr/bin/env python3
import os,sys
from pathlib import Path
Path(os.environ['FAKE_DOCKER_ENTERED']).write_text('started')
sys.stdin.read()
''')
    docker.chmod(0o755)
    marker=tmp_path/'entered'
    env=dict(os.environ,PATH=str(tmp_path)+os.pathsep+os.environ['PATH'],FAKE_DOCKER_ENTERED=str(marker))
    command=[sys.executable,str(scripts/'sdk_recovery_cli.py'),'--local','--check','--stdin-heartbeat']
    return command,env,marker


@pytest.mark.parametrize('input_text',['','cancel\n'])
def test_initial_eof_or_cancel_never_launches_recovery_worker(tmp_path,input_text):
    command,env,marker=setup_cli(tmp_path)
    result=subprocess.run(command,input=input_text,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          env=env,timeout=8)
    assert result.returncode==1 and not marker.exists()
    assert '未启动SDK恢复' in result.stdout


@pytest.mark.parametrize('cancel',[True,False])
def test_gui_cancel_or_eof_terminates_the_supervised_pipeline(tmp_path,cancel):
    command,env,marker=setup_cli(tmp_path)
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          env=env,text=True) as process:
        process.stdin.write('alive\n');process.stdin.flush()
        deadline=time.monotonic()+5
        while not marker.exists() and time.monotonic()<deadline:time.sleep(.01)
        assert marker.exists()
        if cancel:
            process.stdin.write('cancel\n');process.stdin.flush()
        else:
            process.stdin.close()
        process.wait(timeout=8)
        output=process.stdout.read()
    assert process.returncode==1
    assert '连接中断或超时' in output and '不自动重发' in output
