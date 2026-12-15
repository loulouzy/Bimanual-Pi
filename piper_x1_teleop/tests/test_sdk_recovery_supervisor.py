"""Exercise restart ordering and disconnects using a fake docker executable."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import pytest

scripts = Path(__file__).resolve().parents[1] / 'robot_scripts'
sys.path.insert(0, str(scripts))
try:
    spec = importlib.util.spec_from_file_location('sdk_recovery_cli_test', scripts / 'sdk_recovery_cli.py')
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
finally:
    sys.path.pop(0)


def supervisor(tmp_path, prepare=42, restart=0, disconnect=False):
    log = tmp_path / 'calls.jsonl'
    docker = tmp_path / 'docker'
    docker.write_text('''#!/usr/bin/env python3
import json,os,sys,time
args=sys.argv[1:]
phase='restart' if args[0]=='restart' else 'verify' if '--verify' in args else 'prepare'
with open(os.environ['FAKE_DOCKER_LOG'],'a') as f:f.write(json.dumps(phase)+'\\n')
if phase=='prepare':
 time.sleep(float(os.environ.get('FAKE_PREPARE_DELAY','0')))
 sys.exit(int(os.environ['FAKE_PREPARE_CODE']))
if phase=='restart':sys.exit(int(os.environ['FAKE_RESTART_CODE']))
''')
    docker.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path)+os.pathsep+os.environ['PATH'],
               FAKE_DOCKER_LOG=str(log), FAKE_PREPARE_CODE=str(prepare),
               FAKE_RESTART_CODE=str(restart), FAKE_PREPARE_DELAY='.6' if disconnect else '0')
    code = cli.HOST_RUNNER.replace("'/tmp/quanta_pico_teleop.lock'", repr(str(tmp_path/'robot.lock')))
    with subprocess.Popen([sys.executable, '-u', '-c', code, 'bootstrap', 'worker',
                           'x1-sdk-server', 'restart_sdk'], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        process.stdin.write(b'alive\n')
        process.stdin.flush()
        if disconnect:
            deadline = time.monotonic()+3
            while not log.exists() and time.monotonic()<deadline:
                time.sleep(.01)
            process.stdin.close()
        process.wait(timeout=6)
        output = process.stdout.read().decode()
    return process.returncode, [json.loads(line) for line in log.read_text().splitlines()], output


def test_restart_occurs_once_between_eligible_preflight_and_verification(tmp_path):
    code, calls, _ = supervisor(tmp_path)
    assert code == 0
    assert calls == ['prepare', 'restart', 'verify']


@pytest.mark.parametrize('prepare', [0, 1])
def test_healthy_or_failed_preflight_never_restarts(tmp_path, prepare):
    code, calls, _ = supervisor(tmp_path, prepare=prepare)
    assert code == prepare
    assert calls == ['prepare']


def test_failed_restart_is_neither_repeated_nor_reported_verified(tmp_path):
    code, calls, _ = supervisor(tmp_path, restart=1)
    assert code == 1
    assert calls == ['prepare', 'restart']


def test_connection_eof_cancels_before_restart(tmp_path):
    code, calls, output = supervisor(tmp_path, disconnect=True)
    assert code == 1
    assert calls == ['prepare']
    assert '未自动重发' in output or '不自动重发' in output
