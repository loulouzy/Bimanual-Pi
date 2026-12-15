"""Subprocess lifecycle tests, without SSH, ROS, SDK or motor commands."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from teleop.feedback_runner import RUNNER
from teleop.ros_feedback import ROSFeedback
from teleop.robot import FeedbackUnavailable, FeedbackDisconnected


def live(pid):
    path=Path(f'/proc/{pid}/stat')
    return path.exists() and path.read_text().split()[2]!='Z'


@pytest.mark.parametrize('close_kind',['eof','lease_expired','parent_killed'])
def test_remote_supervisor_reaps_only_its_child(close_kind):
    worker="import os,json,time;print(json.dumps(dict(child_pid=os.getpid())),flush=True);time.sleep(60)"
    env=dict(os.environ,PYTHONPATH='.',LD_LIBRARY_PATH='/usr/lib')
    unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
    p=subprocess.Popen([sys.executable,'-u','-c',RUNNER,worker,'test-feedback-lifecycle','/proc/self/environ'],
                       env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    child=None
    try:
        for _ in range(3):
            row=json.loads(p.stdout.readline())
            if 'child_pid' in row:child=row['child_pid']
        assert child and live(child)
        if close_kind=='eof':p.stdin.close()
        elif close_kind=='parent_killed':p.kill()
        # With no lease renewals the supervisor must stop itself and its child.
        p.wait(timeout=8)
        deadline=time.monotonic()+2
        while live(child) and time.monotonic()<deadline:time.sleep(.01)
        assert not live(child)
        assert unrelated.poll() is None
    finally:
        if p.poll() is None:p.kill();p.wait(timeout=2)
        unrelated.terminate();unrelated.wait(timeout=2)


def local_stream(monkeypatch, script):
    native=subprocess.Popen
    observed=[]
    def popen(command,**kwargs):
        observed.append(command)
        return native([sys.executable,'-u','-c',script],**kwargs)
    monkeypatch.setattr('teleop.ros_feedback.subprocess.Popen',popen)
    return observed


def test_startup_timeout_keeps_real_stage_instead_of_self_generated_ssh_eof(monkeypatch):
    local_stream(monkeypatch,"import time,json;print(json.dumps(dict(startup_stage='creating_ros_node')),flush=True);time.sleep(60)")
    with pytest.raises(FeedbackUnavailable,match='启动超时.*creating_ros_node') as exc:
        ROSFeedback('fake-host',startup_timeout_s=.3)
    assert not isinstance(exc.value,FeedbackDisconnected)
    assert 'SSH feedback stream closed' not in str(exc.value)


def test_process_exit_preserves_stderr(monkeypatch):
    local_stream(monkeypatch,"import sys;print('mock missing ROS environment',file=sys.stderr,flush=True);sys.exit(2)")
    with pytest.raises(FeedbackDisconnected,match='mock missing ROS environment'):
        ROSFeedback('fake-host',startup_timeout_s=.5)


def test_feedback_connect_and_close_never_activate_or_resume_motion(monkeypatch):
    script='''import sys,json
print(json.dumps(dict(robot_state=0,robot_error='')),flush=True)
for side in ('left','right'):
 print(json.dumps(dict(side=side,stamp=123,names=[side+'_arm_joint'+str(i) for i in range(1,7)],q=[0.]*6)),flush=True)
for line in sys.stdin:pass
'''
    commands=local_stream(monkeypatch,script)
    r=ROSFeedback('fake-host',startup_timeout_s=1.)
    try:
        assert r.read('left').source_timestamp_ns==123
        assert 'source /opt/xr/bot/setup.bash' not in commands[0][-1]
        assert 'piper-feedback-' in commands[0][-1]
    finally:r.close();r.close()
    assert r.process.poll()==0
