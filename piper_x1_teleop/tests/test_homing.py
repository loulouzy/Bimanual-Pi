import os
import queue
import threading
import io
from types import SimpleNamespace
import pytest
from teleop.config import Config


def test_home_job_selects_ros_feedback_and_retains_protection_preflight(monkeypatch):
    from teleop.homing import HomeJob
    calls=[]
    def create(argv,**kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout=iter([]),wait=lambda:0)
    monkeypatch.setattr('teleop.homing.subprocess.Popen',create)
    job=HomeJob('fake-host','fake:50051')
    command=calls[0][-1]
    assert 'arms_factory_home.sh --feedback ros --server fake:50051' in command
    assert command.index('piper_home_preflight') < command.index('arms_factory_home.sh')
    assert job.events.get(timeout=1)==('done',0)


def test_recovery_button_uses_robot_shell_entry_and_cancel_protocol(monkeypatch):
    from teleop.homing import HomeJob
    calls=[]
    stdin=io.StringIO()
    process=SimpleNamespace(stdout=iter([]),stdin=stdin,poll=lambda:None,wait=lambda:0)
    monkeypatch.setattr('teleop.homing.subprocess.Popen',lambda argv,**kw:(calls.append(argv) or process))
    class DeferredThread:
        def __init__(self,target,**kw):self.target=target
        def start(self):pass
    monkeypatch.setattr('teleop.homing.threading.Thread',DeferredThread)
    job=HomeJob('fake-host','fake:50051',backend='recover_sdk')
    argv=calls[0]
    assert '-T' in argv and '-tt' not in argv
    assert argv[-1]=='exec $HOME/robot-homing/recover_sdk.sh --restart-sdk --stdin-heartbeat'
    assert 'native_home_bridge' not in argv[-1] and 'arms_factory_home' not in argv[-1]
    job.stop()
    assert stdin.getvalue()=='cancel\n'

@pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='Tk display required')
def test_gui_home_waits_for_disconnect_and_never_autorestarts(monkeypatch):
    import tkinter as tk
    from teleop.gui import App
    root=tk.Tk();root.withdraw()
    app=App(root,Config(feedback_ssh_host='robot-host'))
    app.output.set('Bimanual-π实机')
    calls=[];closed=threading.Event()
    app.runtime=SimpleNamespace(close=lambda:calls.append('close'),closed_event=closed,
                                snapshot=lambda:{'state':'断开中'})
    monkeypatch.setattr('teleop.gui.messagebox.askokcancel',lambda *a,**k:True)
    job=SimpleNamespace(events=queue.Queue(),stop=lambda:calls.append('stop'))
    def create(*args):calls.append('home');return job
    monkeypatch.setattr('teleop.gui.HomeJob',create)
    try:
        app.factory_home()
        assert calls==['close'] and app.auto_start_cancelled
        app._home_after_disconnect();assert calls==['close']
        closed.set();app._home_after_disconnect();assert calls==['close','home']
        app.factory_home();assert calls==['close','home']
        app.stop_home();assert calls[-1]=='stop'
        job.events.put(('done',0));app._poll_home()
        assert not app.home_busy and app.auto_start_cancelled
    finally:root.destroy()
