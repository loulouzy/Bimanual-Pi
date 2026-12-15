"""Exercise real Tk controls with simulated session and homing subprocess."""
import os
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from teleop.config import Config


pytestmark = pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='Tk display required')


@pytest.fixture
def panel(tmp_path,monkeypatch):
    import tkinter as tk
    from teleop.dual_live_gui import DualLiveApp
    root=tk.Tk();root.withdraw()
    calls=[]
    cfg=SimpleNamespace(configs={'left':Config(feedback_ssh_host='fake-wired',robot_address='fake:50051')})
    monkeypatch.setattr('teleop.dual_live_gui.load_dual_live_config',lambda *args:cfg)
    app=DualLiveApp(root,tmp_path/'config.json',session_factory=lambda c:calls.append('connect'))
    closed=threading.Event()
    session=SimpleNamespace(config=cfg,closed_event=closed,close_error='',closing=False,
                            close=lambda:calls.append('close'),
                            request_follow=lambda sides:calls.append('follow'),
                            pause=lambda sides:calls.append('pause'),
                            status=lambda:dict(arms={},failure_reason='',wait_reason=''))
    app.session=session
    monkeypatch.setattr('teleop.dual_live_gui.messagebox.askokcancel',lambda *a,**kw:True)
    job=SimpleNamespace(events=queue.Queue(),stop=lambda:calls.append('stop'))
    def home(host,address):
        calls.append(('home',host,address))
        return job
    monkeypatch.setattr('teleop.dual_live_gui.HomeJob',home)
    yield app,session,job,calls
    try:root.destroy()
    except tk.TclError:pass


def test_home_waits_for_whole_dual_session_and_blocks_follow_and_reconnect(panel):
    app,session,job,calls=panel
    app.home_btn.invoke()
    assert app.home_busy and calls==['close']
    app._home_after_disconnect()
    assert calls==['close']
    app.connect();app.follow();app.follow(('left',));app.pause();app.disconnect()
    assert calls==['close']
    app.refresh()
    assert str(app.connect_btn['state'])=='disabled'
    assert str(app.follow_btn['state'])=='disabled'
    assert str(app.home_btn['state'])=='disabled'
    assert str(app.home_stop_btn['state'])=='normal'
    session.closed_event.set()
    app._home_after_disconnect();app._home_after_disconnect();app.factory_home()
    assert calls==['close',('home','fake-wired','fake:50051')]
    job.events.put(('line','双臂零位完成'))
    job.events.put(('done',0))
    app._poll_home()
    assert not app.home_busy and '完成' in app.info.get()
    app.refresh()
    assert str(app.connect_btn['state'])=='normal'
    assert str(app.follow_btn['state'])=='disabled'
    assert 'follow' not in calls and 'connect' not in calls


def test_cancel_pending_home_never_launches_after_disconnect(panel):
    app,session,job,calls=panel
    app.factory_home();app.stop_home()
    session.closed_event.set();app._home_after_disconnect()
    assert calls==['close'] and not app.home_busy


def test_failed_disconnect_prevents_home(panel):
    app,session,job,calls=panel
    app.factory_home();session.close_error='in-flight RPC did not finish'
    app._home_after_disconnect()
    assert calls==['close'] and not app.home_busy
    assert '未执行归零' in app.info.get()


@pytest.mark.parametrize('exit_code',[0,130,1])
def test_interrupt_waits_for_remote_exit_and_never_restarts_follow(panel,exit_code):
    app,session,job,calls=panel
    session.closed_event.set()
    app.factory_home();app._home_after_disconnect();app.stop_home()
    assert calls[-1]=='stop' and app.home_busy
    app._poll_home()
    assert app.home_busy
    job.events.put(('done',exit_code));app._poll_home()
    assert not app.home_busy and '保持停止' in app.info.get()
    assert 'follow' not in calls and 'connect' not in calls


def test_cancel_confirmation_has_no_side_effects(panel,monkeypatch):
    app,session,job,calls=panel
    monkeypatch.setattr('teleop.dual_live_gui.messagebox.askokcancel',lambda *a,**kw:False)
    app.factory_home()
    assert not app.home_busy and calls==[]


def test_exit_cancels_pending_home_without_starting_motion(panel):
    app,session,job,calls=panel
    app.factory_home();app.exit()
    session.closed_event.set();app._home_after_disconnect()
    assert not app.home_busy and not any(isinstance(c,tuple) for c in calls)


def test_exit_during_home_interrupts_and_waits_for_remote_process(panel):
    app,session,job,calls=panel
    session.closed_event.set()
    app.factory_home();app._home_after_disconnect();app.exit()
    assert app.exiting and app.home_busy and calls[-2:] == ['stop','close']
    assert app.root.winfo_exists()
    job.events.put(('done',130));app._poll_home();app._wait_close()
    assert not app.home_busy
