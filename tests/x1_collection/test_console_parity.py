import fcntl
import json
import os
from pathlib import Path
import queue
import threading
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import pytest
from PyQt5 import QtCore, QtTest, QtWidgets as W

from x1_data_collection.core import load_config, english_task, TASK_INSTRUCTIONS_EN, DEFAULT_TASK_EN
from x1_data_collection.collector import Collector
from x1_data_collection.gui import Window
from x1_data_collection.home import CollectionHome
from x1_data_collection.follow import FollowController
from x1_data_collection.follow_worker import serve
from test_follow_gui import wait_closed, FakeFollow


@pytest.fixture
def app():return W.QApplication.instance() or W.QApplication([])


@pytest.fixture(autouse=True)
def no_real_sdk_handoff():
    from unittest.mock import patch
    with patch('x1_data_collection.home.wait_previous_sdk',lambda *_:None):
        yield


@pytest.fixture
def window(app,tmp_path):
    cfg=load_config();cfg.update(output_root=str(tmp_path/'episodes'),arm_pairing='same_side',motion_direction='native')
    path=tmp_path/'capture.json';path.write_text(json.dumps(cfg))
    win=Window(path);win.follow=FakeFollow()
    yield win
    win.close();wait_closed(app,win)


def test_console_sync_requires_full_disconnect_and_never_connects_or_moves(window,tmp_path,monkeypatch):
    console=tmp_path/'console.json'
    console.write_text(json.dumps(dict(arm_pairing='cross_side',motion_direction='mirror_lateral')))
    monkeypatch.setattr(window.follow,'options',lambda:(console,{}),raising=False)
    events=[]
    def disconnect():events.append('disconnect');window.collector.connected=False
    def connect():events.append('connect');window.collector.connected=True
    monkeypatch.setattr(window.collector,'disconnect',disconnect)
    monkeypatch.setattr(window.collector,'connect',connect)
    monkeypatch.setattr(window,'worker',lambda name,fn:(fn(),window.worker_done(name,None)))
    original=window.config['arms'].copy()
    window.collector.connected=True;window.refresh()
    assert not window.sync_control_btn.isEnabled()
    window.sync_control_settings()
    assert events==[] and window.config['arm_pairing']=='same_side'
    window.collector.connected=False;window.refresh()
    assert window.sync_control_btn.isEnabled()
    window.sync_control_btn.click()
    assert events==[]
    assert window.follow_pairing.currentData()=='cross_side'
    assert window.follow_direction.currentData()=='mirror_lateral'
    assert window.config['arms']==original
    assert json.loads(window.config_path.read_text())['arm_pairing']=='cross_side'
    assert not window.follow.calls


def test_task_choices_default_to_both_arms_and_record_selected_instruction(window,monkeypatch):
    assert not window.task.isEditable()
    assert [window.task.itemText(i) for i in range(window.task.count())] == list(TASK_INSTRUCTIONS_EN)
    assert window.task.currentText() == DEFAULT_TASK_EN == 'Pour the soda water into the cup using both arms.'
    calls=[]
    monkeypatch.setattr(window,'worker',lambda name,fn:(calls.append(name),fn()))
    monkeypatch.setattr(window.collector,'start_episode',lambda task,sides:calls.append(task))
    window.start_episode()
    assert calls==['start',DEFAULT_TASK_EN]


@pytest.mark.parametrize('task',['','12345','对准装配','Align 模块'])
def test_non_english_or_empty_tasks_are_rejected_before_clock_or_device_access(task,monkeypatch):
    monkeypatch.setattr('x1_data_collection.collector.calibrate_clock',lambda *_:pytest.fail('must validate before network'))
    c=Collector(load_config())
    try:
        with pytest.raises(ValueError,match='英文'):c.start_episode(task,('left',))
    finally:c.close()


def test_camera_order_larger_preview_and_no_per_arm_control_buttons(window):
    assert list(window.cameras)==['left_wrist','head','right_wrist']
    assert all(pane.image.minimumHeight()>=135 for pane in window.cameras.values())
    texts=[b.text() for b in window.findChildren(W.QPushButton)]
    assert '开始本侧' not in texts and '暂停本侧' not in texts
    assert '开始示教跟随' in texts and '暂停双臂／取消等待' in texts


def fake_follow(events,close=None):
    return SimpleNamespace(pause=lambda:events.append('pause'),
                           close=close or (lambda:events.append('close')),
                           options=lambda:(Path('unused'),dict(feedback_ssh_host='fake',robot_address='fake:50051')))


def test_home_closes_only_own_follow_holds_control_lock_and_never_resumes(tmp_path,monkeypatch):
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(tmp_path));events=[]
    path=tmp_path/f'piper-x1-live-{os.getuid()}.lock'
    def job(host,address):
        assert events==['pause','close']
        with path.open('a') as lock:
            with pytest.raises(BlockingIOError):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        events.append('home');q=queue.Queue();q.put(('line','done'));q.put(('done',0))
        return SimpleNamespace(events=q)
    monkeypatch.setattr('x1_data_collection.home.HomeJob',job)
    home=CollectionHome();result=home.run(fake_follow(events))
    assert events==['pause','close','home'] and not home.busy
    assert '手动开始' in result and home.snapshot()['lines']==['done']
    with path.open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)


def test_home_never_takes_control_from_external_panel(tmp_path,monkeypatch):
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(tmp_path))
    monkeypatch.setattr('x1_data_collection.home.HomeJob',lambda *_:pytest.fail('external controller owns the lock'))
    with (tmp_path/f'piper-x1-live-{os.getuid()}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(RuntimeError,match='独立控制台'):CollectionHome().run(fake_follow([]))


def test_home_failure_surfaces_robot_cause_without_restarting(tmp_path,monkeypatch):
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(tmp_path));events=[]
    cause="夹爪未在 8 秒内到达打开目标：{'left': 1.4414, 'right': 1.5112}；未开始双臂回零"
    q=queue.Queue()
    for line in ('Traceback (most recent call last):', '  raise RuntimeError(...)',
                 '\x1b[31mRuntimeError: '+cause+'\x1b[0m', 'Connection to fake closed.'):
        q.put(('line',line))
    q.put(('done',1))
    monkeypatch.setattr('x1_data_collection.home.HomeJob',lambda *_:SimpleNamespace(events=q))
    home=CollectionHome()
    with pytest.raises(RuntimeError) as error:home.run(fake_follow(events))
    assert cause in str(error.value) and '夹爪标零' in str(error.value)
    assert '\x1b' not in str(error.value) and 'Connection to' not in str(error.value)
    assert events==['pause','close'] and not home.busy


def test_home_failure_without_python_exception_keeps_log_hint():
    from x1_data_collection.home import failure_message
    assert failure_message('归零',255,['Connection failed'])=='归零进程退出码 255；保持停止，请检查归零日志'


def test_home_waits_after_closing_follow_and_never_launches_when_sdk_exit_fails(tmp_path,monkeypatch):
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(tmp_path));events=[]
    def wait(host,should_continue):
        assert events==['pause','close'] and host=='fake'
        assert should_continue()
        events.append('wait_sdk_idle')
        raise RuntimeError('厂家SDK服务异常：stop timeout')
    monkeypatch.setattr('x1_data_collection.home.wait_previous_sdk',wait)
    monkeypatch.setattr('x1_data_collection.home.HomeJob',lambda *_:pytest.fail('must not start mode or homing'))
    home=CollectionHome()
    with pytest.raises(RuntimeError,match='SDK服务异常'):home.run(fake_follow(events))
    assert events==['pause','close','wait_sdk_idle'] and not home.busy


def test_cancel_while_follow_closes_never_launches_home(tmp_path,monkeypatch):
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(tmp_path))
    entered=threading.Event();release=threading.Event();results=[]
    def close():entered.set();assert release.wait(2)
    monkeypatch.setattr('x1_data_collection.home.HomeJob',lambda *_:pytest.fail('cancelled before home'))
    home=CollectionHome();thread=threading.Thread(target=lambda:results.append(home.run(fake_follow([],close))))
    thread.start();assert entered.wait(1);home.stop();release.set();thread.join(2)
    assert results==['已取消归零；保持停止'] and not home.busy


def test_home_disconnect_failure_never_launches_job(monkeypatch):
    def close():raise RuntimeError('inflight request still running')
    monkeypatch.setattr('x1_data_collection.home.HomeJob',lambda *_:pytest.fail('close failed'))
    home=CollectionHome()
    with pytest.raises(RuntimeError,match='inflight'):home.run(fake_follow([],close))
    assert not home.busy


def test_home_interrupt_waits_for_remote_completion_before_releasing_lock(tmp_path,monkeypatch):
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(tmp_path))
    started=threading.Event();q=queue.Queue();results=[]
    def job(*_):started.set();return SimpleNamespace(events=q,stop=lambda:q.put(('done',130)))
    monkeypatch.setattr('x1_data_collection.home.HomeJob',job)
    home=CollectionHome();thread=threading.Thread(target=lambda:results.append(home.run(fake_follow([]))))
    thread.start();assert started.wait(1);home.stop();thread.join(2)
    assert not thread.is_alive() and results==['归零已中断；保持停止']


def test_sdk_recovery_closes_own_follow_and_routes_shell_backend_without_homing(tmp_path,monkeypatch):
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(tmp_path));events=[]
    def job(host,address,backend):
        assert events==['pause','close'] and backend=='recover_sdk'
        q=queue.Queue();q.put(('line','SDK idle'));q.put(('done',0))
        return SimpleNamespace(events=q)
    monkeypatch.setattr('x1_data_collection.home.HomeJob',job)
    home=CollectionHome(backend='recover_sdk')
    monkeypatch.setattr('x1_data_collection.home.wait_previous_sdk',lambda *_:pytest.fail('recovery must allow failed SDK'))
    result=home.run(fake_follow(events))
    assert 'SDK恢复完成' in result and '手动开始' in result and not home.busy
    assert home.snapshot()['lines']==['SDK idle']


def test_gui_sdk_recovery_confirmation_explains_conditional_restart_and_routes_backend(window,monkeypatch):
    calls=[]
    class FakeHome:
        busy=False
        def __init__(self,backend):calls.append(('backend',backend))
        def run(self,follow):return 'not run by test'
        def snapshot(self):return dict(busy=False,message='not run by test',lines=[])
    monkeypatch.setattr('x1_data_collection.gui.CollectionHome',FakeHome)
    monkeypatch.setattr(window,'worker',lambda name,fn:calls.append(name))
    def confirm(*args):
        assert '只有 SDK 仍处于 ERROR' in args[2] and '不自动归零' in args[2]
        return W.QMessageBox.Ok
    monkeypatch.setattr(W.QMessageBox,'question',confirm)
    assert window.recover_sdk_btn.text()=='恢复SDK（必要时重启）'
    window.recover_sdk_btn.click()
    assert calls==[('backend','recover_sdk'),'home']


def test_gui_sdk_recovery_cancel_and_recording_guard_never_launch_job(window,monkeypatch):
    monkeypatch.setattr('x1_data_collection.gui.CollectionHome',lambda **kw:pytest.fail('must not start recovery'))
    monkeypatch.setattr(W.QMessageBox,'question',lambda *_:W.QMessageBox.Cancel)
    window.recover_sdk()
    window.collector.saving=True
    try:
        monkeypatch.setattr(W.QMessageBox,'question',lambda *_:pytest.fail('recording guard'))
        window.recover_sdk();window.refresh()
        assert not window.recover_sdk_btn.isEnabled()
    finally:window.collector.saving=False


def test_controller_incremental_start_and_pause_preserve_other_requested_arm():
    cfg=load_config();c=FollowController(cfg,Path('unused'))
    c.process=SimpleNamespace(poll=lambda:None)
    c.active_arm_pairing=cfg['arm_pairing'];c.active_motion_direction=cfg['motion_direction']
    sent=[];c._send=sent.append
    c.start(('left',));c.start(('right',));assert c.requested==('left','right')
    c.pause(('left',));assert c.requested==('right',)
    assert sent[-1]==dict(command='pause',sides=('left',))
    with pytest.raises(ValueError):c.pause(('other',))
    c.pause();assert c.requested==()


def test_worker_selected_pause_routes_only_to_selected_side():
    class Session:
        def __init__(self):self.calls=[];self.closed_event=threading.Event();self.close_error=''
        def connect(self):pass
        def pause(self,sides=None):self.calls.append(sides)
        def close(self):self.closed_event.set()
        def status(self):return dict(arms={})
    s=Session();requests=queue.Queue();messages=[]
    requests.put(dict(command='pause',sides=['left']))
    requests.put(dict(command='pause',sides=['invalid']))
    requests.put(dict(command='close'))
    serve(s,requests,messages.append)
    assert s.calls==[('left',)] and any(m['kind']=='error' for m in messages)


def test_gui_home_confirmation_closes_follow_and_returns_stopped(window,monkeypatch):
    calls=[]
    class FakeHome:
        busy=True
        message='pending'
        def run(self,follow):
            follow.pause();follow.close();self.busy=False
            return '双臂归零完成；保持停止'
        def snapshot(self):return dict(busy=self.busy,message=self.message,lines=[])
    monkeypatch.setattr('x1_data_collection.gui.CollectionHome',FakeHome)
    def confirm(*args):
        assert '0.304 m' in args[2]
        calls.append('confirm');return W.QMessageBox.Ok
    monkeypatch.setattr(W.QMessageBox,'question',confirm)
    monkeypatch.setattr(window,'worker',lambda name,fn:window.worker_done(name,fn()))
    window.factory_home()
    assert calls==['confirm'] and window.follow.calls==['pause','close']
    assert not window.home.busy
    window.refresh()
    assert '保持停止' in window.home_status.text()
    assert not window.follow.running and not window.home_stop_btn.isEnabled()


def test_gui_home_is_blocked_while_recording_and_cancel_does_nothing(window,monkeypatch):
    monkeypatch.setattr('x1_data_collection.gui.CollectionHome',lambda:pytest.fail('not approved'))
    monkeypatch.setattr(W.QMessageBox,'question',lambda *_:W.QMessageBox.Cancel)
    window.factory_home();assert not window.follow.calls
    window.collector.saving=True
    try:
        monkeypatch.setattr(W.QMessageBox,'question',lambda *_:pytest.fail('recording guard'))
        window.factory_home();window.refresh();assert not window.home_btn.isEnabled()
    finally:window.collector.saving=False


def test_pause_unselected_arm_does_not_abort_single_arm_episode(window):
    class Independent(FakeFollow):
        def pause(self,sides=None):self.calls.append(('pause',sides))
    window.follow=Independent()
    window.collector.stop_event.set();window.collector.thread.join(1)
    window.collector.writer=SimpleNamespace(meta=dict(sides=['left']))
    try:
        window.pause_follow(('right',));assert window.collector.failure==''
        window.pause_follow(('left',));assert '暂停' in window.collector.failure
    finally:window.collector.writer=None


def test_selectors_require_full_capture_and_follow_disconnect(window,monkeypatch):
    monkeypatch.setattr(window.collector,'connect',lambda:pytest.fail('must not reconnect'))
    window.collector.connected=True;window.refresh()
    assert not window.follow_pairing.isEnabled() and not window.follow_direction.isEnabled()
    with pytest.raises(RuntimeError,match='完全断开'):
        window._change_control_options('cross_side','mirror_lateral')
    window.collector.connected=False;window.collector.remote=object();window.refresh()
    assert not window.follow_pairing.isEnabled()
    window.collector.remote=None;window.refresh()
    assert window.follow_pairing.isEnabled() and window.follow_direction.isEnabled()
    window._change_control_options('cross_side','mirror_lateral')
    assert window.config['arm_pairing']=='cross_side' and window.config['motion_direction']=='mirror_lateral'
    assert not window.follow.calls


def test_native_ros_home_confirmation_explains_factory_targets_and_routes_backend(window,monkeypatch):
    calls=[]
    class FakeHome:
        def __init__(self,backend):calls.append(('backend',backend))
        def run(self,follow):return 'not started by test'
    monkeypatch.setattr('x1_data_collection.gui.CollectionHome',FakeHome)
    monkeypatch.setattr(window,'worker',lambda name,fn:calls.append(name))
    def confirm(*args):
        assert '不调用 SDK' in args[2] and '闭合夹爪' in args[2] and '不保证高度为 0.304 m' in args[2]
        return W.QMessageBox.Ok
    monkeypatch.setattr(W.QMessageBox,'question',confirm)
    window.home_backend.setCurrentIndex(window.home_backend.findData('native_ros'))
    assert '闭合' in window.home_status.text()
    window.factory_home()
    assert calls==[('backend','native_ros'),'home']
    window.home=None
