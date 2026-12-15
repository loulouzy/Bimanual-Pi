import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import time
import json
from unittest.mock import Mock

import pytest
from PyQt5 import QtWidgets,QtCore,QtTest
from x1_data_collection.gui import Window


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class FakeFollow:
    def __init__(self): self.calls=[];self.running=False;self.requested=()
    def start(self,sides,mode):
        self.calls.append(('start',sides,mode));self.running=True;self.requested=sides
    def pause(self): self.calls.append('pause');self.requested=()
    def close(self): self.calls.append('close');self.running=False
    def snapshot(self):
        return dict(running=self.running,closing=False,status={},error='',message='测试',requested=self.requested)


def wait_closed(app,window):
    deadline=time.monotonic()+2
    while not window.resources_closed and time.monotonic()<deadline:
        app.processEvents();time.sleep(.005)
    assert window.resources_closed


def test_can_enable_button_precedes_connect_and_only_enables_adapters(app,tmp_path,monkeypatch):
    from x1_data_collection.core import load_config
    cfg=load_config();cfg['output_root']=str(tmp_path/'episodes')
    path=tmp_path/'collection.json';path.write_text(json.dumps(cfg))
    window=Window(path);window.follow=FakeFollow();calls=[]
    try:
        controls=window.centralWidget().layout().itemAt(2).layout()
        assert controls.indexOf(window.can_enable_btn)<controls.indexOf(window.connect_btn)
        monkeypatch.setattr('x1_data_collection.gui.enable_can',lambda arms:(calls.append(arms) or 'CAN 已启用'))
        monkeypatch.setattr(window.collector,'connect',lambda:pytest.fail('no automatic camera connection'))
        monkeypatch.setattr(window,'worker',lambda name,fn:window.worker_done(name,fn()))
        window.can_enable_btn.click()
        assert calls==[cfg['arms']] and window.collector.message=='CAN 已启用'
        assert window.follow.calls==[] and not window.collector.connected
        window.collector.connected=True
        window.refresh()
        assert window.can_enable_btn.isEnabled()
        window.can_enable_btn.click()
        assert calls==[cfg['arms']]*2 and window.collector.connected and not window.follow.calls
        for target,attribute in ((window.collector,'starting'),(window.collector,'saving'),
                                 (window.follow,'running'),(window,'busy'),(window,'exiting')):
            setattr(target,attribute,True);window.refresh()
            assert not window.can_enable_btn.isEnabled()
            window.enable_can_interfaces()
            assert len(calls)==2
            setattr(target,attribute,False)
        window.refresh();assert window.can_enable_btn.isEnabled()
    finally:
        window.close();wait_closed(app,window)


def test_enable_can_recovers_piper_input_during_preview(app,tmp_path,monkeypatch):
    from x1_data_collection.core import load_config
    cfg=load_config()
    cfg['output_root']=str(tmp_path/'episodes')
    config_path=tmp_path/'collection.json'
    config_path.write_text(json.dumps(cfg))
    arms=cfg['arms']
    for spec in arms.values():
        interface=tmp_path/spec['interface']
        interface.mkdir()
        (interface/'flags').write_text('0')
    serials={spec['interface']:spec['serial'] for spec in arms.values()}
    monkeypatch.setattr('x1_data_collection.sources.Path',lambda path:tmp_path)
    monkeypatch.setattr('x1_data_collection.sources.adapter_serial',serials.__getitem__)
    def receive(source):
        source.callback(dict(stream='piper_gripper/'+source.side,opening_m=.04,
                             source_timestamp_ns=time.time_ns()),b'')
        source.stop.wait()
    monkeypatch.setattr('x1_data_collection.sources.PiperSource._run',receive)
    remote=Mock()
    monkeypatch.setattr('x1_data_collection.collector.RemoteSource',lambda *args:remote)
    monkeypatch.setattr('x1_data_collection.collector.calibrate_clock',lambda host:dict(offset_ns=0,uncertainty_s=.001))
    def enable(arms):
        for spec in arms.values():
            (tmp_path/spec['interface']/'flags').write_text('1')
        return 'CAN 已启用'
    monkeypatch.setattr('x1_data_collection.gui.enable_can',enable)
    window=Window(config_path)
    window.follow=FakeFollow()
    c=window.collector
    try:
        c.connect()
        assert len(c.pipers)==2 and all(p.thread is None for p in c.pipers)
        store=c.store
        window.refresh()
        window.can_enable_btn.click()
        deadline=time.monotonic()+3
        while (window.busy or len(c.store.history)<2) and time.monotonic()<deadline:
            app.processEvents()
            time.sleep(.005)
        assert window.collector.message=='CAN 已启用'
        for side in arms:
            stream='piper_gripper/'+side
            assert store.history[stream][-1][0]['opening_m']==.04 and stream not in store.errors
        threads=[p.thread for p in c.pipers]
        assert c.start_piper_readers()==[] and [p.thread for p in c.pipers]==threads
        assert c.connected and c.remote is remote and c.store is store
        remote.start.assert_called_once()
        remote.close.assert_not_called()
        assert window.follow.calls==[]
    finally:
        window.close();wait_closed(app,window)


def test_gui_buttons_use_selected_arm_and_pause_without_starting_recording(app):
    window=Window(Path(__file__).resolve().parents[2]/'x1_data_collection/config.json')
    fake=FakeFollow();window.follow=fake
    window.collector.connected=True
    window.sides.setCurrentIndex(2)
    window.refresh()
    assert window.follow_start_btn.isEnabled()
    QtTest.QTest.mouseClick(window.follow_start_btn,QtCore.Qt.LeftButton)
    assert fake.calls==[('start',('right',),'ruckig')]
    assert window.collector.writer is None
    window.refresh()
    assert not window.sides.isEnabled() and not window.follow_start_btn.isEnabled()
    QtTest.QTest.mouseClick(window.follow_pause_btn,QtCore.Qt.LeftButton)
    assert fake.calls[-1]=='pause'
    window.close();wait_closed(app,window)
    assert fake.calls[-2:]==['pause','close']


def test_close_requested_during_background_work_still_closes_follow(app):
    window=Window(Path(__file__).resolve().parents[2]/'x1_data_collection/config.json')
    fake=FakeFollow();window.follow=fake
    window.busy=True
    window.close()
    assert window.exiting and not window.resources_closed
    window.worker_done('connect',None)
    wait_closed(app,window)
    assert fake.calls==['pause','close']


def test_pairing_switch_persists_and_is_blocked_until_capture_and_follow_disconnect(app,tmp_path):
    from x1_data_collection.core import load_config
    cfg=load_config();cfg.update(output_root=str(tmp_path/'episodes'),arm_pairing='same_side')
    path=tmp_path/'collection.json';path.write_text(json.dumps(cfg))
    window=Window(path);fake=FakeFollow();window.follow=fake
    try:
        window.follow_pairing.setCurrentIndex(window.follow_pairing.findData('cross_side'))
        assert window.config['arm_pairing']=='cross_side'
        assert json.loads(path.read_text())['arm_pairing']=='cross_side'
        assert 'Piper 右主臂' in window.arm_boxes['left'].title()
        assert not fake.calls
        window.collector.connected=True;window.refresh()
        assert not window.follow_pairing.isEnabled()
        fake.running=True
        window.follow_pairing.setCurrentIndex(window.follow_pairing.findData('same_side'))
        assert window.config['arm_pairing']=='cross_side'
        assert window.follow_pairing.currentData()=='cross_side'
        window.collector.connected=False;fake.running=True;window.refresh()
        assert not window.follow_pairing.isEnabled()
        window.follow_pairing.setCurrentIndex(window.follow_pairing.findData('same_side'))
        assert window.config['arm_pairing']=='cross_side'
        fake.running=False;window.refresh()
        assert window.follow_pairing.isEnabled()
        window.follow_pairing.setCurrentIndex(window.follow_pairing.findData('same_side'))
        assert json.loads(path.read_text())['arm_pairing']=='same_side'
    finally:
        window.close();wait_closed(app,window)


def test_arm_labels_always_use_current_collection_assignment(app,tmp_path):
    from x1_data_collection.core import load_config
    cfg=load_config();cfg.update(output_root=str(tmp_path/'episodes'),arm_pairing='same_side')
    path=tmp_path/'collection.json';path.write_text(json.dumps(cfg))
    window=Window(path);window.follow=FakeFollow()
    try:
        window._update_pairing_labels()
        assert 'Piper 左主臂' in window.arm_boxes['left'].title()
        window.config['arm_pairing']='cross_side'
        window._update_pairing_labels()
        assert 'Piper 右主臂' in window.arm_boxes['left'].title()
        window.config['arm_pairing']='same_side'
        assert window.config['arm_pairing']=='same_side'
    finally:
        window.close();wait_closed(app,window)


def test_motion_direction_selector_persists_and_cannot_change_live(app,tmp_path):
    from x1_data_collection.core import load_config
    cfg=load_config();cfg.update(output_root=str(tmp_path/'episodes'),motion_direction='native')
    path=tmp_path/'collection.json';path.write_text(json.dumps(cfg))
    window=Window(path);window.follow=FakeFollow()
    try:
        window.follow_direction.setCurrentIndex(window.follow_direction.findData('mirror_lateral'))
        assert window.config['motion_direction']=='mirror_lateral'
        assert json.loads(path.read_text())['motion_direction']=='mirror_lateral'
        window.collector.connected=True;window.refresh()
        assert not window.follow_direction.isEnabled()
        window.follow.running=True
        window.follow_direction.setCurrentIndex(window.follow_direction.findData('native'))
        assert window.follow_direction.currentData()=='mirror_lateral'
        assert window.config['motion_direction']=='mirror_lateral'
    finally:window.close();wait_closed(app,window)
