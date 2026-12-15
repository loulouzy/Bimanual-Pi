import json
import time
from types import SimpleNamespace

from test_camera_gaps import capture, tick
from test_console_parity import app, window
from x1_data_collection.trajectory_editor import import_episode, setup_editor


def test_suboptimal_save_preserves_usable_data_and_editor_quality(capture,tmp_path):
    c,writer,_,feed = capture
    for i in range(1,36):
        tick(c,feed,i)
    result = c.stop_episode('suboptimal')
    assert result['usable'] and result['outcome'] == 'partial'
    assert result['disposition'] == 'usable' and result['frames'] == 36
    assert 'clock_end' in result and '次优' in c.message
    assert not json.loads((writer.path/'validation.json').read_text())['errors']
    replay = import_episode(writer.path,tmp_path/'replay')
    setup_editor()
    from pi05_piper.feedback.bundle import ReplayBundle, AnnotationStore
    bundle = ReplayBundle(replay)
    assert AnnotationStore(bundle).load()['segments'][0]['quality'] == 'suboptimal'
    assert bundle.manifest['source_usable'] is True


def test_suboptimal_save_still_checks_end_clock_and_rejects_bad_data(capture,monkeypatch):
    c,writer,_,feed = capture
    for i in range(1,36):
        tick(c,feed,i)
    monkeypatch.setattr('x1_data_collection.collector.calibrate_clock',
                        lambda _:dict(offset_ns=1_000_000_000,uncertainty_s=.001))
    result = c.stop_episode('suboptimal')
    assert result['outcome'] == 'partial' and not result['usable']
    assert '跨机时钟变化' in result['stop_reason']
    assert '标记不可用' in c.message and result['stop_reason'] in result['validation_errors']


def test_suboptimal_short_recording_cannot_bypass_quality_checks(capture):
    c,writer,_,feed = capture
    result = c.stop_episode('suboptimal')
    assert not result['usable'] and result['outcome'] == 'partial'
    assert '有效时长不足 1 秒' in result['validation_errors']


def test_suboptimal_button_and_s_key_follow_recording_and_input_guards(window,app,monkeypatch):
    from PyQt5 import QtCore, QtGui, QtTest, QtWidgets as W
    calls = []
    monkeypatch.setattr(window,'stop_episode',lambda disposition:calls.append(disposition))
    buttons = [window.start_btn,window.keep_btn,window.suboptimal_btn,window.reject_btn]
    row = window.keep_btn.parentWidget().layout().itemAt(3).layout()
    assert row.count() == 4 and [row.itemAt(i).widget() for i in range(4)] == buttons
    assert not window.suboptimal_btn.isEnabled()
    window.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress,QtCore.Qt.Key_S,QtCore.Qt.NoModifier))
    assert not calls
    window.collector.stop_event.set()
    window.collector.thread.join(1)
    window.collector.writer = SimpleNamespace(meta=dict(started_ns=time.time_ns(),sides=['left','right']),
        frame_count=42,camera_skipped_frames=0)
    try:
        window.show()
        window.refresh()
        window.suboptimal_btn.click()
        window.suboptimal_btn.setFocus()
        QtTest.QTest.keyClick(window,QtCore.Qt.Key_S)
        assert calls == ['suboptimal','suboptimal']
        edit = W.QLineEdit(window)
        edit.show()
        edit.setFocus()
        QtTest.QTest.keyClick(window,QtCore.Qt.Key_S)
        assert len(calls) == 2
        window.suboptimal_btn.setFocus()
        QtTest.QTest.keyClick(window,QtCore.Qt.Key_S,QtCore.Qt.ControlModifier)
        window.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress,QtCore.Qt.Key_S,
            QtCore.Qt.NoModifier,'s',True))
        assert len(calls) == 2
        window.busy = True
        window.refresh()
        assert not window.suboptimal_btn.isEnabled()
        QtTest.QTest.keyClick(window,QtCore.Qt.Key_S)
        assert len(calls) == 2
    finally:
        window.busy = False
        window.collector.writer = None
