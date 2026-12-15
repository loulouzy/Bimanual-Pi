from pathlib import Path
import json
from types import SimpleNamespace
import time
from x1_data_collection.tasks import SODA_WATER_TASKS
from test_console_parity import app,window


def test_ready_after_saved_episode_never_claims_it_is_still_recording(window,monkeypatch):
    c=window.collector
    c.last_episode=Path('saved_episode')
    monkeypatch.setattr(c,'ready',lambda sides:dict(held_sources={'arm_command/right':dict(age_s=40)}))
    window.refresh()
    assert window.readiness.text().startswith('未录制：')
    assert '继续采集' not in window.readiness.text()
    assert window.record_status.text()=='录制已停止'


def test_live_camera_wait_is_visible_as_recording_with_skip_count(window,monkeypatch):
    c=window.collector
    c.writer=SimpleNamespace(meta=dict(started_ns=time.time_ns(),sides=['left','right']),
                             frame_count=42,camera_skipped_frames=3)
    c.camera_wait=dict(duration_s=.3,reason='camera/head 数据过期 (0.210s)')
    monkeypatch.setattr(c,'ready',lambda sides:dict(held_sources={}))
    try:
        window.refresh()
        assert '录制中，等待相机恢复' in window.readiness.text()
        assert '已跳过 3' in window.readiness.text()
        assert '录制中' in window.record_status.text() and '相机跳过 3' in window.record_status.text()
        assert not window.start_btn.isEnabled() and window.keep_btn.isEnabled()
    finally:c.writer=None;c.camera_wait=None


def test_saving_is_distinguished_from_active_recording(window,monkeypatch):
    c=window.collector;c.saving=True
    monkeypatch.setattr(c,'ready',lambda sides:dict(held_sources={}))
    try:
        window.refresh()
        assert '正在保存' in window.connection.text()
        assert '当前未录制' in window.readiness.text() and '当前未录制' in window.record_status.text()
    finally:c.saving=False


def test_statistics_and_last_stop_survive_live_errors(window,monkeypatch):
    c=window.collector
    window.task.setCurrentText(SODA_WATER_TASKS['both'])
    path=Path(window.config['output_root'])/'episode_20261110_180249_test'
    path.mkdir(parents=True)
    reason='piper_gripper/right: invalid gripper frame'
    (path/'episode.json').write_text(json.dumps(dict(schema='x1_bimanual_v1',status='complete',usable=False,
        task='Test a saved reason',frames=349,stop_reason=reason)))
    window.refresh_statistics()
    c.last_stop_reason=reason
    c.error('arm_state/left','later timestamp warning')
    monkeypatch.setattr(c,'ready',lambda sides:dict(held_sources={}))
    window.refresh()
    assert window.collection_counts['total'] == 1 and window.collection_counts['unusable'] == 1
    assert reason in window.last_stop_label.text()
    assert 'later timestamp warning' in window.message.text()


def test_gripper_display_distinguishes_saturated_ratio_and_raw_target(window,monkeypatch):
    import struct
    from piper_x1_teleop.teleop.can_reader import decode_gripper_command
    raw=struct.pack('>iHBB',102300,1000,1,0)
    c=window.collector
    c.ingest(dict(stream='piper_gripper/left',source_timestamp_ns=time.time_ns(),can_id='0x159',
                  raw_hex=raw.hex(),**decode_gripper_command(raw)),b'')
    monkeypatch.setattr(c,'ready',lambda sides:dict(held_sources={}))
    window.refresh()
    assert 'Piper 目标: 100.0%' in window.arm_labels['left'].text()
    assert '原始目标 102.3 mm，已限幅' in window.arm_labels['left'].text()


def test_preparing_recording_is_visible_and_start_is_disabled(window,monkeypatch):
    c=window.collector;c.starting=True
    monkeypatch.setattr(c,'ready',lambda sides:dict(held_sources={}))
    try:
        window.refresh()
        assert window.record_status.text()=='正在准备录制'
        assert '尚未开始采样' in window.readiness.text()
        assert not window.start_btn.isEnabled()
    finally:c.starting=False
