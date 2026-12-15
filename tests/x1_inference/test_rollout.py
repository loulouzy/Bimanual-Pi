import hashlib
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from x1_inference.rollout import (RolloutRecorder, annotate, contained, export_manifest,
    iter_events, list_rollouts, load_observation, load_sample_payload, read_rollout, verify_archive, trash_rollout)


def recorder(tmp_path, **kwargs):
    metadata = dict(mode='live', prompt='Pick up the cloth.', sides=['right'], dimension=14,
                    policy=dict(checkpoint='/models/30000', step=30000))
    return RolloutRecorder(tmp_path, metadata, min_free_gb=0, **kwargs)


def observation():
    return dict(state=np.arange(14, dtype=np.float32), prompt='Pick up the cloth.',
                images={key: np.full((224, 224, 3), index, np.uint8)
                        for index, key in enumerate(('front', 'left', 'right'))})


def test_archive_preserves_native_bytes_exact_inputs_times_and_rejections(tmp_path):
    writer = recorder(tmp_path)
    native = b'encoded native camera payload'
    sample = dict(stream='camera/head', source_timestamp_ns=100, aligned_timestamp_ns=90,
                  local_receive_ns=120, suffix='.jpg', sequence=9)
    writer.sample(sample, native)
    writer.sample(sample, native)  # Seeding and live reception may meet at the same sample.
    obs = observation()
    expected = obs['images']['front'].copy()
    writer.observation(obs, 90, {'camera/head': sample}, request_id=1)
    obs['images']['front'][:] = 99
    writer.event('policy_response', request_id=1, result={'actions': np.array([[np.nan, np.inf]])})
    writer.event('prediction_rejected', request_id=1, reason='NaN')
    writer.finish('manual_pause', run_error='feedback fault')
    meta = read_rollout(writer.path)
    assert meta['data_complete'] and meta['run_error'] == 'feedback fault'
    assert meta['quality'] is None and meta['reward'] is None and meta['task_terminated'] is None
    assert meta['counts']['sensor/camera/head'] == 1
    rows = [json.loads(line) for line in (writer.path/'samples.jsonl').read_text().splitlines()]
    assert rows[0]['sample'] == sample
    assert load_sample_payload(writer.path, rows[0]) == native
    assert rows[0]['sha256'] == hashlib.sha256(native).hexdigest()
    events = list(iter_events(writer.path))
    assert events[0]['provenance']['camera/head']['source_timestamp_ns'] == 100
    arrays = load_observation(writer.path, events[0])
    np.testing.assert_array_equal(arrays['image_front'], expected)
    np.testing.assert_array_equal(arrays['state'], obs['state'])
    assert events[1]['result']['actions'] == [['nan', 'inf']]
    assert all(name in meta['index_sha256'] for name in ('events.jsonl','samples.jsonl'))
    assert verify_archive(writer.path)['valid']


def test_annotations_keep_three_outcomes_raw_data_and_revision_history(tmp_path):
    paths = []
    for quality in ('success', 'suboptimal', 'failure'):
        writer = recorder(tmp_path)
        writer.observation(observation(), 90, {}, request_id=1)
        writer.finish('manual_pause')
        raw = (writer.path/'rollout.json').read_bytes()
        annotate(writer.path, quality, quality+' notes', expected_revision=0)
        assert (writer.path/'rollout.json').read_bytes() == raw
        assert read_rollout(writer.path)['quality'] == quality
        paths.append(writer.path)
    annotation = annotate(paths[0], 'failure', 'reassessed', expected_revision=1)
    assert annotation['revision'] == 2 and len(annotation['history']) == 2
    assert annotation['history'][0]['quality'] == 'success'
    with pytest.raises(ValueError, match='其他窗口'):
        annotate(paths[0], 'success', expected_revision=1)
    with pytest.raises(ValueError, match='只能'):
        annotate(paths[0], 'discard')
    assert len(list_rollouts(tmp_path)) == 3
    output = tmp_path/'manifest.jsonl'
    assert export_manifest(tmp_path, output) == 3
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert {row['quality'] for row in rows} == {'suboptimal','failure'}
    assert all(row['reward'] is None for row in rows)
    assert all(path.exists() for path in paths)


def test_active_abandoned_and_incomplete_records_remain_distinct_from_outcome(tmp_path):
    active = recorder(tmp_path)
    assert read_rollout(active.path)['status'] == 'recording'
    with pytest.raises(ValueError, match='完成保存'):
        annotate(active.path, 'success')
    active.finish('rpc_cleanup_failed', motion_cleanup_complete=False)
    annotate(active.path, 'failure')
    assert not read_rollout(active.path)['data_complete']
    unlabelled = recorder(tmp_path)
    unlabelled.finish('time_limit')
    abandoned = recorder(tmp_path)
    abandoned.finish('normal')
    meta = json.loads((abandoned.path/'rollout.json').read_text())
    meta['status'] = 'recording'
    (abandoned.path/'rollout.json').write_text(json.dumps(meta))
    assert read_rollout(abandoned.path)['status'] == 'interrupted'
    annotate(abandoned.path, 'failure')
    assert export_manifest(tmp_path, tmp_path/'manifest.jsonl') == 0
    assert len(list_rollouts(tmp_path)) == 3


def test_disk_error_preserves_archive_and_notifies_controller(tmp_path, monkeypatch):
    errors = []
    notified = threading.Event()
    def failure(reason):
        errors.append(reason); notified.set()
    writer = recorder(tmp_path, on_error=failure)
    def broken(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(np, 'savez_compressed', broken)
    writer.observation(observation(), 90, {})
    assert notified.wait(2)
    writer.finish('recording_error')
    meta = read_rollout(writer.path)
    assert meta['status'] == 'incomplete' and not meta['data_complete']
    assert len(errors) == 1 and 'disk full' in errors[0]
    annotate(writer.path, 'failure')
    assert export_manifest(tmp_path, tmp_path/'manifest.jsonl') == 0


def test_queue_overflow_never_silently_drops_data_or_blocks_sensor(tmp_path, monkeypatch):
    release = threading.Event()
    original = RolloutRecorder._write
    def stalled(self):
        self.ready.set()
        release.wait(2)
        original(self)
    monkeypatch.setattr(RolloutRecorder, '_write', stalled)
    writer = recorder(tmp_path, queue_size=1)
    assert writer.event('first')
    tick = time.monotonic()
    assert not writer.event('second')
    assert time.monotonic()-tick < .1 and '队列已满' in writer.error
    release.set()
    writer.finish('recording_error')
    meta = read_rollout(writer.path)
    assert meta['status'] == 'incomplete'
    metrics = meta['writer_metrics']
    assert metrics['queue_peak'] == 1 and metrics['queue_full'] == 1
    assert metrics['enqueued'] == metrics['dequeued'] == 1


def test_archive_paths_and_corrupt_observation_are_rejected(tmp_path):
    writer = recorder(tmp_path)
    writer.observation(observation(), 90, {})
    writer.finish('manual_pause')
    event = next(iter_events(writer.path))
    path = writer.path/event['path']
    path.write_bytes(path.read_bytes() + b'corruption')
    with pytest.raises(ValueError, match='校验失败'):
        load_observation(writer.path, event)
    with pytest.raises(ValueError, match='越出'):
        contained(writer.path, '../outside.npz')


def test_rollout_review_can_replay_relabel_filter_and_export(tmp_path, monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_inference.rollout_gui import RolloutDialog
    app = W.QApplication.instance() or W.QApplication([])
    writer = recorder(tmp_path)
    writer.observation(observation(), 90, {}, request_id=1)
    writer.finish('manual_pause')
    dialog = RolloutDialog(tmp_path, selected=str(writer.path))
    dialog.show()
    deadline = time.monotonic() + 3
    while not dialog.observations and time.monotonic() < deadline:
        app.processEvents(); time.sleep(.005)
    assert dialog.observations and dialog.play.isEnabled()
    assert not dialog.cameras['front'].image.pixmap().isNull()
    dialog.quality.setCurrentIndex(dialog.quality.findData('failure'))
    dialog.notes.setText('Dropped the cloth.')
    dialog.save_label()
    assert read_rollout(writer.path)['quality'] == 'failure'
    assert read_rollout(writer.path)['annotation']['notes'] == 'Dropped the cloth.'
    dialog.filter.setCurrentIndex(dialog.filter.findData('unlabelled'))
    assert not dialog.rows
    assert read_rollout(writer.path)['quality'] == 'failure'
    dialog.filter.setCurrentIndex(dialog.filter.findData('failure'))
    assert len(dialog.rows) == 1
    output = tmp_path/'dataset.jsonl'
    monkeypatch.setattr(W.QFileDialog,'getSaveFileName',lambda *a: (str(output), ''))
    dialog.export()
    assert json.loads(output.read_text())['quality'] == 'failure'
    dialog.close()


def test_motion_batched_sdk_events_do_not_hide_the_response_in_text_buffers():
    from x1_inference.motion import MotionProcess
    read_fd, write_fd = os.pipe()
    stdout = os.fdopen(read_fd, 'r')
    motion = MotionProcess()
    motion.process = SimpleNamespace(stdout=stdout)
    captured = []
    motion.on_event = captured.append
    try:
        frames = [dict(event='joint_ack', side='left', target=[0]*6),
                  dict(event='gripper_rate_skipped', side='left'),
                  dict(applied=dict(left=[0]*6))]
        os.write(write_fd, ''.join(json.dumps(item)+'\n' for item in frames).encode())
        assert motion._read(.3, threading.Event()) == frames[-1]
        assert captured == frames[:2]
    finally:
        os.close(write_fd); stdout.close()


def test_motion_close_keeps_late_acknowledgments_after_cancellation():
    from x1_inference.motion import MotionProcess
    read_fd, write_fd = os.pipe()
    stdout = os.fdopen(read_fd, 'r')
    motion = MotionProcess()
    ack = dict(event='joint_ack', side='right', target=[0]*6, context=dict(request_id=3, step_index=1))
    os.write(write_fd, (json.dumps(ack)+'\n').encode()); os.close(write_fd)
    motion.process = SimpleNamespace(stdout=stdout, poll=lambda:0, wait=lambda **kwargs:0)
    captured = []
    motion.on_event = captured.append
    try:
        motion.close()
        assert captured == [ack] and motion.process is None
    finally:
        stdout.close()


def test_full_queue_is_bounded_and_marks_incomplete(tmp_path, monkeypatch):
    original = RolloutRecorder._write
    release = threading.Event()
    def stalled(self):
        self.ready.set()
        release.wait(2)
        original(self)
    monkeypatch.setattr(RolloutRecorder, '_write', stalled)
    writer = recorder(tmp_path, queue_size=1)
    assert writer.event('first')
    assert not writer.event('second')
    assert '队列' in writer.error
    release.set()
    writer.finish('recording_error')
    assert read_rollout(writer.path)['status'] == 'incomplete'


def test_observation_corruption_and_escaped_paths_are_rejected(tmp_path):
    writer = recorder(tmp_path)
    writer.observation(observation(), 90, {})
    writer.finish('normal')
    event = next(iter_events(writer.path))
    (writer.path / event['path']).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='校验'):
        load_observation(writer.path, event)
    assert not verify_archive(writer.path)['valid']
    with pytest.raises(ValueError, match='越出'):
        contained(writer.path, '../external.npz')


def test_corrupt_index_cannot_be_published_as_training_manifest(tmp_path):
    writer = recorder(tmp_path)
    writer.event('run_end')
    writer.finish('manual_pause')
    annotate(writer.path, 'failure')
    (writer.path/'events.jsonl').write_text('{}\n')
    assert not verify_archive(writer.path, payloads=False)['valid']
    output = tmp_path/'manifest.jsonl'
    output.write_text('old manifest\n')
    with pytest.raises(ValueError, match='校验'):
        export_manifest(tmp_path, output)
    assert output.read_text() == 'old manifest\n'
    raw = (writer.path/'rollout.json').read_bytes()
    with pytest.raises(ValueError, match='覆盖原始'):
        export_manifest(tmp_path, writer.path/'rollout.json')
    assert (writer.path/'rollout.json').read_bytes() == raw


def test_trash_moves_only_selected_archive_and_preserves_other_records(tmp_path):
    import shutil
    first, second = recorder(tmp_path), recorder(tmp_path)
    first.finish('normal'); second.finish('normal')
    annotate(first.path, 'failure', 'Keep annotation with archived data.')
    destination = tmp_path/'.trash-test'/first.path.name
    destination.parent.mkdir()
    def move(path):
        shutil.move(path, destination)
        return True, str(destination)
    identity = (first.path.stat().st_dev, first.path.stat().st_ino)
    assert trash_rollout(tmp_path, first.path, move, expected_identity=identity) == str(destination)
    assert not first.path.exists() and second.path.exists()
    assert read_rollout(destination)['quality'] == 'failure'
    assert len(list_rollouts(tmp_path)) == 1


@pytest.mark.parametrize('status', ['recording', 'incomplete'])
def test_trash_refuses_active_writer_even_if_status_says_incomplete(tmp_path, status):
    writer = recorder(tmp_path)
    meta = json.loads((writer.path/'rollout.json').read_text())
    meta['status'] = status
    (writer.path/'rollout.json').write_text(json.dumps(meta))
    def unexpected(path):
        pytest.fail('Active rollout must not reach filesystem deletion')
    try:
        with pytest.raises(ValueError, match='正在录制'):
            trash_rollout(tmp_path, writer.path, unexpected)
        assert read_rollout(writer.path)['recording_active']
    finally:
        writer.finish('test_end')


def test_trash_failure_preserves_data_and_releases_locks(tmp_path):
    writer = recorder(tmp_path)
    writer.finish('normal')
    raw = (writer.path/'rollout.json').read_bytes()
    with pytest.raises(OSError, match='未删除'):
        trash_rollout(tmp_path, writer.path, lambda path:(False, ''))
    assert (writer.path/'rollout.json').read_bytes() == raw
    annotate(writer.path, 'success')
    assert read_rollout(writer.path)['quality'] == 'success'


def test_trash_refuses_outside_root_symlinks_and_replaced_selection(tmp_path):
    root = tmp_path/'archive'
    writer = recorder(root)
    writer.finish('normal')
    def unexpected(path):
        pytest.fail('Invalid selection must not reach deletion')
    with pytest.raises(ValueError, match='当前数据目录'):
        trash_rollout(root, root, unexpected)
    with pytest.raises(ValueError, match='当前数据目录'):
        trash_rollout(tmp_path/'other', writer.path, unexpected)
    linked = root/'rollout_link'
    linked.symlink_to(writer.path, target_is_directory=True)
    with pytest.raises(ValueError, match='符号链接'):
        trash_rollout(root, linked, unexpected)
    with pytest.raises(ValueError, match='已改变'):
        trash_rollout(root, writer.path, unexpected, expected_identity=(-1, -1))
    assert writer.path.exists()


def pump_until(app, predicate):
    deadline = time.monotonic()+3
    while not predicate() and time.monotonic()<deadline:
        app.processEvents(); time.sleep(.005)
    assert predicate()


def test_management_details_and_confirmed_delete_refresh_selection(tmp_path, monkeypatch):
    import shutil
    from PyQt5 import QtCore, QtWidgets as W
    from x1_inference.rollout_gui import RolloutDialog
    app = W.QApplication.instance() or W.QApplication([])
    first, second = recorder(tmp_path), recorder(tmp_path)
    first.observation(observation(), 90, {}, request_id=1)
    first.sample(dict(stream='camera/head', source_timestamp_ns=90, aligned_timestamp_ns=90, suffix='.jpg'), b'raw camera bytes')
    first.event('sdk_event', event='joint_ack', side='right', target=[0]*6)
    first.event('prediction_rejected', request_id=2, reason='NaN')
    first.finish('manual_pause'); second.finish('manual_pause')
    dialog = RolloutDialog(tmp_path, selected=str(first.path))
    dialog.show()
    pump_until(app, lambda: 'MiB' in dialog.data_summary.text())
    assert '原图 1' in dialog.data_summary.text()
    assert '关节回执 1' in dialog.data_summary.text() and '拒绝 1' in dialog.data_summary.text()
    confirmations=[]
    def confirm(*args):
        confirmations.append(args[2]);return W.QMessageBox.Yes
    monkeypatch.setattr(W.QMessageBox, 'question', confirm)
    destination = tmp_path/'.trash-test'/first.path.name
    destination.parent.mkdir()
    def move(path):
        shutil.move(path, destination);return True,str(destination)
    monkeypatch.setattr(QtCore.QFile, 'moveToTrash', move)
    dialog.delete_selected()
    pump_until(app, lambda:not dialog.deleting)
    assert confirmations and str(first.path) in confirmations[0]
    assert len(dialog.rows)==1 and dialog.selected_path==str(second.path)
    assert not first.path.exists() and destination.exists() and second.path.exists()
    assert '回收站' in dialog.feedback.text()
    dialog.close()


@pytest.mark.parametrize('response', ['cancel', 'trash_failure'])
def test_management_cancel_or_trash_failure_keeps_record(tmp_path, monkeypatch, response):
    from PyQt5 import QtCore, QtWidgets as W
    from x1_inference.rollout_gui import RolloutDialog
    app = W.QApplication.instance() or W.QApplication([])
    writer = recorder(tmp_path); writer.finish('normal')
    dialog = RolloutDialog(tmp_path, selected=str(writer.path))
    monkeypatch.setattr(W.QMessageBox, 'question', lambda *a:W.QMessageBox.No if response=='cancel' else W.QMessageBox.Yes)
    warnings=[]
    monkeypatch.setattr(W.QMessageBox, 'warning', lambda *a:warnings.append(a[2]))
    attempts=[]
    monkeypatch.setattr(QtCore.QFile, 'moveToTrash', lambda path:attempts.append(path) or (False,''))
    dialog.delete_selected()
    pump_until(app, lambda:not dialog.deleting)
    assert writer.path.exists() and len(dialog.rows)==1
    if response=='cancel':
        assert not attempts and not warnings
    else:
        assert attempts and warnings and '删除失败' in dialog.feedback.text()
    dialog.close()


def test_management_active_record_cannot_open_delete_confirmation(tmp_path, monkeypatch):
    from PyQt5 import QtWidgets as W
    from x1_inference.rollout_gui import RolloutDialog
    app=W.QApplication.instance() or W.QApplication([])
    writer=recorder(tmp_path)
    dialog=RolloutDialog(tmp_path,selected=str(writer.path))
    assert not dialog.delete_btn.isEnabled()
    monkeypatch.setattr(W.QMessageBox,'question',lambda *a:pytest.fail('Active records cannot be deleted'))
    warnings=[]
    monkeypatch.setattr(W.QMessageBox,'warning',lambda *a:warnings.append(a[2]))
    dialog.delete_selected()
    assert warnings and '正在录制' in warnings[0] and writer.path.exists()
    writer.finish('test_end');dialog.close()

@pytest.mark.parametrize('partial',[False,True])
def test_rollout_review_opens_separate_editor_for_selected_archive(tmp_path, monkeypatch, partial):
    from PyQt5 import QtWidgets as W
    from x1_inference import rollout_gui

    app = W.QApplication.instance() or W.QApplication([])
    writer = recorder(tmp_path)
    if partial:
        writer.fail('模拟保存不完整')
    writer.finish('manual_pause')
    calls = []
    monkeypatch.setattr(rollout_gui, 'launch_editor', lambda *args, **kwargs: calls.append((args, kwargs)))
    dialog = rollout_gui.RolloutDialog(tmp_path, selected=str(writer.path))
    dialog.open_editor()
    assert calls == [((str(tmp_path), str(writer.path)), {'rollout': True})]
    dialog.close()
    app.processEvents()


def test_camera_chunk_rotation_metrics_and_payload_validation(tmp_path, monkeypatch):
    from x1_inference import rollout

    monkeypatch.setattr(rollout, 'IMAGE_CHUNK_BYTES', 8)
    monkeypatch.setattr(rollout, 'CHECKPOINT_SECONDS', 60)
    writer = recorder(tmp_path)
    for index, payload in enumerate((b'abcd', b'efgh', b'ijk')):
        assert writer.sample(dict(stream='camera/head', aligned_timestamp_ns=index+1, suffix='.png'), payload)
    writer.observation(observation(), 90, {})
    writer.finish('manual_pause')
    rows = [json.loads(line) for line in (writer.path/'samples.jsonl').read_text().splitlines()]
    assert rows[0]['path'] == rows[1]['path'] != rows[2]['path']
    assert [row['offset'] for row in rows] == [0, 4, 0]
    assert [load_sample_payload(writer.path,row) for row in rows] == [b'abcd', b'efgh', b'ijk']
    assert verify_archive(writer.path)['valid']
    meta = read_rollout(writer.path)
    assert meta['sensor_payload_layout'] == 'chunked_v1'
    metrics = meta['writer_metrics']
    assert metrics['enqueued'] == metrics['dequeued'] == 4
    assert metrics['timing']['image_write']['calls'] == 3
    assert metrics['timing']['image_sync']['calls'] == 2
    assert metrics['timing']['observation_compress']['calls'] == 1
    snapshots = [json.loads(line) for line in (writer.path/'writer_metrics.jsonl').read_text().splitlines()]
    assert snapshots[-1]['dequeued_per_s'] > 0 and snapshots[-1]['queue_depth'] == 0

    chunk_path = writer.path/rows[0]['path']
    chunk_path.write_bytes(b'abcd')
    assert load_sample_payload(writer.path,rows[0]) == b'abcd'
    assert not verify_archive(writer.path)['valid']

    legacy = writer.path/'images'/'old.jpg'
    legacy.write_bytes(b'original')
    row = dict(path='images/old.jpg', bytes=8, sha256=hashlib.sha256(b'original').hexdigest())
    assert load_sample_payload(writer.path,row) == b'original'


def test_image_checkpoint_is_readable_while_writer_is_idle(tmp_path, monkeypatch):
    from x1_inference import rollout

    monkeypatch.setattr(rollout, 'CHECKPOINT_SECONDS', .02)
    writer = recorder(tmp_path)
    try:
        writer.sample(dict(stream='camera/head', aligned_timestamp_ns=1), b'original frame')
        deadline = time.monotonic() + 3
        diagnostics = writer.path/'writer_metrics.jsonl'

        def synced_snapshot():
            # fsync now completes on its own thread; a later snapshot reports it.
            for line in diagnostics.read_text().splitlines():
                snapshot = json.loads(line)
                if snapshot['timing'].get('image_sync', {}).get('calls') == 1:
                    return snapshot
            return None
        while synced_snapshot() is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert writer.thread.is_alive() and not writer.closed
        row = json.loads((writer.path/'samples.jsonl').read_text())
        assert load_sample_payload(writer.path,row) == b'original frame'
        snapshot = synced_snapshot()
        assert snapshot is not None, 'idle checkpoint was never made durable'
        assert snapshot['queue_depth'] == 0 and snapshot['queue_peak'] == 1
    finally:
        writer.finish('manual_pause')


def _fill(writer, count, *, seconds):
    """Submit ``count`` small records spread over ``seconds`` like the live sensor stream."""
    start = time.monotonic()
    for index in range(count):
        if not writer.event('sensor_like', index=index):
            return index
        lag = start + seconds * (index + 1) / count - time.monotonic()
        if lag > 0:
            time.sleep(lag)
    return count


def test_slow_fsync_does_not_stall_ingestion(tmp_path, monkeypatch):
    """Regression for a recorded live rollout: a 247+163 ms fsync spike overflowed a 0.24 s queue."""
    from x1_inference import rollout

    real_fsync = os.fsync

    def slow_fsync(fd):
        time.sleep(.4)
        real_fsync(fd)
    monkeypatch.setattr(rollout, 'CHECKPOINT_SECONDS', .05)
    writer = recorder(tmp_path, queue_size=300)
    monkeypatch.setattr(os, 'fsync', slow_fsync)
    # ~2,500 records/s for 1.2 s: a writer blocked 0.4 s per fsync would need ~1,000 slots.
    assert _fill(writer, 3000, seconds=1.2) == 3000
    monkeypatch.setattr(os, 'fsync', real_fsync)
    writer.finish('manual_pause')
    meta = read_rollout(writer.path)
    assert meta['data_complete'], meta['recording_error']
    metrics = meta['writer_metrics']
    assert metrics['queue_full'] == 0 and metrics['queue_peak'] < 300
    assert metrics['enqueued'] == metrics['dequeued'] == 3000
    assert metrics['sync_pending'] == 0 and metrics['sync_coalesced'] > 0
    assert len(list(iter_events(writer.path))) == 3000
    assert verify_archive(writer.path)['valid']


def test_stalled_fsync_fails_the_recording(tmp_path, monkeypatch):
    from x1_inference import rollout

    release = threading.Event()
    real_fsync = os.fsync
    calls = []

    def stuck_fsync(fd):
        calls.append(fd)
        release.wait(5)
        real_fsync(fd)
    monkeypatch.setattr(rollout, 'CHECKPOINT_SECONDS', .02)
    monkeypatch.setattr(rollout, 'SYNC_STALL_SECONDS', .2)
    errors = []
    writer = RolloutRecorder(tmp_path, dict(mode='live'), errors.append, min_free_gb=0)
    monkeypatch.setattr(os, 'fsync', stuck_fsync)
    try:
        writer.event('first')
        deadline = time.monotonic() + 3
        while not writer.error and time.monotonic() < deadline:
            time.sleep(.01)
        assert '磁盘同步' in writer.error and calls
    finally:
        release.set()
        monkeypatch.setattr(os, 'fsync', real_fsync)
        writer.finish('recording_error')
    assert read_rollout(writer.path)['status'] == 'incomplete'
    deadline = time.monotonic() + 2
    while not errors and time.monotonic() < deadline:
        time.sleep(.01)
    assert errors and '磁盘同步' in errors[0]


def test_fsync_error_fails_the_recording(tmp_path, monkeypatch):
    from x1_inference import rollout

    def broken(fd):
        raise OSError(5, 'Input/output error')
    real_fsync = os.fsync
    monkeypatch.setattr(rollout, 'CHECKPOINT_SECONDS', .02)
    writer = recorder(tmp_path)
    monkeypatch.setattr(os, 'fsync', broken)
    writer.event('first')
    deadline = time.monotonic() + 3
    while not writer.error and time.monotonic() < deadline:
        time.sleep(.01)
    monkeypatch.setattr(os, 'fsync', real_fsync)  # finish() must still persist rollout.json
    writer.finish('recording_error')
    meta = read_rollout(writer.path)
    assert meta['status'] == 'incomplete' and 'fsync 失败' in meta['recording_error']


def test_queue_byte_budget_is_enforced(tmp_path, monkeypatch):
    original = RolloutRecorder._write
    release = threading.Event()

    def stalled(self):
        self.ready.set()
        release.wait(2)
        original(self)
    monkeypatch.setattr(RolloutRecorder, '_write', stalled)
    writer = recorder(tmp_path, queue_bytes=10)
    assert writer.sample(dict(stream='camera/head', aligned_timestamp_ns=1), b'123456')
    assert not writer.sample(dict(stream='camera/head', aligned_timestamp_ns=2), b'123456')
    assert '队列已满' in writer.error
    release.set()
    writer.finish('recording_error')
    meta = read_rollout(writer.path)
    assert meta['status'] == 'incomplete'
    assert meta['writer_metrics']['queue_bytes_peak'] == 6 and meta['writer_metrics']['queue_bytes'] == 0
