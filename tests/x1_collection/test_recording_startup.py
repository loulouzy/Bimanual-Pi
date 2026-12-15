"""Startup lock contention and deadline accounting, without robot connections."""
import json
import threading
import time
from types import SimpleNamespace

import pytest

from x1_data_collection.collector import Collector
from x1_data_collection.core import EpisodeWriter
from x1_data_collection.storage import EpisodeReader
from x1_data_collection.tasks import SODA_WATER_TASKS
from test_camera_gaps import capture,tick


def test_task_routes_new_recordings_and_saved_prompts(capture,tmp_path,monkeypatch):
    collector,_,base,_=capture
    monkeypatch.setattr('x1_data_collection.collector.time',
                        SimpleNamespace(time_ns=lambda:base,monotonic=time.monotonic))
    collector.stop_episode('unusable', 'start routing test')
    root = tmp_path/'soda_water'
    collector.config['output_root'] = str(root)
    for task in (SODA_WATER_TASKS['both'], 'Pour the soda water into the cup using one arm.'):
        collector.start_episode(task,('left',))
        path = collector.writer.path
        collector.stop_episode('unusable', 'end routing test')
        meta = json.loads((path/'episode.json').read_text())
        assert path.parent == root and meta['task'] == task
        assert meta['config']['output_root'] == str(root)


@pytest.mark.parametrize('late,expected_missed',[(0.,0),(.02,0),(.12,3)])
def test_actual_clock_loop_reanchors_after_startup_and_counts_only_missed_deadlines(monkeypatch,late,expected_missed):
    import x1_data_collection.collector as module
    clock=SimpleNamespace(value=0.)
    base=1_800_000_000_000_000_000
    fake_time=SimpleNamespace(monotonic=lambda:clock.value,time_ns=lambda:base+round(clock.value*1e9))
    monkeypatch.setattr(module,'time',fake_time)
    calls=[]
    class Stop:
        done=False;waits=0
        def is_set(self):return self.done
        def wait(self,delay):
            self.waits+=1
            clock.value+=delay+(late if self.waits==2 else 0)
            return self.done
    class Lock:
        first=True
        def __enter__(self):
            if self.first:
                clock.value+=.1  # startup holds the lock for 100 ms
                self.first=False
        def __exit__(self,*args):pass
    collector=Collector.__new__(Collector)
    collector.config={'fps':30};collector.stop_event=Stop();collector.lock=Lock();collector.writer=object()
    def sample(now,mono,**kwargs):
        calls.append(dict(now=now,mono=mono,**kwargs))
        if len(calls)==3:collector.stop_event.done=True
    collector._sample_once=sample
    collector._sample()
    assert calls[0]['now']==base+round((.1+1/30)*1e9)
    assert calls[0]['scheduler_missed']==0
    assert calls[1]['scheduler_missed']==expected_missed
    assert calls[1]['now']-calls[0]['now']==pytest.approx((1/30+late)*1e9,abs=1)
    assert len(calls)==3  # no fabricated catch-up frames


def test_direct_tick_reads_wall_clock_after_acquiring_lock(capture):
    c,writer,base,feed=capture
    entered=threading.Event();captured=[]
    original=c.store.frame
    def frame(now,sides):
        captured.append(now)
        return original(now,sides)
    c.store.frame=frame
    def sample():
        entered.set();c._sample_once()
    with c.lock:
        thread=threading.Thread(target=sample);thread.start();assert entered.wait(1)
        time.sleep(.08)
        released_ns=time.time_ns()
    thread.join(2)
    assert not thread.is_alive()
    assert captured[-1]>=released_ns-round(c.config['alignment_delay_s']*1e9)
    assert c.last_tick>=released_ns


def test_disk_preparation_does_not_publish_writer_or_block_ingestion(capture,monkeypatch):
    import x1_data_collection.collector as module
    c,old,base,feed=capture
    c.stop_episode('unusable','prepare another episode')
    entered=threading.Event();release=threading.Event();errors=[]
    def slow_writer(*args,**kwargs):
        entered.set();assert release.wait(2)
        return EpisodeWriter(*args,**kwargs)
    monkeypatch.setattr(module,'EpisodeWriter',slow_writer)
    def start():
        try:c.start_episode('Test startup preparation',('left',))
        except Exception as exc:errors.append(exc)
    thread=threading.Thread(target=start);thread.start()
    try:
        assert entered.wait(1)
        assert c.starting and c.writer is None
        acquired=c.lock.acquire(timeout=.1)
        assert acquired
        c.lock.release()
        feed(1)
    finally:
        release.set();thread.join(3)
    assert not errors and c.writer is not None and not c.starting
    assert c.writer.ready_event.is_set()
    assert c.writer.meta['startup']['ready_ns']>=c.writer.meta['startup']['requested_ns']
    assert c.writer.frame_count==0


def test_stop_during_preparation_cancels_unpublished_writer(capture,monkeypatch):
    import x1_data_collection.collector as module
    c,old,base,feed=capture
    c.stop_episode('unusable','prepare another episode')
    entered=threading.Event();release=threading.Event();writers=[];errors=[]
    def slow_writer(*args,**kwargs):
        entered.set();assert release.wait(2)
        writer=EpisodeWriter(*args,**kwargs);writers.append(writer)
        return writer
    monkeypatch.setattr(module,'EpisodeWriter',slow_writer)
    def start():
        try:c.start_episode('Test cancellation during preparation',('left',))
        except Exception as exc:errors.append(str(exc))
    thread=threading.Thread(target=start);thread.start();assert entered.wait(1)
    c.stop_episode('unusable','cancel startup')
    release.set();thread.join(3)
    assert not thread.is_alive() and c.writer is None and not c.starting
    assert errors and '取消' in errors[0]
    assert not writers[0].thread.is_alive()
    meta=json.loads((writers[0].path/'episode.json').read_text())
    assert meta['status']=='complete' and not meta['usable'] and meta['frames']==0


def test_real_runtime_gap_is_audited_and_still_fails_quality(capture):
    c,writer,base,feed=capture
    now=feed(3)
    c._sample_once(now,100.1,scheduler_missed=2,scheduled_mono=100.+1/30)
    for index in range(4,40):tick(c,feed,index)
    result=c.stop_episode()
    assert result['skipped_frames']==2 and not result['usable']
    with EpisodeReader(writer.path) as reader:
        gaps=[event for event in reader.rows('event') if event['stream']=='recording/scheduler_gap']
    assert len(gaps)==1 and gaps[0]['missed_frames']==2
    assert gaps[0]['delay_s']==pytest.approx(2/30)


def test_simultaneous_manual_stop_and_sampling_failure_do_not_deadlock(capture):
    c,writer,base,feed=capture
    entered=threading.Event();release=threading.Event()
    def frame(*args):
        entered.set();assert release.wait(2)
        raise ValueError('simulated feedback failure')
    c.store.frame=frame
    def sample():
        with c.lock:
            reason=c._sample_once(base+33_333_333,100.033,defer_stop=True)
        if reason is not None:c.stop_episode('unusable',reason,expected_writer=writer)
    sampling=threading.Thread(target=sample);sampling.start();assert entered.wait(1)
    stopping=threading.Thread(target=lambda:c.stop_episode('unusable','manual stop'));stopping.start()
    release.set();sampling.join(3);stopping.join(3)
    assert not sampling.is_alive() and not stopping.is_alive()
    assert c.writer is None and not writer.thread.is_alive()


def test_writer_initialization_failure_never_publishes_recording(capture,monkeypatch):
    import x1_data_collection.collector as module
    c,old,base,feed=capture
    c.stop_episode('unusable','prepare another episode')
    writers=[]
    def failed_writer(*args,**kwargs):
        writer=EpisodeWriter(*args,**kwargs);writers.append(writer)
        def wait_ready():
            raise ValueError('simulated disk initialization failure')
        writer.wait_ready=wait_ready
        return writer
    monkeypatch.setattr(module,'EpisodeWriter',failed_writer)
    with pytest.raises(ValueError,match='disk initialization failure'):
        c.start_episode('Test failed preparation',('left',))
    assert c.writer is None and not c.starting and not writers[0].thread.is_alive()
    meta=json.loads((writers[0].path/'episode.json').read_text())
    assert meta['status']=='complete' and not meta['usable']


def test_late_failure_from_previous_episode_cannot_stop_new_episode(capture):
    c,old,base,feed=capture
    c.stop_episode('unusable','prepare another episode')
    c.start_episode('Test episode identity fence',('left',))
    active=c.writer;generation=c.start_generation
    c.stop_episode('unusable','late previous failure',expected_writer=old)
    assert c.writer is active and c.start_generation==generation
