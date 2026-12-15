import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from test_trajectory_editor import make_waiting_episode
from x1_data_collection.core import atomic_json
from x1_data_collection.export_edited import build_plan, export_reviewed, _export_dataset
from x1_data_collection.trajectory_editor import import_episode, setup_editor

setup_editor()
from pi05_piper.feedback.bundle import ReplayBundle, AnnotationStore
from pi05_piper.feedback.editing import remove_range


@pytest.fixture(params=['legacy_files','mcap_zstd'])
def edited(tmp_path,request):
    source = make_waiting_episode(tmp_path,storage_format=request.param)
    meta = json.loads((source/'episode.json').read_text())
    meta.update(usable=True,outcome='success')
    atomic_json(source/'episode.json',meta)
    root = tmp_path/'replays'
    replay = import_episode(source,root/'test')
    bundle = ReplayBundle(replay)
    store = AnnotationStore(bundle)
    a = store.load()
    edit = remove_range(bundle,a['edit'],int(bundle.times[30]),int(bundle.times[60]))
    a = store.save(a['segments'],a['revision'],edit=edit)
    a.update(reviewed=True,task_prompt='Pour the soda water into the cup using both arms.')
    atomic_json(store.path,a)
    # The editor cache can be missing/stale; the saved timeline is authoritative.
    (replay/'saved_data').mkdir()
    (replay/'saved_data'/'stale.txt').write_text('old uncut version')
    return source,root,replay,store


def test_plan_uses_latest_reviewed_ranges_without_original_duplicate(edited):
    source,root,replay,store = edited
    plan = build_plan(source.parent,root)
    assert (plan['source_episodes'],plan['output_episodes'],plan['source_frames'],plan['selected_frames']) == (1,2,96,66)
    assert [(c['first'],c['stop']) for c in plan['projects'][0]['clips']] == [(0,30),(60,96)]
    assert plan['projects'][0]['task'] == 'Pour the soda water into the cup using both arms.'
    a = store.load()
    a['reviewed'] = False
    atomic_json(store.path,a)
    with pytest.raises(ValueError,match='没有已审阅'):
        build_plan(source.parent,root)


@pytest.mark.parametrize('storage',['video','image'])
def test_only_selected_cameras_actions_states_and_timestamps_reach_lerobot(edited,tmp_path,monkeypatch,storage):
    source,root,replay,store = edited
    plan = build_plan(source.parent,root)
    dataset = SimpleNamespace(frames=[],episodes=[],stopped=False)
    def add(frame):
        dataset.frames.append(frame)
    def save():
        dataset.episodes.append(len(dataset.frames))
    dataset.add_frame = add
    dataset.save_episode = save
    dataset.stop_image_writer = lambda:setattr(dataset,'stopped',True)
    dataset.create_hf_dataset = lambda:None
    module = ModuleType('lerobot.common.datasets.lerobot_dataset')
    module.CODEBASE_VERSION = 'v2.1'
    created = {}
    def create(**kwargs):
        created.update(kwargs)
        return dataset
    module.LeRobotDataset = SimpleNamespace(create=create)
    monkeypatch.setitem(sys.modules,'lerobot.common.datasets.lerobot_dataset',module)
    datasets = ModuleType('datasets')
    datasets.__version__ = '3.6.0'
    monkeypatch.setitem(sys.modules,'datasets',datasets)
    mapping = _export_dataset(plan,tmp_path/'dataset','local/test',32,lambda *args,**kwargs:None,storage)
    assert created['use_videos'] == (storage == 'video')
    assert all(created['features']['observation.images.'+name]['dtype'] == storage for name in ('front','left','right'))
    assert dataset.episodes == [30,66] and dataset.stopped
    bundle = ReplayBundle(replay)
    indices = list(range(30))+list(range(60,96))
    for frame,index in zip(dataset.frames,indices):
        np.testing.assert_array_equal(frame['action'],bundle.data['action'][index].astype(np.float32))
        np.testing.assert_array_equal(frame['observation.state'],bundle.data['state'][index].astype(np.float32))
        assert frame['source_timestamp_ns'][0] == bundle.times[index]
        assert frame['task'] == plan['projects'][0]['task']
        assert all(frame['observation.images.'+name].shape == (32,32,3) for name in ('front','left','right'))
    assert [m['source_frame_range'] for m in mapping] == [[0,30],[60,96]]


def test_conversion_rejects_changed_review_and_never_publishes_partial_data(edited,tmp_path,monkeypatch):
    source,root,replay,store = edited
    plan = build_plan(source.parent,root)
    before = (source/'episode.json').read_bytes()
    def change_during_write(plan,stage,*args):
        stage.mkdir()
        (stage/'partial').write_text('incomplete')
        a = store.load()
        a['task_prompt'] = 'Changed task'
        atomic_json(store.path,a)
        return []
    monkeypatch.setattr('x1_data_collection.export_edited._export_dataset',change_during_write)
    monkeypatch.setattr('x1_data_collection.export_edited.verify_dataset',lambda *args:{})
    target = tmp_path/'converted'
    with pytest.raises(ValueError,match='工程已改变'):
        export_reviewed(plan,target)
    assert not target.exists() and not list(tmp_path.glob('.converted.build-*'))
    assert (source/'episode.json').read_bytes() == before
