import hashlib
import json
from pathlib import Path

from x1_data_collection.core import TASK_INSTRUCTIONS_EN
from x1_data_collection.statistics import collection_statistics
from test_console_parity import app, window

BOTH_TASK = TASK_INSTRUCTIONS_EN[0]
SINGLE_TASK = 'Pour the soda water into the cup using one arm.'


def write_episode(root,name,task,usable=True,status='complete',outcome='success'):
    path = root/name
    path.mkdir(parents=True)
    (path/'episode.json').write_text(json.dumps(dict(schema='x1_bimanual_v1',status=status,
        usable=usable,outcome=outcome,task=task,sides=['left','right'])))
    return path


def write_override(replays,name,source,prompt,segments=None,edit=None):
    path = replays/name
    path.mkdir(parents=True)
    raw = json.dumps(dict(source_root=str(source),signal_contract=dict(kind='x1_joint_rad_gripper_ratio_v1'))).encode()
    (path/'bundle.json').write_bytes(raw)
    (path/'annotations.json').write_text(json.dumps(dict(task_prompt=prompt,segments=segments or [],edit=edit or {},
        bundle_sha256=hashlib.sha256(raw).hexdigest())))
    return path/'annotations.json'


def test_counts_all_completed_recordings_without_200_limit_or_dimension_inference(tmp_path):
    root = tmp_path/'data'
    prompts = (BOTH_TASK, SINGLE_TASK)
    for i in range(205):
        write_episode(root,f'episode_{i:04d}',prompts[i%2],usable=i%2==0)
    write_episode(root,'episode_recording',BOTH_TASK,status='recording')
    write_episode(root,'episode_saving',BOTH_TASK,status='saving')
    (root/'episode_corrupt').mkdir()
    (root/'episode_corrupt'/'episode.json').write_text('{')
    # Nested exported data are not additional recordings.
    write_episode(root/'episode_0000'/'saved_data','episode_copy',BOTH_TASK)
    assert collection_statistics(root,tmp_path/'replays') == dict(total=205,success=103,suboptimal=0,unusable=102,
        both=103,single=102,unknown=0)


def test_saved_editor_task_overrides_old_prompt_and_refreshes_after_changes(tmp_path):
    root = tmp_path/'data'
    replays = tmp_path/'replays'
    source = write_episode(root,'episode_old','Legacy custom prompt without arm hint.')
    override = write_override(replays,'reviewed',source,SINGLE_TASK)
    # A different directory with the same episode name must not affect this data.
    other = write_episode(tmp_path/'other','episode_old',BOTH_TASK)
    write_override(replays,'unrelated',other,BOTH_TASK)
    assert collection_statistics(root,replays)['single'] == 1
    data = json.loads(override.read_text())
    data['task_prompt'] = BOTH_TASK
    override.write_text(json.dumps(data))
    assert collection_statistics(root,replays)['both'] == 1
    data['bundle_sha256'] = 'stale fingerprint'
    override.write_text(json.dumps(data))
    stats = collection_statistics(root,replays)
    assert stats['unknown'] == 1 and stats['both'] == stats['single'] == 0


def test_saved_editor_quality_is_counted_once_without_task_override(tmp_path):
    root,replays = tmp_path/'data',tmp_path/'replays'
    source = write_episode(root,'episode_edited',BOTH_TASK)
    segments = [dict(start_ns=0,end_ns=10,quality='success'),
                dict(start_ns=10,end_ns=20,quality='suboptimal'),
                dict(start_ns=20,end_ns=30,quality='suboptimal')]
    path = write_override(replays,'edited',source,None,segments,
        dict(origin_ns=0,observed_end_ns=30,deleted=[]))
    counts = collection_statistics(root,replays)
    assert counts['total'] == counts['suboptimal'] == 1 and counts['success'] == 0
    # Deleting the poor portions leaves a successful recording.
    data = json.loads(path.read_text())
    data['edit']['deleted'] = [[10,20],[20,30]]
    path.write_text(json.dumps(data))
    counts = collection_statistics(root,replays)
    assert counts['success'] == 1 and counts['suboptimal'] == 0
    data['edit']['deleted'] = [[0,30]]
    path.write_text(json.dumps(data))
    assert collection_statistics(root,replays)['unusable'] == 1


def test_editor_quality_cannot_override_failed_data_checks_or_stale_bundle(tmp_path):
    root,replays = tmp_path/'data',tmp_path/'replays'
    source = write_episode(root,'episode_bad',SINGLE_TASK,usable=False)
    segments = [dict(start_ns=0,end_ns=10,quality='success')]
    write_override(replays,'bad',source,BOTH_TASK,segments)
    assert collection_statistics(root,replays)['unusable'] == 1
    source = write_episode(root,'episode_stale',SINGLE_TASK)
    path = write_override(replays,'stale',source,None,[dict(start_ns=0,end_ns=10,quality='suboptimal')])
    data = json.loads(path.read_text())
    data['bundle_sha256'] = 'stale fingerprint'
    path.write_text(json.dumps(data))
    counts = collection_statistics(root,replays)
    assert counts['success'] == 1 and counts['suboptimal'] == 0 and counts['unusable'] == 1


def test_statistics_panel_separates_success_suboptimal_and_unusable(window,tmp_path,monkeypatch):
    from PyQt5 import QtWidgets as W
    root = Path(window.config['output_root'])
    write_episode(root,'episode_both',BOTH_TASK,usable=True)
    write_episode(root,'episode_single',SINGLE_TASK,usable=False)
    write_episode(root,'episode_suboptimal',SINGLE_TASK,outcome='partial')
    write_episode(root,'episode_bad_suboptimal',BOTH_TASK,usable=False,outcome='partial')
    window.refresh_statistics()
    launched = []
    monkeypatch.setattr('x1_data_collection.trajectory_editor.launch_editor',launched.append)
    window.task.setCurrentText(BOTH_TASK)
    window.open_editor()
    assert launched == [str(root)]
    assert window.folder_btn.toolTip() == str(root)
    assert window.collection_counts == dict(total=4,success=1,suboptimal=1,unusable=2,both=2,single=2,unknown=0)
    assert set(window.statistics_labels) == {'total','success','suboptimal','unusable','both','single'}
    assert window.statistics_labels['total'][1].text() == '累计录制\n4 条'
    assert window.statistics_labels['single'][1].text() == '单臂\n2 条'
    assert window.statistics_labels['success'][1].text() == '成功\n1 条'
    assert window.statistics_labels['suboptimal'][1].text() == '次优\n1 条'
    assert not window.findChildren(W.QListWidget)
    buttons = {button.text() for button in window.findChildren(W.QPushButton)}
    assert not buttons.intersection({'回看 / 停止','保存评审','导出训练数组 NPZ','打开片段目录'})
