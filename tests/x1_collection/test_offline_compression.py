import json
from pathlib import Path

import pytest

from x1_data_collection.compress import compress_episode, compress_path, file_sha256
from x1_data_collection.core import atomic_json, load_config
from x1_data_collection.storage import EpisodeReader, MCAP_FILE, verify_mcap
from test_trajectory_editor import make_waiting_episode


def snapshot(root):
    return {str(p.relative_to(root)):file_sha256(p) for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('sides',[('left',),('right',),('left','right')])
def test_offline_compression_preserves_records_image_bytes_review_and_originals(tmp_path,sides):
    source=make_waiting_episode(tmp_path/'input',sides)
    before=snapshot(source)
    target=tmp_path/'compressed'
    report=compress_episode(source,target)
    assert report['exact_records_verified'] and report['exact_image_bytes_verified']
    assert report['frames']==96 and report['images']==288
    assert not report['usable']
    assert not (target/'images').exists() and not (target/'frames.jsonl').exists()
    assert snapshot(source)==before
    original=json.loads((source/'episode.json').read_text())
    converted=json.loads((target/'episode.json').read_text())
    for key in ('usable','outcome','disposition','task','notes','frames','sides','dimension_names','units'):
        assert converted[key]==original[key]
    assert converted['recording_storage']['compression']=='zstd'
    assert converted['compression_provenance']['source_files_sha256']['episode.json']==before['episode.json']
    with EpisodeReader(source) as plain,EpisodeReader(target) as compressed:
        assert list(plain.rows())==list(compressed.rows())
        assert list(plain.rows('event'))==list(compressed.rows('event'))
        for name in compressed.index['images']:
            assert compressed.image_bytes(name)==plain.image_bytes(name)
    assert verify_mcap(target)['verified_images']==288


def test_offline_compression_rejects_recording_and_existing_or_nested_targets(tmp_path):
    source=make_waiting_episode(tmp_path/'input')
    target=tmp_path/'compressed'
    target.mkdir();(target/'operator-file').write_text('keep')
    with pytest.raises(ValueError):compress_episode(source,target)
    assert (target/'operator-file').read_text()=='keep'
    with pytest.raises(ValueError):compress_episode(source,source/'nested')
    meta=json.loads((source/'episode.json').read_text());meta['status']='recording'
    atomic_json(source/'episode.json',meta)
    with pytest.raises(ValueError,match='仍在录制'):
        compress_episode(source,tmp_path/'not-created')
    assert not (tmp_path/'not-created').exists()


def test_offline_compression_cleans_partial_output_on_missing_image(tmp_path):
    source=make_waiting_episode(tmp_path/'input')
    next((source/'images').rglob('*.png')).unlink()
    before=snapshot(source)
    with pytest.raises(FileNotFoundError):compress_episode(source,tmp_path/'compressed')
    assert not (tmp_path/'compressed').exists()
    assert not list(tmp_path.glob('.compressed.compress-*'))
    assert snapshot(source)==before


def test_offline_compression_aborts_if_operator_review_changes_during_conversion(tmp_path,monkeypatch):
    from x1_data_collection import compress
    source=make_waiting_episode(tmp_path/'input')
    native=compress.MCAPWriter.finish
    def finish(writer):
        native(writer)
        meta=json.loads((source/'episode.json').read_text())
        meta['notes']='New operator review'
        atomic_json(source/'episode.json',meta)
    monkeypatch.setattr(compress.MCAPWriter,'finish',finish)
    with pytest.raises(ValueError,match='发生变化'):
        compress_episode(source,tmp_path/'compressed')
    assert not (tmp_path/'compressed').exists()
    assert json.loads((source/'episode.json').read_text())['notes']=='New operator review'


def test_offline_batch_skips_active_episodes_and_preserves_completed_episode_names(tmp_path):
    source=make_waiting_episode(tmp_path/'input')
    active=source.parent/'episode_active';active.mkdir()
    atomic_json(active/'episode.json',dict(status='recording'))
    report=compress_path(source.parent,tmp_path/'compressed')
    assert len(report['episodes'])==1
    assert report['skipped']==[str(active)]
    assert (tmp_path/'compressed'/source.name/MCAP_FILE).is_file()
    assert not (tmp_path/'compressed'/'episode_active').exists()


def test_live_defaults_are_original_jpeg_files():
    config=load_config()
    assert config['storage_format']=='legacy_files'
    assert config['raw_image_format']=='jpeg'
    assert config['jpeg_quality']==95
