import json
from test_camera_gaps import capture,tick


def test_episode_writes_start_and_end_lift_snapshots(capture,monkeypatch):
    c,writer,base,feed=capture
    start=json.loads((writer.path/'episode.json').read_text())['lift_start']
    assert start['position_m']==.304 and start['status']=='ok'
    monkeypatch.setattr('x1_data_collection.collector.collection_lift_snapshot',lambda *args:dict(status='ok',position_m=.31,read_at_ns=123))
    tick(c,feed,1)
    result=c.stop_episode('unusable','metadata test')
    assert result['lift_start']==start and result['lift_end']['position_m']==.31
    saved=json.loads((writer.path/'episode.json').read_text())
    assert saved['lift_end']==result['lift_end']


def test_end_read_failure_preserves_unknown_instead_of_reference(capture,monkeypatch):
    c,writer,base,feed=capture
    monkeypatch.setattr('x1_data_collection.collector.collection_lift_snapshot',lambda *args:dict(status='unknown',position_m=None,error='timeout'))
    result=c.stop_episode('unusable','metadata test')
    assert result['lift_end']['position_m'] is None and result['lift_end']['status']=='unknown'
