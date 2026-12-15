import ast
import hashlib
import json
import os
from pathlib import Path
import types

import cv2
import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from x1_data_collection.core import atomic_json, load_config, validate_episode
from x1_data_collection.storage import EpisodeReader, MCAP_FILE, INDEX_FILE, verify_mcap, iter_rows
from x1_data_collection.export import export_npz, export_lerobot
from x1_data_collection.trajectory_editor import import_episode, export_x1_episodes, setup_editor
from x1_data_collection.wire import compress_wire,decompress_wire,SourceRateLimiter
from x1_data_collection.sources import unpack_payload
from x1_data_collection.tasks import SODA_WATER_TASKS
from test_trajectory_editor import make_waiting_episode
from test_collection import make_episode

setup_editor()
from pi05_piper.feedback.bundle import ReplayBundle,AnnotationStore
from pi05_piper.feedback.editing import remove_range


@pytest.fixture
def source(tmp_path,request):
    return make_waiting_episode(tmp_path,getattr(request,'param',('left','right')),'mcap_zstd')


@pytest.mark.parametrize('load_from_file',[False,True])
def test_new_recordings_default_to_files_with_older_config(tmp_path,load_from_file):
    config=load_config()
    config.pop('storage_format')
    config.update(output_root=str(tmp_path/'episodes'),min_free_gb=.001,arm_pairing='same_side')
    if load_from_file:
        path=tmp_path/'old-config.json'
        atomic_json(path,config)
        config=load_config(path)
        assert config['storage_format']=='legacy_files'
    writer,result=make_episode(config)
    assert result['usable']
    assert result['recording_storage']['storage_id']=='files'
    assert (writer.path/'frames.jsonl').is_file()
    assert (writer.path/'images').is_dir()
    assert not (writer.path/MCAP_FILE).exists()


@pytest.mark.parametrize('source',[('left',),('right',),('left','right')],indirect=True)
def test_mcap_exact_roundtrip_and_no_duplicate_uncompressed_recording(source):
    meta = json.loads((source/'episode.json').read_text())
    assert {p.name for p in source.iterdir()} == {'episode.json','validation.json',MCAP_FILE,INDEX_FILE}
    assert meta['recording_storage']['compression'] == 'zstd'
    result = validate_episode(source,meta)
    assert result['errors'] == []
    assert result['storage']['exact_payloads_verified'] is True
    assert result['storage']['verified_images'] == 96*3
    assert result['storage']['stored_bytes'] < result['storage']['payload_bytes']*.4
    with EpisodeReader(source) as reader:
        rows = list(reader.rows())
        assert len(rows)==96 and len(rows[0]['action'])==7*len(meta['sides'])
        assert rows[-1]['held_sources']
        assert rows[-1]['sources']['arm_command/'+meta['sides'][0]]['aligned_timestamp_ns'] < rows[-1]['timestamp_ns']-1_000_000_000
        for camera in ('head','left_wrist','right_wrist'):
            payload=reader.image_bytes(rows[60]['images'][camera])
            decoded=cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(decoded,np.zeros((16,16,3),np.uint8))
        events=list(reader.rows('event'))
        assert len(events)>96 and events[0]['stream']=='robot_state'


def test_mcap_npz_export_materializes_exact_images_and_refuses_unrelated_files(source):
    meta=json.loads((source/'episode.json').read_text());meta['usable']=True;atomic_json(source/'episode.json',meta)
    npz=export_npz(source)
    with np.load(npz,allow_pickle=False) as archive:
        assert archive['action'].shape==(96,14)
        assert archive['action_held'][-1].all()
        with EpisodeReader(source) as reader:
            original=list(reader.rows())[40]
            relative=archive['observation.images.front'][40]
            assert (source/relative).read_bytes()==reader.image_bytes(original['images']['head'])
    export_npz(source)  # Repeat uses only matching export images.
    (source/relative).write_bytes(b'operator-edited-file')
    with pytest.raises(ValueError,match='不一致'):
        export_npz(source)
    assert (source/relative).read_bytes()==b'operator-edited-file'


def test_mcap_editor_and_native_cut_keep_old_source_times_and_lossless_image_bytes(source,tmp_path):
    before=hashlib.sha256((source/MCAP_FILE).read_bytes()).hexdigest()
    replay=import_episode(source,tmp_path/'replay')
    bundle=ReplayBundle(replay)
    assert (replay/'source_episode'/MCAP_FILE).is_file()
    with EpisodeReader(source) as reader:
        rows=list(reader.rows())
        assert bundle.image_path(60,'front').read_bytes()==reader.image_bytes(rows[60]['images']['head'])
    store=AnnotationStore(bundle);data=store.load()
    edit=remove_range(bundle,data['edit'],int(bundle.times[30]),int(bundle.times[60]))
    data=store.save(data['segments'],data['revision'],edit=edit)
    cut=export_x1_episodes(replay,tmp_path/'cut',data['revision'])
    clips=list(cut.glob('episode_*'));assert len(clips)==2
    ranges=set()
    for clip in clips:
        meta=json.loads((clip/'episode.json').read_text())
        a,b=meta['edit_provenance']['source_frame_range'];ranges.add((a,b))
        assert (clip/MCAP_FILE).is_file() and not (clip/'frames.jsonl').exists()
        assert list(iter_rows(clip))==rows[a:b]
        assert validate_episode(clip,meta)['errors']==[]
        assert not meta['usable'] and meta['disposition']=='needs_review'
        identities={(e['stream'],e['aligned_timestamp_ns']) for e in iter_rows(clip,'event')}
        assert all((s['stream'],s['aligned_timestamp_ns']) in identities for r in rows[a:b] for s in r['sources'].values())
    assert ranges=={(0,30),(60,96)}
    assert hashlib.sha256((source/MCAP_FILE).read_bytes()).hexdigest()==before


def test_mcap_tampered_image_index_is_detected(source):
    index=json.loads((source/INDEX_FILE).read_text());name=next(iter(index['images']))
    index['images'][name]['sha256']='0'*64;atomic_json(source/INDEX_FILE,index)
    with pytest.raises(ValueError,match='校验失败'):
        verify_mcap(source)
    meta=json.loads((source/'episode.json').read_text())
    assert any('MCAP' in s for s in validate_episode(source,meta)['errors'])


def test_mcap_missing_footer_is_not_a_complete_recording(source):
    file=source/MCAP_FILE
    with file.open('r+b') as handle:
        handle.truncate(file.stat().st_size-50)
    with pytest.raises(Exception):
        verify_mcap(source)


@pytest.mark.parametrize('raw_format',['png','jpeg'])
def test_raw_transport_preserves_final_encoding_and_compressed_input_bytes(raw_format):
    # Execute the actual encoder function without importing ROS or starting a subscriber.
    import x1_data_collection
    tree=ast.parse((Path(x1_data_collection.__file__).parent/'remote_source.py').read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='image')
    emitted=[]
    class Compressed:pass
    namespace=dict(cv2=cv2,np=np,time=__import__('time'),CompressedImage=Compressed,
        compress_wire=compress_wire,
        CONFIG={'fps':30,'raw_image_format':raw_format,'jpeg_quality':95,'cameras':{'head':{'topic':'/raw'}}},
        last_stamp={},image_rates={'head':SourceRateLimiter(30)},
        image_counts={'head':dict(received=0,input_queue_dropped=0,rate_limited=0,duplicate=0)},
        send=lambda *args,**kwargs:emitted.append((args,kwargs)))
    exec(compile(ast.Module(body=[function],type_ignores=[]),'<remote-image-test>','exec'),namespace)
    pixels=np.random.default_rng(42).integers(0,256,(24,32,3),dtype=np.uint8)
    header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=1800000000,nanosec=1),frame_id='head')
    raw=types.SimpleNamespace(header=header,encoding='rgb8',height=24,width=32,step=96,data=pixels.tobytes())
    namespace['image']('head',raw)
    payload=unpack_payload(emitted[-1][1],emitted[-1][0][2])
    if raw_format=='png':
        assert payload.startswith(b'\x89PNG')
        decoded=cv2.cvtColor(cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(decoded,pixels)
    else:
        # The JPEG path retains the configured quality and a single generation.
        expected=cv2.imencode('.jpg',cv2.cvtColor(pixels,cv2.COLOR_RGB2BGR),
                              [cv2.IMWRITE_JPEG_QUALITY,95])[1].tobytes()
        assert payload==expected
    namespace['last_stamp'].clear()
    namespace['image_rates']['head'] = SourceRateLimiter(30)
    compressed=Compressed();compressed.header=header
    compressed.data=cv2.imencode('.jpg',pixels)[1].tobytes()
    namespace['image']('head',compressed)
    assert emitted[-1][0][2]==compressed.data


def test_lossless_wire_roundtrip_and_bad_size_rejected():
    original=bytes(range(256))*100
    encoded=compress_wire(original)
    assert decompress_wire(encoded,len(original))==original
    for size in (None,-1,33*1024*1024,len(original)-1):
        with pytest.raises(ValueError):decompress_wire(encoded,size)


def test_lerobot_conversion_reads_mcap_without_extracted_source_images(source,tmp_path,monkeypatch):
    import sys
    meta=json.loads((source/'episode.json').read_text());meta['usable']=True;atomic_json(source/'episode.json',meta)
    captured={}
    class Dataset:
        @classmethod
        def create(cls,**kwargs):captured['features']=kwargs['features'];return cls()
        def add_frame(self,frame):
            captured['count']=captured.get('count',0)+1
            assert frame['action'].shape==(14,)
            assert frame['observation.images.front'].shape==(32,32,3)
        def save_episode(self):captured['saved']=True
        def finalize(self):captured['finalized']=True
    for name in ('lerobot','lerobot.common','lerobot.common.datasets','lerobot.common.datasets.lerobot_dataset'):
        module=types.ModuleType(name);module.__path__=[]
        monkeypatch.setitem(sys.modules,name,module)
    sys.modules['lerobot.common.datasets.lerobot_dataset'].LeRobotDataset=Dataset
    output=tmp_path/'lerobot';output.mkdir()
    # The fake dataset must create its own target like the actual API does.
    output.rmdir()
    native=Dataset.create
    def create(**kwargs):Path(kwargs['root']).mkdir();return native(**kwargs)
    monkeypatch.setattr(Dataset,'create',create)
    export_lerobot(source.parent,output,'local/test',size=32)
    assert captured['count']==96 and captured['saved'] and captured['finalized']
    assert not (source/'images').exists()


def test_gui_counts_mcap_episode_without_loading_images_or_connecting_robot(source,tmp_path):
    from PyQt5 import QtCore,QtWidgets as W
    from x1_data_collection.gui import Window
    app=W.QApplication.instance() or W.QApplication([])
    meta=json.loads((source/'episode.json').read_text())
    config=meta['config'];config['output_root']=str(source.parent);atomic_json(tmp_path/'config.json',config)
    window=Window(tmp_path/'config.json')
    try:
        window.task.setCurrentText(SODA_WATER_TASKS['both'])
        assert window.collection_counts['total']==1
        assert window.collection_counts['success' if meta['usable'] else 'unusable']==1
        assert all(pane.pixmap is None for pane in window.cameras.values())
        assert not window.collector.connected and not window.follow.snapshot()['running']
    finally:
        window.close()
        import time
        deadline=time.monotonic()+2
        while not window.resources_closed and time.monotonic()<deadline:
            app.processEvents();time.sleep(.005)
        assert window.resources_closed
