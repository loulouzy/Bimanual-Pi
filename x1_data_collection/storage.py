"""Indexed MCAP/Zstd storage and a common reader for legacy X1 episodes.

MCAP contains canonical JSON events/frames and the exact encoded image bytes.
It uses the x1_bimanual profile, not a synthetic ROS 2 CDR representation.
"""
from collections import Counter, OrderedDict
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time

MCAP_FILE = 'recording.mcap'
INDEX_FILE = 'storage_index.json'
FRAME_TOPIC = '/x1/frames'
EVENT_PREFIX = '/x1/events/'
IMAGE_PREFIX = '/x1/images/'


def mcap_api():
    try:
        import mcap.reader
    except ImportError:
        dependencies = Path(os.environ.get('X1_COLLECTION_DEPENDENCIES',
            str(Path.home()/'.local/share/x1-data-collection/python')))
        if str(dependencies) not in sys.path:
            sys.path.insert(0,str(dependencies))
    try:
        from mcap.writer import Writer, CompressionType
        from mcap.reader import make_reader
        import zstandard
    except ImportError as exc:
        raise RuntimeError('缺少 MCAP/Zstd 依赖，请运行 x1_data_collection/install_storage_deps.sh') from exc
    return Writer, CompressionType, make_reader


def safe_path(root, name):
    root = Path(root).resolve()
    path = (root/name).resolve()
    if not path.is_relative_to(root) or Path(name).is_absolute():
        raise ValueError('片段文件路径越出目录：'+str(name))
    return path


def is_mcap(path):
    path = Path(path)
    if (path/MCAP_FILE).is_file():
        return True
    meta = path/'episode.json'
    return meta.is_file() and json.loads(meta.read_text()).get('recording_storage',{}).get('storage_id') == 'mcap'


def _json(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')


def _digest_update(digest, stamp, published, sequence, payload):
    digest.update(struct.pack('<QQIQ',stamp,published,sequence,len(payload)))
    digest.update(payload)


class MCAPWriter:
    def __init__(self, path, chunk_size=4*1024*1024):
        Writer,CompressionType,_ = mcap_api()
        self.path = Path(path)
        self.file = (self.path/MCAP_FILE).open('xb')
        self.writer = Writer(self.file,chunk_size=chunk_size,compression=CompressionType.ZSTD,
                             enable_crcs=True,enable_data_crcs=True)
        self.writer.start(profile='x1_bimanual',library='x1_data_collection')
        self.schema = self.writer.register_schema('x1_bimanual.Record','jsonschema',
            _json({'type':'object','additionalProperties':True}))
        self.channels, self.hashes, self.counts = {}, {}, Counter()
        self.images = {}
        self.payload_bytes = 0
        self.closed = False

    def _message(self, topic, encoding, payload, stamp, published):
        if topic not in self.channels:
            self.channels[topic] = self.writer.register_channel(topic,encoding,
                self.schema if encoding=='json' else 0)
            self.hashes[topic] = hashlib.sha256()
        sequence = self.counts[topic]
        self.writer.add_message(self.channels[topic],stamp,payload,published,sequence)
        _digest_update(self.hashes[topic],stamp,published,sequence,payload)
        self.counts[topic] += 1
        self.payload_bytes += len(payload)

    def append(self, kind, meta, payload=b''):
        stamp = int(meta.get('timestamp_ns',meta.get('aligned_timestamp_ns',time.time_ns())))
        published = meta.get('source_timestamp_ns')
        published = published if isinstance(published,int) and published>0 else stamp
        if payload:
            name = meta['path']
            safe_path(self.path,name)
            if not name.startswith('images/'):
                raise ValueError('MCAP 图像必须使用 images/ 相对路径')
            digest = hashlib.sha256(payload).hexdigest()
            if name in self.images:
                if self.images[name]['sha256'] != digest:
                    raise ValueError('同一路径的图像字节发生变化')
            else:
                encoding = 'image/png' if payload.startswith(b'\x89PNG\r\n\x1a\n') else 'image/jpeg'
                if encoding=='image/jpeg' and not payload.startswith(b'\xff\xd8'):
                    raise ValueError('MCAP 图像不是 PNG/JPEG')
                camera = meta['stream'].split('/',1)[1]
                topic = IMAGE_PREFIX+camera+'/'+encoding.split('/')[1]
                self._message(topic,encoding,payload,stamp,published)
                self.images[name] = dict(topic=topic,log_time_ns=stamp,size=len(payload),sha256=digest,
                    encoding=encoding,source_timestamp_ns=meta.get('source_timestamp_ns'))
        self._message(FRAME_TOPIC if kind=='frame' else EVENT_PREFIX+meta['stream'],'json',_json(meta),stamp,published)

    def finish(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.writer.finish()
            self.file.flush()
            os.fsync(self.file.fileno())
        finally:
            self.file.close()
        index = dict(schema='x1_mcap_index_v1',file=MCAP_FILE,profile='x1_bimanual',compression='zstd',
            images=self.images,payload_bytes=self.payload_bytes,
            channels={topic:dict(count=self.counts[topic],sha256=digest.hexdigest()) for topic,digest in self.hashes.items()})
        from .core import atomic_json
        atomic_json(self.path/INDEX_FILE,index)


class EpisodeReader:
    def __init__(self, path):
        self.path = Path(path)
        self.mcap = is_mcap(path)
        self.file = None
        self.cache = OrderedDict()
        self.index = None
        if self.mcap:
            _,_,make_reader = mcap_api()
            self.index = json.loads((self.path/INDEX_FILE).read_text())
            if self.index.get('schema') != 'x1_mcap_index_v1' or self.index.get('file') != MCAP_FILE:
                raise ValueError('MCAP 存储索引格式无效')
            self.file = (self.path/MCAP_FILE).open('rb')
            self.reader = make_reader(self.file,validate_crcs=True)

    def close(self):
        if self.file:
            self.file.close()
        self.cache.clear()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()

    def rows(self,kind='frame'):
        if not self.mcap:
            with (self.path/('frames.jsonl' if kind=='frame' else 'events.jsonl')).open() as handle:
                for line in handle:
                    if line.strip():
                        yield json.loads(line)
            return
        topics = [FRAME_TOPIC] if kind=='frame' else [t for t in self.index['channels'] if t.startswith(EVENT_PREFIX)]
        for _,_,message in self.reader.iter_messages(topics=topics,log_time_order=False):
            yield json.loads(message.data)

    def image_exists(self,name):
        safe_path(self.path,name or '__missing__')
        if self.mcap:
            return self.index['images'].get(name,{}).get('size',0)>0
        file = self.path/(name or '__missing__')
        return file.is_file() and file.stat().st_size>0

    def image_bytes(self,name):
        safe_path(self.path,name)
        if not self.mcap:
            return (self.path/name).read_bytes()
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        spec = self.index['images'][name]
        stamp = spec['log_time_ns']
        for _,_,message in self.reader.iter_messages(topics=[spec['topic']],start_time=stamp,end_time=stamp+1):
            if hashlib.sha256(message.data).hexdigest() != spec['sha256']:
                raise ValueError('MCAP 图像内容校验失败：'+name)
            self.cache[name] = message.data
            if len(self.cache)>6:
                self.cache.popitem(last=False)
            return message.data
        raise ValueError('MCAP 缺少图像消息：'+name)

    def extract_images(self,destination,names=None):
        destination = Path(destination)
        if not self.mcap:
            wanted = set(names) if names is not None else {str(p.relative_to(self.path)) for p in (self.path/'images').rglob('*') if p.is_file()}
            for name in wanted:
                target = safe_path(destination,name)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(safe_path(self.path,name),target)
            return
        wanted = set(names) if names is not None else set(self.index['images'])
        if not wanted <= self.index['images'].keys():
            raise ValueError('MCAP 图像索引缺少所需图像')
        lookup = {(s['topic'],s['log_time_ns']):name for name,s in self.index['images'].items() if name in wanted}
        topics = sorted({key[0] for key in lookup})
        seen = set()
        for _,channel,message in self.reader.iter_messages(topics=topics,log_time_order=False):
            name = lookup.get((channel.topic,message.log_time))
            if name is None:
                continue
            if hashlib.sha256(message.data).hexdigest() != self.index['images'][name]['sha256']:
                raise ValueError('MCAP 解压图像校验失败：'+name)
            target = safe_path(destination,name)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(message.data)
            seen.add(name)
        if seen != wanted:
            raise ValueError('MCAP 中缺少已索引的图像')


def iter_rows(path,kind='frame'):
    with EpisodeReader(path) as reader:
        yield from reader.rows(kind)


def verify_mcap(path):
    """Read back every payload with CRC and per-channel exact-byte hashes."""
    with EpisodeReader(path) as source:
        if not source.mcap:
            return {}
        summary = source.reader.get_summary()
        if summary is None or (source.index['channels'] and not summary.chunk_indexes):
            raise ValueError('MCAP 缺少完整索引或文件尾')
        if any(chunk.compression != 'zstd' for chunk in summary.chunk_indexes):
            raise ValueError('MCAP 未使用 Zstd 分块压缩')
        counts,hashes = Counter(),{}
        images = {(s['topic'],s['log_time_ns']):name for name,s in source.index['images'].items()}
        seen = set()
        for _,channel,message in source.reader.iter_messages(log_time_order=False):
            digest = hashes.setdefault(channel.topic,hashlib.sha256())
            _digest_update(digest,message.log_time,message.publish_time,message.sequence,message.data)
            counts[channel.topic] += 1
            if channel.topic.startswith(IMAGE_PREFIX):
                name = images.get((channel.topic,message.log_time))
                if name is None or hashlib.sha256(message.data).hexdigest() != source.index['images'][name]['sha256']:
                    raise ValueError('MCAP 原始图像字节校验失败')
                seen.add(name)
        actual = {topic:dict(count=counts[topic],sha256=digest.hexdigest()) for topic,digest in hashes.items()}
        if actual != source.index['channels'] or seen != set(source.index['images']):
            raise ValueError('MCAP 消息或图像索引与原始写入不一致')
        return dict(compression='zstd',chunks=len(summary.chunk_indexes),verified_messages=sum(counts.values()),
            verified_images=len(seen),payload_bytes=source.index['payload_bytes'],
            stored_bytes=(Path(path)/MCAP_FILE).stat().st_size,exact_payloads_verified=True)
