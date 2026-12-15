"""Small libzstd bridge, also injected into the read-only robot subscriber."""
import ctypes
from collections import deque, OrderedDict
import queue
import threading
import time

_wire_codec = None


class SourceRateLimiter:
    """Source-time token bucket; one extra frame absorbs timestamp jitter."""
    def __init__(self, fps):
        self.fps = fps
        self.tokens = 2.
        self.previous = None

    def accept(self, stamp):
        if self.previous is not None:
            if stamp <= self.previous:
                return False
            self.tokens = min(2., self.tokens+(stamp-self.previous)*self.fps/1e9)
        self.previous = stamp
        if self.tokens < 1.-1e-6:
            return False
        self.tokens = max(0.,self.tokens-1.)
        return True


class WirePackets:
    """Bound image latency while preserving queued non-image events.

    Images use small bounded FIFOs, dropping the oldest on overflow. State
    and command events keep FIFO order and fail explicitly on overflow.
    """
    def __init__(self, image_streams, max_events=2048, event_burst=64, image_depth=3):
        if type(image_depth) is not int or not 1 <= image_depth <= 8:
            raise ValueError('image_depth must be an integer from 1 to 8')
        self.image_streams = frozenset(image_streams)
        self.max_events = max_events
        self.event_burst = event_burst
        self.events = deque()
        self.images = OrderedDict()
        self.condition = threading.Condition()
        self.events_sent = 0
        self.image_depth = image_depth
        self.image_dropped = {stream: 0 for stream in self.image_streams}

    def put(self, stream, data, payload, timeout=1):
        with self.condition:
            if stream in self.image_streams:
                frames = self.images.setdefault(stream, deque())
                if len(frames) >= self.image_depth:
                    frames.popleft()
                    self.image_dropped[stream] += 1
                frames.append((data, payload))
            else:
                if not self.condition.wait_for(lambda: len(self.events) < self.max_events, timeout):
                    raise queue.Full('状态传输队列已满')
                self.events.append((data, payload))
            self.condition.notify_all()

    def get(self, timeout=None):
        with self.condition:
            if not self.condition.wait_for(lambda: self.events or self.images, timeout):
                raise queue.Empty
            if self.events and (not self.images or self.events_sent < self.event_burst):
                packet = self.events.popleft()
                self.events_sent += 1
            else:
                stream, frames = self.images.popitem(last=False)
                packet = frames.popleft()
                if frames:
                    self.images[stream] = frames
                self.events_sent = 0
            self.condition.notify_all()
            return packet

    def get_batch(self, max_packets=64, max_wait_s=.001):
        """Coalesce tiny events into one pipe write; bound extra wait to 1 ms."""
        batch = [self.get()]
        deadline = time.monotonic()+max_wait_s
        while len(batch)<max_packets:
            remaining = deadline-time.monotonic()
            if remaining<=0:
                break
            try:
                batch.append(self.get(timeout=remaining))
            except queue.Empty:
                break
        return batch


def _zstd():
    global _wire_codec
    if _wire_codec is None:
        codec = ctypes.CDLL('libzstd.so.1')
        codec.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
        codec.ZSTD_compressBound.restype = ctypes.c_size_t
        codec.ZSTD_compress.argtypes = [ctypes.c_void_p,ctypes.c_size_t,ctypes.c_char_p,ctypes.c_size_t,ctypes.c_int]
        codec.ZSTD_compress.restype = ctypes.c_size_t
        codec.ZSTD_decompress.argtypes = [ctypes.c_void_p,ctypes.c_size_t,ctypes.c_char_p,ctypes.c_size_t]
        codec.ZSTD_decompress.restype = ctypes.c_size_t
        codec.ZSTD_isError.argtypes = [ctypes.c_size_t]
        codec.ZSTD_isError.restype = ctypes.c_uint
        _wire_codec = codec
    return _wire_codec


def compress_wire(payload):
    codec = _zstd()
    output = ctypes.create_string_buffer(codec.ZSTD_compressBound(len(payload)))
    length = codec.ZSTD_compress(output,len(output),payload,len(payload),1)
    if codec.ZSTD_isError(length):
        raise ValueError('无损图像传输 Zstd 压缩失败')
    return output.raw[:length]


def decompress_wire(payload,expected_size):
    if not isinstance(expected_size,int) or not 0<expected_size<=32*1024*1024:
        raise ValueError('无损图像传输长度无效')
    codec = _zstd()
    output = ctypes.create_string_buffer(expected_size)
    length = codec.ZSTD_decompress(output,len(output),payload,len(payload))
    if codec.ZSTD_isError(length) or length!=expected_size:
        raise ValueError('无损图像传输 Zstd 解压失败')
    return output.raw[:length]
