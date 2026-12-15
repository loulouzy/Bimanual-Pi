"""Bounded OpenPI websocket transport, compatible with its numpy msgpack wire format."""
import msgpack
import numpy as np


def pack_array(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in 'buif':
            raise ValueError('unsupported array dtype')
        return {b'__ndarray__': True, b'data': value.tobytes(),
                b'dtype': value.dtype.str, b'shape': value.shape}
    if isinstance(value, np.generic):
        return value.item()
    return value


def unpack_array(value):
    if b'__ndarray__' in value:
        dtype = np.dtype(value[b'dtype'])
        if dtype.kind not in 'buif':
            raise ValueError('unsupported array dtype')
        return np.frombuffer(value[b'data'], dtype=dtype).reshape(value[b'shape'])
    return value


def pack(value):
    return msgpack.packb(value, default=pack_array)


def unpack(value):
    if not isinstance(value, bytes):
        raise RuntimeError('策略服务错误：' + str(value)[:2000])
    return msgpack.unpackb(value, object_hook=unpack_array)


class PolicyClient:
    def __init__(self, endpoint, timeout=10.):
        from websockets.sync.client import connect
        self.socket = connect(endpoint, open_timeout=5, close_timeout=1,
                              compression=None, max_size=32 * 1024 * 1024)
        self.timeout = timeout
        try:
            self.metadata = unpack(self.socket.recv(timeout=5))
        except Exception:
            self.close()
            raise

    def infer(self, observation):
        self.socket.send(pack(observation))
        return unpack(self.socket.recv(timeout=self.timeout))

    def close(self):
        self.socket.close()
