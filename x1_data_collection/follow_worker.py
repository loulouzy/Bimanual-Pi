"""JSON IPC adapter for the existing DualLiveSession, in its own venv.

The collection window sends explicit start/pause/close requests. EOF pauses
and fully closes the session before releasing the inherited controller lock.
"""
import argparse
from contextlib import redirect_stdout
import json
import os
import queue
import signal
import sys
import threading
import time
from uuid import uuid4
from piper_x1_teleop.teleop.arm_pairing import ARM_PAIRINGS, leader_side_for, MOTION_DIRECTIONS


def serve(session, requests, emit, *, interval=.1):
    closing = False
    next_status = 0.
    samples = queue.Queue(maxsize=4096)
    lost = threading.Event()
    session_id = uuid4().hex
    pairing = getattr(getattr(session,'config',None),'arm_pairing','same_side')
    direction = getattr(getattr(session,'config',None),'motion_direction','native')
    # Capture confirmed SDK targets after mapping/trajectory processing. The
    # SDK's joint RPC is not guaranteed to publish a ROS controller command.
    for side,runtime in getattr(session,'runtimes',{}).items():
        original = runtime._event
        def event(name, _side=side, _original=original, **data):
            _original(name,**data)
            if name == 'command_accepted':
                meta = dict(stream='arm_command/'+_side,source_timestamp_ns=time.time_ns(),
                            arm_pairing=pairing,leader_side=leader_side_for(_side,pairing),robot_side=_side,
                            motion_direction=direction,
                            position=list(data['target']),publisher_gid='sdk:'+session_id,
                            source='Piper-X1 confirmed SDK joint target',
                            source_sequence=data.get('source_sequence'),rpc_duration_s=data.get('rpc_duration_s'))
                try:samples.put_nowait(meta)
                except queue.Full:lost.set()
        runtime._event = event
    try:
        session.connect()  # Read-only; request_follow is separate and explicit.
        emit(dict(kind='connected'))
        while True:
            if lost.is_set():
                emit(dict(kind='error',reason='示教动作采集队列溢出，当前片段不可训练'))
                lost.clear()
            for _ in range(256):
                try:sample=samples.get_nowait()
                except queue.Empty:break
                emit(dict(kind='action',data=sample))
            try:
                request = requests.get(timeout=.02)
            except queue.Empty:
                request = None
            if request is not None:
                try:
                    command = request['command']
                    if command == 'close':
                        closing = True
                        session.close()
                    elif closing:
                        raise RuntimeError('示教会话正在关闭')
                    elif command == 'follow':
                        sides = tuple(request['sides'])
                        if not sides or len(set(sides)) != len(sides) or any(s not in ('left','right') for s in sides):
                            raise ValueError('示教侧别无效')
                        session.request_follow(sides)
                    elif command == 'pause':
                        if 'sides' in request:
                            sides = tuple(request['sides'])
                            if not sides or len(set(sides)) != len(sides) or any(s not in ('left','right') for s in sides):
                                raise ValueError('暂停侧别无效')
                            session.pause(sides)
                        else:
                            session.pause()
                    else:
                        raise ValueError('未知示教请求')
                    emit(dict(kind='ack', command=command))
                except Exception as exc:
                    emit(dict(kind='error', reason=str(exc)))
            if closing and session.closed_event.is_set():
                emit(dict(kind='closed'))
                return
            now = time.monotonic()
            if now >= next_status:
                emit(dict(kind='status', data=session.status(), close_error=session.close_error))
                next_status = now + interval
    finally:
        session.close()
        # Do not release the shared control lock with commands still in flight.
        while not session.closed_event.wait(.05):
            if session.close_error:
                emit(dict(kind='error',reason='示教关闭失败，继续保留控制锁：'+session.close_error))
                time.sleep(1)


def read_requests(stream, requests, emit):
    try:
        for line in stream:
            try:
                requests.put(json.loads(line))
            except ValueError:
                emit(dict(kind='error',reason='示教请求格式错误'))
    finally:
        requests.put({'command':'close'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--mode',choices=('legacy','ruckig'),default='ruckig')
    parser.add_argument('--arm-pairing',choices=tuple(ARM_PAIRINGS.values()),default=None)
    parser.add_argument('--motion-direction',choices=tuple(MOTION_DIRECTIONS.values()),default=None)
    parser.add_argument('--lock-fd',type=int,required=True)
    args = parser.parse_args()
    from piper_x1_teleop.teleop.dual_live import DualLiveSession, load_dual_live_config
    # Ensure the inherited descriptor remains open until serve has fully closed.
    os.fstat(args.lock_fd)
    requests = queue.Queue()
    protocol_out = sys.stdout
    output_lock = threading.Lock()
    def emit(message):
        try:
            with output_lock:
                print(json.dumps(message,ensure_ascii=False,allow_nan=False),file=protocol_out,flush=True)
        except (BrokenPipeError,OSError):
            requests.put({'command':'close'})
    signal.signal(signal.SIGTERM,lambda *_: requests.put({'command':'close'}))
    signal.signal(signal.SIGINT,lambda *_: requests.put({'command':'close'}))
    threading.Thread(target=read_requests,args=(sys.stdin,requests,emit),daemon=True).start()
    try:
        # SDK diagnostics (including channel teardown) must not corrupt IPC.
        with redirect_stdout(sys.stderr):
            config = load_dual_live_config(args.config,args.mode,arm_pairing=args.arm_pairing,
                                          motion_direction=args.motion_direction)
            serve(DualLiveSession(config), requests, emit)
    except Exception as exc:
        emit(dict(kind='fatal',reason=str(exc)))
        raise


if __name__ == '__main__':
    main()
