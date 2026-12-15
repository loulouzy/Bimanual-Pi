import fcntl
import json
import os
from pathlib import Path
import queue
import threading
import time

import pytest

from x1_data_collection.core import load_config
from x1_data_collection.follow import FollowController
from x1_data_collection.follow_worker import serve, read_requests

ROOT = Path(__file__).resolve().parents[2]


class Session:
    def __init__(self):
        self.events = []
        self.closed_event = threading.Event()
        self.close_error = ''
        self.hold_close = False
    def connect(self): self.events.append('connect')
    def request_follow(self,sides): self.events.append(('follow',sides))
    def pause(self): self.events.append('pause')
    def close(self):
        self.events.append('close')
        if not self.hold_close: self.closed_event.set()
    def status(self): return {'arms':{},'failure_reason':''}


def test_connect_never_implicitly_follows_and_selected_arm_routed():
    session,requests,messages = Session(),queue.Queue(),[]
    thread=threading.Thread(target=serve,args=(session,requests,messages.append),daemon=True)
    thread.start()
    deadline=time.monotonic()+1
    while not messages and time.monotonic()<deadline:time.sleep(.005)
    assert session.events==['connect']
    requests.put({'command':'follow','sides':['left']})
    requests.put({'command':'pause'})
    requests.put({'command':'close'})
    thread.join(2)
    assert not thread.is_alive()
    assert session.events[:4]==['connect',('follow',('left',)),'pause','close']
    assert messages[-1]['kind']=='closed'


def test_invalid_side_cannot_trigger_follow():
    session,requests,messages=Session(),queue.Queue(),[]
    requests.put({'command':'follow','sides':['other']})
    requests.put({'command':'close'})
    serve(session,requests,messages.append)
    assert not any(isinstance(x,tuple) for x in session.events)
    assert any(x['kind']=='error' for x in messages)


def test_worker_keeps_running_until_all_inflight_commands_close():
    session,requests=Session(),queue.Queue()
    session.hold_close=True
    requests.put({'command':'close'})
    thread=threading.Thread(target=serve,args=(session,requests,lambda _:None),daemon=True)
    thread.start();time.sleep(.05)
    assert thread.is_alive()
    session.closed_event.set();thread.join(1)
    assert not thread.is_alive()


def controller():
    return FollowController(load_config(),ROOT/'x1_data_collection/config.json')


def test_follow_config_matches_capture_and_gripper_calibration():
    control=controller()
    path,base=control.options()
    assert path.name=='config.dual-live.json'
    assert base['leader_gripper_full_open_m']==control.config['gripper_full_open_m']
    control.config['gripper_full_open_m']=.1
    with pytest.raises(ValueError,match='标定'):
        control.options()


def test_different_robot_and_swapped_can_rejected():
    control=controller();control.config['ssh_host']='other'
    with pytest.raises(ValueError,match='主机'):
        control.options()
    control=controller();control.config['arms']['left']['interface']='can0'
    with pytest.raises(ValueError,match='CAN'):
        control.options()


def test_existing_panel_control_lock_prevents_worker_launch(tmp_path,monkeypatch):
    import sys
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(tmp_path))
    monkeypatch.setenv('PIPER_TELEOP_PYTHON',sys.executable)
    path=tmp_path/f'piper-x1-live-{os.getuid()}.lock'
    with path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        control=controller()
        with pytest.raises(RuntimeError,match='独立 Piper-X1'):
            control.start(('left',))
        assert control.process is None
        assert control.control_lock is None


def test_invalid_start_never_launches_process():
    control=controller()
    with pytest.raises(ValueError): control.start(('other',))
    with pytest.raises(ValueError): control.start(('left',),'unknown')
    assert control.process is None


def test_idle_close_and_pause_do_not_launch_any_robot_session():
    control=controller();control.pause();control.close()
    assert not control.snapshot()['running']


def test_parent_pipe_eof_requests_full_session_close():
    import io
    requests,messages=queue.Queue(),[]
    read_requests(io.StringIO('{"command":"pause"}\nbad json\n'),requests,messages.append)
    assert requests.get()=={'command':'pause'}
    assert requests.get()=={'command':'close'}
    assert messages[0]['kind']=='error'


def test_collection_controller_ipc_roundtrip_and_shared_lock(tmp_path,monkeypatch):
    import subprocess,sys
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(tmp_path))
    monkeypatch.setenv('PIPER_TELEOP_PYTHON',sys.executable)
    actual_popen=subprocess.Popen
    launched=[]
    fake_worker='''import sys,json
print('SDK diagnostics',flush=True)
for line in sys.stdin:
 r=json.loads(line)
 if r['command']=='close':
  print(json.dumps({'kind':'closed'}),flush=True)
  break
 state='跟随' if r['command']=='follow' else '暂停'
 sides=r.get('sides',['left','right'])
 if r['command']=='follow':
  print(json.dumps({'kind':'action','data':{'stream':'arm_command/'+sides[0],'position':[.2]*6}}),flush=True)
 print(json.dumps({'kind':'status','data':{'failure_reason':'','arms':{s:{'state':state} for s in sides}}}),flush=True)
'''
    def spawn(args,**kwargs):
        launched.append(args)
        return actual_popen([sys.executable,'-u','-c',fake_worker],**kwargs)
    monkeypatch.setattr('x1_data_collection.follow.subprocess.Popen',spawn)
    control=controller()
    actions=[]
    control.on_action=actions.append
    try:
        control.start(('right',),'ruckig')
        deadline=time.monotonic()+2
        while not control.snapshot()['status'] and time.monotonic()<deadline:time.sleep(.005)
        assert control.snapshot()['status']['arms']=={'right':{'state':'跟随'}}
        assert actions==[{'stream':'arm_command/right','position':[.2]*6}]
        assert 'x1_data_collection.follow_worker' in launched[0]
        with (tmp_path/f'piper-x1-live-{os.getuid()}.lock').open('a') as another:
            with pytest.raises(BlockingIOError):fcntl.flock(another,fcntl.LOCK_EX|fcntl.LOCK_NB)
        control.pause()
        control.close()
        assert not control.snapshot()['running']
        assert control.control_lock is None
    finally:
        control.close()


@pytest.mark.parametrize('as_dict',[True,False])
def test_ros_command_callback_supports_jazzy_dict_and_object_message_info(as_dict):
    import ast
    from types import SimpleNamespace
    source=ast.parse((ROOT/'x1_data_collection/remote_source.py').read_text())
    command=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='command')
    received=[]
    namespace={'send':lambda *args,**kwargs:received.append((args,kwargs))}
    exec(compile(ast.Module(body=[command],type_ignores=[]),'remote_command','exec'),namespace)
    info={'publisher_gid':bytes([1,2,3]),'source_timestamp':123}
    if not as_dict:info=SimpleNamespace(**info)
    namespace['command']('arm_command/right',SimpleNamespace(data=[.1]*6),info)
    assert received[0][1]==dict(position=[.1]*6,publisher_gid='010203',dds_source_timestamp_ns=123)


def test_only_confirmed_sdk_target_is_forwarded_as_training_action():
    from types import SimpleNamespace
    session,requests,messages=Session(),queue.Queue(),[]
    logged=[]
    runtime=SimpleNamespace(_event=lambda name,**data:logged.append(name))
    session.runtimes={'right':runtime}
    thread=threading.Thread(target=serve,args=(session,requests,messages.append),daemon=True)
    thread.start()
    deadline=time.monotonic()+1
    while not messages and time.monotonic()<deadline:time.sleep(.005)
    runtime._event('command_attempt',target=[.9]*6)
    runtime._event('feedback',joints=[.1]*6)
    runtime._event('command_accepted',target=[.2]*6,source_sequence=42,rpc_duration_s=.01)
    deadline=time.monotonic()+1
    while not any(m['kind']=='action' for m in messages) and time.monotonic()<deadline:time.sleep(.005)
    requests.put({'command':'close'});thread.join(2)
    actions=[m['data'] for m in messages if m['kind']=='action']
    assert len(actions)==1
    assert actions[0]['stream']=='arm_command/right' and actions[0]['position']==[.2]*6
    assert actions[0]['source_sequence']==42
    assert actions[0]['publisher_gid'].startswith('sdk:')
    assert logged==['command_attempt','feedback','command_accepted']
