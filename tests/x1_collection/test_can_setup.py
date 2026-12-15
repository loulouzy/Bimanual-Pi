"""CAN identity, activation and authentication boundaries, without hardware changes."""
import fcntl
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from x1_data_collection import can_setup as setup
from x1_data_collection.core import load_config


@pytest.fixture
def arms():
    return load_config()['arms']


def states(arms, up):
    return {side:dict(interface=s['interface'], up=up, bitrate=1_000_000 if up else None)
            for side,s in arms.items()}


@pytest.fixture(autouse=True)
def runtime_dir(monkeypatch, tmp_path):
    monkeypatch.setenv('XDG_RUNTIME_DIR',str(tmp_path))


def test_both_usb_identities_checked_before_any_interface_change(arms,monkeypatch):
    commands=[]
    monkeypatch.setattr(setup.os,'geteuid',lambda:0)
    monkeypatch.setattr(setup,'adapter_serial',lambda name:'0'*32)
    monkeypatch.setattr(setup,'ip_run',lambda *args:commands.append(args))
    with pytest.raises(RuntimeError,match='序列号'):setup.apply_can(arms)
    assert commands==[]


def test_activation_is_idempotent_and_never_takes_an_up_interface_down(arms,monkeypatch):
    current={s['interface']:False for s in arms.values()};commands=[]
    monkeypatch.setattr(setup.os,'geteuid',lambda:0)
    serials={s['interface']:s['serial'] for s in arms.values()}
    monkeypatch.setattr(setup,'adapter_serial',serials.__getitem__)
    def ip(*args):
        commands.append(args)
        name=args[args.index('dev')+1]
        if args[0]=='-details':
            return json.dumps([dict(flags=['UP'] if current[name] else [],linkinfo=dict(
                info_kind='can',info_data=dict(state='ERROR-ACTIVE' if current[name] else 'STOPPED',
                                               bittiming=dict(bitrate=1_000_000))))])
        if args[-1]=='up':current[name]=True
        return ''
    monkeypatch.setattr(setup,'ip_run',ip)
    assert all(s['up'] for s in setup.apply_can(arms).values())
    mutations=[args for args in commands if args[0]=='link']
    assert len(mutations)==4
    assert all('down' not in args and 'name' not in args for args in mutations)
    commands.clear();setup.apply_can(arms)
    assert not any(args[0]=='link' for args in commands)


@pytest.mark.parametrize('state,bitrate',[('BUS-OFF',1_000_000),('ERROR-ACTIVE',500_000)])
def test_active_bus_fault_or_wrong_bitrate_refuses_reconfiguration(arms,monkeypatch,state,bitrate):
    serials={s['interface']:s['serial'] for s in arms.values()};calls=[]
    monkeypatch.setattr(setup,'adapter_serial',serials.__getitem__)
    def ip(*args):
        calls.append(args)
        return json.dumps([dict(flags=['UP'],linkinfo=dict(info_kind='can',
            info_data=dict(state=state,bittiming=dict(bitrate=bitrate))))])
    monkeypatch.setattr(setup,'ip_run',ip)
    with pytest.raises(RuntimeError):setup.inspect_can(arms)
    assert all(args[0]=='-details' for args in calls)


def test_already_enabled_skips_authentication(arms,monkeypatch):
    monkeypatch.setattr(setup,'inspect_can',lambda _:states(arms,True))
    monkeypatch.setattr(setup.subprocess,'run',lambda *_a,**_k:pytest.fail('no authentication needed'))
    assert 'CAN 已启用' in setup.enable_can(arms)


def test_auth_uses_isolated_system_python_and_checks_result(arms,monkeypatch):
    current=[False];calls=[]
    monkeypatch.setattr(setup.os,'geteuid',lambda:1002)
    monkeypatch.setattr(setup,'inspect_can',lambda _:states(arms,current[0]))
    def run(args,**kwargs):
        calls.append(args);current[0]=True
        return SimpleNamespace(returncode=0,stderr='')
    monkeypatch.setattr(setup.subprocess,'run',run)
    assert 'CAN 已启用' in setup.enable_can(arms)
    args=calls[0]
    assert args[:3]==['/usr/bin/pkexec','/usr/bin/python3','-I']
    assert Path(args[3]).is_absolute() and args[4]=='--apply'
    assert json.loads(args[5])==arms


@pytest.mark.parametrize('code',[126,127,1])
def test_cancelled_or_failed_auth_never_reports_enabled(arms,monkeypatch,code):
    monkeypatch.setattr(setup.os,'geteuid',lambda:1002)
    monkeypatch.setattr(setup,'inspect_can',lambda _:states(arms,False))
    monkeypatch.setattr(setup.subprocess,'run',lambda *_a,**_k:SimpleNamespace(returncode=code,stderr=''))
    with pytest.raises(RuntimeError):setup.enable_can(arms)


def test_external_controller_lock_blocks_activation(arms,monkeypatch,tmp_path):
    monkeypatch.setattr(setup,'inspect_can',lambda _:pytest.fail('controller owns CAN'))
    with (tmp_path/f'piper-x1-live-{os.getuid()}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(RuntimeError,match='独立控制台'):setup.enable_can(arms)


@pytest.mark.parametrize('interface',['eth0','can0;reboot','../can0','-can0'])
def test_non_can_or_shell_input_rejected(arms,interface):
    arms['left']['interface']=interface
    with pytest.raises(ValueError):setup.validated_arms(arms)
