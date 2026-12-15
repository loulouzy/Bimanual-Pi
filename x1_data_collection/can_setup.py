"""Enable identified local SocketCAN adapters; never send arm commands.

The privileged entry point uses only the standard library and runs with Python
isolated mode. No GUI, ROS, SDK, workspace configuration or policy is loaded.
"""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

IP = '/usr/sbin/ip'
BITRATE = 1_000_000


def validated_arms(arms):
    if not isinstance(arms, dict) or set(arms) != {'left', 'right'}:
        raise ValueError('必须配置左右两只 CAN 适配器')
    result = {}
    for side in ('left', 'right'):
        spec = arms[side]
        interface, serial = spec['interface'], spec['serial'].upper()
        if not re.fullmatch(r'can[0-9A-Za-z_]{1,12}', interface):
            raise ValueError('CAN 接口名称无效')
        if not re.fullmatch(r'[0-9A-F]{8,64}', serial):
            raise ValueError('CAN USB 序列号无效')
        result[side] = dict(interface=interface, serial=serial)
    if (len({s['interface'] for s in result.values()}) != 2 or
            len({s['serial'] for s in result.values()}) != 2):
        raise ValueError('左右 CAN 接口和序列号不能重复')
    return result


def adapter_serial(interface):
    device = Path('/sys/class/net') / interface / 'device'
    if not device.exists():
        raise RuntimeError(interface + ' 未连接，请检查 USB-CAN')
    device = device.resolve()
    for parent in (device, *device.parents):
        path = parent / 'serial'
        if path.is_file():
            return path.read_text().strip().upper()
    raise RuntimeError(interface + ' 无法读取 USB 序列号')


def ip_run(*args):
    result = subprocess.run([IP, *args], capture_output=True, text=True, timeout=5)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or 'CAN 接口操作失败')
    return result.stdout


def inspect_can(arms):
    result = {}
    for side, spec in validated_arms(arms).items():
        interface = spec['interface']
        if adapter_serial(interface) != spec['serial']:
            raise RuntimeError(interface + ' USB 序列号与配置不匹配，未启用 CAN')
        info = json.loads(ip_run('-details', '-json', 'link', 'show', 'dev', interface))[0]
        link = info.get('linkinfo', {})
        if link.get('info_kind') != 'can':
            raise RuntimeError(interface + ' 不是 SocketCAN 接口')
        data = link.get('info_data', {})
        up = 'UP' in info.get('flags', [])
        bitrate = data.get('bittiming', {}).get('bitrate')
        if up and bitrate != BITRATE:
            raise RuntimeError(interface + ' 已启用但不是 1 Mbps；请先停止使用并手动检查波特率')
        if up and data.get('state') in ('BUS-OFF', 'STOPPED'):
            raise RuntimeError(interface + ' 状态异常：' + data['state'] + '，请检查 CAN 接线')
        result[side] = dict(interface=interface, up=up, bitrate=bitrate)
    return result


def apply_can(arms):
    if os.geteuid() != 0:
        raise RuntimeError('启用 CAN 需要管理员权限')
    # Validate BOTH identities before changing either interface, then recheck
    # before each operation in case a USB adapter was removed during the dialog.
    state = inspect_can(arms)
    for side, spec in validated_arms(arms).items():
        if not state[side]['up']:
            inspect_can(arms)
            ip_run('link', 'set', 'dev', spec['interface'], 'type', 'can', 'bitrate', str(BITRATE))
            inspect_can(arms)
            ip_run('link', 'set', 'dev', spec['interface'], 'up')
    return inspect_can(arms)


def enable_can(arms):
    arms = validated_arms(arms)
    lock_path = Path(os.environ.get('XDG_RUNTIME_DIR', '/tmp')) / f'piper-x1-live-{os.getuid()}.lock'
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('独立控制台或示教仍占用 CAN，请先断开示教') from None
        state = inspect_can(arms)
        if not all(s['up'] for s in state.values()):
            if os.geteuid() == 0:
                apply_can(arms)
            else:
                try:
                    result = subprocess.run([
                        '/usr/bin/pkexec', '/usr/bin/python3', '-I', str(Path(__file__).resolve()),
                        '--apply', json.dumps(arms)], capture_output=True, text=True, timeout=120)
                except FileNotFoundError:
                    raise RuntimeError('缺少 pkexec，无法打开系统管理员认证窗口') from None
                except subprocess.TimeoutExpired:
                    raise RuntimeError('CAN 启用认证超时，请检查接口状态后重试') from None
                if result.returncode in (126, 127):
                    raise RuntimeError('CAN 启用未完成：管理员认证已取消或未授权')
                if result.returncode:
                    raise RuntimeError(result.stderr.strip() or 'CAN 启用失败，请检查 USB 接线')
        state = inspect_can(arms)
        if not all(s['up'] and s['bitrate'] == BITRATE for s in state.values()):
            raise RuntimeError('CAN 未完全启用，请检查 USB 接线后重试')
    names = '、'.join(s['interface'] for s in state.values())
    return f'CAN 已启用：{names} · 1 Mbps'


if __name__ == '__main__':
    try:
        if len(sys.argv) != 3 or sys.argv[1] != '--apply':
            raise ValueError('此入口只用于 GUI 的 CAN 启用认证')
        apply_can(json.loads(sys.argv[2]))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
