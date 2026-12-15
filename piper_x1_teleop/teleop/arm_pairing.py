"""Physical leader to robot-arm assignment, independent of joint-angle mapping."""
import json
import os
from pathlib import Path
import stat
import tempfile

SIDES = ('left', 'right')
ARM_PAIRINGS = {
    '同名对应（左→左，右→右）': 'same_side',
    '左右交换（左→右，右→左）': 'cross_side',
}
MOTION_DIRECTIONS = {
    '原方向': 'native',
    '左右方向补偿（前后／上下不变）': 'mirror_lateral',
}


def validate_motion_direction(mode):
    if mode not in MOTION_DIRECTIONS.values():
        raise ValueError('运动方向必须为 native 或 mirror_lateral')
    return mode


def motion_direction_label(mode):
    validate_motion_direction(mode)
    return next(label for label,value in MOTION_DIRECTIONS.items() if value==mode)


def validate_arm_pairing(mode):
    if mode not in ARM_PAIRINGS.values():
        raise ValueError('主从对应模式必须为 same_side 或 cross_side')
    return mode


def leader_side_for(robot_side, mode):
    validate_arm_pairing(mode)
    if robot_side not in SIDES:
        raise ValueError('机器人侧别必须为 left 或 right')
    return robot_side if mode == 'same_side' else SIDES[1-SIDES.index(robot_side)]


def pairing_label(mode):
    validate_arm_pairing(mode)
    return next(label for label, value in ARM_PAIRINGS.items() if value == mode)


def read_arm_pairing(path):
    data = json.loads(Path(path).read_text())
    return validate_arm_pairing(data.get('arm_pairing', 'same_side'))


def save_arm_pairing(path, mode):
    """Only update the assignment; CAN identities always describe physical arms."""
    save_control_options(path,arm_pairing=validate_arm_pairing(mode))


def save_motion_direction(path, mode):
    save_control_options(path,motion_direction=validate_motion_direction(mode))


def save_control_options(path, **options):
    path = Path(path)
    data = json.loads(path.read_text())
    data.update(options)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        os.fchmod(fd, stat.S_IMODE(path.stat().st_mode))
        with os.fdopen(fd, 'w') as file:
            fd = None
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    finally:
        if fd is not None:
            os.close(fd)
        if os.path.exists(name):
            os.unlink(name)
