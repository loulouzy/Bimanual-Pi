"""Explicit lift-only movement with the shared control lock and input lease."""
import queue
import threading
import time
from .motion_worker import InputLease,main
from piper_x1_teleop.teleop.robot import X1Robot,require_success
from x1_data_collection.lift_worker import read_position


def execute_lift(robot,lift,target,stopped,lease,emit,timeout=60.,feedback_check=lambda:None):
    if not 0<=target<=.78:raise ValueError('升降目标超出范围')
    deadline=time.monotonic()+timeout
    def check():
        if stopped.is_set():raise RuntimeError('已取消升降移动')
        if time.monotonic()-lease.last_seen>.5:raise TimeoutError('升降控制保活中断')
        if time.monotonic()>=deadline:raise TimeoutError('升降移动超时')
        feedback_check()
    check();before=read_position(lift);check()
    emit(dict(event='lift_before',position_m=before,target_m=target))
    if abs(before-target)<=.003:return dict(position_m=before,target_m=target,already_aligned=True)
    from x2robot.sdk import LiftPosition
    issued=False
    try:
        robot.activate(lambda:not stopped.is_set() and time.monotonic()<deadline)
        check();issued=True
        require_success(lift.set_lift_position(LiftPosition(position=target),timeout=.5),'set lift height')
        emit(dict(event='lift_command_ack',target_m=target))
        stable=0
        while True:
            check();position=read_position(lift);check()
            emit(dict(event='lift_position',position_m=position,target_m=target))
            stable=stable+1 if abs(position-target)<=.003 else 0
            if stable>=3:return dict(position_m=position,target_m=target,already_aligned=False)
            stopped.wait(.1)
    except Exception:
        # Do not retry an ambiguous target RPC. On cancellation/error, make one
        # separately audited hold-at-fresh-feedback attempt if a target was issued.
        if issued:
            try:
                position=read_position(lift)
                if not 0<=position<=.78:raise ValueError('无法在有效范围内保持升降')
                require_success(lift.set_lift_position(LiftPosition(position=position),timeout=.5),'hold lift')
                emit(dict(event='lift_cancel_hold_ack',position_m=position))
            except Exception as exc:emit(dict(event='lift_cancel_hold_unknown',error=str(exc)))
        raise


def serve(requests,stopped,emit,lease=None):
    first=requests.get(timeout=5)
    if first.get('command')!='connect':raise ValueError('首条请求必须为 connect')
    config,settings=first['config'],first['settings'];lease=lease or InputLease()
    robot=X1Robot(config['robot_address'],config['rpc_timeout_s'],feedback_ssh_host=config['feedback_ssh_host'],
        feedback_timeout_s=config['feedback_timeout_s'],gripper_side=None)
    done=threading.Event()
    def cancel_connection():
        while not done.wait(.02):
            if stopped.is_set():robot.feedback_recovery_stop.set()
    threading.Thread(target=cancel_connection,daemon=True).start()
    try:
        robot.connect()
        if stopped.is_set():return
        from x2robot.sdk import LiftControllerStub
        lift=LiftControllerStub(robot.channels.get_channel('sensor'))
        emit(dict(connected=True))
        request=requests.get(timeout=5)
        if request.get('command')!='move_lift':raise ValueError('需要明确的升降移动请求')
        if time.monotonic()-request['sent_mono']>.3:raise ValueError('升降请求已过期')
        from .core import models, validate_measured_joints
        arms=models()
        def feedback_check():
            for side in ('left','right'):
                validate_measured_joints(robot.read_joints(side).joints, arms[side], side)
        result=execute_lift(robot,lift,settings['lift_reference_m'],stopped,lease,emit,feedback_check=feedback_check)
        emit(dict(lift_done=result))
    finally:
        stopped.set();robot.close();done.set()


if __name__=='__main__':main(serve)
