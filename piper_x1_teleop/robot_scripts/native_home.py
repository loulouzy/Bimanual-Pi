#!/usr/bin/env python3
"""Optional vendor ROS homing, with no x2robot SDK calls or joint publishers.

This is the vendor's complete homing operation, NOT the collection preset:
its installed configuration closes grippers and owns its lift/waist behavior.
Only --execute starts motion. --check performs reads only.
"""
import argparse
import json
import math
import signal
import sys
import threading
import time

HOME_SERVICE = '/application/request/homing'
TASK_SERVICE = '/application/request/get_current_task_info'
STOP_SERVICE = '/application/request/task_operation'
HOME_TASK = 6
HOME_MODES = (9, 11)


def task_error(task):
    if task['type']==0 and task['status']==1 and task['error_code']==4:return
    if task['error_code']:
        raise RuntimeError(f'厂家当前任务异常：{task}；请先在厂家控制台恢复，未自动清错或重启')


def home_finished(snapshot, accepted, after):
    """A service receipt alone never proves a completed physical operation."""
    return (accepted and snapshot['mode_received'] >= after
            and snapshot['mode'] in HOME_MODES and snapshot['planner'] == 3
            and max(abs(v) for q in snapshot['arms'].values() for v in q) < .03)


class NativeHome:
    def __init__(self, transport, cancelled, emit=print, clock=time.monotonic):
        self.io,self.cancelled,self.emit,self.clock = transport,cancelled,emit,clock
        self.issued = False
        self.accepted = False
        self.stop_future = None
        self.cancel_attempted = False

    def cancel(self):
        """Stop only the homing task this operation may have started, once."""
        if not self.issued or self.cancel_attempted:return
        self.cancel_attempted=True
        self.emit('请求中断厂家归位；等待厂家停止回执，不重发归位请求。')
        deadline = self.clock()+15
        sent = None
        acknowledged = False
        while self.clock() < deadline:
            self.io.spin(.05)
            task = self.io.task()
            if task is None:continue
            if task['type'] == HOME_TASK:
                if sent is None:sent=self.io.stop_home()
                if sent.done():
                    response=sent.result()
                    if not response.res:raise RuntimeError(f'厂家拒绝中断归位，error_code={response.error_code}；停止状态未确认')
                    acknowledged=True
            elif sent is None and (self.io.start_done() or self.accepted):
                # Do not send a global stop to SDK/teleoperation/other tasks.
                if task['type']==0 or task['status']==1:return
            elif acknowledged:return
        raise RuntimeError('厂家归位中断未能确认；不要启动其他控制，请检查厂家状态或硬件急停')

    def run(self, execute=False):
        try:
            deadline=self.clock()+15
            while True:
                if execute and self.cancelled():return '归位已取消，未发送请求'
                self.io.spin(.05)
                snapshot=self.io.snapshot()
                task=snapshot['task'];task_error(task)
                # A last SDK client may take several seconds to release its task.
                # Wait/read only; never stop or reset another owner's task.
                idle=task['type']==0 or (task['status']==1 and task['error_code']==0)
                if idle or not execute:break
                if self.clock()>=deadline:
                    raise RuntimeError(f'厂家其他任务尚未释放：{task}；请在原控制窗口结束，未执行归位')
            self.io.require_services()
            self.emit('ROS只读检查通过：双臂／夹爪／升降／保护反馈新鲜，厂家归位及中断服务可用。')
            self.emit('厂家ROS归位：双臂零位，夹爪按厂家配置闭合；不保证升降为0.304 m。')
            self.emit('当前关节：'+json.dumps(snapshot['arms'],ensure_ascii=False))
            if not execute:return '只读检查结束，未请求归位、模式切换或运动'
            if self.cancelled():return '归位已取消，未发送请求'
            self.io.require_services()
            started=self.clock()
            self.io.start_home()  # At most one mutation, never replay on timeout.
            self.issued=True
            stable=None
            observed_started=False
            while self.clock()-started < 180:
                self.io.spin(.05)
                if self.cancelled():
                    self.cancel();return '厂家归位已中断；保持停止'
                snapshot=self.io.snapshot()
                task_error(snapshot['task'])
                if self.io.start_done() and not self.accepted:
                    response=self.io.start_result()
                    if not response.res:
                        raise RuntimeError(f'厂家拒绝ROS归位，error_code={response.error_code}；不重发请求')
                    self.accepted=True
                    self.emit('厂家已接收ROS归位请求，等待规划器完成与真实关节到位。')
                if not self.accepted and self.clock()-started > 15:
                    raise RuntimeError('ROS归位请求回执超时，执行状态可能未知；不重发请求')
                if (snapshot['task']['type']==HOME_TASK and snapshot['task']['status'] not in (0,1)) or (snapshot['mode'] in HOME_MODES and snapshot['planner']==2):
                    observed_started=True
                if observed_started and home_finished(snapshot,self.accepted,started):
                    stable=self.clock() if stable is None else stable
                    if self.clock()-stable >= .3:
                        return '厂家ROS双臂归位完成（真实关节误差 < 0.03 rad）；保持停止'
                else:stable=None
            raise RuntimeError('厂家ROS归位超过180秒，申请中断')
        except Exception:
            if self.issued:
                try:self.cancel()
                except Exception as exc:self.emit(str(exc))
            raise


class RosTransport:
    def __init__(self):
        import rclpy
        from sensor_msgs.msg import JointState
        from x2robot_msgs.msg import RobotArmState
        from protocol.msg import ModeControllerEnabledStatus
        from protocol.srv import RequestHoming,GetCurrentTaskInfo,TaskOperation
        from rclpy.qos import QoSProfile,ReliabilityPolicy
        self.rclpy=rclpy;rclpy.init()
        self.node=rclpy.create_node('piper_native_factory_home')
        self.samples={};self.protection=None;self.mode=None;self.task_sample=None
        self.start_future=None;self.task_future=None;self.task_started=0.
        self.start_client=self.node.create_client(RequestHoming,HOME_SERVICE)
        self.task_client=self.node.create_client(GetCurrentTaskInfo,TASK_SERVICE)
        self.stop_client=self.node.create_client(TaskOperation,STOP_SERVICE)
        self.RequestHoming,self.GetCurrentTaskInfo,self.TaskOperation=RequestHoming,GetCurrentTaskInfo,TaskOperation
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        names={s+'_arm':[f'{s}_arm_joint{i}' for i in range(1,7)] for s in ('left','right')}
        names.update({s+'_gripper':[s+'_arm_gripper'] for s in ('left','right')});names['lift']=['lift_joint']
        self.names=names
        self.subs=[self.node.create_subscription(JointState,'/'+k+'/joint_states',
                    lambda m,k=k:self.joints(k,m),qos) for k in names]
        self.subs.append(self.node.create_subscription(RobotArmState,'/robot_state',self.state,10))
        self.subs.append(self.node.create_subscription(ModeControllerEnabledStatus,
              '/realtime_controller_manager/mode_controller_enabled_status',self.controller,10))

    def joints(self,key,msg):
        stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        if not 0 <= (self.node.get_clock().now().nanoseconds-stamp)/1e9 < .5:return
        if list(msg.name)!=self.names[key] or len(msg.position)!=len(msg.name):return
        if not all(math.isfinite(x) for x in msg.position):return
        old=self.samples.get(key)
        if old and stamp <= old[2]:return
        self.samples[key]=(list(msg.position),time.monotonic(),stamp)

    def state(self,msg):self.protection=(int(msg.robot_state),msg.error_msg,time.monotonic())
    def controller(self,msg):self.mode=(int(msg.mode),bool(msg.ready),int(msg.motion_planner_status),time.monotonic())
    def spin(self,timeout):
        if self.task_future is not None and self.task_future.done():
            task=self.task_future.result().task_info
            self.task_sample=({'type':int(task.type),'status':int(task.status),'error_code':int(task.error_code)},time.monotonic())
            self.task_future=None
        if self.task_future is not None and time.monotonic()-self.task_started>1:
            self.task_future.cancel();self.task_future=None
        if self.task_future is None and time.monotonic()-self.task_started>.2 and self.task_client.service_is_ready():
            self.task_started=time.monotonic();self.task_future=self.task_client.call_async(self.GetCurrentTaskInfo.Request())
        self.rclpy.spin_once(self.node,timeout_sec=timeout)

    def task(self):
        if self.task_sample is not None and time.monotonic()-self.task_sample[1]<.75:return self.task_sample[0]
        return None

    def snapshot(self):
        # Initial discovery can wait; after issuing an autonomous request, any
        # feedback gap is fatal so the caller attempts an explicit home stop.
        deadline=time.monotonic()+(5 if self.start_future is None else .5)
        while True:
            now=time.monotonic()
            p=self.protection
            if p and (p[0]==7 or p[1].strip()):raise RuntimeError('机器人保护／故障：'+p[1])
            fresh=(p and now-p[2]<.5 and self.mode and now-self.mode[3]<.5 and self.task() is not None
                   and all(k in self.samples and now-self.samples[k][1]<.5 for k in self.names))
            if fresh:
                return dict(task=dict(self.task()),arms={s:self.samples[s+'_arm'][0] for s in ('left','right')},
                            mode=self.mode[0],planner=self.mode[2],mode_received=self.mode[3])
            if time.monotonic()>=deadline:raise RuntimeError('ROS归位反馈缺失或过期；未确认机器人真实状态')
            self.spin(.05)

    def require_services(self):
        for client in (self.start_client,self.task_client,self.stop_client):
            if not client.wait_for_service(timeout_sec=2):raise RuntimeError('厂家归位／状态／中断服务不可用，未执行归位')
    def start_home(self):self.start_future=self.start_client.call_async(self.RequestHoming.Request())
    def start_done(self):return self.start_future is not None and self.start_future.done()
    def start_result(self):return self.start_future.result()
    def stop_home(self):
        return self.stop_client.call_async(self.TaskOperation.Request(operation_type=2,task_type=HOME_TASK,is_from_remote=False))
    def stop_sdk(self):
        return self.stop_client.call_async(self.TaskOperation.Request(operation_type=2,task_type=5,is_from_remote=False))
    def close(self):self.node.destroy_node();self.rclpy.try_shutdown()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    model=json.load(open('/opt/xr/config/device_config.json')).get('model')
    if str(model).lower()!='ex001':raise RuntimeError('厂家ROS归位仅核对过EX001，拒绝在其他机型执行')
    stop=threading.Event();last=[time.monotonic()]
    def consume():
        try:
            for line in sys.stdin:
                if line.strip()=='alive':last[0]=time.monotonic()
                elif line.strip()=='cancel':stop.set()
        finally:stop.set()
    if args.execute:threading.Thread(target=consume,daemon=True).start()
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.set())
    cancelled=lambda:stop.is_set() or (args.execute and time.monotonic()-last[0]>5)
    io=RosTransport()
    try:
        io.require_services()
        print(NativeHome(io,cancelled,emit=lambda s:print(s,flush=True)).run(args.execute),flush=True)
    finally:io.close()

if __name__=='__main__':
    try:main()
    except Exception as exc:print('ROS归位失败：'+str(exc),flush=True);sys.exit(1)
