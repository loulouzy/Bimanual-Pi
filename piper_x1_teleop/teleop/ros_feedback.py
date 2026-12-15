"""Read timestamped hardware joint feedback over an SSH ROS subscriber."""
import json
import math
import os
import subprocess
import threading
import time
import shlex
from collections import deque
from uuid import uuid4
from .feedback_runner import RUNNER
from .robot import JointFeedback, FeedbackUnavailable, FeedbackDisconnected
from .kinematics import vector
if __package__ == 'teleop':
    from robot_scripts.sdk_task_state import SDK_STATUS_MAX_AGE_S
else:
    from ..robot_scripts.sdk_task_state import SDK_STATUS_MAX_AGE_S

REMOTE = '''import json,time,sys
print(json.dumps(dict(startup_stage='importing_ros')),flush=True)
import rclpy
from sensor_msgs.msg import JointState
from x2robot_msgs.msg import RobotArmState
from protocol.srv import GetCurrentTaskInfo
from protocol.msg import SdkStatus
from rclpy.qos import QoSProfile,ReliabilityPolicy
rclpy.init()
print(json.dumps(dict(startup_stage='creating_ros_node')),flush=True)
n=rclpy.create_node('piper_readonly_feedback_'+sys.argv[1][-8:])
last={}
qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
def emit(side,m):
 now=time.monotonic()
 if now-last.get(side,0)<__PERIOD__:return
 last[side]=now
 stamp=m.header.stamp.sec*1000000000+m.header.stamp.nanosec
 age=(n.get_clock().now().nanoseconds-stamp)/1e9
 if not 0<=age<__MAX_AGE__:return
 print(json.dumps(dict(side=side,stamp=stamp,names=list(m.name),q=list(m.position))),flush=True)
subs=[n.create_subscription(JointState,'/'+side+'_arm/joint_states',lambda m,s=side:emit(s,m),qos) for side in __SIDES__]
previous_state=None
state_sent_at=0.
def state(m):
 global previous_state,state_sent_at
 now=time.monotonic()
 value=(int(m.robot_state),m.error_msg)
 if value==previous_state and now-state_sent_at<.05:return
 previous_state,state_sent_at=value,now
 print(json.dumps(dict(robot_error=m.error_msg,robot_state=int(m.robot_state))),flush=True)
state_sub=n.create_subscription(RobotArmState,'/robot_state',state,10)
def sdk_status(m):
 print(json.dumps(dict(sdk_status=dict(status=int(m.status),error_reason=m.error_reason))),flush=True)
sdk_sub=n.create_subscription(SdkStatus,'/sdk/status',sdk_status,qos)
task_client=n.create_client(GetCurrentTaskInfo,'/application/request/get_current_task_info')
task_future=None
task_started=0.
def task_query():
 global task_future,task_started
 if task_future is not None and not task_future.done():
  if time.monotonic()-task_started<1:return
  task_future.cancel()
 if not task_client.service_is_ready():return
 task_started=time.monotonic()
 task_future=task_client.call_async(GetCurrentTaskInfo.Request())
 def done(future):
  if future.cancelled():return
  try:
   task=future.result().task_info
   print(json.dumps(dict(sdk_task=dict(type=int(task.type),status=int(task.status),error_code=int(task.error_code)))),flush=True)
  except Exception:pass
 task_future.add_done_callback(done)
task_timer=n.create_timer(.2,task_query)
print(json.dumps(dict(startup_stage='waiting_for_fresh_joint_and_protection_state')),flush=True)
rclpy.spin(n)
'''

class ROSFeedback:
    def __init__(self, host, *, sides=('left','right'), max_age_s=.3, rate_hz=100, startup_timeout_s=8):
        if not sides or len(set(sides))!=len(sides) or any(s not in ('left','right') for s in sides):
            raise ValueError('invalid feedback arm sides')
        if not math.isfinite(max_age_s) or max_age_s<=0 or not math.isfinite(rate_hz) or not 0<rate_hz<=100:
            raise ValueError('invalid feedback age or rate')
        self.sides,self.max_age_s=tuple(sides),max_age_s
        self.lock=threading.Lock()
        self.samples={}
        self.sdk_task=None
        self.sdk_status=None
        self.error=None
        self.stream_closed=False
        self.robot_error=None
        self.robot_state_received_at=None
        if not math.isfinite(startup_timeout_s) or startup_timeout_s<=0:
            raise ValueError('invalid feedback startup timeout')
        self.stop=threading.Event()
        self.close_lock=threading.Lock()
        self.startup_stage='opening_ssh'
        self.stderr_tail=deque(maxlen=12)
        self.session_token='piper-feedback-'+uuid4().hex
        remote=REMOTE.replace('__SIDES__',repr(self.sides)).replace('__PERIOD__',repr(1/rate_hz)).replace('__MAX_AGE__',repr(max_age_s))
        container=os.environ.get('X1_SDK_CONTAINER','x1-sdk-server')
        command='docker exec -i '+shlex.quote(container)+' python3 -u -c '+shlex.quote(RUNNER)+' '+shlex.quote(remote)+' '+shlex.quote(self.session_token)
        self.process=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=5',host,
            command],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
        self.thread=threading.Thread(target=self._run,daemon=True)
        self.thread.start()
        self.stderr_thread=threading.Thread(target=self._read_stderr,daemon=True)
        self.lease_thread=threading.Thread(target=self._lease,daemon=True)
        self.stderr_thread.start();self.lease_thread.start()
        deadline=time.monotonic()+startup_timeout_s
        while time.monotonic()<deadline:
            with self.lock:
                if len(self.samples)==len(self.sides) and self.robot_error is not None:return
                if self.error:break
            time.sleep(.02)
        with self.lock:
            error,closed,stage=self.error,self.stream_closed,self.startup_stage
            received=','.join(sorted(self.samples)) or 'none'
        self.close()
        detail=' | '.join(self.stderr_tail)[-1600:]
        if error and not closed:
            raise RuntimeError('ROS feedback unavailable: '+str(error))
        if error:
            raise FeedbackDisconnected(f'ROS反馈进程退出：{error}；阶段={stage}；{detail}')
        raise FeedbackUnavailable(f'ROS反馈启动超时（{startup_timeout_s:g}s）；阶段={stage}；已收到关节={received}；{detail}')

    def _lease(self):
        try:
            while not self.stop.is_set():
                self.process.stdin.write('alive\n');self.process.stdin.flush()
                if self.stop.wait(1.):break
        except (BrokenPipeError,OSError,ValueError):pass

    def _read_stderr(self):
        for line in self.process.stderr:
            self.stderr_tail.append(line.strip()[-512:])

    def _run(self):
        try:
            for line in self.process.stdout:
                try:msg=json.loads(line)
                except json.JSONDecodeError:continue
                if 'startup_stage' in msg:
                    with self.lock:self.startup_stage=str(msg['startup_stage'])[:120]
                    continue
                if 'robot_state' in msg:
                    with self.lock:
                        self.robot_error = (msg['robot_error'] or '机器人保护停止') if msg['robot_state']==7 or msg['robot_error'].strip() else ''
                        self.robot_state_received_at=time.monotonic()
                    continue
                if 'sdk_task' in msg:
                    task=msg['sdk_task']
                    if set(task)!={'type','status','error_code'} or any(type(v) is not int or not 0<=v<=255 for v in task.values()):
                        raise ValueError('厂家SDK任务状态无效')
                    with self.lock:self.sdk_task=(dict(task),time.monotonic())
                    continue
                if 'sdk_status' in msg:
                    sdk=msg['sdk_status']
                    if (set(sdk)!={'status','error_reason'} or type(sdk['status']) is not int
                            or sdk['status'] not in (0,1,2,3) or not isinstance(sdk['error_reason'],str)):
                        raise ValueError('厂家SDK实时状态无效')
                    with self.lock:self.sdk_status=(dict(sdk),time.monotonic())
                    continue
                side=msg['side']
                if side not in self.sides or msg['names']!=[f'{side}_arm_joint{i}' for i in range(1,7)]:
                    raise ValueError('unexpected ROS joint order')
                try:
                    joints=vector(msg['q'])
                except ValueError as exc:
                    raise ValueError(f'{side} 真实关节反馈包含 NaN/Inf 或长度不是 6；请核对厂家硬件与控制服务') from exc
                sample=JointFeedback(joints,int(msg['stamp']))
                with self.lock:self.samples[side]=(sample,time.monotonic())
            if not getattr(self,'stop',threading.Event()).is_set():
                self.stream_closed=True
                self.error='SSH feedback stream closed'
        except Exception as e:self.error=str(e)

    def read(self,side):
        with self.lock:
            if side not in self.sides:
                raise ValueError('feedback side not subscribed')
            now=time.monotonic()
            sample=self.samples.get(side)
            if self.robot_error:
                raise RuntimeError('机器人保护状态：'+self.robot_error)
            if self.robot_error is None:
                raise FeedbackUnavailable('尚未收到机器人保护状态')
            if self.error:
                if getattr(self,'stream_closed',False):
                    raise FeedbackDisconnected('ROS 反馈连接中断，等待只读重连')
                raise RuntimeError('ROS feedback stream failed: '+str(self.error))
            if self.robot_state_received_at is None or now-self.robot_state_received_at>self.max_age_s:
                raise FeedbackUnavailable('机器人保护状态更新过期')
            if sample is None:
                raise FeedbackUnavailable('尚未收到 ROS 关节反馈')
            age=now-sample[1]
            if not 0<=age<=self.max_age_s:
                raise FeedbackUnavailable(f'ROS 关节反馈间隔 {age*1000:.0f} ms，超过 {self.max_age_s*1000:.0f} ms')
            return sample[0]

    def read_sdk_task(self, *, after=0., timeout=3., include_sdk_status=False):
        deadline=time.monotonic()+timeout
        while True:
            with self.lock:
                if self.robot_error:
                    raise RuntimeError('机器人保护状态：'+self.robot_error)
                if self.error:
                    raise FeedbackUnavailable('无法确认厂家任务状态：'+str(self.error))
                now=time.monotonic()
                item=self.sdk_task
                if (self.robot_state_received_at is not None and
                    now-self.robot_state_received_at<=self.max_age_s and item is not None and
                    item[1]>=after and now-item[1]<=.75):
                    result=dict(item[0])
                    sdk=self.sdk_status
                    if not include_sdk_status:return result
                    if sdk is not None and sdk[1]>=after and now-sdk[1]<=SDK_STATUS_MAX_AGE_S:
                        result['sdk_status']=dict(sdk[0])
                        return result
            if time.monotonic()>=deadline:
                # A mode request must not be attempted repeatedly without
                # authoritative task status, even if joint telemetry works.
                raise RuntimeError('无法读取新鲜厂家SDK任务状态／SDK实时状态；未切换模式，请检查application与SDK服务')
            if self.stop.wait(.02):raise RuntimeError('示教反馈已关闭，未切换模式')

    def close(self):
        with self.close_lock:
            self.stop.set()
            self.lease_thread.join(timeout=.2)
            if not self.lease_thread.is_alive():
                try:self.process.stdin.close()  # Remote EOF triggers scoped group cleanup.
                except (BrokenPipeError,OSError):pass
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=2)
            self.thread.join(timeout=1)
            self.stderr_thread.join(timeout=1)
            self.lease_thread.join(timeout=1)
