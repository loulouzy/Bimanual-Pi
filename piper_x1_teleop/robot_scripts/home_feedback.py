"""Read-only ROS feedback for the host-side factory homing script."""
import json
import math
import os
import subprocess
import threading
import time
import uuid
from readonly_supervisor import RUNNER
from sdk_task_state import SDK_STATUS_MAX_AGE_S
from types import SimpleNamespace


NAMES = {side+'_arm':[f'{side}_arm_joint{i}' for i in range(1,7)] for side in ('left','right')}
NAMES.update({side+'_gripper':[side+'_arm_gripper'] for side in ('left','right')})
NAMES['lift'] = ['lift_joint']

REMOTE = '''import json,time,rclpy
from sensor_msgs.msg import JointState
from x2robot_msgs.msg import RobotArmState
from protocol.srv import GetCurrentTaskInfo
from protocol.msg import SdkStatus
from rclpy.qos import QoSProfile,ReliabilityPolicy
rclpy.init();n=rclpy.create_node('piper_factory_home_feedback');last={}
qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
def emit(key,m):
 now=time.monotonic()
 if now-last.get(key,0)<.02:return
 stamp=m.header.stamp.sec*10**9+m.header.stamp.nanosec
 age=(n.get_clock().now().nanoseconds-stamp)/1e9
 if not 0<=age<.5:return
 last[key]=now
 print(json.dumps(dict(key=key,names=list(m.name),q=list(m.position),stamp=stamp)),flush=True)
keys=('left_arm','right_arm','left_gripper','right_gripper','lift')
subs=[n.create_subscription(JointState,'/'+k+'/joint_states',lambda m,k=k:emit(k,m),qos) for k in keys]
def state(m):
 now=time.monotonic()
 if now-last.get('state',0)<.05 and m.robot_state!=7 and not m.error_msg.strip():return
 last['state']=now
 print(json.dumps(dict(state=int(m.robot_state),error=m.error_msg)),flush=True)
sub=n.create_subscription(RobotArmState,'/robot_state',state,10)
def sdk_status(m):
 print(json.dumps(dict(sdk_status=dict(status=int(m.status),error_reason=m.error_reason))),flush=True)
sdk_sub=n.create_subscription(SdkStatus,'/sdk/status',sdk_status,qos)
task_client=n.create_client(GetCurrentTaskInfo,'/application/request/get_current_task_info')
pending=None;query_started=0.
def task_query():
 global pending,query_started
 if pending is not None and not pending.done():
  if time.monotonic()-query_started<1:return
  pending.cancel()
 if not task_client.service_is_ready():return
 query_started=time.monotonic()
 pending=task_client.call_async(GetCurrentTaskInfo.Request())
 def done(f):
  if f.cancelled():return
  try:
   task=f.result().task_info
   print(json.dumps(dict(sdk_task=dict(type=int(task.type),status=int(task.status),error_code=int(task.error_code)))),flush=True)
  except Exception:pass
 pending.add_done_callback(done)
task_timer=n.create_timer(.5,task_query)
rclpy.spin(n)
'''


class FeedbackNotReady(RuntimeError):
    pass


class HomeFeedback:
    def __init__(self):
        self.lock = threading.RLock()
        self.samples = {}
        self.state = None
        self.sdk_task = None
        self.sdk_status = None
        self.error = None
        self.process = self.thread = None
        self.closed = False
        self.last_start = -float('inf')
        self.waited_s = 0.
        self.generation = 0

    def _start(self):
        if self.error:
            raise RuntimeError(self.error)
        if self.closed:
            raise RuntimeError('归位反馈已关闭')
        if self.process is not None and self.process.poll() is None:
            return
        now = time.monotonic()
        if now-self.last_start < 1.:
            raise FeedbackNotReady('等待只读反馈订阅重连')
        if self.thread is not None:
            self.thread.join(timeout=1.)
        self.last_start = now
        with self.lock:
            self.samples.clear()
            self.state = None
            self.sdk_task = None
            self.sdk_status = None
        container = os.environ.get('X1_SDK_CONTAINER', 'x1-sdk-server')
        self.process = subprocess.Popen(['docker','exec','-i',container,'python3','-u','-c',
            RUNNER,REMOTE,'piper-home-feedback-'+uuid.uuid4().hex],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
        self.thread = threading.Thread(target=self._run,args=(self.process,),daemon=True)
        self.thread.start()
        threading.Thread(target=self._heartbeat,args=(self.process,),daemon=True).start()

    def _heartbeat(self, process):
        while not self.closed and process.poll() is None:
            try:process.stdin.write('alive\n');process.stdin.flush()
            except (BrokenPipeError,OSError,ValueError):break
            time.sleep(.5)
        try:process.stdin.close()
        except (OSError,ValueError):pass

    def _accept(self, msg):
        now = time.monotonic()
        with self.lock:
            if 'sdk_status' in msg:
                sdk = msg['sdk_status']
                if (set(sdk) != {'status','error_reason'} or type(sdk['status']) is not int
                        or sdk['status'] not in (0,1,2,3) or not isinstance(sdk['error_reason'],str)):
                    raise ValueError('归位SDK实时状态数据无效')
                self.sdk_status = (dict(sdk),now)
                return
            if 'sdk_task' in msg:
                task = msg['sdk_task']
                if set(task) != {'type','status','error_code'} or any(type(v) is not int or not 0 <= v <= 255 for v in task.values()):
                    raise ValueError('归位SDK任务状态数据无效')
                self.sdk_task = (dict(task),now)
                return
            if 'state' in msg:
                self.state = (msg['state'],msg['error'],now)
                return
            key,q,stamp = msg['key'],msg['q'],int(msg['stamp'])
            if key not in NAMES or msg['names'] != NAMES[key] or len(q) != len(NAMES[key]):
                raise ValueError('归位反馈关节名称／顺序／维度不匹配')
            if not all(math.isfinite(x) for x in q) or stamp <= 0:
                raise ValueError('归位反馈包含 NaN/Inf 或无效源时间戳')
            previous = self.samples.get(key)
            if previous is not None and stamp <= previous[1]:
                return  # Repeated timestamps never refresh a stale sample.
            self.samples[key] = (list(q),stamp,now)

    def _run(self, process):
        try:
            for line in process.stdout:
                try:msg = json.loads(line)
                except json.JSONDecodeError:continue
                if 'startup_stage' in msg:continue
                self._accept(msg)
        except Exception as exc:
            with self.lock:self.error = '归位反馈无效：'+str(exc)

    def snapshot(self):
        self._start()
        now = time.monotonic()
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if self.state is not None and (self.state[0] == 7 or self.state[1].strip()):
                raise RuntimeError('机器人保护状态：'+(self.state[1] or '保护停止'))
            if self.process.poll() is not None:
                raise FeedbackNotReady('只读反馈订阅断开，等待重连')
            if self.state is None or now-self.state[2] > .5:
                raise FeedbackNotReady('等待新鲜机器人保护状态')
            missing = [k for k in NAMES if k not in self.samples or now-self.samples[k][2] > .5]
            if missing:
                raise FeedbackNotReady('等待新鲜反馈：'+', '.join(missing))
            return {k:list(v[0]) for k,v in self.samples.items()}

    def read(self, key):
        started,last_notice,waiting = time.monotonic(),-float('inf'),False
        try:
            while True:
                try:
                    snapshot = self.snapshot()
                    result = snapshot if key is None else snapshot[key]
                    if waiting:
                        self.generation += 1
                        print('真实反馈已恢复，从实测位置继续；未重发旧运动命令。',flush=True)
                    return result
                except FeedbackNotReady as exc:
                    waiting = True
                    now = time.monotonic()
                    if now-last_notice >= 1.:
                        print(str(exc)+'；停止新发送并等待，可中断归零。',flush=True)
                        last_notice = now
                    time.sleep(.05)
        finally:
            if waiting:self.waited_s += time.monotonic()-started

    def read_sdk_task(self, *, after=0., timeout=3., include_sdk_status=False):
        deadline = time.monotonic()+timeout
        while True:
            try:
                self.snapshot()  # Also require fresh joints and hardware protection.
                with self.lock:
                    item = self.sdk_task
                    if item is not None and item[1] >= after and time.monotonic()-item[1] <= .75:
                        result = dict(item[0])
                        sdk = self.sdk_status
                        if not include_sdk_status:
                            return result
                        if sdk is not None and sdk[1] >= after and time.monotonic()-sdk[1] <= SDK_STATUS_MAX_AGE_S:
                            result['sdk_status'] = dict(sdk[0])
                            return result
            except FeedbackNotReady:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError('无法读取新鲜SDK任务状态／SDK实时状态，未确认工作模式；未开始归位，请检查厂家application与SDK服务')
            time.sleep(.05)

    def close(self):
        self.closed = True
        if self.process is not None and self.process.poll() is None:
            try:self.process.stdin.close()
            except (OSError,ValueError):pass
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=2)
        if self.thread is not None:self.thread.join(timeout=2)


class FeedbackDevice:
    def __init__(self, sdk, feedback, key):
        self.sdk,self.feedback,self.key = sdk,feedback,key

    def __getattr__(self, name):
        return getattr(self.sdk,name)

    def get_joint_states(self, **kwargs):
        return SimpleNamespace(position=self.feedback.read(self.key))

    def get_position(self, **kwargs):
        return SimpleNamespace(position=self.feedback.read(self.key)[0])

    get_lift_position = get_position


class FeedbackRobot:
    def __init__(self, sdk, feedback):
        self.sdk,self.feedback = sdk,feedback
        for key in NAMES:
            setattr(self,key,FeedbackDevice(getattr(sdk,key),feedback,key))

    def __getattr__(self, name):
        return getattr(self.sdk,name)
