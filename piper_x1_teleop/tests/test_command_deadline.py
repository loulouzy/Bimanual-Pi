"""Long-tail command ACKs are bounded by actual data freshness, never retried."""
from concurrent import futures
import time
import numpy as np
import pytest
grpc=pytest.importorskip('grpc')
from x2robot.sdk import LeftArmControllerStub,ExecutionResult
from teleop.robot import X1Robot,JointFeedback
from teleop.config import Config
from teleop.can_reader import LeaderSample
from teleop.runtime import Runtime


def wait_for(predicate,timeout=3):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if predicate():return
        time.sleep(.003)
    raise AssertionError('timeout')


def test_original_ack_can_arrive_after_300ms_without_a_retry():
    calls=[]
    def send(request,context):
        calls.append(time.monotonic());time.sleep(.32)
        return ExecutionResult(is_success=True).SerializeToString()
    server=grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler('xr.sdk.LeftArmController',
        {'SetJointPositions':grpc.unary_unary_rpc_method_handler(send)}),))
    port=server.add_insecure_port('127.0.0.1:0');server.start()
    channel=grpc.insecure_channel(f'127.0.0.1:{port}')
    grpc.channel_ready_future(channel).result(timeout=2)  # Exclude initial transport setup from the RPC deadline.
    r=X1Robot('unused',.3,controlled_side='left',command_rpc_timeout_s=.38)
    r.left_arm=LeftArmControllerStub(channel)
    try:
        r.send_joints_with_deadline('left',np.zeros(6),.38)
        assert len(calls)==1
        with pytest.raises(grpc.RpcError) as error:
            r.send_joints_with_deadline('left',np.zeros(6),.04)
        assert error.value.code()==grpc.StatusCode.DEADLINE_EXCEEDED
        time.sleep(.35)
        assert len(calls)==2  # Exactly one request per explicit call, no retries.
    finally:channel.close();server.stop(0).wait()


class Reader:
    def __init__(self,interface,callback,on_error,max_age_s):self.callback=callback
    def start(self):pass
    def close(self):pass


class Backend:
    simulated=False
    def __init__(self):self.timeouts=[]
    def connect(self):pass
    def read_joints(self,side):return JointFeedback(np.array([0.,.6,-.9,0.,0.,0.]),time.time_ns())
    def activate(self,should_continue=lambda:True):assert should_continue()
    def send_joints_with_deadline(self,side,q,timeout):self.timeouts.append(timeout)
    def send_joints(self,*args):raise AssertionError('must use bounded deadline')
    def close(self):pass


def test_command_deadline_shrinks_with_original_sample_age(tmp_path):
    cfg=Config(leader_can_interface='fake',live_motion_verified=True,continuous_follow=True,
               direct_joint_targets=True,input_timeout_s=.4,feedback_timeout_s=.5,rpc_timeout_s=.3,
               command_rpc_timeout_s=.38,rate_hz=100,log_directory=str(tmp_path))
    b=Backend();r=Runtime(cfg,backend=b,reader_factory=Reader);r.connect()
    try:
        wait_for(lambda:r.reader is not None and r.feedback is not None and r.feedback.source_advanced_at is not None)
        r.reader.callback(LeaderSample((0.,1.,-1.,0.,0.,0.),1,time.monotonic()-.30,()))
        r.align_and_follow();wait_for(lambda:bool(b.timeouts))
        assert 0<max(b.timeouts)<.1
        time.sleep(.12);count=len(b.timeouts);time.sleep(.04)
        assert len(b.timeouts)==count and r.state=='跟随'
    finally:r.close();assert r.closed_event.wait(3)


def test_deadline_cannot_outlive_freshness_configuration():
    with pytest.raises(ValueError,match='freshness'):
        Config(input_timeout_s=.4,feedback_timeout_s=.5,command_rpc_timeout_s=.45)


def test_unknown_command_outcome_is_not_retried_and_rpc_wait_is_visible(tmp_path):
    class TimedOut(Backend):
        def send_joints_with_deadline(self,side,q,timeout):
            self.timeouts.append(timeout);time.sleep(.04)
            raise TimeoutError('reply not received')
    cfg=Config(leader_can_interface='fake',live_motion_verified=True,continuous_follow=True,
               direct_joint_targets=True,input_timeout_s=.4,feedback_timeout_s=.5,rpc_timeout_s=.3,
               command_rpc_timeout_s=.38,rate_hz=100,log_directory=str(tmp_path))
    b=TimedOut();r=Runtime(cfg,backend=b,reader_factory=Reader);r.connect()
    try:
        wait_for(lambda:r.reader is not None and r.feedback is not None and r.feedback.source_advanced_at is not None)
        r.reader.callback(LeaderSample((0.,1.,-1.,0.,0.,0.),1,time.monotonic(),()))
        r.align_and_follow();wait_for(lambda:r.state=='故障')
        s=r.snapshot()
        assert s['last_command_rpc_error'] and s['last_command_rpc_s']>=.035
        time.sleep(.05);assert len(b.timeouts)==1
    finally:r.close();assert r.closed_event.wait(3)


def test_nearly_expired_input_waits_instead_of_sending_with_submillisecond_deadline(tmp_path):
    cfg=Config(leader_can_interface='fake',live_motion_verified=True,continuous_follow=True,
               direct_joint_targets=True,input_timeout_s=.4,feedback_timeout_s=.5,rpc_timeout_s=.3,
               command_rpc_timeout_s=.38,rate_hz=100,log_directory=str(tmp_path))
    b=Backend();r=Runtime(cfg,backend=b,reader_factory=Reader);r.connect()
    try:
        wait_for(lambda:r.reader is not None and r.feedback is not None and r.feedback.source_advanced_at is not None)
        r.reader.callback(LeaderSample((0.,1.,-1.,0.,0.,0.),1,time.monotonic()-.375,()))
        r.align_and_follow()
        time.sleep(.10)
        assert r.state=='跟随' and not b.timeouts
        r.reader.callback(LeaderSample((0.,1.,-1.,0.,0.,0.),2,time.monotonic(),()))
        wait_for(lambda:len(b.timeouts)>2)
        assert min(b.timeouts)>=.02
        assert r.state=='跟随'
    finally:r.close();assert r.closed_event.wait(3)


def test_send_budget_is_checked_again_after_logging_and_scheduling_delay(tmp_path):
    cfg=Config(leader_can_interface='fake',live_motion_verified=True,continuous_follow=True,
               direct_joint_targets=True,input_timeout_s=.4,feedback_timeout_s=.5,rpc_timeout_s=.3,
               command_rpc_timeout_s=.38,rate_hz=100,log_directory=str(tmp_path))
    b=Backend();r=Runtime(cfg,backend=b,reader_factory=Reader)
    original_event=r._event
    expired=[]
    def event(name,**data):
        original_event(name,**data)
        if name=='command_attempt':time.sleep(.035)
        if name=='command_expired_before_send':expired.append(data)
    r._event=event;r.connect()
    try:
        wait_for(lambda:r.reader is not None and r.feedback is not None and r.feedback.source_advanced_at is not None)
        r.reader.callback(LeaderSample((0.,1.,-1.,0.,0.,0.),1,time.monotonic()-.34,()))
        r.align_and_follow()
        wait_for(lambda:bool(expired))
        assert not b.timeouts and r.state=='跟随'
    finally:r.close();assert r.closed_event.wait(3)
