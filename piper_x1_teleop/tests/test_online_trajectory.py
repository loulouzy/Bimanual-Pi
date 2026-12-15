"""Online trajectory and real-policy tests using fake I/O, never MuJoCo/hardware."""
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import pytest

from teleop.can_reader import LeaderSample
from teleop.config import Config
from teleop.robot import JointFeedback
from teleop.runtime import Runtime
from teleop.trajectory import OnlineJointPlanner, TrajectoryPlanningError

pytest.importorskip('ruckig')


def planner(margin=0.):
    return OnlineJointPlanner(np.zeros(6), [1.5]*6, [7.5]*6, [75.]*6, np.tile([-2.,2.], (6,1)),
                              synchronization_margin_s=margin)


def test_recorded_stationary_failure_holds_last_acked_position_until_commit():
    # Exact six-axis input from teleop-20261109-113655-4c8422da, which failed
    # in Ruckig 0.12.2 step 2, DoF 3, with a zero synchronization duration.
    data = json.loads((Path(__file__).parent/'fixtures'/'ruckig_stationary_failure.json').read_text())
    p = planner()
    p.position = np.array(data['current_position'])
    p.velocity = np.array(data['current_velocity'])
    p.acceleration = np.array(data['current_acceleration'])
    before = [value.copy() for value in (p.position, p.velocity, p.acceleration)]
    # Bypassing calculation must be proactive, not an exception retry.
    class NoCalculation:
        def calculate(self, *args):
            raise AssertionError('stationary residue must not call Ruckig')
    p.otg = NoCalculation()
    step = p.propose(data['target_position'], .01)
    assert step.stationary_hold and step.duration == 0.
    assert np.array_equal(step.position, before[0])
    assert np.array_equal(step.velocity, np.zeros(6))
    assert np.array_equal(step.acceleration, np.zeros(6))
    assert all(np.array_equal(value, old) for value, old in
               zip((p.position, p.velocity, p.acceleration), before))
    p.commit(step)
    for _ in range(1000):
        p.commit(p.propose(data['target_position'], .01))
    assert np.array_equal(p.position, before[0])
    assert np.array_equal(p.velocity, np.zeros(6))
    assert np.array_equal(p.acceleration, np.zeros(6))


@pytest.mark.parametrize('moving_axis', range(6))
@pytest.mark.parametrize('component', ['position', 'velocity', 'acceleration'])
def test_stationary_guard_never_discards_motion_on_any_axis(component, moving_axis):
    p = planner()
    target = p.position.copy()
    if component == 'position':
        target[moving_axis] = 1e-7  # Much smaller than a visible operator motion.
    else:
        getattr(p, component)[moving_axis] = .01
    step = p.propose(target, .01)
    assert not step.stationary_hold
    assert step.duration > 0.


def test_completed_trajectory_normalizes_endpoint_and_can_restart_after_long_hold():
    p = planner()
    target = np.array([.11, -.27, .39, -.081, .015, -.031])
    completed = False
    for i in range(800):
        step = p.propose(target, [.01, .013, .02][i % 3])
        if step.duration <= step.sample_dt:
            completed = True
            assert np.array_equal(step.position, target)
            assert np.array_equal(step.velocity, np.zeros(6))
            assert np.array_equal(step.acceleration, np.zeros(6))
        p.commit(step)
    assert completed and step.stationary_hold
    new_target = -target
    step = p.propose(new_target, .01)
    assert not step.stationary_hold
    assert np.max(np.abs(step.position-target)) <= 1.5*.01 + 1e-12


class FailingCalculation:
    def __init__(self, raises):
        self.calls, self.raises = 0, raises
    def calculate(self, inp, trajectory):
        self.calls += 1
        if self.raises:
            raise RuntimeError('injected synchronization failure')
        return -111


@pytest.mark.parametrize('raises', [True, False])
def test_calculation_failures_keep_state_and_bound_local_attempts(raises):
    p = planner()
    p.otg = FailingCalculation(raises)
    with pytest.raises(TrajectoryPlanningError) as error:
        p.propose(np.ones(6), .01)
    # Generic errors stop immediately. Only synchronization code -111 gets
    # at most two pure local recomputations; no RPC or state commit occurs.
    assert p.otg.calls == (1 if raises else 3)
    assert np.array_equal(p.position, np.zeros(6))
    assert error.value.diagnostics['position_delta'] == [1.]*6
    assert error.value.diagnostics['max_jerk'] == [75.]*6
    assert error.value.diagnostics['synchronization'] == 'Time'


def test_recorded_time_sync_failure_keeps_bounds_and_sync_after_small_padding():
    data=json.loads((Path(__file__).parent/'fixtures'/'ruckig_time_sync_failure.json').read_text())
    p=planner()
    for component in ('position','velocity','acceleration'):
        setattr(p,component,np.array(data['current_'+component]))
    before=[value.copy() for value in (p.position,p.velocity,p.acceleration)]
    inp=p.ruckig.InputParameter(6)
    for key in ('current_position','current_velocity','current_acceleration','target_position',
                'target_velocity','target_acceleration','max_velocity','max_acceleration','max_jerk'):
        setattr(inp,key,data[key])
    assert p.otg.validate_input(inp,True,True)
    trajectory=p.ruckig.Trajectory(6)
    with pytest.raises(Exception,match='error in step 2'):
        p.otg.calculate(inp,trajectory)
    failed_duration=trajectory.duration
    step=p.propose(data['target_position'],data['sample_dt_s'])
    assert step.synchronization_padding_s==pytest.approx(1e-6)
    assert step.duration==pytest.approx(failed_duration+1e-6,abs=1e-12)
    assert all(np.array_equal(value,old) for value,old in zip((p.position,p.velocity,p.acceleration),before))
    assert np.max(np.abs(step.position-before[0])) <= 1.5*step.sample_dt+1e-8
    assert np.max(np.abs(step.velocity-before[1])) <= 7.5*step.sample_dt+1e-8
    assert np.max(np.abs(step.acceleration-before[2])) <= 75*step.sample_dt+1e-8
    p.commit(step)
    for index in range(250):
        old_a=p.acceleration.copy()
        dt=(.007670863,.01,.02)[index%3]
        step=p.propose(data['target_position'],dt)
        assert np.max(np.abs(step.velocity))<=1.5+1e-8
        assert np.max(np.abs(step.acceleration))<=7.5+1e-8
        assert np.max(np.abs(step.acceleration-old_a))<=75*dt+1e-8
        p.commit(step)
    assert p.position==pytest.approx(data['target_position'],abs=1e-10)
    assert step.stationary_hold


def test_invalid_input_result_is_not_recalculated():
    p=planner()
    class Invalid:
        calls=0
        def calculate(self,inp,trajectory):
            self.calls+=1
            return -100
    p.otg=Invalid()
    with pytest.raises(TrajectoryPlanningError):p.propose(np.ones(6),.01)
    assert p.otg.calls==1


def test_recorded_sync_failure_is_avoided_proactively_with_five_ms_margin():
    data=json.loads((Path(__file__).parent/'fixtures'/'ruckig_time_sync_failure.json').read_text())
    p=planner(.005)
    for component in ('position','velocity','acceleration'):
        setattr(p,component,np.array(data['current_'+component]))
    calls=[]
    native=p.otg
    class Observed:
        def calculate(self,inp,trajectory):
            calls.append((int(inp.synchronization),inp.minimum_duration))
            return native.calculate(inp,trajectory)
    p.otg=Observed()
    before=[q.copy() for q in (p.position,p.velocity,p.acceleration)]
    step=p.propose(data['target_position'],data['sample_dt_s'])
    assert len(calls)==2
    assert calls[0][0]==int(p.ruckig.Synchronization.No)
    assert calls[1][0]==int(p.ruckig.Synchronization.Time)
    assert calls[1][1]==pytest.approx(.059638108504019204+.005)
    assert step.synchronization_padding_s==pytest.approx(.005)
    assert step.duration>=calls[1][1]-1e-12
    assert all(np.array_equal(q,old) for q,old in zip((p.position,p.velocity,p.acceleration),before))
    assert np.max(np.abs(step.position-before[0]))<=1.5*step.sample_dt+1e-8
    assert np.max(np.abs(step.velocity-before[1]))<=7.5*step.sample_dt+1e-8
    assert np.max(np.abs(step.acceleration-before[2]))<=75*step.sample_dt+1e-8


def test_margin_preserves_bounds_through_retargeting_and_stop():
    p=planner(.005)
    for index in range(1500):
        target=(.4*np.sin(index*.013+np.arange(6)*.7) if index<1000 else np.zeros(6))
        dt=(.008,.01,.017)[index%3]
        previous_a=p.acceleration.copy()
        step=p.propose(target,dt)
        assert np.max(np.abs(step.velocity))<=1.5+1e-8
        assert np.max(np.abs(step.acceleration))<=7.5+1e-8
        assert np.max(np.abs(step.acceleration-previous_a))<=75*dt+1e-8
        p.commit(step)
    assert np.max(np.abs(p.position))<1e-9


def test_stopped_axis_at_limit_stays_stopped_while_other_axes_move():
    p=planner(.005)
    p.limits[2]=[-2.,0.]
    p.velocity[2]=1e-15
    p.acceleration[2]=-3e-13
    for index in range(500):
        target=np.zeros(6);target[3]=.3*np.sin(index*.02)
        step=p.propose(target,.01)
        assert step.position[2]==step.velocity[2]==step.acceleration[2]==0.
        p.commit(step)


@pytest.mark.parametrize('case_index', [0, 1])
@pytest.mark.parametrize('margin', [0., .005])
def test_recorded_boundary_residue_does_not_create_motion_beyond_j3_zero(case_index, margin):
    cases=json.loads((Path(__file__).parent/'fixtures'/'ruckig_boundary_residue.json').read_text())
    data=cases[case_index]
    p=OnlineJointPlanner(data['current_position'],[1.5]*6,[7.5]*6,[75.]*6,
                         data['limits'],synchronization_margin_s=margin)
    p.velocity=np.array(data['current_velocity'])
    p.acceleration=np.array(data['current_acceleration'])
    before=[q.copy() for q in (p.position,p.velocity,p.acceleration)]
    # The unnormalized native input invents positive J3 motion although its
    # start and target are both at the upper bound. No hardware is involved.
    inp=p.ruckig.InputParameter(6)
    for key in ('current_position','current_velocity','current_acceleration','target_position'):
        setattr(inp,key,data[key])
    inp.target_velocity=inp.target_acceleration=[0.]*6
    inp.max_velocity=[1.5]*6;inp.max_acceleration=[7.5]*6;inp.max_jerk=[75.]*6
    trajectory=p.ruckig.Trajectory(6)
    assert int(p.otg.calculate(inp,trajectory))>=0
    assert trajectory.at_time(data['sample_dt_s'])[0][2]>1e-9
    step=p.propose(data['target_position'],data['sample_dt_s'])
    assert step.position[2]==step.velocity[2]==step.acceleration[2]==0.
    assert step.position[3]!=before[0][3]  # The moving wrist still advances.
    assert all(np.array_equal(q,old) for q,old in zip((p.position,p.velocity,p.acceleration),before))
    assert np.all(step.position>=p.limits[:,0]) and np.all(step.position<=p.limits[:,1])


@pytest.mark.parametrize('value',[-.001,.101,float('nan'),True])
def test_invalid_sync_margin_configuration_is_rejected(value):
    with pytest.raises(ValueError,match='margin'):
        Config(trajectory_sync_margin_s=value)


@pytest.mark.parametrize('component', ['position', 'velocity', 'acceleration'])
def test_nonfinite_current_state_is_rejected_before_stationary_hold(component):
    p = planner()
    getattr(p, component)[3] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        p.propose(np.zeros(6), .01)


def test_retargeted_trajectory_bounds_motion_and_preserves_derivatives():
    p = planner()
    largest_step = 0.
    for i in range(400):
        # A large reversal during motion and a subsequent stationary target.
        target = np.ones(6) * (1.2 if i < 35 else -.8)
        old_p, old_v, old_a = p.position.copy(), p.velocity.copy(), p.acceleration.copy()
        step = p.propose(target, .01)
        assert np.max(np.abs(step.velocity)) <= 1.5 + 1e-8
        assert np.max(np.abs(step.acceleration)) <= 7.5 + 1e-8
        assert np.max(np.abs(step.position-old_p)) <= 1.5*.01 + 1e-8
        assert np.max(np.abs(step.velocity-old_v)) <= 7.5*.01 + 1e-8
        assert np.max(np.abs(step.acceleration-old_a)) <= 75*.01 + 1e-7
        largest_step = max(largest_step, np.max(np.abs(step.position-old_p)))
        p.commit(step)
    assert largest_step < .016  # Raw target reversal was 2 radians.
    assert p.position == pytest.approx(np.ones(6)*-.8, abs=1e-7)
    assert p.velocity == pytest.approx(np.zeros(6), abs=1e-7)


def test_unacknowledged_proposal_does_not_advance_state_and_latest_target_wins():
    p = planner()
    first = p.propose(np.ones(6), .01)
    assert p.position == pytest.approx(np.zeros(6))
    assert p.propose(np.ones(6), .01).position == pytest.approx(first.position)
    opposite = p.propose(-np.ones(6), .01)
    assert np.all(opposite.position < 0)
    p.commit(opposite)
    assert p.position == pytest.approx(opposite.position)


def test_limits_are_not_hidden_by_clipping_an_overshooting_braking_path():
    p = planner()
    p.position[:] = 1.999
    p.velocity[:] = 1.
    with pytest.raises(ValueError, match='limits'):
        p.propose(np.zeros(6), .01)
    assert p.position == pytest.approx([1.999]*6)
    with pytest.raises(ValueError, match='limits'):
        planner().propose(np.ones(6)*3, .01)


def test_config_keeps_old_mode_default_and_rejects_invalid_planner_settings():
    assert Config().trajectory_mode == 'legacy'
    for changes in ({'trajectory_mode':'unknown'},
                    {'trajectory_mode':'ruckig'},
                    {'trajectory_max_jerk_rad_s3':[0.]*6},
                    {'trajectory_max_accel_rad_s2':[float('nan')]*6}):
        with pytest.raises(ValueError):
            Config(**changes)


class Reader:
    def __init__(self, interface, callback, on_error, max_age_s): self.callback = callback
    def start(self): pass
    def close(self): pass


class FollowingBackend:
    simulated = False
    def __init__(self):
        self.q = np.array([0.,.6,-.9,0.,0.,0.])
        self.commands = []
        self.fail = False
        self.delay = .003
    def connect(self): pass
    def read_joints(self, side): return JointFeedback(self.q.copy(), time.time_ns())
    def activate(self, should_continue=lambda:True): assert should_continue()
    def send_joints(self, side, q):
        time.sleep(self.delay)
        if self.fail: raise TimeoutError('unknown result')
        self.q = q.copy()
        self.commands.append((time.monotonic(), q.copy()))
    def close(self): pass


def wait_for(predicate, timeout=3):
    until = time.monotonic()+timeout
    while time.monotonic() < until:
        if predicate(): return
        time.sleep(.003)
    raise AssertionError('timeout')


def session(tmp_path, mode='ruckig', input_timeout=2., absolute=False, backend=None):
    cfg = Config(side='left', leader_can_interface='fake', rate_hz=100, input_timeout_s=input_timeout,
                 log_directory=str(tmp_path), live_motion_verified=True, direct_joint_targets=True,
                 continuous_follow=True, auto_resync=True, continuous_resync=True,
                 tracking_error_grace_s=.3, trajectory_mode=mode,
                 mapping_mode='absolute' if absolute else 'relative')
    b = backend or FollowingBackend()
    r = Runtime(cfg, backend=b, reader_factory=Reader)
    r.connect()
    wait_for(lambda:r.reader is not None and r.feedback is not None and r.feedback.source_advanced_at is not None)
    r.reader.callback(LeaderSample((0.,1.,-1.,0.,0.,0.), 1, time.monotonic(), ()))
    r.follow() if absolute else r.align_and_follow()
    wait_for(lambda:len(b.commands)>2)
    return r, b


def test_runtime_planning_failure_stops_before_send_and_logs_inputs(tmp_path):
    r, b = session(tmp_path)
    failing = FailingCalculation(True)
    try:
        with r.command_lock, r.lock:
            p = r.joint_planner
            p.otg = failing
            r.preview = replace(r.preview, target=r.preview.target + np.array([.1,0.,0.,0.,0.,0.]))
            accepted = r.last_command.copy()
            count = len(b.commands)
        wait_for(lambda:r.state == '故障')
        assert failing.calls == 1
        assert len(b.commands) == count
        assert np.array_equal(r.last_command, accepted)
        assert r.joint_planner is None
        assert '命令执行状态可能未知' not in r.reason
    finally:
        r.close(); assert r.closed_event.wait(3)
    events = [json.loads(line) for line in r.event_log.path.read_text().splitlines()]
    failures = [e for e in events if e['event'] == 'trajectory_failed']
    assert len(failures) == 1
    failure = failures[0]
    for key in ('current_position','current_velocity','current_acceleration','target_position',
                'target_velocity','target_acceleration','max_velocity','max_acceleration',
                'max_jerk','position_delta'):
        assert len(failure[key]) == 6
    assert 0 <= failure['leader_age_s'] < r.config.input_timeout_s
    assert 0 <= failure['feedback_age_s'] < r.config.feedback_timeout_s
    assert not any(e['event'] == 'command_failed' for e in events)
    assert not any(e['event'] == 'command_attempt' and e['monotonic_s'] >= failure['monotonic_s']
                   for e in events)


@pytest.mark.parametrize('mode', ['legacy','ruckig'])
def test_original_and_planned_modes_have_distinct_step_response(tmp_path, mode):
    r, b = session(tmp_path, mode)
    try:
        before = len(b.commands)
        r.reader.callback(LeaderSample((.2,1.,-1.,0.,0.,0.), 2, time.monotonic(), ()))
        wait_for(lambda:b.commands[-1][1][0] > .19)
        commands = np.array([q for _,q in b.commands[before:]])
        if mode == 'ruckig':
            assert len(commands) > 10
            assert np.max(np.abs(np.diff(commands[:,0]))) < .016
        else:
            assert np.max(commands[:4,0]) == pytest.approx(.2, abs=1e-6)
        r.pause();wait_for(lambda:r.state=='暂停')
        count = len(b.commands);time.sleep(.05)
        assert len(b.commands)==count and r.joint_planner is None
    finally:
        r.close();assert r.closed_event.wait(3)


def test_data_gap_holds_then_resumes_without_advancing_missing_trajectory_time(tmp_path):
    r, b = session(tmp_path, input_timeout=.15)
    try:
        r.reader.callback(LeaderSample((.35,1.,-1.,0.,0.,0.), 2, time.monotonic(), ()))
        wait_for(lambda:b.commands[-1][1][0] > .005)
        time.sleep(.2)
        count = len(b.commands);time.sleep(.04)
        assert len(b.commands)==count and r.joint_planner is None
        previous = b.commands[-1][1].copy()
        r.reader.callback(LeaderSample((.5,1.,-1.,0.,0.,0.), 3, time.monotonic(), ()))
        wait_for(lambda:len(b.commands)>count+1)
        assert np.max(np.abs(b.commands[count][1]-previous)) < .001
        assert r.state=='跟随'
    finally:
        r.close();assert r.closed_event.wait(3)


def test_slow_rpc_has_no_catchup_step_and_timeout_is_not_retried(tmp_path):
    r, b = session(tmp_path)
    try:
        b.delay = .06
        r.reader.callback(LeaderSample((.35,1.,-1.,0.,0.,0.), 2, time.monotonic(), ()))
        wait_for(lambda:len(b.commands)>12)
        q = np.array([q for _,q in b.commands])
        assert np.max(np.abs(np.diff(q[:,0]))) <= 1.5*.01 + 1e-6
        # The fake records only successful replies. Inspect its last ACK
        # after the fault fence; waiting for the busy command lock here can
        # starve until the leader sample expires and clears the planner.
        b.fail = True
        wait_for(lambda:r.state=='故障')
        accepted = b.commands[-1][1].copy()
        count = len(b.commands);time.sleep(.1)
        assert len(b.commands)==count and r.joint_planner is None
        assert r.last_command == pytest.approx(accepted)
    finally:
        r.close();assert r.closed_event.wait(3)
    events = [json.loads(line) for line in r.event_log.path.read_text().splitlines()]
    assert sum(e['event']=='command_failed' for e in events)==1
    attempt = next(e for e in events if e['event']=='command_attempt')
    assert attempt['trajectory_mode']=='ruckig' and attempt['trajectory_sample_dt_s'] <= .01


def test_comparison_preserves_live_config_except_mode_and_log_directory():
    # Import the launcher without running Tk or connecting any device.
    import importlib.util
    from pathlib import Path
    base = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('comparison_launcher', base/'start_live_compare.py')
    launcher = importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    a = asdict(launcher.comparison_config('left','legacy'))
    b = asdict(launcher.comparison_config('left','ruckig'))
    assert {key for key in a if a[key]!=b[key]} == {
        'trajectory_mode','log_directory','gripper_direct_targets'}
    assert a['mapping_mode'] == b['mapping_mode'] == 'absolute'


def test_reference_correction_retargets_without_restarting_planner_at_rest(tmp_path):
    r, b = session(tmp_path)
    try:
        r.reader.callback(LeaderSample((.2,1.,-1.,0.,0.,0.), 2, time.monotonic(), ()))
        wait_for(lambda:r.joint_planner is not None and r.joint_planner.velocity[0] > .2)
        with r.lock:
            p = r.joint_planner
            v, a, position = p.velocity.copy(), p.acceleration.copy(), p.position.copy()
            r._resync_locked('test reference change during motion')
            assert r.joint_planner is p
            step = p.propose(r.last_command, .01)
        assert np.max(np.abs(step.velocity-v)) <= 7.5*.01+1e-8
        assert np.max(np.abs(step.acceleration-a)) <= 75*.01+1e-7
        assert np.max(np.abs(step.position-position)) <= 1.5*.01+1e-8
    finally:
        r.close();assert r.closed_event.wait(3)


def test_comparison_report_separates_planner_lag_and_feedback_error(tmp_path):
    from tools.compare_live_sessions import summarize
    events=[dict(event='connect_requested',trajectory_mode='ruckig',side='left'),
            dict(event='command_attempt',mapped_target=[.2]*6,target=[0.]*6),
            dict(event='command_accepted',monotonic_s=1.,target=[0.]*6,rpc_duration_s=.01),
            dict(event='feedback',joints=[.01]*6),
            dict(event='command_accepted',monotonic_s=1.02,target=[.02]*6,rpc_duration_s=.02),
            dict(event='automatic_resync'),dict(event='gripper_command'),
            dict(event='fault',reason='test fault')]
    path=tmp_path/'session.jsonl'
    path.write_text(''.join(json.dumps(event)+'\n' for event in events))
    result=summarize(path)
    assert result['accepted_commands']==2 and result['active_ack_rate_hz']==pytest.approx(50.)
    assert result['accepted_joint_step_deg']['max']==pytest.approx(np.rad2deg(.02))
    assert result['mapped_to_sent_joint_difference_deg']['max']==pytest.approx(np.rad2deg(.2))
    assert result['feedback_to_last_acked_command_deg']['max']==pytest.approx(np.rad2deg(.01))
    assert result['automatic_resyncs']==result['gripper_commands']==1
    assert result['faults']==['test fault']


def test_absolute_start_acquires_without_align_and_restarts_with_the_same_mapping(tmp_path):
    r,b=session(tmp_path,absolute=True,input_timeout=5.)
    try:
        assert r.acquiring
        assert r.preview.target[:3]==pytest.approx([0.,1.,-1.])
        assert r.mapper.reference[0]==pytest.approx(np.zeros(6))
        assert r.mapper.reference[1]==pytest.approx(np.zeros(6))
        before=r.preview.desired_rotation.copy()
        wait_for(lambda:not r.acquiring,timeout=4)
        assert b.q[:3]==pytest.approx([0.,1.,-1.],abs=.05)
        r.pause();wait_for(lambda:r.state=='暂停')
        b.q[:3]=[0.,.3,-.4]
        wait_for(lambda:abs(r.feedback.joints[1]-.3)<1e-8)
        r.reader.callback(LeaderSample((0.,1.,-1.,0.,0.,0.),2,time.monotonic(),()))
        r.follow();wait_for(lambda:r.state=='跟随')
        assert r.preview.target[:3]==pytest.approx([0.,1.,-1.])
        assert r.preview.desired_rotation==pytest.approx(before)
    finally:
        r.close();assert r.closed_event.wait(3)


def test_absolute_gap_resumes_without_changing_fixed_references(tmp_path):
    r,b=session(tmp_path,absolute=True,input_timeout=.15)
    try:
        time.sleep(.2)
        count=len(b.commands);time.sleep(.04)
        assert len(b.commands)==count
        r.reader.callback(LeaderSample((.1,1.,-1.,0.,0.,0.),2,time.monotonic(),()))
        wait_for(lambda:r.preview.source_sequence==2)
        wait_for(lambda:len(b.commands)>count)
        assert r.preview.target[:3]==pytest.approx([.1,1.,-1.])
        assert r.mapper.reference[0]==pytest.approx(np.zeros(6))
        assert r.mapper.reference[1]==pytest.approx(np.zeros(6))
    finally:
        r.close();assert r.closed_event.wait(3)
    events=[json.loads(line) for line in r.event_log.path.read_text().splitlines()]
    assert not any(e['event']=='automatic_resync' for e in events)


def test_absolute_mode_paces_lagging_hardware_without_rewriting_mapping(tmp_path):
    class Frozen(FollowingBackend):
        def send_joints(self,side,q):
            time.sleep(.003)
            self.commands.append((time.monotonic(),q.copy()))
    r,b=session(tmp_path,absolute=True,input_timeout=3.,backend=Frozen())
    try:
        wait_for(lambda:r.lead_holding)
        count=len(b.commands)
        time.sleep(.08)
        assert r.state=='跟随' and len(b.commands)>count
        assert np.max(np.abs(r.last_command-b.q)) <= .2+1e-8
        assert r.preview.target[:3]==pytest.approx([0.,1.,-1.])
        assert r.mapper.reference[1]==pytest.approx(np.zeros(6))
    finally:
        r.close();assert r.closed_event.wait(3)
