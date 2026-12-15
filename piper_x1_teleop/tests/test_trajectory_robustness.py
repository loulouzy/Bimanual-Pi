"""Boundary, repeated-target and numerical-failure tests with no robot I/O."""
from dataclasses import replace
import numpy as np
import pytest

from teleop.trajectory import (OnlineJointPlanner, TrajectoryLimitError,
                              TrajectoryPlanningError, trajectory_position_bounds)

ruckig = pytest.importorskip('ruckig')


def planner(position=None):
    return OnlineJointPlanner(np.zeros(6) if position is None else position,
                              [1.5]*6,[7.5]*6,[75.]*6,np.tile([-1.,1.],(6,1)),
                              synchronization_margin_s=.005)


def test_identical_target_reuses_only_committed_trajectory_time():
    p=planner();target=np.full(6,.7)
    first=p.propose(target,.01)
    p.commit(first)
    class NoSolve:
        def calculate(self,*args):
            raise AssertionError('unchanged target must reuse the certified trajectory')
    p.otg=NoSolve()
    second=p.propose(target,.01)
    repeated=p.propose(target,.01)
    assert second.trajectory_reused and second.solver_attempts==0
    assert np.array_equal(second.position,repeated.position)
    assert np.array_equal(p.position,first.position)
    p.commit(second)
    third=p.propose(target,.01)
    assert np.max(third.position)>np.max(second.position)
    with pytest.raises(TrajectoryPlanningError):
        p.propose(-target,.01)


def test_uncommitted_first_proposal_is_never_cached():
    p=planner();target=np.full(6,.7)
    first=p.propose(target,.01)
    repeated=p.propose(target,.01)
    assert not first.trajectory_reused and not repeated.trajectory_reused
    assert np.array_equal(first.position,repeated.position)


def test_cached_state_cannot_hide_an_external_velocity_change():
    p=planner();target=np.full(6,.7)
    p.commit(p.propose(target,.01))
    p.velocity[0]+=.01
    assert not p.propose(target,.01).trajectory_reused


def test_cached_completed_endpoint_normalizes_documented_numeric_residue():
    p=planner();target=np.full(6,.2);first=p.propose(target,.01)
    native=first._continuation.trajectory
    class EndpointResidue:
        duration=native.duration
        def at_time(self,t):
            q,v,a=map(np.array,native.at_time(t))
            if t>=self.duration:
                q+=5e-10;v+=5e-10;a+=5e-11
            return q,v,a
    modified=replace(first._continuation,trajectory=EndpointResidue())
    p.commit(replace(first,_continuation=modified))
    for _ in range(100):p.commit(p.propose(target,.01))
    assert np.array_equal(p.position,target)
    assert np.array_equal(p.velocity,np.zeros(6))
    assert np.array_equal(p.acceleration,np.zeros(6))
    assert p.propose(target,.01).stationary_hold


def test_stopped_axes_are_disabled_for_both_duration_probe_and_sync():
    p=planner();p.velocity[2]=-3.875e-17;p.acceleration[2]=4.653e-16
    seen=[];native=p.otg
    class Observed:
        def calculate(self,inp,tr):
            seen.append((list(inp.enabled),list(inp.current_velocity),list(inp.current_acceleration)))
            return native.calculate(inp,tr)
    p.otg=Observed()
    target=np.zeros(6);target[3]=.2
    step=p.propose(target,.01)
    assert len(seen)==2
    assert all(enabled==[False,False,False,True,False,False] for enabled,_,_ in seen)
    assert all(v[2]==a[2]==0. for _,v,a in seen)
    assert step.position[3]>0.


def test_sync_extensions_are_bounded_and_keep_original_state():
    p=planner();native=p.otg;times=[]
    class TwiceFails:
        def calculate(self,inp,tr):
            if inp.synchronization==ruckig.Synchronization.Time:
                times.append(inp.minimum_duration)
                if len(times)<3:return -111
            return native.calculate(inp,tr)
    p.otg=TwiceFails()
    step=p.propose(np.full(6,.2),.01)
    assert len(times)==3 and step.solver_attempts==3
    assert times[1]-times[0]==pytest.approx(.005)
    assert times[2]-times[1]==pytest.approx(.01)
    assert step.synchronization_padding_s==pytest.approx(.02)
    assert np.array_equal(p.position,np.zeros(6))


def test_invalid_kinematic_state_is_reported_without_a_proposal():
    p=planner();p.velocity[0]=1.5;p.acceleration[0]=1.
    with pytest.raises(TrajectoryPlanningError):p.propose(np.full(6,.9),.01)
    assert p.position[0]==0. and p.velocity[0]==1.5


@pytest.mark.parametrize('velocity_mode',[False,True])
def test_analytic_bounds_enclose_dense_samples_and_include_brake_prefix(velocity_mode):
    rng=np.random.default_rng(763)
    for _ in range(25):
        inp=ruckig.InputParameter(6)
        inp.current_position=rng.uniform(-.8,.8,6)
        inp.current_velocity=rng.uniform(-.5,.5,6)
        # An initially excessive acceleration makes Ruckig add a brake prefix.
        inp.current_acceleration=rng.uniform(-9.,9.,6)
        inp.target_position=rng.uniform(-.8,.8,6)
        inp.target_velocity=inp.target_acceleration=[0.]*6
        inp.max_velocity=[1.5]*6;inp.max_acceleration=[7.5]*6;inp.max_jerk=[75.]*6
        if velocity_mode:inp.control_interface=ruckig.ControlInterface.Velocity
        tr=ruckig.Trajectory(6);ruckig.Ruckig(6,.01).calculate(inp,tr)
        bounds=trajectory_position_bounds(tr,np.zeros(6,dtype=bool),np.array(inp.current_position))
        samples=np.array([tr.at_time(t)[0] for t in np.linspace(0,tr.duration,1501)])
        assert np.all(samples>=bounds[:,0]-1e-10)
        assert np.all(samples<=bounds[:,1]+1e-10)
        assert np.max(samples.max(axis=0)-bounds[:,1])<=1e-10
        assert np.max(bounds[:,1]-samples.max(axis=0))<1e-5


def test_boundary_certificate_catches_future_overshoot_before_first_sample():
    p=planner([.99,0,0,0,0,0]);p.velocity[0]=.4
    original=p.position.copy()
    with pytest.raises(TrajectoryLimitError) as error:
        p.propose(np.zeros(6),.001)
    # First millisecond would fit; the whole braking path cannot fit.
    assert .99+.4*.001<1.
    assert error.value.diagnostics['stage']=='path'
    assert error.value.diagnostics['joint_index']==1
    assert error.value.diagnostics['excess_rad']>0.
    assert 'braking_failure' in error.value.diagnostics
    assert np.array_equal(p.position,original)


def test_injected_out_of_bounds_solver_path_brakes_then_rejoins_target():
    p=planner([.98,0,0,0,0,0]);p.velocity[0]=.1
    target=np.array([1.,.5,0,0,0,0]);native=p.otg
    class BadPositionSolve:
        def calculate(self,inp,tr):
            if (inp.control_interface==ruckig.ControlInterface.Position and
                    inp.synchronization==ruckig.Synchronization.Time):
                saved=list(inp.target_position)
                bad=saved.copy();bad[0]=1.001
                inp.target_position=bad
                try:return native.calculate(inp,tr)
                finally:inp.target_position=saved
            return native.calculate(inp,tr)
    p.otg=BadPositionSolve()
    step=p.propose(target,.01)
    assert step.boundary_braking
    assert step.position[0]>.98 and step.velocity[0]>0.  # No instantaneous reset.
    p.commit(step);p.otg=native
    for _ in range(15):
        old_a=p.acceleration.copy();step=p.propose(target,.01)
        assert np.max(np.abs(step.acceleration-old_a))<=75*.01+1e-8
        assert np.all(step.position<=1.) and np.all(step.position>=-1.)
        p.commit(step)
    assert not step.boundary_braking  # Coming to rest must not freeze the mapping.
    for _ in range(200):p.commit(p.propose(target,.01))
    assert p.position==pytest.approx(target,abs=1e-10)


def test_sub_resolution_motion_is_not_mistaken_for_identical_target():
    p=planner();target=np.zeros(6);target[3]=1e-7
    step=p.propose(target,.01)
    assert not step.stationary_hold and step.position[3]>0.
    for _ in range(50):
        p.commit(step);step=p.propose(target,.01)
    assert step.position[3]==pytest.approx(1e-7,abs=1e-12)
