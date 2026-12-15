import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from teleop.config import Config
from teleop.kinematics import WristMapper
from teleop.dual_live import load_dual_live_config
from teleop.arm_pairing import motion_direction_label

S=np.diag([1.,-1.,1.])


@pytest.mark.parametrize('side',['left','right'])
def test_lateral_mirror_changes_yaw_and_wrist_consistently_without_reversing_pitch(side):
    normal=WristMapper(side,best_effort=True,max_solver_step=float('inf'))
    mirror=WristMapper(side,best_effort=True,max_solver_step=float('inf'),motion_direction='mirror_lateral')
    for m in (normal,mirror):m.align(np.zeros(6),np.zeros(6))
    # Two smooth motions and reversals exercise all six leader joints.
    sign=np.array([-1,1,1,1,-1,-1])
    for i in range(200):
        t=i*.025
        q=np.array([.3*np.sin(t),1.+.2*np.sin(t*.5),-1.4+.2*np.cos(t*.7),
                    .3*np.sin(t*.8),.2*np.sin(t*.6),.2*np.cos(t*.9)])
        a=normal.solve(q);b=mirror.solve(q)
        assert b.target[:3]==pytest.approx(a.target[:3]*sign[:3],abs=1e-12)
        assert b.desired_rotation==pytest.approx(S@a.desired_rotation@S,abs=1e-12)
        assert np.linalg.det(b.desired_rotation)==pytest.approx(1.)
        assert b.target==pytest.approx(a.target*sign,abs=1e-6)
        assert mirror.x1.validate(b.target) is not None
        # Heterogeneous linkage offsets mean TCP positions are approximate,
        # while the direction/angle mapping and SO(3) transform are exact.
        p=normal.x1.forward(a.target)[:3,3];pm=mirror.x1.forward(b.target)[:3,3]
        assert pm[2]==pytest.approx(p[2],abs=1e-7)
        assert abs(pm[0]-p[0])<.002
    q=np.array([.1,1.,-1.4,0.,0.,0.]);dq=q.copy();dq[0]+=.01
    p1=normal.x1.forward(normal.solve(q).target)[:3,3]
    p2=normal.x1.forward(normal.solve(dq).target)[:3,3]
    m1=mirror.x1.forward(mirror.solve(q).target)[:3,3]
    m2=mirror.x1.forward(mirror.solve(dq).target)[:3,3]
    assert p2[1]>p1[1] and m2[1]<m1[1]


def test_reflection_is_applied_after_base_alignment_and_keeps_reference_zero():
    args=dict(base_rpy_deg=(15.,-10.,25.),best_effort=True,max_solver_step=float('inf'))
    normal=WristMapper('left',**args)
    mirror=WristMapper('left',motion_direction='mirror_lateral',**args)
    follower=np.array([.1,.8,-1.,.2,.1,-.1]);leader=np.array([0.,.8,-1.,.2,0.,0.])
    for m in (normal,mirror):m.align(leader,follower)
    ref=normal.x1.forward(follower)[:3,:3]
    assert mirror.desired_orientation(leader)==pytest.approx(ref)
    moved=leader+np.array([.1,.02,-.01,.1,-.1,.1])
    dn=normal.desired_orientation(moved)@ref.T
    dm=mirror.desired_orientation(moved)@ref.T
    assert dm==pytest.approx(S@dn@S)


@pytest.mark.parametrize('pairing',['same_side','cross_side'])
def test_direction_is_independent_of_arm_assignment(tmp_path,pairing):
    project=Path(__file__).resolve().parents[1]
    data=json.loads((project/'config.dual-live.json').read_text())
    data['base_config']=str(project/'config.left-live-wired.json')
    path=tmp_path/'dual.json';path.write_text(json.dumps(data))
    cfg=load_dual_live_config(path,arm_pairing=pairing,motion_direction='mirror_lateral')
    assert cfg.motion_direction=='mirror_lateral'
    assert all(c.motion_direction=='mirror_lateral' for c in cfg.configs.values())
    with pytest.raises(ValueError):Config(motion_direction='invert_all_joints')


def test_gui_direction_change_requires_finished_disconnect(tmp_path):
    import os,threading
    from types import SimpleNamespace
    if not os.environ.get('DISPLAY'):pytest.skip('Tk display required')
    import tkinter as tk
    from teleop.dual_live_gui import DualLiveApp
    project=Path(__file__).resolve().parents[1]
    data=json.loads((project/'config.dual-live.json').read_text())
    data.update(base_config=str(project/'config.left-live-wired.json'),motion_direction='native')
    path=tmp_path/'dual.json';path.write_text(json.dumps(data))
    root=tk.Tk();root.withdraw();app=DualLiveApp(root,path)
    app.session=SimpleNamespace(closed_event=threading.Event())
    try:
        app.direction.set(motion_direction_label('mirror_lateral'));app.change_direction()
        assert app._direction_mode=='native'
        assert json.loads(path.read_text())['motion_direction']=='native'
        app.session.closed_event.set()
        app.direction.set(motion_direction_label('mirror_lateral'));app.change_direction()
        assert app._direction_mode=='mirror_lateral'
        assert load_dual_live_config(path).configs['left'].motion_direction=='mirror_lateral'
    finally:root.destroy()
