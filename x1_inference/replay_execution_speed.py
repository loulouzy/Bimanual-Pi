"""Read-only rollout validation and limiter/tracking evidence; no robot or model connection."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .core import (defaults,models,validate_actions,validate_execution_chunk,PredictionRejected,
                   joint_inset_safety)
from piper_x1_teleop.teleop.runtime import RateLimiter


def distribution(values):
    if not len(values):return None
    return dict(zip(('min','median','p95','max'),map(float,np.percentile(values,[0,50,95,100]))))


def replay(path):
    path=Path(path).resolve()
    meta=json.loads((path/'rollout.json').read_text())
    events=[json.loads(line) for line in (path/'events.jsonl').open()]
    responses={e['request_id']:e for e in events if e['kind']=='policy_response'}
    observations={e['request_id']:e for e in events if e['kind']=='policy_observation'}
    rejected={e['request_id'] for e in events if e['kind']=='prediction_rejected'}
    arms=models();dimension=meta['dimension'];side=meta['policy_side'];sides=meta['sides']
    settings=dict(defaults(),**meta['settings']);updated=dict(settings,plausible_speed_rad_s=2.,joint_limit_tolerance=.05)
    # Old and new time rule are also compared using identical clipped targets,
    # separating the horizon fix from the increased range tolerance.
    rows=[];clips_by_joint=defaultdict(list)
    for rid,response in responses.items():
        obs=observations[rid]
        obs_path=path/obs['path']
        assert hashlib.sha256(obs_path.read_bytes()).hexdigest()==obs['sha256']
        with np.load(obs_path,allow_pickle=False) as stored:state=stored['state'].astype(float)
        raw=np.asarray(response['result']['actions'],dtype=float);clips=[]
        row=dict(request_id=rid,recorded_rejected=rid in rejected)
        for label,rules in [('old',dict(settings,plausible_speed_rad_s=0.)),('new',updated)]:
            try:
                actions=validate_actions(raw,dimension,arms,side,execute_steps=rules['execute_steps'],
                    gripper_tolerance=rules['gripper_tolerance'],joint_limit_tolerance=rules['joint_limit_tolerance'],
                    joint_limit_inset=rules['joint_limit_inset'],joint_clips=clips if label=='new' else None)
                validate_execution_chunk(actions,state,sides,dimension,side,arms,rules,legacy_delta_check=True)
                row[label+'_valid']=True
            except PredictionRejected as exc:row.update({label+'_valid':False,label+'_reason':str(exc)})
        actions=validate_actions(raw,dimension,arms,side,execute_steps=updated['execute_steps'],
                    gripper_tolerance=updated['gripper_tolerance'],joint_limit_tolerance=.05,
                    joint_limit_inset=updated['joint_limit_inset'])
        errors=[]
        for i,a in enumerate(actions[:settings['execute_steps']]):
            deltas={f'{s}_J{j+1}':float(abs(a[(0 if dimension==7 or s=='left' else 7)+j]-
                state[(0 if dimension==7 or s=='left' else 7)+j])) for s in sides for j in range(6)}
            joint=max(deltas,key=deltas.get);delta=deltas[joint]
            allowed=updated['max_target_delta_rad']+i/updated['fps']*updated['plausible_speed_rad_s']
            errors.append(dict(row=i,joint=joint,deviation_rad=delta,allowed_rad=allowed,margin_rad=allowed-delta))
        row['rows']=errors
        for c in clips:clips_by_joint[c['side']+'_'+c['joint']].append(c)
        rows.append(row)
    rejected_rows=[r for r in rows if r['recorded_rejected']]
    margins=[dict(row=i,allowed_rad=updated['max_target_delta_rad']+i/updated['fps']*updated['plausible_speed_rad_s'],
                  deviation_rad=distribution([r['rows'][i]['deviation_rad'] for r in rejected_rows]),
                  margin_rad=distribution([r['rows'][i]['margin_rad'] for r in rejected_rows]))
             for i in range(settings['execute_steps'])]
    return dict(rollout=str(path),read_only=True,
        events_sha256=hashlib.sha256((path/'events.jsonl').read_bytes()).hexdigest(),
        reference='Matched policy_observation NPZ state, not later SDK feedback. All NPZ hashes verified.',
        predictions=len(rows),recorded_rejections=len(rejected_rows),
        rejected_now_pass=sum(r['new_valid'] for r in rejected_rows),
        old_pass=sum(r['old_valid'] for r in rows),new_pass=sum(r['new_valid'] for r in rows),
        old_pass_new_reject=sum(r['old_valid'] and not r['new_valid'] for r in rows),
        rejected_row_margins=margins,
        clipping_by_joint={k:dict(count=len(v),correction_rad=distribution([c['correction_rad'] for c in v]),
            raw_overshoot_rad=distribution([c['overshoot_rad'] for c in v])) for k,v in clips_by_joint.items()},
        tracking=tracking_evidence(path,events,meta['robot_config']['max_tracking_error_rad']),blocks=rows)


def tracking_evidence(path,events,threshold):
    """As-of comparisons: latest locally available feedback vs preceding ACK target.

    This approximates worker checks; worker's separate SSH feedback is not recorded
    here, so it cannot establish an exact SDK safety margin at higher speeds.
    """
    sensors=defaultdict(list)
    for line in (path/'samples.jsonl').open():
        item=json.loads(line).get('sample',{})
        if item.get('stream','').startswith('arm_state/'):
            sensors[item['stream'].split('/')[1]].append((item['local_receive_ns'],item['position']))
    by_joint=defaultdict(list);ages=[];all_errors=[];wrist=[]
    for side,items in sensors.items():
        items.sort();times=[i[0] for i in items];previous=None
        for e in events:
            if e['kind']!='sdk_event' or e.get('event')!='joint_ack' or e['side']!=side:continue
            at=e['rpc_started_ns'];idx=bisect_right(times,at)-1
            if idx>=0 and previous is not None:
                age=(at-times[idx])/1e9
                if age<=.75:
                    delta=np.abs(np.asarray(items[idx][1])-previous['target']);ages.append(age)
                    all_errors.append(float(np.max(delta)))
                    for j,v in enumerate(delta):by_joint[f'{side}_J{j+1}'].append(float(v))
                    if side=='right':
                        elapsed=(at-previous['rpc_started_ns'])/1e9
                        speed=abs(e['target'][3]-previous['target'][3])/elapsed if elapsed>0 else 0
                        if speed>.15:wrist.append(dict(speed_rad_s=speed,error_rad=float(delta[3]),
                                                     effective_lag_s=float(delta[3]/speed)))
            previous=e
    lag=[w['effective_lag_s'] for w in wrist]
    return dict(threshold_rad=threshold,reference='Latest local ROS feedback available before RPC vs preceding ACK. '
        'Worker uses a separate SSH feedback path; these are observational estimates, not its exact check.',
        asof_feedback_age_s=distribution(ages),max_axis_error_rad=distribution(all_errors),
        sampled_comparisons=len(all_errors),comparisons_above_threshold=sum(v>threshold for v in all_errors),
        by_joint_error_rad={k:distribution(v) for k,v in by_joint.items()},
        right_J4_moving=dict(samples=len(wrist),effective_lag_s=distribution(lag),
                           speed_rad_s=distribution([w['speed_rad_s'] for w in wrist])),
        conditional_constant_lag_projection={name:dict(speed_rad_s=speed,
            error_rad=distribution([speed*t for t in lag]),
            max_lag_before_threshold_s=threshold/speed) for name,speed in [('A',.8),('B',1.5)]},
        limitation='Effective lag includes tracking dynamics/noise and command scheduling. Scaling error with speed '
                   'assumes unchanged lag, not a prediction of hardware behavior. Do not raise the .12 threshold from this replay.')


def simulate():
    """Actual shared RateLimiter, three observed boundary joints, 21 feasible speeds."""
    arms=models();cfg=dict(max_speed_rad_s=[.4]*6,max_accel_rad_s2=[1.2]*6);reports=[]
    for name,v,a,inset in [('default',.4,1.2,.015),('A',.8,3.,.03),('B',1.5,7.5,.055)]:
        settings=dict(defaults(),inference_trajectory='rate_limiter',inference_max_speed_rad_s=[v]*6,inference_max_accel_rad_s2=[a]*6,
                      joint_limit_inset=inset)
        safety=joint_inset_safety(cfg,settings);valid=0;control_errors=0;min_margin=float('inf')
        for side,j,upper in [('right',1,False),('left',1,False),('left',5,True)]:
            m=arms[side];direction=1 if upper else -1;edge=m.limits[j,int(upper)]
            for speed in np.linspace(0,v,21):
                for margin in [inset,0.]:
                    q=np.mean(m.limits,axis=1);q[j]=edge-direction*.3
                    limiter=RateLimiter(q,safety['effective_speed_rad_s'],safety['accel_rad_s2'],m.limits)
                    limiter.velocity[j]=direction*speed;target=q.copy();target[j]=edge-direction*margin
                    try:
                        for _ in range(600):
                            position=limiter.step(target,1/30)
                            if margin:min_margin=min(min_margin,float(np.min(np.minimum(position-m.limits[:,0],m.limits[:,1]-position))))
                        if margin:valid+=1
                    except ValueError as exc:
                        if margin or 'deceleration would cross a joint limit' not in str(exc):raise
                        control_errors+=1
        reports.append(dict(profile=name,safety=safety,simulations=63,inset_pass=valid,
                            zero_inset_limit_errors=control_errors,minimum_physical_margin_rad=min_margin,
                            J2_shift_from_observed_rest_rad=inset-.005,
                            J2_shift_from_observed_rest_deg=float(np.degrees(inset-.005))))
    return reports


def simulate_tracking():
    """Conditional pure-delay plant, not an identified robot dynamics model."""
    reports=[];m=models()['right'];dt=1/30
    for profile,v,a,inset in [('A',.8,3.,.03),('B',1.5,7.5,.055)]:
        for planned_speed in [.8,1.76]:
            for delay_ticks in [1,2,3,4,5,6]:
                q=np.mean(m.limits,axis=1);q[3]=.5
                limiter=RateLimiter(q,[v]*6,[a]*6,m.limits)
                history=[q.copy()];errors=[]
                for tick in range(90):
                    feedback=history[max(0,len(history)-1-delay_ticks)]
                    errors.append(float(np.max(np.abs(limiter.position-feedback))))
                    goal=q.copy();goal[3]=.5-min((tick+1)*dt*planned_speed,1.3)
                    history.append(limiter.step(goal,dt))
                reports.append(dict(profile=profile,planned_speed_rad_s=planned_speed,
                    plant_delay_s=delay_ticks*dt,peak_tracking_error_rad=max(errors),
                    margin_rad=.12-max(errors),would_exceed_threshold=max(errors)>.12))
    return dict(assumption='30 Hz command follower with fixed delay, no other dynamics/noise; '
        'not fitted hardware behavior. Servo check compares delayed feedback to preceding limiter command.',cases=reports)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('rollout');parser.add_argument('--output',required=True);parser.add_argument('--tracking-rollout')
    args=parser.parse_args();out=Path(args.output).resolve();source=Path(args.rollout).resolve()
    if out==source or source in out.parents:raise ValueError('报告须写在原始 rollout 外')
    report=replay(source);report['limiter_simulations']=simulate()
    report['tracking_simulations']=simulate_tracking()
    if args.tracking_rollout:
        other=Path(args.tracking_rollout).resolve()
        ev=[json.loads(line) for line in (other/'events.jsonl').open()]
        meta=json.loads((other/'rollout.json').read_text())
        report['additional_tracking']=dict(rollout=str(other),
            events_sha256=hashlib.sha256((other/'events.jsonl').read_bytes()).hexdigest(),
            evidence=tracking_evidence(other,ev,meta['robot_config']['max_tracking_error_rad']))
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('blocks','tracking','limiter_simulations','clipping_by_joint','additional_tracking','tracking_simulations')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
