"""Read-only motion metrics and open-loop planner replay, never hardware I/O."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.signal import savgol_filter,welch


def distribution(values):
    return dict(zip(('median','p95','max'),map(float,np.percentile(values,[50,95,100])))) if len(values) else None


def uniform(times,positions,fps=30):
    t=np.asarray(times,dtype=float);q=np.asarray(positions,dtype=float)
    if len(t)<4 or q.shape!=(len(t),6) or not np.isfinite(q).all():raise ValueError('轨迹数据不足或形状无效')
    order=np.argsort(t,kind='stable');t,q=t[order],q[order]
    keep=np.r_[np.diff(t)>1e-9,True];t,q=t[keep],q[keep];t=t-t[0]
    grid=np.arange(int(t[-1]*fps)+1)/fps
    output=np.column_stack([np.interp(grid,t,q[:,j]) for j in range(6)])
    # A missing command interval means hold last target, not invented motion.
    idx=np.maximum(np.searchsorted(t,grid,side='right')-1,0);nxt=np.minimum(idx+1,len(t)-1)
    gaps=t[nxt]-t[idx]>.1
    output[gaps]=q[idx[gaps]]
    return grid,output


def metrics(times,positions,fps=30,exclude=()):
    t,q=uniform(times,positions,fps);valid=np.ones(len(t),dtype=bool)
    for start,end in exclude:valid&=~((t>=start-.2)&(t<=end+.2))
    if np.sum(valid)<4:raise ValueError('排除窗口后有效轨迹不足')
    duration=float(np.sum(valid)/fps) if exclude else float(t[-1]);result={}
    runs=np.split(np.arange(len(t)),np.flatnonzero(np.diff(valid.astype(int)))+1)
    runs=[part for part in runs if len(part)>=8 and valid[part[0]]]
    for label,values in [('raw',q),('filtered_7frames',savgol_filter(q,min(7,len(q)//2*2-1),3,axis=0) if len(q)>=7 else q)]:
        v=np.gradient(values,1/fps,axis=0);a=np.gradient(v,1/fps,axis=0);step=np.abs(np.diff(a,axis=0))
        rows=[]
        for j in range(6):
            sign=0;candidate=0;stable=0;reversals=0
            for index,velocity in enumerate(v[:,j]):
                if not valid[index]:sign=0;candidate=0;stable=0;continue
                new=1 if velocity>.03 else -1 if velocity<-.03 else 0
                if not new:candidate=0;stable=0;continue
                if new!=candidate:candidate=new;stable=1
                else:stable+=1
                if stable>=2 and new!=sign:
                    if sign:reversals+=1
                    sign=new
            power=0.;weight=0; hf_power=0.; total_power=0.
            for run in runs:
                f,p=welch(v[run,j],fs=fps,nperseg=min(512,len(run)),nfft=512,detrend='constant')
                hf_power += np.sum(p[f >= 3]) * len(run)
                total_power += np.sum(p[f > .2]) * len(run)
                band=(f>=1.7)&(f<=2.3)
                power+=float(np.sum(p[band])*(f[1]-f[0]))*len(run);weight+=len(run)
            power=power/weight if weight else 0.
            rows.append(dict(joint=f'J{j+1}',acceleration_step_rad_s2=distribution(step[valid[1:]&valid[:-1],j]),
                speed_reversals_per_s=reversals/duration if duration else 0.,speed_reversals=reversals,
                hf_velocity_fraction=float(hf_power / max(total_power, 1e-12)),
                acceleration_p95_rad_s2=float(np.percentile(abs(a[valid,j]), 95)),
                pulse_2hz_velocity_amplitude_rad_s=float(np.sqrt(2*power))))
        result[label]=rows
    return dict(duration_s=duration,samples=len(t),excluded_intervals_s=list(exclude),derivative_mask_padding_s=.2,**result)


def load_rollout(path):
    path=Path(path);events=[json.loads(l) for l in (path/'events.jsonl').open()]
    streams={side:[] for side in ['left','right']};requests={}
    for e in events:
        if e['kind']=='action_request':requests[e['request_id'],e['step_index'],e.get('sample_index')]=e
        if e['kind']=='sdk_event' and e.get('event')=='joint_ack':
            streams[e['side']].append(e)
    return events,streams,requests


def simulate(path):
    from .core import models,defaults,inference_motion_limits,command_frequency
    from .motion_worker import new_planner
    meta=json.loads((Path(path)/'rollout.json').read_text());_,streams,requests=load_rollout(path)
    result={};arms=models();settings=dict(defaults(),**meta['settings'])
    for method in ['rate_limiter','ruckig']:
        by_side={};faults=[]
        for side,acks in streams.items():
            if not acks:continue
            initial=np.array(acks[0].get('previous_command',acks[0]['target']))
            motion=inference_motion_limits(meta['robot_config'],dict(settings,inference_trajectory=method))
            planner=new_planner(initial,motion,arms[side].limits);times=[];positions=[];accels=[]
            for ack in acks:
                context=ack['context'];key=(context['request_id'],context['step_index'],context.get('sample_index'))
                request = requests[key]
                target = np.array(request['target'][side][:6])
                dt = ack.get('sample_dt_s') or 1 / command_frequency(settings)
                reference = (request.get('tracking') or {}).get(side)
                try:
                    if method == 'ruckig' and reference is not None:
                        measured = np.asarray(ack['measured_before_rpc'])
                        lead = settings['max_target_delta_rad']
                        limited = np.clip(target, measured - lead, measured + lead)
                        step = planner.propose_tracking(limited, dt, np.where(limited == target, reference['velocity'], 0.),
                                                       np.where(limited == target, reference['acceleration'], 0.))
                    else:
                        step = planner.propose(target, dt)
                    planner.commit(step);accels.append(step.acceleration.tolist())
                except (ValueError,RuntimeError) as exc:faults.append(dict(side=side,context=context,reason=str(exc)))
                positions.append(planner.position.tolist());times.append(ack['ack_ns']/1e9)
            by_side[side]=metrics(times,positions)
            by_side[side]['planned_acceleration_step_rad_s2']=distribution(np.abs(np.diff(accels,axis=0)).ravel())
        result[method]=dict(by_side=by_side,planner_rejections=len(faults),rejections=faults)
    return dict(mode='open_loop_same_accepted_request_trace',planners=result,
                limitation='No new images, measured response, tracking checks or RTC inference. '
                'Replays one proposed sample per recorded ACK; cannot establish new closed-loop task quality.')


def analyze(rollout,dataset,with_replay=False,exclude=()):
    import pandas as pd
    rollout=Path(rollout).resolve();dataset=Path(dataset).resolve()
    events,streams,_=load_rollout(rollout);meta=json.loads((rollout/'rollout.json').read_text())
    actual={}
    for side,rows in streams.items():
        if rows:
            offset=(rows[0]['ack_ns']-meta['started_ns'])/1e9
            actual[side]=metrics([e['ack_ns']/1e9 for e in rows],[e['target'] for e in rows],
                exclude=[(a-offset,b-offset) for a,b in exclude])
    taskmap={e['task']:e['task_index'] for e in map(json.loads,(dataset/'meta/tasks.jsonl').read_text().splitlines())}
    if meta['prompt'] not in taskmap:raise ValueError('示教中没有同名任务，无法同任务比较')
    demos=[]
    for path in sorted((dataset/'data').glob('*/*.parquet')):
        frame=pd.read_parquet(path,columns=['timestamp','task_index','action'])
        if int(frame['task_index'].iloc[0])!=taskmap[meta['prompt']]:continue
        q=np.stack(frame['action']);times=frame['timestamp'].to_numpy()
        demos.append(dict(episode=path.stem,by_side={s:metrics(times,q[:,i*7:i*7+6]) for i,s in enumerate(['left','right'])}))
    median={};ratios={}
    for side in actual:
        median[side]=[];ratios[side]=[]
        for j in range(6):
            baseline=[d['by_side'][side]['filtered_7frames'][j] for d in demos]
            b=dict(joint=f'J{j+1}',acceleration_step_p95_rad_s2=float(np.median([d['acceleration_step_rad_s2']['p95'] for d in baseline])),
                speed_reversals_per_s=float(np.median([d['speed_reversals_per_s'] for d in baseline])),
                pulse_2hz_velocity_amplitude_rad_s=float(np.median([d['pulse_2hz_velocity_amplitude_rad_s'] for d in baseline])))
            a=actual[side]['filtered_7frames'][j]
            ratio=a['acceleration_step_rad_s2']['p95']/b['acceleration_step_p95_rad_s2'] if b['acceleration_step_p95_rad_s2']>1e-9 else None
            median[side].append(b);ratios[side].append(dict(joint=f'J{j+1}',acceleration_step_p95_ratio=ratio,
                meets_1_5x=bool(ratio<=1.5) if ratio is not None else None,
                speed_reversals_per_s_difference=a['speed_reversals_per_s']-b['speed_reversals_per_s']))
    report=dict(excluded_run_intervals_s=list(exclude),rollout=str(rollout),dataset=str(dataset),prompt=meta['prompt'],demonstrations=len(demos),
        definitions=dict(channel='SDK ACK joint commands vs demonstration action columns, both in rad',
            resampling='30 Hz linear interpolation within <=100ms intervals; hold previous command across longer gaps',
            filters='Raw finite differences and identical 7-frame cubic Savitzky-Golay filtered derivatives; ratio uses filtered p95',
            reversal='Sign change after |velocity|>0.03 rad/s for >=2 samples, divided by total duration',
            pulse='sqrt(2*integrated Welch velocity PSD over 1.7–2.3 Hz), rad/s',
            limitation='Digital command metrics, not direct motor acceleration or task-stage matched physical measurements.'),
        recorded=dict(predictions=sum(e['kind']=='policy_response' for e in events),
            rejections=sum(e['kind']=='prediction_rejected' for e in events),
            rejection_reasons=dict(Counter(e['reason'] for e in events if e['kind']=='prediction_rejected'))),
        actual=actual,demo_median=median,actual_to_demo=ratios,episodes=demos,
        events_sha256=hashlib.sha256((rollout/'events.jsonl').read_bytes()).hexdigest())
    if with_replay:
        python=Path(__file__).resolve().parents[1]/'piper_x1_teleop/.venv/bin/python'
        result=subprocess.run([str(python),'-m','x1_inference.motion_analysis','--simulate-only',str(rollout)],
            capture_output=True,text=True,check=True,timeout=180)
        report['counterfactual']=json.loads(result.stdout)
        for method,simulation in report['counterfactual']['planners'].items():
            simulation['to_demo']={side:[dict(joint=f'J{j+1}',acceleration_step_p95_ratio=
                (entry['filtered_7frames'][j]['acceleration_step_rad_s2']['p95']/median[side][j]['acceleration_step_p95_rad_s2']
                 if median[side][j]['acceleration_step_p95_rad_s2']>1e-9 else None))
                for j in range(6)] for side,entry in simulation['by_side'].items()}
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rollout');parser.add_argument('--dataset');parser.add_argument('--output')
    parser.add_argument('--with-replay',action='store_true');parser.add_argument('--simulate-only')
    parser.add_argument('--exclude',action='append',default=[],help='人工干预窗口，run 起点后的秒数，例如 44:47；可重复')
    parser.add_argument('--p0-replay', metavar='ROLLOUT', help='重放录制块、RTC 接缝和已确认的动作时刻')
    args=parser.parse_args()
    if args.p0_replay:
        from .replay_jitter import replay
        print(json.dumps(replay(Path(args.p0_replay)), indent=2, allow_nan=False))
        return
    if args.simulate_only:
        print(json.dumps(simulate(args.simulate_only),ensure_ascii=False));return
    if not args.rollout or not args.dataset or not args.output:parser.error('需要 --rollout、--dataset、--output')
    out=Path(args.output).resolve();source=Path(args.rollout).resolve();data=Path(args.dataset).resolve()
    if source==out or source in out.parents or data==out or data in out.parents:raise ValueError('报告须写在原始数据之外')
    exclude=[tuple(map(float,item.split(':'))) for item in args.exclude]
    if any(len(v)!=2 or not np.isfinite(v).all() or v[1]<=v[0] for v in exclude):raise ValueError('排除窗口须为 start:end')
    report=analyze(source,data,args.with_replay,exclude)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k in ['demonstrations','recorded','actual_to_demo']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
