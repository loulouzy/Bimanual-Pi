"""Read-only replay of rejected raw predictions; never connects to a robot or model."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .core import defaults,models,validate_actions,PredictionRejected,ObservationSource,base_robot_config,joint_inset_safety


def replay(log_path, *, tolerance=.03, inset=.015, execute_steps=10):
    path=Path(log_path)
    records=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    start=next(r for r in records if r.get('message')=='开始实机推理')
    dimension=start['metadata']['dimension'];side=start['metadata'].get('side')
    settings=dict(defaults(),inference_trajectory='rate_limiter',joint_limit_tolerance=tolerance,joint_limit_inset=inset,execute_steps=execute_steps)
    arms=models();grouped=defaultdict(list);rows=[];reasons=Counter()
    for number,record in enumerate(records,1):
        if record.get('message')!='预测已丢弃，等待新观测后重新推理' or 'raw_actions' not in record:
            continue
        raw=record['raw_actions'];clips=[];reason=record['reason'];reasons[reason]+=1
        row=dict(log_line=number,time_ns=record['time_ns'],previous_reason=reason)
        try:
            validate_actions(raw,dimension,arms,side,execute_steps=execute_steps,
                gripper_tolerance=settings['gripper_tolerance'])
            row['previous_range_valid']=True
        except PredictionRejected:
            row['previous_range_valid']=False
        try:
            validate_actions(raw,dimension,arms,side,execute_steps=execute_steps,
                gripper_tolerance=settings['gripper_tolerance'],joint_limit_tolerance=tolerance,
                joint_limit_inset=inset,joint_clips=clips)
            row['updated_range_valid']=True
        except PredictionRejected as exc:
            row.update(updated_range_valid=False,reason=str(exc))
        row['joint_clips']=clips
        for change in clips:grouped[f"{change['side']}_{change['joint']}"].append(change)
        # Inspect the original physical excess independently of correction size.
        a=np.asarray(raw,dtype=float)[:execute_steps]
        sides=('left','right') if dimension==14 else (side,)
        row['raw_max_overshoot_rad']=max(float(np.max(np.maximum(
            np.maximum(arms[s].limits[:,0]-a[:,i*7:i*7+6],a[:,i*7:i*7+6]-arms[s].limits[:,1]),0)))
            for i,s in enumerate(sides))
        rows.append(row)
    def distribution(values):
        return dict(zip(('min','median','p95','max'),map(float,np.percentile(values,[0,50,95,100]))))
    groups={name:dict(changed_values=len(changes),
            correction_rad=distribution([c['correction_rad'] for c in changes]),
            raw_overshoot_rad=distribution([c['overshoot_rad'] for c in changes]))
            for name,changes in grouped.items()}
    source=ObservationSource(settings['collection_config'])
    return dict(log=str(path.resolve()),log_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        read_only=True,physical_motion_requested=False,settings={k:settings[k] for k in
            ('joint_limit_tolerance','joint_limit_inset','execute_steps','gripper_tolerance')},
        inset_safety=joint_inset_safety(base_robot_config(source),settings),
        rejected_blocks=len(rows),previous_reason_counts=dict(reasons),
        newly_range_valid=sum(not r['previous_range_valid'] and r['updated_range_valid'] for r in rows),
        already_range_valid=sum(r['previous_range_valid'] for r in rows),
        updated_range_valid=sum(r['updated_range_valid'] for r in rows),
        over_tolerance_blocks=sum(r['raw_max_overshoot_rad']>tolerance+1e-9 for r in rows),
        maximum_raw_overshoot_rad=max((r['raw_max_overshoot_rad'] for r in rows),default=0),
        clipping_by_joint=groups,blocks=rows,
        limitation='Range validation only; does not simulate changed closed-loop observations or SDK timing. '
                   'Correction includes the inset, and is larger than raw limit overshoot.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log');parser.add_argument('--output',required=True)
    parser.add_argument('--tolerance',type=float,default=.03)
    parser.add_argument('--inset',type=float,default=.015)
    parser.add_argument('--execute-steps',type=int,default=10)
    args=parser.parse_args()
    report=replay(args.log,tolerance=args.tolerance,inset=args.inset,execute_steps=args.execute_steps)
    out=Path(args.output)
    if out.resolve()==Path(args.log).resolve():raise ValueError('输出不能覆盖原始日志')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('blocks','previous_reason_counts')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
