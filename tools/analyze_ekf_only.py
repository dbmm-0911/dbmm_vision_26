#!/usr/bin/env python3
"""Audit fixed-camera visual EKF records; target truth is used offline only."""
import argparse,collections,csv,itertools,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('geometry',type=Path);p.add_argument('output',type=Path);a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True)
events=json.loads((a.run/'events.json').read_text());assert events['completed'] and events['ekf_only']
times={r['name']:int(r['timestamp_ns']) for r in events['events']};start,end=times['warmup_end'],times['motion_end']
scene=[json.loads(f.read_text()) for f in sorted((Path(events['simulator_session'])/'frames').glob('*.json'))];truth={(d['sequence'],d['timestamp_ns']):d for d in scene};records=[json.loads(f.read_text()) for f in sorted(a.run.glob('ekf/ekf-*/frames/*.json'))]
commands={d['command']['sender_timestamp_ns'] for d in scene if d.get('command') and int(d['command']['sender_timestamp_ns'])>=times['ekf_start']}
assert not commands,'EKF-only phase wrote gimbal commands'
assert not any(d.get('actuator',{}).get('shots',0) for d in scene)
assert not any(d['gimbal'].get('aim') or 'planned_command_angle' in d['gimbal'] for d in records),'Downstream controller ran'
geometry=json.loads(a.geometry.read_text());offset=np.array(geometry['body_center_offset_group0'])
# Ground-truth motion must use capture UTC too, not the simulator time scale.
samples=sorted((int(d['timestamp_ns']),t['yaw']) for d in scene for t in d['targets'] if not t['controlled'])
truth_clock=(np.array([v[0] for v in samples],dtype=np.int64)-start)*1e-9
truth_yaw=np.unwrap([v[1] for v in samples])
def capture_rate(ns):
 t=(ns-start)*1e-9;lo=max(t-.05,truth_clock[0]);hi=min(t+.05,truth_clock[-1])
 return float((np.interp(hi,truth_clock,truth_yaw)-np.interp(lo,truth_clock,truth_yaw))/(hi-lo))

def rotation(q):
 w,x,y,z=np.asarray(q)/np.linalg.norm(q);return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def stat(v):
 v=np.asarray([x for x in v if math.isfinite(x)]);return {'count':len(v),'mean':float(v.mean()),'median':float(np.median(v)),'p95':float(np.quantile(v,.95)),'max':float(v.max())} if len(v) else {'count':0}
rows=[];missing=0;last=None
for d in records:
 n=int(d['timestamp_ns'])
 prior_update=last
 if d['matches']:last=n
 if not start<=n<=end:continue
 gt=truth.get((d['sequence'],d['timestamp_ns']))
 if gt is None:missing+=1;continue
 target=next(t for t in gt['targets'] if not t['controlled']);plates=[p for p in gt['plates'] if p['robot_id']==target['robot_id']];expected=np.array(target['origin_world'])+rotation(target['rotation_wxyz'])@offset
 s=d.get('tracker',{}).get('state');error=float('nan');normalized=float('nan');rate=float('nan')
 if s:
  estimate=np.array(s[:3])+np.array(d['camera']['reference_origin_world']);delta=estimate-expected;error=float(np.linalg.norm(delta[:2]));cov=np.array(d['tracker']['covariance_row_major']).reshape(17,17)[:2,:2];normalized=float(delta[:2]@np.linalg.solve(cov,delta[:2]));rate=s[10]
 matched=[]
 for m in d['matches']:
  observed=np.array(d['measurements'][m['observation']]['center'])+np.array(d['camera']['reference_origin_world']);matched.append(min(np.linalg.norm(observed-np.array(p['center_world'])) for p in plates))
 rows.append({'time_s':(n-start)*1e-9,'timestamp_ns':n,'sequence':d['sequence'],'status':d['tracking_status'],'matches':len(d['matches']),'observation_age_s':(n-prior_update)*1e-9 if prior_update else float('nan'),'center_xy_error_m':error,'center_xy_normalized_error_squared':normalized,'estimated_yaw_rate_radps':rate,'truth_yaw_rate_radps':capture_rate(n),'matched_PnP_error_m':float(np.mean(matched)) if matched else float('nan')})
summary={'mode':'fixed_camera_real_RGB_EKF_only','events':events,'truth_rate_clock':'capture UTC, 100 ms centered yaw derivative','motion_frames':len(rows),'exact_truth_missing':missing,'post_start_gimbal_commands':len(commands),'shots':0,'aim_or_mpc_computed':False,'status_counts':dict(collections.Counter(r['status'] for r in rows)),'center_reference':'asset-fitted symmetry center at group0 plate height; XY gauge invariant on flat floor','center_xy_error_m':stat([r['center_xy_error_m'] for r in rows]),'center_xy_normalized_error_squared':stat([r['center_xy_normalized_error_squared'] for r in rows]),'yaw_rate_absolute_error_radps':stat([abs(r['estimated_yaw_rate_radps']-r['truth_yaw_rate_radps']) for r in rows]),'matched_PnP_error_m':stat([r['matched_PnP_error_m'] for r in rows]),'observation_age_s':stat([r['observation_age_s'] for r in rows])}
with (out/'visual-ekf-only.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'visual-ekf-only.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(3,1,figsize=(10,8),constrained_layout=True);t=[r['time_s'] for r in rows]
axes[0].plot(t,[r['truth_yaw_rate_radps'] for r in rows],label='Actual target yaw rate');axes[0].plot(t,[r['estimated_yaw_rate_radps'] for r in rows],label='Visual EKF yaw rate');axes[0].set_ylabel('rad/s')
axes[1].plot(t,[r['center_xy_error_m']*1000 for r in rows],label='Center XY error vs asset-calibrated truth');axes[1].set_ylabel('mm')
axes[2].plot(t,[r['center_xy_normalized_error_squared'] for r in rows],label='Center XY normalized squared error');axes[2].axhline(2,color='red',ls='--',label='Expected mean under calibrated Gaussian model');axes[2].set_ylabel('squared Mahalanobis');axes[2].set_xlabel('Seconds after warmup')
for ax in axes:ax.legend();ax.grid(alpha=.25)
fig.suptitle('Fixed-camera real RGB EKF audit: no ballistic, MPC or fire');fig.savefig(out/'visual-ekf-only.png',dpi=140)
