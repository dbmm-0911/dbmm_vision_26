#!/usr/bin/env python3
"""Qualify tracking stability independently of accuracy. Truth is offline only."""
import argparse,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--speed-limit',type=float,required=True);p.add_argument('--yaw-rate-limit',type=float,required=True);p.add_argument('--required-speed',type=float);a=p.parse_args()
e=json.loads((a.run/'events.json').read_text());times={x['name']:int(x['timestamp_ns']) for x in e['events']};start,end=times['warmup_end'],times.get('run_end',times['motion_end']);truth={}
for f in sorted((Path(e['simulator_session'])/'frames').glob('*.json')):
 d=json.loads(f.read_text());truth[(d['sequence'],d['timestamp_ns'])]=d
failures=[];incomplete=[];failure_first={};visible_frames=0
ns=0
def fail(reason):
 failures.append(reason);failure_first.setdefault(reason,{'timestamp_ns':str(ns),'sequence':d['sequence']})
last=None;visible_since=None;runaway=None;frames=0;max_age=0
for f in sorted(a.run.glob('ekf/ekf-*/frames/*.json')):
 d=json.loads(f.read_text());ns=int(d['timestamp_ns']);prior_update=last
 if d['matches']:last=ns
 if not start<=ns<=end:continue
 frames+=1;gt=truth.get((d['sequence'],d['timestamp_ns']))
 if gt is None:incomplete.append('missing_exact_frame_truth');continue
 camera=gt['camera'];R=np.array(camera['optical_to_world']).reshape(3,3);origin=np.array(camera['origin_world']);K=np.array(camera['intrinsics']).reshape(3,3);enemies={t['robot_id'] for t in gt['targets'] if not t['controlled']};visible=False
 for plate in gt['plates']:
  if plate['robot_id'] not in enemies:continue
  center=np.array(plate['center_world']);view=origin-center
  if np.array(plate['normal_world'])@view<.2*np.linalg.norm(view):continue
  optical=(np.array(plate['corners_world'])-origin)@R
  if np.any(optical[:,2]<=.1):continue
  pixel=optical@K.T;pixel=pixel[:,:2]/pixel[:,2:]
  if np.any(pixel[:,0]<0) or np.any(pixel[:,0]>=d['width']) or np.any(pixel[:,1]<0) or np.any(pixel[:,1]>=d['height']):continue
  if min(np.linalg.norm(pixel[1]-pixel[0]),np.linalg.norm(pixel[2]-pixel[3]))>=6:visible=True
 if visible:
  visible_frames+=1
  if visible_since is None:visible_since=ns
  age=(ns-max(prior_update or visible_since,visible_since))*1e-9;max_age=max(max_age,age)
  if age>.2:fail('visible_observation_gap')
  if d['tracking_status']=='initialized' and ns-visible_since>200_000_000:fail('visible_track_reset')
 else:visible_since=None
 snap=d.get('tracker')
 if not snap:continue
 x=np.array(snap['state']);P=np.array(snap['covariance_row_major']).reshape(len(x),len(x))
 if not np.isfinite(x).all() or not np.isfinite(P).all():fail('nonfinite');continue
 if np.linalg.eigvalsh((P+P.T)/2).min() < -1e-9*max(1,np.linalg.norm(P,2)):fail('non_psd_covariance')
 if not .05<=x[12]<=.6 or not .05<=x[12]+x[13]<=.6:fail('geometry_out_of_bounds')
 outside=np.linalg.norm(x[3:6])>2*a.speed_limit+.5 or abs(x[10])>2*a.yaw_rate_limit+.5
 if outside:
  if runaway is None:runaway=ns
  if ns-runaway>=500_000_000:fail('sustained_runaway')
 else:runaway=None
if not e.get('completed'):incomplete.append('run_not_completed')
if (times['motion_end']-start)*1e-9<59.9:incomplete.append('requires_60_seconds')
if not frames:incomplete.append('no_frames')
if not visible_frames:incomplete.append('no_visible_target_frames')
scenario_motion=None
if e.get('scenario') in ['slow','fast'] and 'spin_start' in times:
 from rotation_motion import verify_motion
 scenario_motion=verify_motion(a.run,e['configured_spin_radps'])
 if not scenario_motion['valid']:incomplete.append('invalid_rotation_scenario')
motion_speed=None
if a.required_speed is not None:
 samples=[]
 for v in truth.values():
  n=int(v['timestamp_ns'])
  if not start<=n<=end:continue
  target=next((t for t in v['targets'] if not t['controlled']),None)
  if target:samples.append((n,target['origin_world']))
 samples.sort();clock=(np.array([s[0] for s in samples],dtype=np.int64)-start)*1e-9
 positions=np.array([s[1] for s in samples]);lo=np.maximum(clock-.05,clock[0]);hi=np.minimum(clock+.05,clock[-1])
 left=np.column_stack([np.interp(lo,clock,positions[:,i]) for i in range(3)])
 right=np.column_stack([np.interp(hi,clock,positions[:,i]) for i in range(3)])
 speed=np.linalg.norm((right-left)/(hi-lo)[:,None],axis=1)
 at_speed=float(np.sum(np.diff(clock)*((speed[:-1]>=.9*a.required_speed)&(speed[1:]>=.9*a.required_speed))))
 motion_speed={'required_mps':a.required_speed,'window_s':.1,'max_mps':float(speed.max()),'p95_mps':float(np.quantile(speed,.95)),'time_at_90_percent_s':at_speed}
 if at_speed<.5:incomplete.append('required_speed_not_reached')
print(json.dumps({'passed':not failures and not incomplete,'frames':frames,'visible_frames':visible_frames,'first_failures':failure_first,'max_visible_observation_age_s':max_age,'failures':sorted(set(failures)),'incomplete':sorted(set(incomplete)),'accuracy_is_gate':False,'motion_speed':motion_speed,'scenario_motion':scenario_motion,'scope':'single run; repeat count is specified by the campaign; no deliberate occlusion'},indent=2))
raise SystemExit(0 if not failures and not incomplete else 1)
