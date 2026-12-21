#!/usr/bin/env python3
"""Offline audit of exact-frame real RGB tracking; simulator truth never feeds EKF."""
import argparse,bisect,collections,csv,json,math,shutil
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run=a.run;out=a.output;out.mkdir(parents=True,exist_ok=True)
events=json.loads((run/'events.json').read_text());assert events.get('completed'),events
name=events['scenario'];times={r['name']:int(r['timestamp_ns']) for r in events['events']};start=times['warmup_end'];end=times['motion_end']
scene=[json.loads(f.read_text()) for f in sorted((Path(events['simulator_session'])/'frames').glob('*.json'))]
assert all(any(not t['controlled'] for t in d['targets']) for d in scene if int(d['timestamp_ns'])>=start), 'Enemy truth missing during evaluation'
scene=[d for d in scene if any(not t['controlled'] for t in d['targets'])];truth={(d['sequence'],d['timestamp_ns']):d for d in scene};clock=[int(d['timestamp_ns']) for d in scene]
target_positions=np.array([next(t['origin_world'] for t in d['targets'] if not t['controlled']) for d in scene])
# Truth packets publish poses, not target velocity; use centered pose differences.
relative_clock=(np.array(clock,dtype=np.int64)-clock[0])*1e-9
# Physics updates can repeat across render packets. A 100ms centered window
# avoids interpreting fixed-step pose staircases as instantaneous speed spikes.
lo=np.maximum(relative_clock-.05,relative_clock[0]);hi=np.minimum(relative_clock+.05,relative_clock[-1])
left=np.column_stack([np.interp(lo,relative_clock,target_positions[:,i]) for i in range(3)])
right=np.column_stack([np.interp(hi,relative_clock,target_positions[:,i]) for i in range(3)])
target_speeds=np.linalg.norm((right-left)/(hi-lo)[:,None],axis=1)
speed_by_key={(d['sequence'],d['timestamp_ns']):float(v) for d,v in zip(scene,target_speeds)}
records=[json.loads(f.read_text()) for f in sorted(run.glob('ekf/ekf-*/frames/*.json'))];controls=list(csv.DictReader((run/'control.csv').open()));controls=[r for r in controls if r.get('status')]
assert all(d['source']=='talos-render' for d in scene);assert not any(int(d['actuator']['shots']) for d in scene if d.get('actuator'));assert not any(r['fire']=='1' for r in controls)
def stat(v):
 v=[float(x) for x in v if math.isfinite(float(x))]
 return {'count':len(v),'median':float(np.median(v)),'p95':float(np.quantile(v,.95)),'max':float(np.max(v))} if len(v) else {'count':0}
def angles(d):
 m=d['camera']['optical_to_world'];return np.array([math.atan2(m[5],m[2]),math.atan2(m[8],math.hypot(m[2],m[5]))])
rows=[];missing_truth=0;last=None;max_age=0;resets=0;updates=0;sources=collections.Counter();matches=collections.Counter();gaps=[];gap_start=None
for d in records:
 n=int(d['timestamp_ns'])
 if d['matches']:last=n
 if not start<=n<=end:continue
 if d['tracking_status']=='initialized':resets+=1
 if d['matches']:updates+=1
 age=(n-last)*1e-9 if last else float('nan');max_age=max(max_age,age)
 if not d['matches'] and gap_start is None:gap_start=n
 if d['matches'] and gap_start is not None:gaps.append((n-gap_start)*1e-9);gap_start=None
 for det in d['raw_detections']:sources['geometric' if det.get('geometric_candidate') else 'neural']+=1
 for m in d['matches']:matches[str(m['slot'])]+=1
 gt=truth.get((d['sequence'],d['timestamp_ns']))
 if gt is None:
  missing_truth+=1
  state=d.get('tracker',{}).get('state')
  row={'time_s':(n-start)*1e-9,'timestamp_ns':n,'sequence':d['sequence'],'status':d['tracking_status'],'candidates':len(d['raw_detections']),'observations':len(d['measurements']),'matches':len(d['matches']),'observation_age_s':age}
  row.update({k:float('nan') for k in ['center_xy_error_m','plate_error_m','target_yaw_rate_radps','estimated_yaw_rate_radps','target_speed_mps','target_root_x','target_root_y','target_x','target_y','estimate_x','estimate_y']})
  rows.append(row)
  continue
 origin=np.array(d['camera']['reference_origin_world']);enemies={t['robot_id'] for t in gt['targets'] if not t['controlled']};target=next(t for t in gt['targets'] if t['robot_id'] in enemies);plates=[p for p in gt['plates'] if p['robot_id']==target['robot_id']];gt_center=np.mean([p['center_world'] for p in plates],axis=0)
 state=d.get('tracker',{}).get('state');estimate=np.array(state[:3])+origin if state else np.full(3,np.nan)
 plate_errors=[min(np.linalg.norm(np.array(d['measurements'][m['observation']]['center'])+origin-np.array(p['center_world'])) for p in plates) for m in d['matches']]
 row={'time_s':(n-start)*1e-9,'timestamp_ns':n,'sequence':d['sequence'],'status':d['tracking_status'],'candidates':len(d['raw_detections']),'observations':len(d['measurements']),'matches':len(d['matches']),'observation_age_s':age,'center_xy_error_m':np.linalg.norm(estimate[:2]-gt_center[:2]),'plate_error_m':np.mean(plate_errors) if plate_errors else float('nan'),'target_yaw_rate_radps':target['yaw_rate'],'estimated_yaw_rate_radps':state[10] if state else float('nan'),'target_speed_mps':speed_by_key[(d['sequence'],d['timestamp_ns'])],'target_root_x':target['origin_world'][0],'target_root_y':target['origin_world'][1],'target_x':gt_center[0],'target_y':gt_center[1],'estimate_x':estimate[0],'estimate_y':estimate[1]};rows.append(row)
active=[r for r in controls if start<=int(r['control_unix_ns'])<=end];sent=[r for r in active if int(r['sent_ns'])>0];angular=[];track=[]
for r in sent:
 n=int(r['reference_start_ns']);i=bisect.bisect_left(clock,n)
 if not 0<i<len(scene) or clock[i]-clock[i-1]>100_000_000:continue
 lo,hi=angles(scene[i-1]),angles(scene[i]);hi[0]=lo[0]+math.remainder(hi[0]-lo[0],2*math.pi);actual=lo+(hi-lo)*(n-clock[i-1])/(clock[i]-clock[i-1]);reference=np.array([float(r['reference_yaw_rad']),float(r['reference_pitch_rad'])]);error=math.degrees(math.hypot(math.remainder(actual[0]-reference[0],2*math.pi),actual[1]-reference[1]));angular.append(error);track.append({'time_s':(n-start)*1e-9,'error_deg':error,'actual_yaw_deg':math.degrees(actual[0]),'reference_yaw_deg':math.degrees(reference[0]),'actual_pitch_deg':math.degrees(actual[1]),'reference_pitch_deg':math.degrees(reference[1])})
summary={'scenario':name,'run':str(run.resolve()),'events':events,'truth_usage':'initial_framing_before_EKF_and_offline_evaluation_only','firing_enabled':False,'exact_frame_truth_missing':missing_truth,'motion_duration_s':(end-start)*1e-9,'frames':len(rows),'updated_frames':updates,'update_fraction':updates/len(rows),'track_reinitializations_during_motion':resets,'max_observation_age_s':max_age,'interruption_duration_s':stat(gaps),'tracking_status_counts':dict(collections.Counter(r['status'] for r in rows)),'candidate_sources':dict(sources),'slot_matches':dict(matches),'control_ticks':len(active),'sent_commands':len(sent),'control_status_counts':dict(collections.Counter(r['status'] for r in active)),'center_xy_error_m':stat([r['center_xy_error_m'] for r in rows]),'matched_plate_error_m':stat([r['plate_error_m'] for r in rows if math.isfinite(r['plate_error_m'])]),'reference_tracking_error_deg':stat(angular),'target_absolute_yaw_rate_radps':stat([abs(r['target_yaw_rate_radps']) for r in rows]),'yaw_rate_absolute_error_radps':stat([abs(r['target_yaw_rate_radps']-r['estimated_yaw_rate_radps']) for r in rows]),'target_speed_estimation_window_s':.1,'target_speed_mps':stat([r['target_speed_mps'] for r in rows]),'target_translation_span_m':float(np.linalg.norm(np.nanmax(np.array([[r['target_root_x'],r['target_root_y']] for r in rows]),axis=0)-np.nanmin(np.array([[r['target_root_x'],r['target_root_y']] for r in rows]),axis=0))),'frame_age_s':stat([float(r['frame_age_s']) for r in sent]),'mpc_solve_ms':stat([float(r['solve_ms']) for r in sent])}
summary['continuous_control_pass']=resets==0 and len(active)==len(sent) and max_age<.2
for suffix,data in [('frames',rows),('tracking',track)]:
 with (out/f'{name}-{suffix}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(out/f'{name}-summary.json').write_text(json.dumps(summary,indent=2));shutil.copyfile(run/'control.csv',out/f'{name}-control.csv');shutil.copyfile(run/'ekf.yaml',out/f'{name}-ekf.yaml');shutil.copyfile(run/'config.toml',out/f'{name}-simulator.toml')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(4,1,figsize=(11,10),constrained_layout=True)
t=[r['time_s'] for r in rows];axes[0].plot(t,[r['target_yaw_rate_radps'] for r in rows],label='Actual target yaw rate');axes[0].plot(t,[r['estimated_yaw_rate_radps'] for r in rows],alpha=.7,label='Visual EKF yaw rate');axes[0].set_ylabel('rad/s')
axes[1].plot(t,[1000*r['center_xy_error_m'] for r in rows],label='Chassis center XY error');axes[1].set_ylabel('mm')
axes[2].plot(t,[1000*r['observation_age_s'] for r in rows],label='Age of last associated observation');axes[2].axhline(200,color='r',ls='--',label='Control timeout');axes[2].set_ylabel('ms')
plot_time=[];plot_error=[];previous=None
for row in track:
 if previous is not None and row['time_s']-previous>.075:
  plot_time.append((previous+row['time_s'])/2);plot_error.append(float('nan'))
 plot_time.append(row['time_s']);plot_error.append(row['error_deg']);previous=row['time_s']
axes[3].plot(plot_time,plot_error,label='Actual muzzle vs same-time aim reference')
stops=[(int(r['control_unix_ns'])-start)*1e-9 for r in active if int(r['sent_ns'])==0]
if stops:axes[3].scatter(stops,[0]*len(stops),marker='x',color='red',label='Control withheld',zorder=5)
axes[3].set_ylabel('deg');axes[3].set_xlabel('Seconds after warmup')
for ax in axes:ax.grid(alpha=.25);ax.legend(loc='upper right')
fig.suptitle(f'Real RGB closed-loop tracking: {name}; fire disabled');fig.savefig(out/f'{name}-tracking.png',dpi=150);plt.close(fig)
print(json.dumps(summary,indent=2))
