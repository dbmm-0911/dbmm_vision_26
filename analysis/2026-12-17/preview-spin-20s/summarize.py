"""Offline analysis of the single 20 s preview run, from the repository root."""
import csv,json,sys,itertools
import numpy as np
from pathlib import Path
sys.path.insert(0,'tools')
from rotation_motion import verify_motion
root=Path('build/preview-spin-20s')
events=json.loads((root/'events.json').read_text())
t={x['name']:int(x['timestamp_ns']) for x in events['events']}
start,end=t['spin_start'],t['motion_end']
sec=(end-start)/1e9
summary=dict(duration_s=sec,motion=verify_motion(root,3),distance_config_m=2)
scene=[json.loads(f.read_text()) for f in sorted(root.glob('simulator/*/frames/*.json'))]
commands={int(d['command']['sender_timestamp_ns']) for d in scene if d.get('command')}
summary.update(setup_commands=sum(n<t['ekf_start'] for n in commands),commands_after_ekf_start=sum(n>=t['ekf_start'] for n in commands),shots=max(d['actuator']['shots'] for d in scene if d.get('actuator')))
poses=np.array([d['camera']['origin_world'] for d in scene if start<=int(d['timestamp_ns'])<end])
summary['camera_span_m']=float(np.linalg.norm(np.ptp(poses,axis=0)))
raw={};last=None;gaps=[];resets=bad=matched=missing=0
for f in sorted(root.glob('ekf/*/frames/*.json')):
 d=json.loads(f.read_text());ns=int(d['timestamp_ns'])
 if start<=ns<end:
  gaps.append((ns-(last or start))/1e6)
  matched+=bool(d['matches']);resets+=d['tracking_status']=='initialized'
  if not d.get('tracker'): missing+=1
  else:
   x=np.array(d['tracker']['state']);P=np.array(d['tracker']['covariance_row_major']).reshape(len(x),len(x))
   raw[ns]=np.linalg.norm(2*x[3:6]+2*x[6:9])
   if not np.isfinite(x).all() or not np.isfinite(P).all() or np.linalg.eigvalsh((P+P.T)/2).min() < -1e-9*max(1,np.linalg.norm(P,2)):bad+=1
 if d['matches']:last=ns
summary.update(ekf_frames=len(gaps),matched=matched,resets=resets,missing_state=missing,invalid_state_or_covariance=bad,max_update_gap_ms=max(gaps))
with next(root.glob('ekf/*/preview.csv')).open() as f:
 frames=[list(g) for n,g in itertools.groupby(csv.DictReader(f),lambda r:int(r['frame_ns'])) if start<=n<end]
rows=[r for g in frames for r in g if r['slot']]
assert all(len(g)==41 and [int(r['index']) for r in g]==list(range(41)) for g in frames)
assert all(int(r['launch_ns'])-int(r['frame_ns'])==int(r['index'])*50000000 for r in rows)
switch=lambda g:sum(a['slot']!=b['slot'] and bool(a['slot'] and b['slot']) for a,b in zip(g,g[1:]))
ms=[float(g[0]['solve_ms']) for g in frames]
summary.update(refreshes=len(frames),display_hz=sum(start<=int(g[0]['display_ns'])<end for g in frames)/sec,solve_mean_ms=float(np.mean(ms)),solve_p95_ms=float(np.percentile(ms,95)),max_residual_m=max(float(r['residual_m']) for r in rows),valid_points=len(rows),total_points=len(frames)*41,complete_curves=sum(all(r['slot'] for r in g) for g in frames),current_switches=switch([g[0] for g in frames]),mean_predicted_switches=float(np.mean([switch(g) for g in frames])),slots=sorted(set(r['slot'] for r in rows)))
def stats(values):
 return dict(zip(['median','p95','max'],np.percentile(values,[50,95,100]).tolist()))
summary.update(
 stationary_spin_frames=sum(int(g[0]['stationary_spin']) for g in frames),
 raw_CA_translation_2s_m=stats([raw[int(g[0]['frame_ns'])] for g in frames]),
 preview_translation_2s_m=stats([float(g[0]['center_displacement_m']) for g in frames]),
 abs_yaw_deg=stats([abs(np.degrees(float(r['yaw_rad']))) for r in rows]),
 abs_pitch_deg=stats([abs(np.degrees(float(r['pitch_rad']))) for r in rows]))
print(json.dumps(summary,indent=2,allow_nan=False))
