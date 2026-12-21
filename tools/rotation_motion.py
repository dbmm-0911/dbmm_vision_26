"""Offline qualification of flat in-place rotation, independent of EKF output."""
import json,math
from pathlib import Path
import numpy as np
def verify_motion(run,rate):
 e=json.loads((run/'events.json').read_text());t={x['name']:int(x['timestamp_ns']) for x in e['events']};samples=[]
 for path in sorted((Path(e['simulator_session'])/'frames').glob('*.json')):
  d=json.loads(path.read_text());n=int(d['timestamp_ns'])
  if not t['spin_start']+1_000_000_000<=n<=t['motion_end']-1_000_000_000:continue
  target=next((x for x in d['targets'] if not x['controlled']),None)
  if target:samples.append((n,target))
 if len(samples)<2:return {'valid':False,'reason':'missing_motion_truth'}
 clock=(np.array([s[0] for s in samples],dtype=np.int64)-samples[0][0])*1e-9
 yaw=np.unwrap([s[1]['yaw'] for s in samples]);lo=np.maximum(clock-.05,clock[0]);hi=np.minimum(clock+.05,clock[-1]);speed=(np.interp(hi,clock,yaw)-np.interp(lo,clock,yaw))/(hi-lo)
 position=np.array([s[1]['origin_world'] for s in samples]);span=float(np.linalg.norm(np.ptp(position[:,:2],axis=0)));tilts=[]
 for _,s in samples:
  q=np.array(s['rotation_wxyz']);q/=np.linalg.norm(q);tilts.append(math.acos(np.clip(1-2*(q[1]*q[1]+q[2]*q[2]),-1,1)))
 median=float(np.median(speed));max_tilt=float(np.degrees(max(tilts)))
 return {'valid':abs(median-rate)<=.2*abs(rate) and span<=.02 and max_tilt<=2,'actual_signed_rate_median_radps':median,'root_xy_span_m':span,'max_tilt_deg':max_tilt,'clock':'capture UTC, 100ms centered derivative'}
