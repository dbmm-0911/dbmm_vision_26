import json,csv,collections,math
from pathlib import Path
import numpy as np
out=Path(__file__).parent
root=Path('build/live-inspect-15534/fixed')
ipc=json.loads((root/'ipc.json').read_text())
data=[json.loads(p.read_text()) for p in sorted(root.glob('ekf-*/frames/*.json'))]
frames=[d for d in data if int(d['timestamp_ns'])>=ipc['before']['unix']]
n=len(frames)
ts=np.array([int(d['timestamp_ns']) for d in frames],dtype=np.int64)
clock=(ts-ts[0])*1e-9
rates=[];gaps=[];last=0;az=[];times=[]
with (out/'live.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['sequence','time_s','status','slots','yaw_rate_radps','observation_yaw_rad'])
 for t,d in zip(clock,frames):
  gaps.append(t-last)
  if d['matches']:last=t
  state=d.get('tracker',{}).get('state')
  rate=state[10] if state else None
  if rate!=None:rates.append(rate)
  y=[m['yaw'] for m in d['measurements'] if 'yaw' in m]
  if y:az.append(np.angle(np.mean(np.exp(4j*np.array(y)))));times.append(t)
  w.writerow([d['sequence'],t,d['tracking_status'],[m['slot'] for m in d['matches']],rate,y])
s=dict(excluded_cached_frames=len(data)-n,duration_s=clock[-1],frames=n,matched=sum(bool(d['matches']) for d in frames),status=collections.Counter(d['tracking_status'] for d in frames),negative_rates=sum(v<0 for v in rates),rate_median=float(np.median(rates)),max_abs_rate=max(map(abs,rates)),max_update_gap_ms=max(gaps)*1000,observed_quarter_turn_unwrap_radps=np.polyfit(times,np.unwrap(az)/4,1)[0],max_observation_dt_s=max(np.diff(times)),command_timestamps_unchanged=ipc['before']['cmd']==ipc['after']['cmd'])
print(json.dumps(s,indent=2));(out/'summary.json').write_text(json.dumps(s,indent=2))
