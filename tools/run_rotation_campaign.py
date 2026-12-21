#!/usr/bin/env python3
"""Current qualification scope: flat-floor in-place spin ONLY; stop at first failed run."""
import argparse,hashlib,json,math,subprocess,sys
import numpy as np
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--distance',type=float,default=2);p.add_argument('--ekf-config',type=Path);p.add_argument('--repeats',type=int,default=1);a=p.parse_args()
if not 1<=a.distance<=8 or not 1<=a.repeats<=3:p.error('distance 1..8 m; repetitions 1..3')
root=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);summary={'scope':'flat_floor_in_place_rotation_only','distance_m':a.distance,'duration_s':60,'required_repetitions':a.repeats,'fire_enabled':False,'yaw_only_enabled':False,'runs':[],'complete':False}
config=(a.ekf_config or root/'yaml/ekf_only.yaml').resolve();frozen=out/'frozen-ekf.yaml';frozen.write_text(config.read_text().replace(chr(34)+'../models/',chr(34)+str(root/'models')+'/'));summary['config_sha256']=hashlib.sha256(frozen.read_bytes()).hexdigest();summary['config_path']=str(frozen)
def save():(out/'campaign.json').write_text(json.dumps(summary,indent=2))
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
save()
for repeat in range(1,a.repeats+1):
 for rate in [3.,.4,-3.,-.4]:
  label=f"{'pos' if rate>0 else 'neg'}-{abs(rate):g}-{repeat}";run=out/label
  with (out/f'{label}-driver.log').open('w') as log:
   result=subprocess.run([sys.executable,str(root/'tools/run_tracking_validation.py'),'fast' if abs(rate)>1 else 'slow','--ekf-only','--ekf-config',str(frozen),'--speed',str(rate),'--duration','60','--distance',str(a.distance),'--output',str(run)],cwd=root,stdout=log,stderr=subprocess.STDOUT)
  if result.returncode:summary['runs'].append({'label':label,'driver_failed':True});save();raise SystemExit(1)
  result=subprocess.run([sys.executable,str(root/'tools/qualify_ekf_stability.py'),str(run),'--speed-limit','0','--yaw-rate-limit',str(abs(rate))],cwd=root,capture_output=True,text=True)
  (out/f'{label}-stability.json').write_text(result.stdout)
  if not result.stdout:summary['runs'].append({'label':label,'checker_error':result.stderr});save();raise SystemExit(1)
  check=json.loads(result.stdout);motion=verify_motion(run,rate);check['scenario_motion']=motion;check['passed']=check['passed'] and motion['valid'];(out/f'{label}-stability.json').write_text(json.dumps(check,indent=2));entry={'label':label,'rate_radps':rate,'result':check};summary['runs'].append(entry);save();print(label,check['passed'],flush=True)
  if not check['passed']:raise SystemExit(1)
summary['complete']=True;save()
