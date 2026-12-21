"""Summarize observed Talos projectile counters and decision windows. No IPC writes."""
from pathlib import Path
import json,csv,collections,statistics,sys,shutil
root=Path(sys.argv[1])
out=Path(__file__).parent
events=json.loads((root/'events.json').read_text())
for name in ('control.csv','events.json','config.toml','ekf.log'):
 shutil.copy2(root/name,out/name)
for p in sorted(root.glob('ekf/ekf-*/follow-*.jpg')):shutil.copy2(p,out/p.name)
start=events['start_tick_ns'];end=events['end_tick_ns']
rows=[r for r in csv.DictReader((root/'control.csv').open()) if start<=int(r['tick_ns'])<end]
def windows(valid):
 active=None;segments=[]
 for i,r in enumerate(rows):
  ns=int(r['tick_ns'])
  if r['fire_reason'] not in valid or int(r['slot'])<0 or not int(r['command_ns']):
   active=None;continue
  limit=int(rows[i+1]['tick_ns']) if i+1<len(rows) else end
  if limit-ns>75_000_000:limit=ns+50_000_000
  if active is None or active[0]!=r['slot'] or active[2]!=ns:
   active=[r['slot'],ns,limit,0];segments.append(active)
  active[2]=limit;active[3]+=int(r['fire'])
 return segments
def stat(segments):
 ms=[(b-a)/1e6 for _,a,b,_ in segments]
 return dict(count=len(ms),mean_ms=statistics.mean(ms) if ms else None,median_ms=statistics.median(ms) if ms else None,max_ms=max(ms,default=None),total_ms=sum(ms),observed_shots=sum(n for *_,n in segments))
aim=windows({'settling','ready','cooldown'})
eligible=windows({'ready','cooldown'})
with (out/'windows.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['criterion','slot','start_s','end_s','duration_ms','requests','right_censored'])
 for label,segments in [('aligned',aim),('settled',eligible)]:
  for slot,a,b,n in segments:w.writerow([label,slot,(a-start)*1e-9,(b-start)*1e-9,(b-a)*1e-6,n,b==end])
requests={int(r['command_ns']) for r in rows if int(r['fire'])}
acks=set();frames=0;history=[];poses={}
for p in sorted(root.glob('simulator/session-*/frames/*.json')):
 try:d=json.loads(p.read_text())
 except ValueError:continue
 u=int(d['timestamp_ns']);a=d.get('actuator')
 if not a or u<events['start']['ns'] or u>events['settled']['ns']:continue
 if u<=events['end']['ns']:
  frames+=1
  for obj in d['targets']:poses.setdefault(obj['robot_id'],[]).append(obj['yaw_rate'])
 cmd=d.get('command')
 if cmd and int(cmd['first_applied_timestamp_ns'])>0:acks.add(int(cmd['sender_timestamp_ns']))
 if not history or history[-1][1:]!=[a['shots'],a['hits']]:history.append([u,a['shots'],a['hits']])
with (out/'counters.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['timestamp_ns','shots','hits']);w.writerows(history)
shots=events['settled']['shots']-events['before']['shots'];hits=events['settled']['hits']-events['before']['hits']
result=dict(elapsed_s=(end-start)/1e9,shots=shots,hits=hits,hit_rate=hits/shots if shots else None,requests=len(requests),applied_requests=len(acks&requests),control_cycles=len(rows),scene_frames=frames,aligned=stat(aim),settled=stat(eligible),reasons=collections.Counter(r['fire_reason'] for r in rows),status=collections.Counter(r['status'] for r in rows),median_yaw_rates={k:statistics.median(v) for k,v in poses.items()},subscribed_after=events['off']['following'])
(out/'summary.json').write_text(json.dumps(result,indent=2));

from math import degrees,dist
target=events['target_id']
scene_data=[]
for path in sorted(root.glob('simulator/session-*/frames/*.json')):
 try:d=json.loads(path.read_text())
 except ValueError:continue
 ns=int(d['timestamp_ns'])
 if not events['start']['ns']<=ns<=events['end']['ns']:continue
 t=next(x for x in d['targets'] if x['robot_id']==target)
 scene_data.append((t['origin_world'],t['yaw_rate'],d['actuator']['local_pitch'],d['actuator']['pitch_limit']))
xy=[x[0][:2] for x in scene_data]
result['target_id']=target
result['max_xy_displacement_m']=max(dist(xy[0],pos) for pos in xy)
result['median_local_pitch_deg']=degrees(statistics.median(x[2] for x in scene_data))
result['pitch_limit_deg']=degrees(scene_data[0][3])
valid_rows=[r for r in rows if int(r['command_ns'])]
for key in ['reference_pitch_rad','feedback_pitch_rad']:
 vals=[degrees(float(r[key])) for r in valid_rows]
 result[key.replace('_rad','_deg')]=dict(min=min(vals),median=statistics.median(vals),max=max(vals))
selected=windows({r['fire_reason'] for r in valid_rows})
# Only count complete slot-to-slot transitions, excluding edge and dropout fragments.
complete=[x for i,x in enumerate(selected) if i and i+1<len(selected) and x[1]==selected[i-1][2] and x[2]==selected[i+1][1] and selected[i-1][0]!=x[0]!=selected[i+1][0]]
result['continuous_selection_between_switches']=stat(complete)
with (out/'selection.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['slot','start_s','end_s','duration_ms','between_switches'])
 for slot,a,b,n in selected:w.writerow([slot,(a-start)*1e-9,(b-start)*1e-9,(b-a)*1e-6,[slot,a,b,n] in complete])
records=[json.loads(p.read_text()) for p in sorted(root.glob('ekf/ekf-*/frames/*.json'))]
result['tracking_status']=dict(collections.Counter(d['tracking_status'] for d in records if events['start']['ns']<=int(d['timestamp_ns'])<=events['end']['ns']))
(out/'summary.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
