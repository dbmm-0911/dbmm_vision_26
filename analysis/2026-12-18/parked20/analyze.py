"""Summarize observed Talos projectile counters and decision windows. No IPC writes."""
from pathlib import Path
import json,csv,collections,statistics,sys,shutil
root=Path(sys.argv[1])
out=Path(__file__).parent
events=json.loads((root/'events.json').read_text())
for name in ('control.csv','events.json','ekf.log'):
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
samples=json.loads((root/'samples.json').read_text())
import math
def motion(team):
    data=[next(x for x in d['targets'] if x['team']==team and x['label']==3) for d in samples]
    return dict(rate_median=statistics.median(x['rate'] for x in data),xy_max_m=max(math.dist(x['xyz'][:2],data[0]['xyz'][:2]) for x in data))
shots=events['settled']['shots']-events['start']['shots']
hits=events['settled']['hits']-events['start']['hits']
result=dict(simulator_pid=events['pid'],elapsed_s=(end-start)*1e-9,target=motion(1),player=motion(0),samples=len(samples),
    start_counts=[events['start'][k] for k in ('shots','hits')],final_counts=[events['off'][k] for k in ('shots','hits')],
    shots=shots,hits=hits,hit_rate=hits/shots if shots else None,requests=len(requests),control_cycles=len(rows),aligned=stat(aim),settled=stat(eligible),
    reasons=collections.Counter(r['fire_reason'] for r in rows),status=collections.Counter(r['status'] for r in rows),
    subscribed_after=events['off']['follow'],stop_read=not events['off']['pending'] and events['off']['cmd'][3]==-1)
shutil.copy2(root/'samples.json',out/'samples.json')
shutil.copy2(root/'before.jpg',out/'before.jpg')
valid_rows=[r for r in rows if int(r['command_ns'])]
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
