"""Audit a real RGB -> tracker -> simulated-fire run. Ground truth is used offline only."""
import argparse
import bisect
import collections
import csv
import json
import math
from pathlib import Path
import shutil
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
run, out = args.run, args.output
out.mkdir(parents=True, exist_ok=True)
events = json.loads((run / 'events.json').read_text())
assert events.get('completed'), events
scene = []
for path in sorted((Path(events['simulator_session']) / 'frames').glob('*.json')):
    data = json.loads(path.read_text())
    assert data['source'] == 'talos-render'
    scene.append(data)
assert scene
clock = [int(d['timestamp_ns']) for d in scene]
source_by_key = {(d['sequence'], d['timestamp_ns']): d for d in scene}
actuation = [d['actuator'] for d in scene if d.get('actuator')]
assert all(a['shots'] >= a['hits'] for a in actuation)
assert all(b['shots'] >= a['shots'] and b['hits'] >= a['hits'] for a,b in zip(actuation,actuation[1:]))
summary = {'source':'actual_RGB_actual_Bevy_Talos_projectiles', 'events':events, 'geometry_is_offline_evaluation_only':True,
           'scene_frames':len(scene), 'shots':actuation[-1]['shots'], 'armor_hits':actuation[-1]['hits'], 'phases':{}}

def stat(values):
    return {'count':len(values),'median':float(np.median(values)),'p95':float(np.quantile(values,.95)),'max':float(np.max(values))} if values else {'count':0}

acks = {}
for d in scene:
    c = d.get('command')
    if c and int(c['first_applied_timestamp_ns']):
        acks.setdefault(int(c['sender_timestamp_ns']), c)
request_rows = []
track_rows = []
for phase in ('dry','fire'):
    controls = [r for r in csv.DictReader((run/f'control-{phase}.csv').open()) if r.get('status')]
    sent = [r for r in controls if int(r.get('sent_ns') or 0)>0]
    requests = [r for r in sent if r['fire']=='1']
    assert all(int(r['command_ns']) in acks for r in requests), 'A requested shot has no applied-command evidence'
    start, end = int(events[f'{phase}_start_ns']), int(events[f'{phase}_end_ns'])
    samples = [d for d in scene if start<=int(d['timestamp_ns'])<=end]
    stats = {'ticks':len(controls),'sent_commands':len(sent),'fire_requests':len(requests),
             'applied_fire_commands':sum(int(r['command_ns']) in acks for r in requests),
             'status_counts':dict(collections.Counter(r['status'] for r in controls)),
             'fire_reasons':dict(collections.Counter(r['fire_reason'] for r in controls)),
             'observed_shots_at_end':samples[-1]['actuator']['shots'],'observed_hits_at_end':samples[-1]['actuator']['hits']}
    for name in ('frame_age_s','solve_ms','reference_ms'):
        stats[name] = stat([float(r[name]) for r in sent])
    session = sorted((run/f'ekf-{phase}').glob('ekf-*'))[-1]
    measurements, sources = [], collections.Counter()
    track_status = collections.Counter()
    records = sorted((session/'frames').glob('*.json'))
    for path in records:
        d = json.loads(path.read_text());track_status[d['tracking_status']]+=1
        for det in d['raw_detections']:
            sources['geometric' if det.get('geometric_candidate') else 'neural']+=1
        truth = source_by_key.get((d['sequence'],d['timestamp_ns']))
        if not truth or not d.get('camera') or not d['camera'].get('reference_origin_world'):continue
        enemies = {t['robot_id'] for t in truth['targets'] if not t['controlled']}
        centers = np.array([p['center_world'] for p in truth['plates'] if p['robot_id'] in enemies])
        origin = np.array(d['camera']['reference_origin_world'])
        for match in d['matches']:
            p=np.array(d['measurements'][match['observation']]['center'])+origin
            measurements.append(float(np.min(np.linalg.norm(centers-p,axis=1))))
    stats['ekf_session']=str(session.resolve());stats['image_frames']=sum(bool(json.loads(p.read_text())['image']) for p in records)
    stats['tracking_status_counts']=dict(track_status);stats['raw_candidate_sources']=dict(sources)
    stats['matched_PnP_nearest_enemy_marker_error_m']=stat(measurements)
    for r in requests:
        n=int(r['command_ns']);a=acks[n]
        request_rows.append({'command_ns':n,'received_ns':a['received_timestamp_ns'],'applied_ns':a['first_applied_timestamp_ns'],
                             'phase':'static_before' if n<int(events['rotation_start_ns']) else 'rotating' if n<int(events['rotation_end_ns']) else 'static_after',
                             'miss_right_m':r['miss_right_m'],'miss_down_m':r['miss_down_m'],
                             'std_right_m':r['std_right_m'],'std_down_m':r['std_down_m']})
    for r in sent:
        n=int(r['reference_start_ns']);i=bisect.bisect_left(clock,n)
        if not 0<i<len(clock) or clock[i]-clock[i-1]>100_000_000:continue
        def angles(d):
            m=d['camera']['optical_to_world'];return np.array([math.atan2(m[5],m[2]),math.atan2(m[8],math.hypot(m[2],m[5]))])
        a,b=angles(scene[i-1]),angles(scene[i]);b[0]=a[0]+math.remainder(b[0]-a[0],2*math.pi)
        actual=a+(b-a)*(n-clock[i-1])/(clock[i]-clock[i-1])
        ey=math.remainder(actual[0]-float(r['reference_yaw_rad']),2*math.pi);ep=actual[1]-float(r['reference_pitch_rad'])
        track_rows.append({'phase':phase,'time_s':(n-int(events['fire_start_ns']))*1e-9,
                           'actual_yaw_rad':actual[0],'reference_yaw_rad':r['reference_yaw_rad'],
                           'actual_pitch_rad':actual[1],'reference_pitch_rad':r['reference_pitch_rad'],
                           'angular_error_deg':math.degrees(math.hypot(ey,ep)),'fire':r['fire']})
    summary['phases'][phase]=stats
    shutil.copyfile(run/f'control-{phase}.csv',out/f'p3-control-{phase}.csv')
assert summary['phases']['dry']['fire_requests']==0
assert summary['phases']['dry']['observed_shots_at_end']==0
assert summary['phases']['fire']['fire_requests']==summary['shots']
assert summary['shots']>0, 'No physical projectile launches were verified'
summary['counter_consistency_passed']=True
summary['fire_request_phases']=dict(collections.Counter(r['phase'] for r in request_rows))
summary['send_to_first_apply_ms']=stat([(int(r['applied_ns'])-r['command_ns'])*1e-6 for r in request_rows])
for phase in ('static','rotation'):
    lo = int(events['fire_start_ns']) if phase=='static' else int(events['rotation_start_ns'])
    hi = int(events['rotation_start_ns']) if phase=='static' else int(events['rotation_end_ns'])
    samples=[d for d in scene if lo<=int(d['timestamp_ns'])<=hi]
    summary[f'{phase}_end_counters']={k:samples[-1]['actuator'][k] for k in ('shots','hits')}
    rates=[abs(t['yaw_rate']) for d in samples for t in d['targets'] if not t['controlled']]
    summary[f'{phase}_target_yaw_rate_radps']=stat(rates)
for name,data in [('p3-fire-ack.csv',request_rows),('p3-tracking.csv',track_rows)]:
    with (out/name).open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
(out/'p3-summary.json').write_text(json.dumps(summary,indent=2))
shutil.copyfile(run/'fire.yaml',out/'validated-ekf-config.yaml')
shutil.copyfile(Path(events['simulator_session'])/'simulator-config.toml',out/'validated-simulator-config.toml')
# Export one exact recorded input frame, not a ground-truth rendering substitute.
for path in sorted((Path(summary['phases']['fire']['ekf_session'])/'frames').glob('*.json')):
    data=json.loads(path.read_text())
    if data['image'] and data['tracking_status']=='updated':
        shutil.copyfile(path.parent.parent/data['image'],out/'p3-visual-input.png');break
print(json.dumps(summary,indent=2))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(3,1,figsize=(10,8),constrained_layout=True)
rows=[r for r in track_rows if r['phase']=='fire'];rotation=(int(events['rotation_start_ns'])-int(events['fire_start_ns']))*1e-9
for ax,name,component in zip(axes[:2],('yaw','pitch'),(0,1)):
    tx=[];reference=[];previous=None
    for row in rows:
        t=row['time_s']
        if previous is not None and t-previous>.075:
            tx.append((previous+t)/2);reference.append(float('nan'))
        tx.append(t);reference.append(math.degrees(float(row[f'reference_{name}_rad'])));previous=t
    actual_scene=[d for d in scene if int(events['fire_start_ns'])<=int(d['timestamp_ns'])<=int(events['fire_end_ns'])]
    actual=[]
    for d in actual_scene:
        m=d['camera']['optical_to_world'];actual.append(math.atan2(m[5],m[2]) if component==0 else math.atan2(m[8],math.hypot(m[2],m[5])))
    if component==0:actual=np.unwrap(actual)
    ax.plot(tx,reference,'--',label='Visual/ballistic reference (gaps: no active solution)')
    ax.plot([(int(d['timestamp_ns'])-int(events['fire_start_ns']))*1e-9 for d in actual_scene],np.degrees(actual),label='Actual gun direction')
    ax.set_ylabel(name+' (deg)');ax.axvline(rotation,color='gray',alpha=.5);ax.grid(alpha=.2)
axes[0].legend(fontsize=8);axes[0].set_title('Real RGB tracking and gated simulated fire; flat floor, slow target rotation')
s=[d for d in scene if int(d['timestamp_ns'])>=int(events['fire_start_ns'])]
axes[2].step([(int(d['timestamp_ns'])-int(events['fire_start_ns']))*1e-9 for d in s],[d['actuator']['shots'] for d in s],label='Actual launches')
axes[2].step([(int(d['timestamp_ns'])-int(events['fire_start_ns']))*1e-9 for d in s],[d['actuator']['hits'] for d in s],'--',label='Armor collisions')
axes[2].axvline(rotation,color='gray',alpha=.5);axes[2].set_ylabel('Count');axes[2].set_xlabel('Time from fire-process start (s)');axes[2].legend(fontsize=8);axes[2].grid(alpha=.2)
fig.savefig(out/'p3-visual-fire.png',dpi=160)
