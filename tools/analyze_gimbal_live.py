import bisect,csv,json,math,statistics,shutil
from pathlib import Path
import numpy as np
import argparse
parser=argparse.ArgumentParser(description="Audit real Talos command application and virtual-reference tracking; no visual/hit-truth claim")
parser.add_argument('control_csv',type=Path)
parser.add_argument('feedback_csv',type=Path)
parser.add_argument('simulator_session',type=Path)
parser.add_argument('output_dir',type=Path)
parser.add_argument('--events',type=Path)
args=parser.parse_args()
out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
events=json.loads(args.events.read_text()) if args.events else {}
if events:
 assert events.get('exit_code')==0,events
 assert events.get('subscription_off_samples',0)==0, 'Subscription was disabled during validation'
rows=[r for r in csv.DictReader(args.control_csv.open()) if r.get('status')]
active=[r for r in rows if int(r['command_ns'])>0]
feedback=list(csv.DictReader(args.feedback_csv.open()))
ns=[int(r['timestamp_ns']) for r in feedback];yaw=np.unwrap([float(r['yaw_rad']) for r in feedback]);pitch=[float(r['pitch_rad']) for r in feedback]
origin=ns[0];time=[(n-origin)*1e-9 for n in ns]
def stats(v):
 a=np.asarray(v);return {'count':len(v),'median':float(np.median(a)),'p95':float(np.quantile(a,.95)),'max':float(np.max(a))} if len(v) else {'count':0}
errors={'static':[],'moving':[]};series=[]
for row in active:
 n=int(row['reference_start_ns']);i=bisect.bisect_left(ns,n)
 if not 0<i<len(ns) or ns[i]-ns[i-1]>100_000_000:continue
 t=(n-origin)*1e-9;actual_yaw=float(np.interp(t,time,yaw));actual_pitch=float(np.interp(t,time,pitch))
 ey=math.remainder(actual_yaw-float(row['reference_yaw_rad']),2*math.pi);ep=actual_pitch-float(row['reference_pitch_rad']);e=math.hypot(ey,ep)
 stage='static' if t<10 else 'moving'
 if 2<=t<9.5 or t>=12:errors[stage].append(e)
 series.append({'time_s':t,'stage':stage,'reference_yaw_rad':row['reference_yaw_rad'],'reference_pitch_rad':row['reference_pitch_rad'],'actual_yaw_rad':actual_yaw,'actual_pitch_rad':actual_pitch,'error_rad':e})
assert active, 'No sent commands: this is not an actuator validation'
commands={int(r['command_ns']):r for r in active};acks={};records=args.simulator_session/'frames'
for path in sorted(records.glob('*.json')):
 d=json.loads(path.read_text());assert d.get('source')=='talos-render', 'Requires actual renderer records'
 c=d.get('command')
 if not c:continue
 sender=int(c['sender_timestamp_ns']);applied=int(c['first_applied_timestamp_ns'])
 if sender in commands and applied:
  assert int(c['received_timestamp_ns'])>=sender and applied>=int(c['received_timestamp_ns']), 'Command clock ordering invalid'
  acks.setdefault(sender,{'command_ns':sender,'received_ns':int(c['received_timestamp_ns']),'applied_ns':applied,'scene_sequence':d['sequence'],'scene_timestamp_ns':int(d['timestamp_ns'])})
summary={'source':'virtual_target_real_Talos_actuator','visual_pipeline_validated':False,'events':events,
         'feedback_frames':len(feedback),'control_ticks':len(rows),'commands_sent':len(active),'commands_acknowledged_and_applied':len(acks),
         'status_counts':{s:sum(r['status']==s for r in rows) for s in sorted(set(r['status'] for r in rows))},
         'feedback_angle_range_deg':{'yaw':[math.degrees(min(yaw)),math.degrees(max(yaw))],'pitch':[math.degrees(min(pitch)),math.degrees(max(pitch))]},
         'phase_error':{stage:{'samples':len(v),'rmse_rad':float(np.sqrt(np.mean(np.square(v)))),'rmse_deg':math.degrees(float(np.sqrt(np.mean(np.square(v))))),'p95_deg':math.degrees(float(np.quantile(v,.95))),'max_deg':math.degrees(max(v))} for stage,v in errors.items() if v}}
for key in ['frame_age_s','solve_ms','reference_ms']:
 summary[key]=stats([float(r[key]) for r in active])
summary['send_to_receive_ms']=stats([(v['received_ns']-v['command_ns'])*1e-6 for v in acks.values()])
summary['send_to_first_apply_ms']=stats([(v['applied_ns']-v['command_ns'])*1e-6 for v in acks.values()])
summary['control_to_first_apply_ms']=stats([(v['applied_ns']-int(commands[k]['control_unix_ns']))*1e-6 for k,v in acks.items()])
assert acks, 'No received/applied commands matched: actuator chain unverified'
summary['all_sent_plans_converged']=all(r['converged']=='1' for r in active)
(out/'p2-live-summary.json').write_text(json.dumps(summary,indent=2))
for filename,data in [('p2-live-reference-tracking.csv',series),('p2-live-command-ack.csv',list(acks.values()))]:
 with (out/filename).open('w') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
if args.control_csv.resolve()!=(out/'p2-live-control.csv').resolve():shutil.copyfile(args.control_csv,out/'p2-live-control.csv')
if args.feedback_csv.resolve()!=(out/'p2-live-feedback.csv').resolve():shutil.copyfile(args.feedback_csv,out/'p2-live-feedback.csv')
print(json.dumps(summary,indent=2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(3,1,figsize=(10,8),constrained_layout=True)
for axis,name in zip(axes[:2],['yaw','pitch']):
 axis.plot([v['time_s'] for v in series],[math.degrees(float(v[f'reference_{name}_rad'])) for v in series],'--',label='Ballistic plate reference')
 axis.plot([v['time_s'] for v in series],[math.degrees(v[f'actual_{name}_rad']) for v in series],label='Actual Talos camera/muzzle pose')
 axis.set_ylabel(f'{name.capitalize()} (deg)');axis.axvline(10,color='gray',alpha=.5);axis.grid(alpha=.2)
axes[0].legend(fontsize=8);axes[0].set_title('Real Bevy/Talos actuator, explicit virtual target (no visual detector)')
axes[2].plot([v['time_s'] for v in series],[math.degrees(v['error_rad']) for v in series],label='2D angular error');axes[2].set_ylabel('Error (deg)');axes[2].set_xlabel('Time from fresh initial frame (s)');axes[2].axvline(10,color='gray',alpha=.5);axes[2].grid(alpha=.2)
fig.savefig(out/'p2-live-following.png',dpi=160)
