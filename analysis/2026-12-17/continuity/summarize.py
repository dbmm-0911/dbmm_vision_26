"""Summarize the single trial from the EKF project root, excluding warmup."""
import csv,json,collections
from pathlib import Path
import numpy as np
out=Path(__file__).parent
ipc=json.loads((out/'ipc.json').read_text())
cmd=json.loads((out/'commands.json').read_text())
cycles=list(csv.DictReader((out/'control.csv').open()))
start=next(i for i,r in enumerate(cycles) if int(r['command_ns'])==ipc['first_ns'])
active=cycles[start:]
sent=[r for r in active if int(r['command_ns'])]
acks={r['cmd'][0] for r in cmd if not r['pending'] and r['cmd'][3]>0}
frames=[json.loads(f.read_text()) for f in sorted(Path('build/continuity/live15').glob('ekf-*/frames/*.json'))]
ts=[int(r['timestamp_ns']) for r in frames if r['matches']]
report=dict(simulator_pid=ipc['pid'],elapsed_s=(ipc['end_request_ns']-ipc['first_ns'])*1e-9,
 warmup_cycles=start,frames=len(frames),matched=len(ts),tracker_status=collections.Counter(d['tracking_status'] for d in frames),
 max_observation_interval_ms=float(np.diff(ts).max()/1e6),median_yaw_rate_radps=float(np.median([r['tracker']['state'][10] for r in frames if r.get('tracker')])),
 commands=len(sent),read_confirmations=sum(int(r['command_ns']) in acks for r in sent),control_status=collections.Counter(r['status'] for r in active),
 stopped_cycles=len(active)-len(sent),skipped_ticks=int(sent[-1]['skipped_ticks'])-int(sent[0]['skipped_ticks']),
 max_control_tick_gap_ms=float(np.diff([int(r['tick_ns']) for r in sent]).max()/1e6),
 max_send_gap_ms=float(np.diff([int(r['command_ns']) for r in sent]).max()/1e6),
 max_abs_clock_step_ms=float(np.abs(np.diff([int(r['control_unix_ns'])-int(r['tick_ns']) for r in active])).max()/1e6),
 converged=sum(int(r['converged']) for r in sent),solve_ms_mean=float(np.mean([float(r['solve_ms']) for r in sent])),
 fire_requests=sum(int(r['fire']) for r in active),stop_consumed=ipc['stop']['cmd'][3]==-1 and not ipc['stop']['pending'],
 subscription_restored=ipc['after']['following']==ipc['before']['following'])
(out/'summary.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
