#!/usr/bin/env python3
"""Summarize independent model tests and simulator oracle replay, scoped by motion events."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('audit',type=Path);p.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[1]);a=p.parse_args();out=a.audit
cases={'rotation':a.workspace/'build/p4-live/fast-v2','translation':a.workspace/'build/p4-live/translation-v5','fixed-camera':a.workspace/'build/ekf-only-fast-v2','fixed-camera-visible':a.workspace/'build/ekf-only-fast-v2'}
def stat(v):
 v=np.array(v);return {'count':len(v),'median':float(np.median(v)),'p95':float(np.quantile(v,.95)),'max':float(v.max()),'rmse':float(np.sqrt(np.mean(v*v)))}
summary={}
for name,run in cases.items():
 events=json.loads((run/'events.json').read_text());times={d['name']:int(d['timestamp_ns']) for d in events['events']};rows=[r for r in csv.DictReader((out/f'{name}-oracle.csv').open()) if times['warmup_end']<=int(r['timestamp_ns'])<=times['motion_end']]
 summary[name]={'mode':'known_identity_visible_precise_markers' if name.endswith('visible') else 'known_identity_all_four_precise_marker_poses_oracle_only','motion_frames':len(rows),'events':events,'center_error_m':stat([float(r['center_error_m']) for r in rows]),'plate_rms_m':stat([float(r['plate_rms_m']) for r in rows]),'yaw_rate_error_radps':stat([abs(float(r['yaw_rate_radps'])-float(r['truth_yaw_rate_radps'])) for r in rows]),'yaw_parameter_error_rad':stat([abs(float(r['yaw_error_rad'])) for r in rows])}
(out/'oracle-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
visual=list(csv.DictReader((out/'visual-ekf-only.csv').open()));e=summary['fixed-camera']['events'];times={d['name']:int(d['timestamp_ns']) for d in e['events']};start=times['warmup_end'];end=times['motion_end'];oracle=[r for r in csv.DictReader((out/'fixed-camera-oracle.csv').open()) if start<=int(r['timestamp_ns'])<=end]
visible=[r for r in csv.DictReader((out/'fixed-camera-visible-oracle.csv').open()) if start<=int(r['timestamp_ns'])<=end]
fig,axes=plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
axes[0].plot([(int(r['timestamp_ns'])-start)*1e-9 for r in oracle],[1000*float(r['center_error_m']) for r in oracle],label='Precise marker oracle: 3D center error')
axes[0].plot([float(r['time_s']) for r in visual],[1000*float(r['center_xy_error_m']) for r in visual],label='Real RGB/PnP/association: XY center error',alpha=.8);axes[0].plot([(int(r['timestamp_ns'])-start)*1e-9 for r in visible],[1000*float(r['center_error_m']) for r in visible],label='Visible precise marker oracle: 3D center error',alpha=.7);axes[0].set_ylabel('mm');axes[0].set_yscale('symlog',linthresh=.1)
axes[1].plot([(int(r['timestamp_ns'])-start)*1e-9 for r in oracle],[float(r['yaw_rate_radps']) for r in oracle],label='Precise marker oracle EKF')
axes[1].plot([float(r['time_s']) for r in visual],[float(r['estimated_yaw_rate_radps']) for r in visual],label='Real RGB EKF',alpha=.8);axes[1].plot([(int(r['timestamp_ns'])-start)*1e-9 for r in oracle],[float(r['truth_yaw_rate_radps']) for r in oracle],ls='--',label='Simulator truth');axes[1].plot([(int(r['timestamp_ns'])-start)*1e-9 for r in visible],[float(r['yaw_rate_radps']) for r in visible],label='Visible marker oracle',alpha=.7);axes[1].set_ylabel('rad/s');axes[1].set_xlabel('Seconds after warmup')
for ax in axes:ax.grid(alpha=.3);ax.legend()
fig.suptitle('Same simulator frames, isolated EKF: oracle vs real visual observations');fig.savefig(out/'oracle-vs-visual.png',dpi=150)
