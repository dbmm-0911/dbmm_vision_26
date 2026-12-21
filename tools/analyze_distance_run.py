#!/usr/bin/env python3
"""Compare frontend/pose/tracking availability by distance; no truth enters EKF."""
import argparse,collections,csv,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('output',type=Path);a=p.parse_args();e=json.loads((a.run/'events.json').read_text());assert e['completed'];t={x['name']:int(x['timestamp_ns']) for x in e['events']};start,end=t['warmup_end'],t['motion_end']
status=collections.Counter();stages=collections.Counter();sources=collections.Counter();bars=[];spacing=[];neural=[];geometric=[];reproj=[];last=None;gap=0;ages=[];example=None;measured_by_frame={};position_errors=[]
for path in sorted(a.run.glob('ekf/ekf-*/frames/*.json')):
 d=json.loads(path.read_text());n=int(d['timestamp_ns']);prior=last
 if d['matches']:last=n
 if not start<=n<=end:continue
 status[d['tracking_status']]+=1
 if prior is not None:gap=max(gap,(n-prior)*1e-9)
 raw=d['raw_detections'];refined=d['refined_detections'];accepted=[x for x in d['pnp'] if x['accepted']]
 stages['no_candidate_frames']+=not bool(raw);stages['raw_candidate_frames']+=bool(raw);stages['refined_candidate_frames']+=bool(refined);stages['PnP_success_frames']+=bool(accepted);stages['candidate_but_no_PnP_frames']+=bool(refined) and not bool(accepted);stages['associated_frames']+=bool(d['matches']);stages['PnP_but_no_update_frames']+=bool(accepted) and not bool(d['matches'])
 if d.get('image') and example is None:example=str(path.parent.parent/d['image'])
 for x in raw:
  is_geo=bool(x.get('geometric_candidate'));sources['geometric' if is_geo else 'neural']+=1
  (geometric if is_geo else neural).append(x['confidence'])
 for x in refined:
  pts=np.array(x['keypoints']);bars.append((np.linalg.norm(pts[1]-pts[0])+np.linalg.norm(pts[2]-pts[3]))/2);spacing.append(np.linalg.norm((pts[2]+pts[3]-pts[0]-pts[1])/2))
 reproj.extend(x['reprojection_error_px'] for x in accepted)
 if d.get('camera',{}).get('reference_origin_world'):
  offset=np.array(d['camera']['reference_origin_world']);measured_by_frame[(d['sequence'],d['timestamp_ns'])]=[np.array(d['measurements'][m['observation']]['center'])+offset for m in d['matches']]
distances=[];new_commands=set();shots=0
for path in sorted((Path(e['simulator_session'])/'frames').glob('*.json')):
 d=json.loads(path.read_text());n=int(d['timestamp_ns'])
 if not start<=n<=end:continue
 target=next((x for x in d['targets'] if not x['controlled']),None)
 if target:
  centers=np.array([p['center_world'] for p in d['plates'] if p['robot_id']==target['robot_id']])
  for measured in measured_by_frame.get((d['sequence'],d['timestamp_ns']),[]):
   if len(centers):position_errors.append(float(np.min(np.linalg.norm(centers-measured,axis=1))))
 if target:distances.append(np.linalg.norm(np.array(target['origin_world'])-np.array(d['camera']['origin_world'])))
 shots=max(shots,d.get('actuator',{}).get('shots',0))
 if d.get('command') and int(d['command']['sender_timestamp_ns'])>=t['ekf_start']:new_commands.add(d['command']['sender_timestamp_ns'])
assert shots==0 and not new_commands
count=sum(status.values())
def stat(v):return {'count':len(v),'median':float(np.median(v)),'p95':float(np.quantile(v,.95)),'min':float(min(v)),'max':float(max(v))} if v else {'count':0}
result={'run':str(a.run.resolve()),'requested_chassis_distance_m':e.get('configured_distance_m'),'actual_camera_to_target_root_distance_m':stat(distances),'duration_s':(end-start)*1e-9,'frames':count,'status':dict(status),'stages':dict(stages),'candidate_sources':dict(sources),'light_bar_length_px':stat(bars),'light_pair_spacing_px':stat(spacing),'neural_confidence':stat(neural),'geometric_quality_not_probability':stat(geometric),'accepted_reprojection_px':stat(reproj),'max_update_gap_s':gap,'post_start_gimbal_commands':len(new_commands),'shots':shots,'example_image':example,'matched_PnP_nearest_marker_error_m':stat(position_errors)}
for key in ['raw_candidate_frames','PnP_success_frames','associated_frames']:result[key+'_fraction']=stages[key]/count if count else 0
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
