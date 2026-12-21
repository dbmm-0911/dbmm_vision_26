#!/usr/bin/env python3
"""Offline endpoint audit: intersect detected pixel rays with the LED plane.

Truth is used only here, never by the online tracker. This estimates the effective
HSV endpoint model; mesh vertices alone are not the detector's endpoint truth.
"""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args()
e=json.loads((a.run/'events.json').read_text());truth={}
for path in (Path(e['simulator_session'])/'frames').glob('*.json'):
 d=json.loads(path.read_text());truth[(d['sequence'],d['timestamp_ns'])]=path
samples=[];errors=[]
for path in sorted(a.run.glob('ekf/ekf-*/frames/*.json')):
 d=json.loads(path.read_text());file=truth.get((d['sequence'],d['timestamp_ns']))
 if not file:continue
 g=json.loads(file.read_text());cam=g['camera'];R=np.array(cam['optical_to_world']).reshape(3,3);K=np.array(cam['intrinsics']).reshape(3,3);origin=np.array(cam['origin_world']);enemy={t['robot_id'] for t in g['targets'] if not t['controlled']}
 plates=[]
 for plate in g['plates']:
  if plate['robot_id'] not in enemy:continue
  c=np.array(plate['center_world']);n=np.array(plate['normal_world']);view=origin-c
  if n@view<.3*np.linalg.norm(view):continue
  corners=np.array(plate['corners_world']);right=corners[3]-corners[0];right/=np.linalg.norm(right);down=np.cross(-n,right);down/=np.linalg.norm(down)
  optical=(c-origin)@R
  if optical[2]<=.1:continue
  projected=K@optical;pixel=projected[:2]/projected[2]
  # LED plane offset is known from the asset, but endpoint extents are fitted
  # from the detector. Do not substitute LED mesh extents for observed endpoints.
  plane=np.array(plate['light_corners_world']).mean(0);plates.append((c,n,right,down,plane,pixel))
 for obs in d['refined_detections']:
  pixels=np.array(obs['keypoints'])
  if not plates:continue
  c,n,right,down,plane,pixel=min(plates,key=lambda x:np.linalg.norm(x[5]-pixels.mean(0)))
  if np.linalg.norm(pixel-pixels.mean(0))>12:continue
  rays=np.c_[pixels,np.ones(4)]@np.linalg.inv(K).T@R.T
  points=origin+rays*((plane-origin)@n/(rays@n))[:,None]
  local=(points-c)@np.array([right,down,-n]).T
  if not np.isfinite(local).all():continue
  samples.append(local)
if not samples:raise SystemExit('No usable exact-frame calibration samples')
s=np.array(samples);med=np.median(s,axis=0);width=np.mean(med[2:,0])-np.mean(med[:2,0]);height=np.mean(med[[1,2],1])-np.mean(med[[0,3],1])
print(json.dumps({'run':str(a.run),'observations':len(s),'endpoint_median_in_plate_m':med.tolist(),'endpoint_p10_m':np.quantile(s,.1,axis=0).tolist(),'endpoint_p90_m':np.quantile(s,.9,axis=0).tolist(),'effective_width_m':width,'effective_height_m':height,'effective_center_m':med.mean(0).tolist(),'scope':'offline only; configuration must be frozen before fresh validation'},indent=2))
