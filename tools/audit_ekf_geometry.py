#!/usr/bin/env python3
"""Fit the four-slot EKF geometry to a fixture independently exported from the GLB."""
import argparse,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('fixture',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
manifest=json.loads((a.fixture/'manifest.json').read_text());assert manifest['source']=='asset-projection'
frames=[json.loads(p.read_text()) for p in sorted((a.fixture/'frames').glob('*.json'))]
def slot(name):
 return {'1_ARMOR_MARKER':0,'_ARMOR_MARKER':1,'2_ARMOR_MARKER':2,'3_ARMOR_MARKER':3}[name]
first=frames[0];plates=sorted(first['plates'],key=lambda p:slot(p['name']));root=np.array(first['targets'][0]['origin_world']);points=np.array([p['center_world'] for p in plates])-root
center=points.mean(axis=0);center[2]=(points[0,2]+points[2,2])/2
r0=(points[0,0]-points[2,0])/2;r1=(points[1,1]-points[3,1])/2;dz=(points[1,2]+points[3,2]-points[0,2]-points[2,2])/2
model=np.array([[r0,0,0],[0,r1,dz],[-r0,0,0],[0,-r1,dz]])
center_errors=[];normal_errors=[]
for frame in frames:
 actual=np.array([p['center_world'] for p in sorted(frame['plates'],key=lambda p:slot(p['name']))]);x=model-model.mean(axis=0);y=actual-actual.mean(axis=0);u,_,vt=np.linalg.svd(x.T@y);rotation=vt.T@u.T
 if np.linalg.det(rotation)<0:vt[-1]*=-1;rotation=vt.T@u.T
 predicted=x@rotation.T+actual.mean(axis=0);center_errors.extend(np.linalg.norm(predicted-actual,axis=1))
 for i,plate in enumerate(sorted(frame['plates'],key=lambda p:slot(p['name']))):
  azimuth=[0,math.pi/2,math.pi,-math.pi/2][i];mount=math.radians(15);normal=rotation@np.array([math.cos(mount)*math.cos(azimuth),math.cos(mount)*math.sin(azimuth),math.sin(mount)])
  normal_errors.append(math.degrees(math.acos(np.clip(normal@np.array(plate['normal_world']),-1,1))))
result={'source':'independent_GLB_mesh_fit','asset_sha256':manifest['asset_sha256'],'frames':len(frames),'geometry_mean':[r0,r1-r0,dz],'body_center_offset_group0':center.tolist(),'max_center_residual_m':float(max(center_errors)),'max_normal_residual_deg':float(max(normal_errors)),'scope':'rigid four-slot geometry only; no PnP endpoint or stochastic-filter validation'}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
assert result['max_center_residual_m']<1e-4 and result['max_normal_residual_deg']<.02
