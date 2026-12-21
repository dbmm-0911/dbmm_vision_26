#!/usr/bin/env python3
"""Regression from real RGB corners, including the first failed spin handovers.

No target truth is supplied to tracking_replay. An independent fresh simulator
campaign is still required; this fixture is a regression/training record.
"""
import csv,json,math,subprocess,sys,tempfile
from pathlib import Path
binary,config,fixture=map(Path,sys.argv[1:])
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);frames=root/'frames';frames.mkdir()
 for i,line in enumerate(fixture.read_text().splitlines()):
  (frames/f'{i:06d}.json').write_text(line)
 result=subprocess.run([str(binary),str(config),str(frames),str(root/'result.csv')],capture_output=True,text=True,check=True)
 rows=list(csv.DictReader((root/'result.csv').open()));last=None;max_gap=0;inits=0
 for r in rows:
  ns=int(r['timestamp_ns']);inits+=int(r['initialized'])
  if last is not None:max_gap=max(max_gap,(ns-last)*1e-9)
  if int(r['matches']):last=ns
  state=[float(r[k]) for k in ['x','y','z','yaw','yaw_rate','pitch','roll']]
  assert all(map(math.isfinite,state)),r
  assert abs(float(r['yaw_rate']))<6.5,r
 assert inits==1,(inits,result.stdout)
 assert max_gap<=.2,(max_gap,result.stdout)
 print(result.stdout.strip(),f'full_inter_update_gap_s={max_gap:.6f}')
