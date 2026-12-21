#!/usr/bin/env python3
"""Linux/X11 real-RGB tracking validation; firing disabled on both sides.

Initial framing is the only one-shot truth-based command, sent BEFORE EKF starts.
Enemy truth is otherwise recorded solely for offline evaluation. The helper scripts provide X11 input and one-shot initial framing.
"""
import argparse,json,os,re,signal,subprocess,time
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('scenario',choices=['static','slow','fast','translation','combined']);p.add_argument('--output',type=Path,required=True);p.add_argument('--key-helper',type=Path,default=Path(__file__).with_name('validation_x11_key.py'));p.add_argument('--framing-helper',type=Path,default=Path(__file__).with_name('validation_initial_framing.py'));p.add_argument('--speed',type=float);p.add_argument('--duration',type=float,default=18);p.add_argument('--hold-seconds',type=float,default=2);p.add_argument('--ekf-only',action='store_true');p.add_argument('--ekf-config',type=Path);p.add_argument('--distance',type=float,default=3);args=p.parse_args()
if not 1 <= args.distance <= 8:raise SystemExit('Distance must be between 1 and 8 metres')
if not 0 < args.duration <= 120 or not 0 < args.hold_seconds <= 10:raise SystemExit('Duration or hold interval out of range')
for process_name in ['daedalus','EKF']:
 if subprocess.run(['pgrep','-x',process_name],stdout=subprocess.DEVNULL).returncode==0:raise SystemExit(f'{process_name} already running; validation requires exclusive IPC')
root=Path(__file__).resolve().parents[1];sim=root.parent/'bevy_robomaster_simulator';out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
for arg in ['key_helper','framing_helper']:setattr(args,arg,getattr(args,arg).resolve())
rate=args.speed if args.speed is not None else (.4 if args.scenario=='slow' else 3.)
config=(root/'yaml/simulator_validation.toml').read_text();config=re.sub(r'rotation_speed = 0\.4\b',f'rotation_speed = {rate}',config,count=1);config=re.sub(r'max_speed = 6\.0\b','max_speed = 1.5',config,count=1)
(out/'config.toml').write_text(config)
c=(args.ekf_config.resolve() if args.ekf_config else root/('yaml/ekf_only.yaml' if args.ekf_only else 'yaml/ekf_sim_tracking.yaml')).read_text().replace('"../models/','"'+str(root/'models')+'/');c=c.replace('enabled: 1  # 仅 TALOS_ALLOW_FIRE','enabled: 0  # 仅 TALOS_ALLOW_FIRE');(out/'ekf.yaml').write_text(c)
env=os.environ.copy();env.update(BEVY_ASSET_ROOT=str(sim),TALOS_VALIDATION_SCENE='1',TALOS_VALIDATION_DISTANCE_M=str(args.distance),TALOS_ALLOW_FIRE='0',TALOS_RECORD_DIR=str(out/'simulator'),TALOS_RECORD_EVERY='1',TALOS_RECORD_MAX_FRAMES='0',TALOS_RECORD_METADATA_ONLY='1',LD_LIBRARY_PATH=str(sim/'target/debug')+':'+subprocess.check_output(['rustc','--print','target-libdir'],text=True).strip())
engine=None;ekf=None;events={'scenario':args.scenario,'configured_distance_m':args.distance,'configured_spin_radps':rate,'firing_enabled':False,'ekf_only':args.ekf_only,'events':[]};keys=[]
def event(name):events['events'].append({'name':name,'timestamp_ns':str(time.time_ns())})
def wait_seconds(seconds):
 end=time.monotonic()+seconds
 while time.monotonic()<end:
  if engine.poll() is not None:raise RuntimeError('Simulator exited')
  if ekf and ekf.poll() is not None:raise RuntimeError('EKF exited')
  time.sleep(min(.1,max(0,end-time.monotonic())))
def key(name,duration=.12,background=False):
 cmd=['python',str(args.key_helper),window,name,str(duration)]
 if background:
  proc=subprocess.Popen(cmd);keys.append(proc);return proc
 subprocess.run(cmd,check=True)
try:
 engine=subprocess.Popen([str(sim/'target/debug/daedalus')],cwd=out,env=env,stdout=open(out/'simulator.log','w'),stderr=subprocess.STDOUT);event('simulator_start')
 deadline=time.monotonic()+30
 while time.monotonic()<deadline:
  paths=sorted((out/'simulator').glob('session-*/frames/*.json'))
  if paths:
   d=json.loads(paths[-1].read_text())
   if len(d['targets'])==2 and time.time_ns()-int(d['timestamp_ns'])<200_000_000:break
  time.sleep(.1)
 else:raise RuntimeError('Validation scene not ready')
 session=paths[-1].parent.parent;events['simulator_session']=str(session)
 windows=subprocess.check_output(['xwininfo','-root','-tree'],text=True);matches=re.findall(r'(0x[0-9a-f]+) "daedalus": \("daedalus" "daedalus"\)',windows)
 if len(matches)!=1:raise RuntimeError('Expected exactly one simulator window')
 window=matches[0];key('F5');wait_seconds(.2)
 events['initial_framing']=json.loads(subprocess.check_output(['python',str(args.framing_helper),str(session)],text=True));wait_seconds(.8)
 e=os.environ.copy();e.update(EKF_CONTROL_CSV=str(out/'control.csv'),EKF_RECORD_DIR=str(out/'ekf'),EKF_RECORD_IMAGE_EVERY='200')
 ekf=subprocess.Popen([str(root/'build/EKF'),str(out/'ekf.yaml')],cwd=root,env=e,stdout=open(out/'ekf.log','w'),stderr=subprocess.STDOUT);event('ekf_start');wait_seconds(7);event('warmup_end')
 if args.scenario in ['slow','fast','combined']:key('u');event('spin_start')
 if args.scenario in ['translation','combined']:
  # Honor the requested motion duration for translation too; always release
  # the key before completing the episode, including a truncated last cycle.
  motion_deadline=time.monotonic()+args.duration
  while time.monotonic()<motion_deadline:
   for direction,button in [('left','j'),('right','l')]:
    remaining=motion_deadline-time.monotonic()
    if remaining<=.1:break
    hold=min(args.hold_seconds,max(.01,remaining-.05))
    event('translate_'+direction+'_start');proc=key(button,hold,True)
    wait_seconds(min(hold+.4,max(.01,motion_deadline-time.monotonic())))
    proc.wait(timeout=hold+2);event('translate_'+direction+'_end')
    remaining=motion_deadline-time.monotonic()
    if remaining>0:wait_seconds(min(1,remaining))
 else:wait_seconds(args.duration)
 event('motion_end')
 if args.scenario in ['slow','fast','combined']:key('u')
 wait_seconds(2);event('run_end');events['completed']=True
except BaseException as error:
 events['error']=str(error);print('ERROR',error,flush=True)
finally:
 for proc in keys:
  if proc.poll() is None:proc.wait(timeout=4)
 for proc in [ekf,engine]:
  if proc and proc.poll() is None:
   proc.terminate()
   try:proc.wait(timeout=8)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
 (out/'events.json').write_text(json.dumps(events,indent=2));print(json.dumps(events),flush=True)
if not events.get('completed'):raise SystemExit(1)
