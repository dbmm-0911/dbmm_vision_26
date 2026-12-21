# Diagnostic initial alignment only; run before the EKF writer starts. No fire advice.
import ctypes as C
import json
import math
import mmap
from pathlib import Path
import struct
import sys
import time
paths=sorted((Path(sys.argv[1])/'frames').glob('*.json'));assert paths
scene=json.loads(paths[-1].read_text());origin=scene['camera']['origin_world']
target=min((t for t in scene['targets'] if not t['controlled']),key=lambda t:math.dist(origin,t['origin_world']))
p=target['origin_world'];v=[p[i]-origin[i] for i in range(3)]
yaw=math.atan2(v[1],v[0]);pitch=math.atan2(v[2],math.hypot(*v[:2]))
lib=C.CDLL('libatomic.so.1');exchange=lib.__atomic_exchange_1
exchange.argtypes=[C.c_void_p,C.c_ubyte,C.c_int];exchange.restype=C.c_ubyte
with open('/tmp/talos_ipc_meta','r+b') as file:
 mem=mmap.mmap(file.fileno(),0);index=mem[1537];assert index<3
 sent_ns=time.time_ns()
 mem[1600+index*32:1632+index*32]=struct.pack('<QfffB11x',sent_ns,math.degrees(yaw),-math.degrees(pitch),math.sqrt(sum(x*x for x in v)),0)
 state=C.c_ubyte.from_buffer(mem,1536);old=exchange(C.addressof(state),index|128,4);mem[1537]=old&3
 del state;mem.close()
print(json.dumps({'sent_ns':str(sent_ns),'mode':'initial_alignment_only','scene_sequence':scene['sequence'],'target_id':target['robot_id'],'yaw_rad':yaw,'pitch_rad':pitch}))
