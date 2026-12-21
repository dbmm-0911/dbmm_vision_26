import ctypes as C
import sys
import time
x=C.CDLL('libX11.so.6');xt=C.CDLL('libXtst.so.6')
x.XOpenDisplay.argtypes=[C.c_char_p];x.XOpenDisplay.restype=C.c_void_p
x.XStringToKeysym.argtypes=[C.c_char_p];x.XStringToKeysym.restype=C.c_ulong
x.XKeysymToKeycode.argtypes=[C.c_void_p,C.c_ulong];x.XKeysymToKeycode.restype=C.c_uint
x.XSetInputFocus.argtypes=[C.c_void_p,C.c_ulong,C.c_int,C.c_ulong]
x.XRaiseWindow.argtypes=[C.c_void_p,C.c_ulong];x.XFlush.argtypes=[C.c_void_p]
xt.XTestFakeKeyEvent.argtypes=[C.c_void_p,C.c_uint,C.c_int,C.c_ulong]
d=x.XOpenDisplay(None);assert d
class EventData(C.Union):
 _fields_=[('b',C.c_char*20),('s',C.c_short*10),('l',C.c_long*5)]
class ClientMessage(C.Structure):
 _fields_=[('type',C.c_int),('serial',C.c_ulong),('send_event',C.c_int),('display',C.c_void_p),('window',C.c_ulong),('message_type',C.c_ulong),('format',C.c_int),('data',EventData)]
x.XDefaultRootWindow.argtypes=[C.c_void_p];x.XDefaultRootWindow.restype=C.c_ulong
x.XInternAtom.argtypes=[C.c_void_p,C.c_char_p,C.c_int];x.XInternAtom.restype=C.c_ulong
x.XSendEvent.argtypes=[C.c_void_p,C.c_ulong,C.c_int,C.c_long,C.c_void_p]
window=int(sys.argv[1],0)
event=ClientMessage();event.type=33;event.send_event=1;event.display=d;event.window=window;event.message_type=x.XInternAtom(d,b'_NET_ACTIVE_WINDOW',0);event.format=32;event.data.l[0]=2
x.XSendEvent(d,x.XDefaultRootWindow(d),0,(1<<19)|(1<<20),C.byref(event));x.XFlush(d);time.sleep(.2)
x.XRaiseWindow(d,window);x.XSetInputFocus(d,window,2,0);x.XFlush(d)
if len(sys.argv)>2:
 key=x.XKeysymToKeycode(d,x.XStringToKeysym(sys.argv[2].encode()));assert key
 xt.XTestFakeKeyEvent(d,key,1,0);x.XFlush(d);time.sleep(float(sys.argv[3]) if len(sys.argv)>3 else .2)
 xt.XTestFakeKeyEvent(d,key,0,0);x.XFlush(d)
