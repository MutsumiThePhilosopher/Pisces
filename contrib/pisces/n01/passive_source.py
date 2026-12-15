"""One bounded, read-only watch of a dedicated X display and optional sink monitor.

No event injection, window inspection, microphone, raw audio return, local files,
network client or background service. The owner transports stdout. Frames are
private. Send a reduced field and a bounded number of native change crops.
"""
import argparse
from array import array
import base64
import ctypes as c
from hashlib import sha256
import json
import math
import os
import re
import resource
import select
import struct
import subprocess
import sys
import time
import zlib


class XImage(c.Structure):
    # Public prefix of XImage, Xlib.h. The allocation remains owned by Xlib.
    _fields_ = [(k,c.c_int) for k in ("width","height","offset","format")]+[
        ("data",c.c_void_p)]+[(k,c.c_int) for k in ("order","unit","bit_order","pad","depth",
        "stride","bits")]+[(k,c.c_ulong) for k in ("red","green","blue")]


def bind(lib,key,result,*args):
    method = getattr(lib,key)
    method.restype = result
    method.argtypes = args
    return method


class Refresh:
    """XDamage wakes a read of actual pixels. It is never itself visual evidence.

    Subscribe only to drawing invalidation on this display root. No input
    masks, application state, accessible text or cursor information.
    """
    def __init__(self):
        self.x = x = c.CDLL("libX11.so.6")
        self.d = d = c.CDLL("libXdamage.so.1")
        display,xid,integer = c.c_void_p,c.c_ulong,c.c_int
        number = c.POINTER(integer)
        bind(x,"XCloseDisplay",integer,display)
        self.display = conn = bind(x,"XOpenDisplay",display,c.c_char_p)(None)
        if not conn:
            raise OSError("display unavailable")
        try:
            self.fd = bind(x,"XConnectionNumber",integer,display)(conn)
            self.root = bind(x,"XDefaultRootWindow",xid,display)(conn)
            screen = bind(x,"XDefaultScreen",integer,display)(conn)
            self.w = bind(x,"XDisplayWidth",integer,display,integer)(conn,screen)
            self.h = bind(x,"XDisplayHeight",integer,display,integer)(conn,screen)
            if not 160<=self.w<=4096 or not 100<=self.h<=2400:
                raise ValueError("unsupported display")
            event,error,major,minor = (integer() for _ in range(4))
            if not (bind(d,"XDamageQueryExtension",integer,display,number,number)(conn,event,error)
                    and bind(d,"XDamageQueryVersion",integer,display,number,number)(conn,major,minor)):
                raise OSError("display notifications unavailable")
            self.code = event.value
            self.buffer = (c.c_long*24)()
            bind(x,"XPending",integer,display)
            bind(x,"XNextEvent",integer,display,c.c_void_p)
            bind(x,"XGetImage",c.POINTER(XImage),display,xid,integer,integer,c.c_uint,c.c_uint,
                 c.c_ulong,integer)
            bind(x,"XDestroyImage",integer,c.POINTER(XImage))
            bind(d,"XDamageSubtract",None,display,xid,xid,xid)
            self.handle = bind(d,"XDamageCreate",xid,display,xid,integer)(conn,self.root,3)
            self.signals = 0
            self.pending = True
        except Exception:
            self.close()
            raise

    def close(self):
        if self.display:
            self.x.XCloseDisplay(self.display)
            self.display = None

    def ready(self):
        while self.x.XPending(self.display):
            self.x.XNextEvent(self.display,self.buffer)
            if c.cast(self.buffer,c.POINTER(c.c_int))[0]==self.code:
                self.signals += 1
                self.pending = True
        return self.pending

    def grab(self):
        if self.pending:
            self.d.XDamageSubtract(self.display,self.handle,0,0)
            self.pending = False
        frame = self.x.XGetImage(self.display,self.root,0,0,self.w,self.h,~0,2)
        if not frame:
            raise ValueError("image unavailable")
        try:
            v = frame.contents
            if (not v.data or (v.width,v.height)!=(self.w,self.h) or
                    not self.w*3<=v.stride<=self.w*4+16):
                raise ValueError("unexpected X11 buffer")
            # Match the fields actually used by the same decoder for both transports.
            header = struct.pack(">25I",100,7,v.format,v.depth,v.width,v.height,v.offset,v.order,
                       v.unit,v.bit_order,v.pad,v.bits,v.stride,4,v.red,v.green,v.blue,*([0]*8))
            return header+c.string_at(v.data,v.height*v.stride)
        finally:
            self.x.XDestroyImage(frame)


def metadata(raw):
    h = struct.unpack_from(">25I",raw)
    w,height,bits,stride = h[4],h[5],h[11],h[12]
    start = h[0]+12*h[19]
    if (h[1:3]!=(7,2) or h[6:8]!=(0,0) or bits not in (24,32)
            or h[14:17]!=(0xff0000,0xff00,0xff) or h[0]<100
            or not 160<=w<=4096 or not 100<=height<=2400
            or stride<w*(bits//8) or len(raw)!=start+height*stride):
        raise ValueError("unsupported display")
    return w,height,bits//8,stride,start


def sample(raw):
    """Legacy point samples, only for comparison with earlier recordings."""
    w,height,unit,stride,start = metadata(raw)
    row = [(2*x+1)*w//320*unit for x in range(160)]
    out = bytearray(160*100*3)
    for y in range(100):
        top = start+(2*y+1)*height//200*stride
        src = raw[top:top+stride]
        if w%160==0:
            step = (w//160)*unit
            for i in range(3):
                out[y*480+i:(y+1)*480:3] = src[row[0]+2-i:w*unit:step]
        else:
            for i in range(3):
                out[y*480+i:(y+1)*480:3] = bytes(src[x+2-i] for x in row)
    return bytes(out),(w,height)


def reduce_display(state,previous,transition):
    """Area-average every RGB site. Incremental updates never discard unsummarized sites."""
    w,h,planes = state
    if previous is not None and transition is None:
        return previous
    if previous is None or not transition["complete"] or transition["cells"]>len(transition["high"]):
        which = range(16000)
        out = bytearray(48000)
    else:
        side = transition["tile"]
        which = set()
        for x,y,_ in transition["high"]:
            # Extend one bin on both sides to cover non-integral sample ratios.
            for j in range(max(0,y*side*100//h-1),min(100,(y+1)*side*100//h+2)):
                which.update(range(j*160+max(0,x*side*160//w-1),
                                   j*160+min(160,(x+1)*side*160//w+2)))
        out = bytearray(previous)
    for pos in which:
        y,x = divmod(pos,160)
        x0,x1 = x*w//160,(x+1)*w//160
        y0,y1 = y*h//100,(y+1)*h//100
        count = (y1-y0)*(x1-x0)
        lines = range(y0*w,y1*w,w)
        for k,channel in enumerate(planes):
            total = sum(sum(channel[p+x0:p+x1]) for p in lines)
            out[3*pos+k] = (total+count//2)//count
    return bytes(out)


def sound(block):
    """Short-time differences at several lags, retaining no PCM."""
    wave = array("h",block)
    if sys.byteorder!="little":
        wave.byteswap()
    energy = sum(x*x for x in wave)
    rms = math.sqrt(energy/len(wave))/32768.
    if rms<.002:
        return rms,None
    shape = [round(sum((wave[i]-wave[i-k])**2 for i in range(k,len(wave)))/energy,4)
             for k in (1,2,3,4,6,8,12,16,24,32,48,64)]
    return rms,shape


def used():
    value = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time(),value.ru_utime+value.ru_stime


def crop(current,x,y,tile):
    w,h,planes = current
    cx,cy = x*tile+tile//2,y*tile+tile//2
    width,height = min(208,w),min(96,h)
    left,top = min(max(0,cx-width//2),w-width),min(max(0,cy-height//2),h-height)
    field = bytearray(3*width*height)
    for k,a in enumerate(planes):
        field[k::3] = b"".join(a[row*w+left:row*w+left+width] for row in range(top,top+height))
    return dict(rect=(left,top,width,height),focus=base64.b64encode(zlib.compress(field,3)).decode())


def native(raw,previous):
    """Compare all color bytes before sampling. Bound work if most of the display changes."""
    w,h,step,stride,start = metadata(raw)
    # The header and color table are not observations. Ignore padding and the unused byte.
    rows = raw[start:]
    if stride!=w*step:
        rows = b"".join(rows[y*stride:y*stride+w*step] for y in range(h))
    planes = tuple(rows[k::step] for k in (2,1,0))
    current = (w,h,planes)
    if previous is None or previous[:2]!=(w,h):
        return current,None
    old = previous[2]
    if old==planes:
        return current,None
    tile = 16
    energy = {}
    pixels = strong = 0
    checked = 0
    # Compare whole scanlines, then chunks. Pure Python visits only changed chunks.
    for y in range(h):
        j = y*w
        if all(a[j:j+w]==b[j:j+w] for a,b in zip(old,planes)):
            continue
        for x in range(0,w,tile):
            left,right = j+x,j+min(x+tile,w)
            if all(a[left:right]==b[left:right] for a,b in zip(old,planes)):
                continue
            checked += right-left
            if checked>50000:
                return current,dict(complete=False,changed_at_least=pixels,strong_at_least=strong)
            key = (x//tile,y//tile)
            weight = 0
            for pos in range(left,right):
                delta = max(abs(a[pos]-b[pos]) for a,b in zip(old,planes))
                pixels += int(delta>0)
                strong += int(delta>16)
                weight += delta
            energy[key] = energy.get(key,0)+weight
    if not pixels:
        return current,None
    high = sorted(energy,key=energy.get,reverse=True)[:24]
    fields = []
    for x,y in high:
        cx,cy = min(w-1,x*tile+tile//2),min(h-1,y*tile+tile//2)
        if any(l<=cx<l+a and t<=cy<t+b for l,t,a,b in (d["rect"] for d in fields)):
            continue
        fields.append(crop(current,x,y,tile))
        if len(fields)==3:
            break
    return current,dict(complete=True,pixels=pixels,strong=strong,cells=len(energy),tile=tile,
                        high=[(a,b,energy[a,b]) for a,b in high],extra=fields[1:],**fields[0])


def wide(state,limit=204800):
    """Bounded occasional original-resolution context, including still content."""
    w,h,planes = state
    if w*h>2000000:
        return None
    raw = bytearray(3*w*h)
    for i,channel in enumerate(planes):
        raw[i::3] = channel
    data = zlib.compress(raw,2)
    if limit is not None and len(data)>limit:
        return None
    return dict(sha256=sha256(raw).hexdigest(),rgb=base64.b64encode(data).decode("ascii"))


def observe(duration,sink=None,period=1.,detail=True,refresh=False,wide_s=0):
    if (os.geteuid()==0 or not re.fullmatch(r":[0-9]{1,3}",os.getenv("DISPLAY",""))
            or not 1<=duration<=43200 or not .15<=period<=10
            or period<.5 and duration>180 or refresh and (period>2 or not detail)
            or wide_s and (not detail or not 10<=wide_s<=600)
            or sink and not re.fullmatch(r"[a-zA-Z0-9_-]+\.monitor",sink)):
        raise ValueError("only a dedicated local display and output monitor are supported")
    child = None
    source = None
    display = None
    if refresh:
        try:
            display = Refresh()
        except (OSError,AttributeError,ValueError):
            display = None
    if sink:
        child = subprocess.Popen(["parec","-d",sink,"--raw","--rate=16000","--format=s16le",
                                  "--channels=1","--latency-msec=100"],stdout=subprocess.PIPE,
                                 stdin=subprocess.DEVNULL,bufsize=0)
        source = child.stdout
    start = time.monotonic()
    due = heartbeat = earliest = start
    frames = blocks = failures = sent = 0
    last = None
    reduced = None
    prior = None
    pending = b""
    active = []
    peak = 0.
    previous = start
    gap = 0.
    reactive = forced = 0
    wide_next = wide_allowed = 0.
    try:
        while True:
            now = time.monotonic()
            end = now-start>=duration
            field = None
            fine = None
            canvas = None
            wake = display is not None and display.ready()
            if not end and (now>=due or wake and now>=earliest):
                try:
                    if display is not None:
                        raw = display.grab()
                        reactive += int(wake)
                        forced += int(not wake)
                    else:
                        raw = subprocess.check_output(["xwd","-root","-silent"],timeout=3,
                                                      stdin=subprocess.DEVNULL)
                    stamp = time.monotonic()
                    acquired = time.time()
                    if detail:
                        comparable = prior is not None
                        prior,fine = native(raw,prior)
                        comparable = comparable and shape==prior[:2]
                        shape = prior[:2]
                        reduced = reduce_display(prior,reduced if comparable else None,fine)
                        image = reduced
                        if (wide_s and now>=wide_allowed and
                                (now>=wide_next or fine and not fine["complete"])):
                            canvas = wide(prior)
                            wide_next,wide_allowed = now+wide_s,now+3.
                    else:
                        image,shape = sample(raw)
                    gap = max(gap,stamp-previous)
                    previous = stamp
                    frames += 1
                    key = sha256(image).hexdigest()
                    if key!=last:
                        field = base64.b64encode(zlib.compress(image,2)).decode()
                        last = key
                except (subprocess.SubprocessError,ValueError,struct.error):
                    failures += 1
                    last = None
                    prior = None
                earliest = now+.15
                due = now+period if display else max(due+period,time.monotonic()+period*.25)
            if source:
                while select.select([source],[],[],0)[0] and len(pending)<128000:
                    data = os.read(source.fileno(),16000)
                    if not data:
                        source = None
                        break
                    pending += data
            while len(pending)>=640:
                level,description = sound(pending[:640])
                pending = pending[640:]
                blocks += 1
                peak = max(peak,level)
                if description is not None:
                    active.append([blocks,round(level,5),description])
            now = time.monotonic()
            if field or fine or canvas or now>=heartbeat or active and now>=min(due,heartbeat)-.05 or end:
                cpu,reaped = used()
                row = dict(seq=sent,t=round(now-start,4),utc=time.time(),terminal=end,
                           frames=frames,timestamp=round(previous-start,4) if frames else None,
                           failures=failures,gap=round(gap,4),shape=shape if frames else None,
                           view=field,sha256=last,monitor=bool(source),blocks=blocks,
                           peak=round(peak,6) if blocks else None,features=active,
                           process=cpu,reaped=reaped)
                if detail:
                    row.update(native=fine,detail=True,field_kind="area/v1",period=period,
                               acquired=acquired if frames else None)
                if refresh:
                    row.update(refresh=bool(display),woken=reactive,polled=forced,
                               signals=display.signals if display else None)
                if canvas and len(json.dumps(row))+len(canvas["rgb"])<518000:
                    row["canvas"] = canvas
                print(json.dumps(row,allow_nan=False,separators=(",",":")),flush=True)
                sent += 1
                heartbeat = now+10
                active,peak,gap = [],0.,0.
            if end:
                break
            timeout = max(0.,min(due,heartbeat,start+duration)-time.monotonic())
            readers = [source] if source else []
            if display:
                if display.ready():
                    timeout = min(timeout,max(0.,earliest-time.monotonic()))
                else:
                    readers.append(display.fd)
            if timeout:
                select.select(readers,[],[],min(timeout,.2) if source else timeout)
    finally:
        if display:
            display.close()
        if child:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seconds",type=int)
    parser.add_argument("--sink")
    parser.add_argument("--period",type=float,default=1.)
    parser.add_argument("--detail",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--refresh",action="store_true")
    parser.add_argument("--wide-s",type=int,default=0,help="seconds between bounded high-resolution views")
    args = parser.parse_args()
    observe(args.seconds,args.sink,args.period,args.detail,args.refresh,args.wide_s)
