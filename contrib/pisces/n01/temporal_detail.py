"""Locate, group and anticipate changes between actual frames before downsampling.

Units are seconds on the sampling clock. A region is a provisional spatial
association, not an object name or an estimate of the display refresh rate.
No knowledge of the desktop layout, time of day or application protocol.
"""
from collections import deque
from hashlib import sha256
from itertools import pairwise
from statistics import median

from .private_stream import unpack


VERSION = "native-transitions/1"


def focus(detail,shape):
    left,top,w,h = detail["rect"]
    if (not all(type(i)==int for i in (left,top,w,h,*shape)) or not 0<w<=208 or not 0<h<=96
            or min(left,top)<0 or left+w>shape[0] or top+h>shape[1]):
        raise ValueError("invalid crop dimensions")
    raw = unpack(detail["focus"],w*h*3)
    if len(raw)!=w*h*3:
        raise ValueError("incomplete crop")
    return raw


def components(detail,shape):
    """Cluster neighboring changed tiles, preserving separate simultaneous events."""
    width,height = shape
    tile = detail["tile"]
    if (tile!=16 or not 1<=len(detail["high"])<=24 or detail["cells"]<len(detail["high"])
            or not 0<=detail["strong"]<=detail["pixels"]<=width*height):
        raise ValueError("inconsistent visual measurement")
    remaining = {}
    for x,y,value in detail["high"]:
        if (not all(type(n)==int for n in (x,y,value)) or not 0<=x*tile<width
                or not 0<=y*tile<height or not 1<=value<=255*tile*tile or (x,y) in remaining):
            raise ValueError("invalid activity cell")
        remaining[x,y] = value
    out = []
    while remaining:
        first = max(remaining,key=remaining.get)
        group = {first:remaining.pop(first)}
        stack = [first]
        while stack:
            a,b = stack.pop()
            for i,j in list(remaining):
                if max(abs(i-a),abs(j-b))<=1:
                    group[i,j] = remaining.pop((i,j))
                    stack.append((i,j))
        energy = sum(group.values())
        def center(axis,size):
            return round(sum(min((p[axis]+.5)*tile,size)*v for p,v in group.items())/energy/size,6)
        out.append(dict(anchor=list(first),x=center(0,width),y=center(1,height),
                        cells=len(group),energy=energy))
    return out


def measure(packet):
    """Describe presence and change separately. A missing frame is not an unchanged one."""
    if not packet.get("detail"):
        return None
    raw = packet.get("native")
    if not raw:
        return dict(changed=False,available=bool(packet["sha256"]))
    if not raw["complete"]:
        return dict(changed=True,available=True,complete=False,lower_bound=raw["changed_at_least"],
                    strong_lower_bound=raw["strong_at_least"],regions=[])
    crops = [raw,*raw.get("extra",())]
    if len(crops)>3:
        raise ValueError("too many local fields")
    views = [dict(rect=c["rect"],key=sha256(focus(c,packet["shape"])).hexdigest()) for c in crops]
    return dict(changed=True,available=True,complete=raw["cells"]==len(raw["high"]),
                pixels=raw["pixels"],strong=raw["strong"],cells=raw["cells"],views=views,
                regions=components(raw,packet["shape"]))


def intervals(entries):
    return [round(b[1]-a[1],4) for a,b in pairwise(entries)]


def recurrence(entries,background,resolution):
    times = intervals(entries)
    if len(times)<2:
        return None
    typical = median(times)
    mad = median(abs(x-typical) for x in times)
    if typical<=0 or mad>.2*typical:
        return None
    tolerance = max(resolution,2*mad)
    return dict(from_seq=entries[-1][0],after_s=round(typical,4),
                due=round(entries[-1][1]+typical,4),slack=round(tolerance,4),
                span=len(times),median_deviation=round(mad,4),last_s=times[-1],
                pooled_s=round(median(intervals(background)),4) if len(background)>=2 else None)


class Temporal:
    """Prequential tracking. Outstanding forecasts are scored or censored exactly once."""
    def __init__(self,capacity=32):
        self.tracks = {}
        self.capacity = capacity
        self.next_id = self.index = 0
        self.prev = None
        self.all = deque(maxlen=17)
        self.resolution = deque(maxlen=25)

    def update(self,packet,measurement):
        n,now = packet["seq"],packet["timestamp"]
        if n!=self.index or measurement is None:
            raise ValueError("expected ordered native input")
        self.index += 1
        prev = self.prev
        self.prev = packet
        changes = []
        settled = []
        available = measurement["available"]
        new = packet["frames"]>(prev["frames"] if prev else 0)
        if new and prev and prev["timestamp"] is not None:
            dt = now-prev["timestamp"]
            if dt<=0:
                raise ValueError("unsorted frame times")
            self.resolution.append(dt/(packet["frames"]-prev["frames"]))
        resolution = max(.1,median(self.resolution)*1.15) if self.resolution else 1.15
        gap = (not available or (prev is not None and (
               prev["failures"]!=packet["failures"] or prev["shape"]!=packet["shape"]))
               or packet["gap"]>max(2.5,2*resolution) or not measurement.get("complete",True))

        def settle(key,reason):
            forecast = self.tracks[key]["pending"]
            if forecast:
                score = dict(track=key,status=reason,prediction=forecast)
                if reason=="returned":
                    score.update(error_s=round(now-forecast["due"],4),
                                 within=abs(now-forecast["due"])<=forecast["slack"])
                settled.append(score)
                self.tracks[key]["pending"] = None

        if gap:
            for key in self.tracks:
                settle(key,"interrupted")
            self.tracks.clear()
            self.all.clear()
        regions = measurement.get("regions",[])
        if regions:
            self.all.append((n,now))
        used = set()
        for region in regions:
            x,y = region["anchor"]
            candidates = []
            for key,t in self.tracks.items():
                if key in used:
                    continue
                a,b = t["anchor"]
                if max(abs(a-x),abs(b-y))<=1:
                    candidates.append(((a-x)**2+(b-y)**2,-t["events"][-1][1],key))
            if candidates:
                key = min(candidates)[-1]
            else:
                if len(self.tracks)>=self.capacity:
                    oldest = min(self.tracks,key=lambda k:self.tracks[k]["events"][-1][1])
                    settle(oldest,"evicted")
                    del self.tracks[oldest]
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = dict(anchor=(x,y),events=deque(maxlen=13),
                                        seen=0,pending=None,views=deque(maxlen=8))
            used.add(key)
            t = self.tracks[key]
            t["anchor"] = (x,y)
            earlier = t["pending"]
            settle(key,"returned")
            t["events"].append((n,now))
            t["seen"] += 1
            forecast = recurrence(t["events"],self.all,resolution)
            t["pending"] = forecast
            view = None
            for j,v in enumerate(measurement["views"]):
                left,top,w,h = v["rect"]
                if left<=x*16+8<left+w and top<=y*16+8<top+h:
                    view = j
                    break
            repeated = None
            if view is not None:
                fingerprint = measurement["views"][view]["key"]
                repeated = fingerprint in t["views"]
                t["views"].append(fingerprint)
            predictable = earlier is not None and abs(now-earlier["due"])<=earlier["slack"]
            changes.append(dict(track=key,seen=t["seen"],view=view,repeated=repeated,
                         expected=predictable,forecast=forecast,**region))
        for key,t in list(self.tracks.items()):
            p = t["pending"]
            if p and new and now>p["due"]+p["slack"]:
                settle(key,"absent")
                del self.tracks[key]
        if packet["terminal"]:
            for key in self.tracks:
                settle(key,"end")
        return dict(policy=VERSION,gap=gap,sampled=new,changes=changes,settled=settled)
