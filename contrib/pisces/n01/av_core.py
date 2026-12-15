"""Bounded active perception for AV01. Projection of the owner's evidence.

Use actual DINOv2/BEATs features for cold start. Predict before assimilation,
expose residuals, and let a familiar background lose priority. A visual
location, working slot and entity hypothesis are different references.
Nothing here assigns an application name or a meaning to a sound.
"""
from collections import Counter,OrderedDict,deque
from dataclasses import dataclass,field
from statistics import median
import math

import numpy as np

from .av_assets import VISION,SOUND
from .av_features import decode,unit


def overlap(a,b):
    x,y,w,h = a
    l,t,u,v = b
    area = max(0,min(x+w,l+u)-max(x,l))*max(0,min(y+h,t+v)-max(y,t))
    return area/max(1,w*h+u*v-area)


@dataclass
class Trace:
    ref: str
    slot: int
    source: str
    scale: str
    appearance: np.ndarray
    rect: list|None
    last: float
    refs: deque = field(default_factory=lambda:deque(maxlen=12))
    intervals: deque = field(default_factory=lambda:deque(maxlen=12))
    residuals: deque = field(default_factory=lambda:deque(maxlen=12))
    alternatives: tuple = ()
    seen: int = 0

    def prior(self):
        if len(self.intervals)<3:
            return None
        delay = median(self.intervals)
        if delay<=0 or median(abs(v-delay) for v in self.intervals)>.25*delay:
            return None
        return self.last+delay

    def advance(self,uid,when,value,rect,candidates):
        prior = self.prior()
        deviation = max(0.,1.-float(self.appearance@value)) if self.seen else None
        if self.seen:
            self.intervals.append(when-self.last)
            self.residuals.append(deviation)
        self.last = when
        self.seen += 1
        self.refs.append(uid)
        self.rect = rect
        self.alternatives = candidates
        # Bounded working impression. Exact current details stay on the direct path.
        self.appearance = unit(.65*value+.35*self.appearance)
        return dict(trace=self.ref,slot=self.slot,observed=self.seen,prior=prior,
                    residual=None if deviation is None else round(deviation,5),
                    timing_error_s=None if prior is None else round(when-prior,4),
                    next_estimate=self.prior(),candidates=list(candidates))


class Tracks:
    def __init__(self,width,capacity,ttl):
        self.width,self.capacity,self.ttl = width,capacity,ttl
        self.traces = OrderedDict()
        self.last = {}

    def forget(self,source):
        for ref,trace in list(self.traces.items()):
            if trace.source==source:
                del self.traces[ref]
        self.last.pop(source,None)

    def update(self,uid,source,entry):
        vector = decode(entry["vector"],self.width)
        now = entry["captured"]
        rect,scale = entry.get("rect"),entry.get("view","sound")
        if now<=self.last.get(source,-1):
            return dict(historical=True)
        self.last[source] = now
        scored = []
        for ref,other in list(self.traces.items()):
            age = now-other.last
            if age>self.ttl:
                del self.traces[ref]
                continue
            if other.source!=source or scale!=other.scale or age<0:
                continue
            likeness = float(vector@other.appearance)
            geometry = overlap(rect,other.rect) if rect else 0.
            scored.append((.8*likeness+.14*geometry+.06*math.exp(-age/self.ttl),ref,likeness))
        scored.sort(reverse=True)
        candidates = tuple(dict(track=k,similarity=round(v,5)) for _,k,v in scored[:2] if v>.35)
        confident = (scored and scored[0][2]>.72 and
                     (len(scored)<2 or scored[0][0]-scored[1][0]>.035))
        if confident:
            trace = self.traces.pop(scored[0][1])
        else:
            if len(self.traces)>=self.capacity:
                self.traces.popitem(last=False)
            used = {t.slot for t in self.traces.values()}
            slot = next(i for i in range(self.capacity) if i not in used)
            trace = Trace("track:"+uid,slot,source,scale,vector,rect,now)
        self.traces[trace.ref] = trace
        result = trace.advance(uid,now,vector,rect,candidates)
        result["ambiguous"] = bool(candidates and not confident)
        result["entity"] = None
        return result


class VCore:
    """Registered scene grid, partial coverage, tracks and unresolved changes.

    DINO directions are kept in their own basis. Grid cells carry direct
    observation time separately from the age of the last sharp reading.
    """
    def __init__(self):
        self.tracks = Tracks(384,32,95.)
        self.shape = self.source = None
        self.field = np.zeros((18,32,384),np.float32)
        self.sampled = np.zeros((18,32),np.float64)
        self.sharp = np.zeros_like(self.sampled)
        self.changed = deque(maxlen=16)
        self.residual = deque(maxlen=8)
        self.focus = OrderedDict()
        self.last = None

    def update(self,uid,stream,e):
        if e["encoder"]!=VISION:
            raise ValueError("unreadable visual space")
        rect = e["rect"]
        x,y,w,h = rect
        W,H = e["native"]
        if min(x,y)<0 or min(w,h)<1 or x+w>W or y+h>H:
            raise ValueError("unregistered visual evidence")
        if self.source!=stream or self.shape!=e["native"]:
            self.__init__()
            self.source = stream
            self.shape = e["native"]
        info = self.tracks.update(uid,stream,e)
        if info.get("historical"):
            return info
        at = e["captured"]
        # Write only cells whose centers are in the observed rectangle.
        # A sub-grid object still retains its own trace and native crop.
        xsites = (np.arange(32)+.5)*(W/32)
        ysites = (np.arange(18)+.5)*(H/18)
        for patch in e["local"]:
            i,j = divmod(patch["cell"],2)
            mask = ((xsites>=x+j*w/2)&(xsites<x+(j+1)*w/2))[None,:]&(
                     (ysites>=y+i*h/2)&(ysites<y+(i+1)*h/2))[:,None]
            self.field[mask] = decode(patch["vector"],384)
            self.sampled[mask] = at
            if e["view"]=="detail":
                self.sharp[mask] = at
        if e["view"]=="detail":
            self.changed.append((uid,at,rect))
        if info["ambiguous"] or not info["candidates"]:
            self.residual.append((uid,at))
        key = tuple(rect)
        self.focus.pop(key,None)
        self.focus[key] = (at,info)
        if len(self.focus)>64:
            self.focus.popitem(last=False)
        self.last = (uid,at,info)
        return info

    def priority(self,box,now):
        """Small bounded adjustment. Explicit scrutiny always bypasses it."""
        score = 0.
        for rect,(at,trace) in self.focus.items():
            age = now-at
            if age<0 or age>60:
                continue
            iou = overlap(box,rect)
            if not iou:
                continue
            err = trace["residual"] or 0.
            expected = trace["next_estimate"] is not None
            weight = 1./math.sqrt(trace["observed"])
            value = weight+min(1.,3*err)-(.6 if expected else 0.)
            learned = trace.get("learned")
            if learned:
                # Appearance never selects an action. An unexpected return
                # can draw another look. A correct 'other' prediction must
                # not quietly discount new (potentially significant) text.
                value += min(.35,.12*learned["surprise"])
                if learned["predicted"] and not learned["unseen"]:
                    value -= .18*learned["probability"]
            score += iou*value*math.exp(-age/18.)
        return min(1.6,max(.6,1+score))


class ACore:
    """Short acoustic traces and versioned utterance cursors by channel."""
    def __init__(self):
        self.tracks = Tracks(768,8,4.)
        self.spans = {}
        self.sounds = deque(maxlen=16)
        self.voices = OrderedDict()
        self.unknown = deque(maxlen=8)
        self.impressions = deque(maxlen=16)
        self.coverage = {}

    def gap(self,source):
        self.tracks.forget(source)
        self.coverage.pop(source,None)
        self.spans.pop(source,None)

    def update(self,uid,source,e):
        if e["kind"]=="audio":
            if e["gap"]:
                self.gap(source)
            self.coverage[source] = (uid,e["end"],e["captured"],e["peak"])
            return {}
        if e["kind"]=="loss":
            self.gap(source)
            return {}
        if e["kind"]=="transcript":
            ref = (source,e["start"])
            self.voices.pop(ref,None)
            self.voices[ref] = (uid,e["version"],e["final"],e["captured"])
            if len(self.voices)>8:
                self.voices.popitem(last=False)
            return dict(utterance="utterance:"+source+":"+str(e["start"]),version=e["version"])
        if e["encoder"]!=SOUND:
            raise ValueError("unreadable acoustic space")
        info = self.tracks.update(uid,source,e)
        if info.get("historical"):
            return info
        new_start = max(e["start"],self.spans.get(source,0))
        info["new_samples"] = max(0,e["end"]-new_start)
        self.spans[source] = max(e["end"],new_start)
        self.sounds.append((uid,e["captured"],info))
        if info["ambiguous"] or not info["candidates"]:
            self.unknown.append(uid)
        self.impressions.append((uid,e["captured"],decode(e["vector"],768)))
        return info
