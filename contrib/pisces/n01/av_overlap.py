"""Recover partial, directly witnessed surfaces without assuming a window ID.

A change in one part of the visual field can coincide with exact survival
of another. Look up an earlier *displayed* view by its visible texture.
Do not paste the old pixels over what is visible now.
"""
from collections import OrderedDict,deque
from hashlib import sha256
import math

import numpy as np
from PIL import Image

from . import av_layout,visual_memory as visuals


def crop(scene,rect):
    x,y,w,h = rect
    return scene.crop((x,y,x+w,y+h))


def texture(scene):
    # Retain several samples per cell, not just mean colour. Do not assign
    # identity to ubiquitous patches of blank background.
    W,H = scene.size
    x,y = max(2,W//24),max(2,H//24)
    grid = np.asarray(scene.resize((x*8,y*8),Image.Resampling.BILINEAR))
    data = grid.reshape(y,8,x,8,3).transpose(0,2,1,3,4).reshape(y,x,-1,3).astype(np.int16)
    informative = (np.max(data,axis=2)-np.min(data,axis=2)).max(axis=-1)>29
    return data,informative


def compare(old,new):
    before,covered = old
    after,visible = new
    if before.shape!=after.shape:
        return None
    n = int(covered.sum())
    if n<8:
        return None
    d = np.abs(before-after).max(axis=3)
    common = (d.max(axis=2)<=3)&covered&visible
    mismatch = ((d>17).sum(axis=2)>=3)&(covered|visible)
    equal = int(common.sum())
    lost = int((covered&mismatch).sum())
    changed = int(mismatch.sum())
    if equal<max(4,.09*n) or lost<max(4,.07*n):
        return None
    # This is a sampling statistic, not an estimate of object probability.
    mask = np.packbits(np.stack([common,mismatch])).tobytes()
    return dict(shared=equal,changed=changed,lost=lost,total=n,
                pattern=sha256(mask).hexdigest(),score=math.sqrt(equal*lost)/n)


def recovered(log,uid,rect,expected):
    row = log.read(uid)
    result = row["result"]
    if (not result.get("current_at_capture") or row["status"]!="confirmed"
            or not row.get("picture")):
        return None
    i,j,s,t = result["box"]
    x,y,w,h = rect
    if not (i<=x<x+w<=i+s and j<=y<y+h<=j+t):
        return None
    field = visuals.retrieve(log.db,row["picture"])
    native = crop(field,[x-i,y-j,w,h])
    if visuals.encoding(native,uid,"probe")["view"]!=expected:
        raise ValueError("a different image cannot stand for this earlier encounter")
    return dict(when=result["observed"],shape=result["shape"],ref=uid,rect=rect,
                seal=expected,texture=texture(native),edges=av_layout.edge_contacts(native))


class Surfaces:
    """Hot index over actual work requests. All source images stay in the ledger."""
    def __init__(self,log):
        self.log = log
        self.saved = OrderedDict()
        self.seen = deque(maxlen=64)
        self.covered = deque(maxlen=24)
        self.sampled = None
        self.pending = None

    def bind(self,snap,codes):
        episode = snap.get("overlap")
        if episode:
            self.seen.append(episode["key"])
            self.covered.append((snap["when"],episode["rect"]))
            self.pending = None
        if not snap.get("images") or len(codes)<3:
            return
        record = self.log.read(codes[-1])
        key = record["desc"]["key"]
        if not key.startswith("surround/"):
            return
        rect = list(map(int,key.split("/")[1].split("-")))
        link = (tuple(rect),record["view"])
        if link in self.saved:
            return
        item = recovered(self.log,snap["images"][0],rect,record["view"])
        if item:
            self.saved[link] = item
            if len(self.saved)>24:
                self.saved.popitem(last=False)

    def match(self,eye,snap):
        if not self.saved or eye.recorded or not eye.canvas or not snap.get("perception"):
            return None
        frame,raw = eye.canvas
        now = snap["when"]
        at = now/1e6
        if not -2<=at-frame["when"]<50:
            return None
        if self.sampled!=frame["uid"]:
            self.sampled = frame["uid"]
            self.pending = None
            im = Image.frombytes("RGB",tuple(frame["shape"]),raw)
            choices = []
            for item in self.saved.values():
                if (item["shape"]!=frame["shape"] or frame["when"]<=item["when"]
                        or at-item["when"]>86400):
                    continue
                if not self.log.history.available(item["ref"],now):
                    continue
                rect = item["rect"]
                stats = compare(item["texture"],texture(crop(im,rect)))
                if not stats:
                    continue
                key = "overlap/"+item["seal"]+"/"+stats["pattern"]
                if key in self.seen:
                    continue
                from .av_core import overlap
                if any(now-t<120_000_000 and overlap(rect,r)>.35 for t,r in self.covered):
                    continue
                value = stats["score"]*math.log1p(stats["shared"])
                choices.append(dict(key=key,old=item["ref"],seal=item["seal"],earlier=item["when"],
                             rect=rect,edges=item["edges"],stats=stats,score=round(value,5),
                             current=frame["uid"],shape=frame["shape"],now=frame["when"]))
            if choices:
                self.pending = max(choices,key=lambda v:v["score"])
        match = self.pending
        if match and all(self.log.history.available(match[k],now) for k in ("old","current")):
            return match
        return None

    def pair(self,eye,match):
        frame,raw = eye.canvas
        if match["current"]!=frame["uid"]:
            raise ValueError("current field moved")
        current = crop(Image.frombytes("RGB",tuple(frame["shape"]),raw),match["rect"])
        earlier = self.log.read(match["old"])
        i,j,_,_ = earlier["result"]["box"]
        x,y,w,h = match["rect"]
        old = crop(visuals.retrieve(self.log.db,earlier["picture"]),[x-i,y-j,w,h])
        before = visuals.encoding(old,match["old"],"then/"+match["seal"][:20])
        if before["view"]!=match["seal"]:
            raise ValueError("mismatched earlier field")
        after = visuals.encoding(current,match["current"],"now/"+"-".join(map(str,match["rect"])))
        return [before,after]
