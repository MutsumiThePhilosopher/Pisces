"""Perception proposals, computed outside the trajectory write lock.

Frozen encoders do the expensive work. Identity, temporal prediction and
attention are deliberately *not* decided by the encoders. Their input to
the owner is an expiring, spatially registered, versioned observation.
"""
import base64
from collections import OrderedDict
from hashlib import sha256
import math
import time
import zlib

import numpy as np
from PIL import Image

from .av_assets import VISION,SOUND
from .temporal_detail import focus
from .trajectory import unpack


def unit(x):
    v = np.asarray(x,dtype=np.float32)
    return v/max(1.e-8,float(np.linalg.norm(v)))


def pack(vector):
    """Direction only, per-vector symmetric quantization. Not a semantic bridge."""
    x = np.asarray(vector,dtype=np.float32)
    if x.ndim!=1 or not np.isfinite(x).all() or not x.any():
        raise ValueError("bad cue")
    raw = np.rint(x*(127./np.abs(x).max())).clip(-127,127).astype(np.int8)
    return base64.b64encode(raw).decode("ascii")


def decode(value,dimension):
    raw = base64.b64decode(value,validate=True)
    if len(raw)!=dimension or not any(raw):
        raise ValueError("incompatible cue")
    return unit(np.frombuffer(raw,np.int8))


def frame_item(p,previous):
    """An immutable job with all required pixels, independent of queued jobs."""
    if not p["sha256"]:
        return None,None
    small = p["view"] or previous
    if not small:
        raise ValueError("missing low-resolution observation")
    item = dict(seq=p["seq"],shape=p["shape"],acquired=p["acquired"],
                stamp=p["camera"],screen=p["sha256"],enqueued=time.time(),
                canvas=p.get("canvas"),native=p.get("native"),small=small)
    return item,small


def layout(job):
    w,h = job["shape"]
    if job.get("canvas"):
        field = job["canvas"]
        raw = unpack(base64.b64decode(field["rgb"],validate=True),w*h*3)
        if len(raw)!=w*h*3 or sha256(raw).hexdigest()!=field["sha256"]:
            raise ValueError("invalid full field")
        return Image.frombytes("RGB",(w,h),raw),"scene",[0,0,w,h],field["sha256"]
    detail = job["native"]
    if detail and detail["complete"]:
        rect = detail["rect"]
        raw = focus(detail,job["shape"])
        return (Image.frombytes("RGB",tuple(rect[2:]),raw),"detail",rect,
                sha256(raw).hexdigest())
    raw = unpack(base64.b64decode(job["small"],validate=True),48000)
    if sha256(raw).hexdigest()!=job["screen"]:
        raise ValueError("missing view")
    return Image.frombytes("RGB",(160,100),raw),"periphery",[0,0,w,h],job["screen"]


class Visual:
    """Content cache only. A cache hit never supplies a fictitious observation."""
    def __init__(self,root):
        from .av_encoders import DINO
        self.encoder = DINO(root)
        self.recent = OrderedDict()

    def __call__(self,job):
        image,scale,rect,seal = layout(job)
        key = (seal,image.size)
        cached = key in self.recent
        if not cached:
            p = self.encoder(image,limit=(336,224))
            vector = p.pool().cpu().numpy()
            shape = list(p.vectors.shape)
            # Four subregion descriptors retain distinctive, local details.
            # Coverage weighting excludes the padded margins even at 1px edges.
            local = []
            for i in range(2):
                for j in range(2):
                    ys = slice(i*shape[0]//2,(i+1)*shape[0]//2)
                    xs = slice(j*shape[1]//2,(j+1)*shape[1]//2)
                    area = p.weights[ys,xs]
                    if area.numel():
                        val = (p.vectors[ys,xs]*area[...,None]).sum((0,1))
                        if val.abs().max()>0:
                            local.append(dict(cell=i*2+j,vector=pack(val.cpu().numpy())))
            self.recent[key] = dict(vector=pack(vector),local=local,grid=shape,resized=list(p.size),
                coverage=round(float(p.weights.mean()),6),edge=round(float(p.weights.min()),6))
            if len(self.recent)>32:
                self.recent.popitem(last=False)
        self.recent.move_to_end(key)
        return dict(kind="vision",encoder=VISION,sample=job["seq"],frame=job["stamp"]["frame"],
                    native=job["shape"],rect=rect,view=scale,pixels=seal,
                    screen=job["screen"],captured=job["acquired"],cached=cached,
                    **self.recent[key])


class Acoustic:
    def __init__(self,root):
        from .av_encoders import BEATs
        self.encoder = BEATs(root)

    def __call__(self,job):
        wave = job["wave"]
        tokens,candidates = self.encoder(wave)
        vectors = tokens.cpu().numpy()
        features = vectors.mean((0,1))
        strips = [pack(v) for v in vectors.mean(1)]
        return dict(kind="acoustic",encoder=SOUND,channel=job["channel"],
                    start=job["start"],end=job["end"],captured=job["captured"],
                    patch_grid=list(vectors.shape),samples_per_step=2560,receptive_samples=2800,
                    waveform=sha256(wave.tobytes()).hexdigest(),candidates=candidates,
                    vector=pack(features),strips=strips,cached=False)
