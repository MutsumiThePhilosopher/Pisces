"""A small recurrent, content-addressed predictor for a returning visual field.

Predict *before* the next capture of this region. A camera observing
changes sparsely has no target for a region that was not re-observed.
Relative geometry, time, texture equality and full DINO directions are
inputs. No item names, application labels, wall clock phases or actions
are supplied as solutions.
"""
from collections import OrderedDict,deque
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .av_assets import VISION
from .av_features import decode

FORMAT = "av-recurrence/1"
STEPS = 6
WIDTH = 32
INPUTS = 8+2*STEPS
MAX_GAP = 155.


@dataclass(frozen=True)
class Frame:
    uid: str
    at: float
    pixels: str
    feature: object
    rect: tuple
    shape: tuple
    stream: str
    view: str

    @property
    def field(self):
        return self.stream,self.shape,self.view,self.rect


def observed(stream,uid,entry):
    if entry["encoder"]!=VISION:
        raise ValueError("incompatible frame")
    return Frame(uid,float(entry["captured"]),entry["pixels"],decode(entry["vector"],384),
                 tuple(entry["rect"]),tuple(entry["native"]),stream,entry["view"])


def example(frames):
    """Construct channels only from the past. Ordering is oldest to newest."""
    if len(frames)!=STEPS or any(a.field!=frames[0].field for a in frames):
        raise ValueError("need one continuous local observation history")
    intervals = np.diff([f.at for f in frames])
    if min(intervals)<=0 or max(intervals)>MAX_GAP:
        raise ValueError("visual interval missing")
    period = float(np.median(intervals))
    x,y,w,h = frames[-1].rect
    W,H = frames[-1].shape
    z = np.stack([f.feature for f in frames])
    dots = np.clip(1.-z@z.T,0.,2.)
    keys = np.array([f.pixels for f in frames])
    features = np.zeros((STEPS,INPUTS),dtype=np.float32)
    dt = np.r_[period,intervals]
    features[:,0] = np.log1p(dt)*.2
    features[:,1] = np.clip(np.log(dt/period),-3,3)
    features[:,2] = np.arange(STEPS)/STEPS
    features[:,3] = math.log1p(period)*.2
    features[:,4:8] = [w/W,h/H,x/W,y/H]
    # Every pair is within the observed prefix. No synthetic padding of
    # pretrained features; the angular kernel uses every channel.
    features[:,8:8+STEPS] = np.sqrt(dots*.5)
    features[:,8+STEPS:] = (keys[None,:]==keys[:,None]).astype(np.float32)
    return features,period


def target(frames,nxt):
    if nxt.field!=frames[-1].field or not 0<nxt.at-frames[-1].at<=MAX_GAP:
        raise ValueError("next frame is not a local continuation")
    hits = [f.pixels==nxt.pixels for f in frames]
    return np.array([not any(hits),*hits],dtype=bool)


class Predictor(nn.Module):
    """Pointer distribution over recently seen contents plus unseen mass."""
    def __init__(self):
        super().__init__()
        self.neck = nn.Sequential(nn.Linear(INPUTS,WIDTH),nn.Tanh())
        self.cell = nn.GRU(WIDTH,WIDTH,batch_first=True)
        self.context = nn.Linear(WIDTH,WIDTH,bias=False)
        self.address = nn.Linear(WIDTH,WIDTH)
        self.score = nn.Linear(WIDTH,1,bias=False)
        self.readout = nn.Linear(WIDTH,2)

    def forward(self,x):
        states,_ = self.cell(self.neck(x))
        query = states[:,-1]
        energy = torch.tanh(self.address(states)+self.context(query)[:,None])
        logits = self.score(energy).squeeze(-1)
        other = self.readout(query)
        return torch.cat((other[:,:1],logits),1),other[:,1].clamp(-2,2)


def loss(model,x,match,dt):
    logits,log_ratio = model(x)
    # Do not penalize one of several references to the exact same image.
    observed = logits.masked_fill(~match,float("-inf"))
    nll = torch.logsumexp(logits,1)-torch.logsumexp(observed,1)
    elapsed = torch.nn.functional.smooth_l1_loss(log_ratio,dt,reduction="none")
    return nll+.15*elapsed


def load(path):
    from safetensors import safe_open
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size>512_000:
        raise ValueError("unavailable temporal checkpoint")
    revision = sha256(path.read_bytes()).hexdigest()
    with safe_open(path,framework="pt",device="cpu") as source:
        meta = source.metadata() or {}
        if meta.get("schema")!=FORMAT or meta.get("vision")!=VISION:
            raise ValueError("temporal model version mismatch")
        if (not set(meta.get("views","").split(","))<={"scene","detail","periphery"}
                or not 0<float(meta.get("train_through","0"))<8.e9
                or int(meta.get("cases","0"))<=0):
            raise ValueError("missing temporal training coverage")
        weights = {k:source.get_tensor(k) for k in source.keys()}
    if not all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in weights.values()):
        raise ValueError("invalid learned temporal state")
    with torch.random.fork_rng():
        net = Predictor()
        net.load_state_dict(weights,strict=True)
    return net.eval().requires_grad_(False),revision,meta


def distribution(frames,weights):
    grouped = {"unseen":float(weights[0])}
    for frame,score in zip(frames,weights[1:],strict=True):
        grouped[frame.pixels] = grouped.get(frame.pixels,0.)+float(score)
    return grouped


def outcome(prediction,frames,nxt):
    if prediction["basis"]!=[e.uid for e in frames]:
        raise ValueError("prediction belongs to another prefix")
    probs = distribution(frames,prediction["probabilities"])
    actual = nxt.pixels if nxt.pixels in probs else "unseen"
    p = probs[actual]
    return dict(predicted=max(probs,key=probs.get)==actual,probability=round(p,6),
                unseen=actual=="unseen",surprise=round(-math.log(max(p,1.e-9)),6),
                seconds_error=round(nxt.at-frames[-1].at-prediction["seconds"],4))


class Recurrence:
    """Small per-location windows. Recorded forecasts, never retroactive ones."""
    def __init__(self,checkpoint=None):
        self.rows = OrderedDict()
        self.pending = {}
        self.network = self.revision = self.meta = None
        self.recent = deque(maxlen=1024)
        self.issued = self.total = self.correct = self.late = self.expired = 0
        self.unseen = 0
        self.surprise = 0.
        if checkpoint is not None:
            self.network,self.revision,self.meta = load(checkpoint)

    def prefix(self,frame):
        rows = self.rows.get(frame.field)
        if not rows or frame.at-rows[-1].at>MAX_GAP:
            return []
        if frame.at<=rows[-1].at:
            return None
        return rows

    @torch.inference_mode()
    def predict(self,frame):
        # A reduced stream may have different sampling and recurrence from
        # native crops. Do not extrapolate to a view absent during fitting.
        if self.network is None or frame.view not in self.meta["views"].split(","):
            return None
        if frame.at<=float(self.meta["train_through"]):
            return None
        rows = self.prefix(frame)
        if rows is None or len(rows)<STEPS-1:
            return None
        items = [*rows[-(STEPS-1):],frame]
        x,period = example(items)
        scores,log_ratio = self.network(torch.from_numpy(x)[None])
        probs = torch.softmax(scores,1)[0].tolist()
        return dict(schema=FORMAT,model=self.revision,basis=[f.uid for f in items],
                    probabilities=[round(p,7) for p in probs],
                    # Keep learned timing for comparison only. The rolling
                    # median was stronger on the first prospective split.
                    trial_seconds=round(math.exp(log_ratio.item())*period,6),
                    seconds=round(period,6))

    def advance(self,frame,forecast):
        rows = self.prefix(frame)
        if rows is None:
            if forecast:
                raise ValueError("historical frame cannot make a forecast")
            return None
        prior = self.pending.pop(frame.field,None)
        score = None
        if prior and len(rows)==STEPS:
            if prior["issued_us"]+100_000<round(frame.at*1.e6):
                score = outcome(prior,rows,frame)
                score.update(basis=rows[-1].uid,model=prior["model"])
                self.total += 1
                self.correct += int(score["predicted"])
                self.unseen += int(score["unseen"])
                self.surprise += score["surprise"]
                self.recent.append((frame.uid,score))
            else:
                self.late += 1
        elif prior:
            self.expired += 1
        items = [*rows[-(STEPS-1):],frame]
        if forecast is not None:
            masses = forecast["probabilities"]
            if (len(items)!=STEPS or forecast["schema"]!=FORMAT
                    or forecast["basis"]!=[e.uid for e in items] or len(masses)!=STEPS+1
                    or not all(0<=p<=1 for p in masses) or abs(sum(masses)-1.)>1.e-5
                    or type(forecast["issued_us"])!=int or forecast["issued_us"]<=0
                    or len(forecast["model"])!=64
                    or not 0<forecast["seconds"]<=MAX_GAP*8):
                raise ValueError("invalid forecast")
            self.issued += 1
            self.pending[frame.field] = forecast
        self.rows[frame.field] = items
        self.rows.move_to_end(frame.field)
        if len(self.rows)>64:
            key,_ = self.rows.popitem(last=False)
            self.expired += int(self.pending.pop(key,None) is not None)
        return score

    def clear(self,stream):
        for key in list(self.rows):
            if key[0]==stream:
                del self.rows[key]
                self.expired += int(self.pending.pop(key,None) is not None)

    def status(self):
        return dict(model=self.revision,issued=self.issued,pending=len(self.pending),
                    assessed=self.total,correct=self.correct,late=self.late,
                    expired=self.expired,novel=self.unseen,
                    average_surprise=round(self.surprise/self.total,5) if self.total else None)
