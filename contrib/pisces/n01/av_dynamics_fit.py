"""Fit visual recurrence on one real feed and report on a later, separate feed.

Example: python -m n01.av_dynamics_fit STATE TRAIN_FEED TEST_FEED THROUGH_SEQ FILE
The output is a private *candidate*. This does not modify an active model,
send observations out, schedule new actions, or commit anything to history.
"""
import argparse
from collections import Counter,defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from safetensors.torch import save
import torch

from . import av_dynamics as dyn
from .av_state import payload
from .conjecture import digest


@dataclass(frozen=True)
class Case:
    prefix: tuple
    after: dyn.Frame
    features: np.ndarray
    hits: np.ndarray
    dt: float
    period: float

    def keys(self):
        return tuple(f.pixels for f in (*self.prefix,self.after))


def windows(db,feed,through,since=0.):
    memory = dyn.Recurrence()
    rows = []
    seen = set()
    last = 0.
    chain = []
    for seq,entry in db.execute("""SELECT seq,body FROM audit WHERE kind='percept'
      AND seq<=? AND json_extract(body,'$.stream')=? ORDER BY seq""",(through,feed)):
        r = json.loads(entry)
        if r["index"]!=len(chain):
            raise ValueError("incomplete training feed")
        chain.append(r["digest"])
        if r["stage"] not in ("vision","skipped","unavailable"):
            continue
        data = payload(db,r)["data"]
        if data["kind"]!="vision":
            if data["worker"]=="vision":
                memory.clear(feed)
            continue
        frame = dyn.observed(feed,r["uid"],data)
        # During relay changes the two cameras may briefly see the same scene.
        if frame.at<=since:
            continue
        seen.add(frame.pixels)
        last = max(last,frame.at)
        prefix = memory.prefix(frame)
        if prefix and len(prefix)==dyn.STEPS:
            x,period = dyn.example(prefix)
            dt = math.log((frame.at-prefix[-1].at)/period)
            rows.append(Case(tuple(prefix),frame,x,dyn.target(prefix,frame),dt,period))
        memory.advance(frame,None)
    if not rows:
        raise ValueError("no complete visual histories in feed")
    return rows,seen,last,digest(chain)


def fit(cases,epochs=24,seed=37):
    # Long regular flashes ought not to erase all influence of rare changes.
    counts = Counter(c.keys() for c in cases)
    weights = torch.tensor([counts[c.keys()]**-.5 for c in cases])
    weights /= weights.mean()
    x = torch.from_numpy(np.stack([c.features for c in cases]))
    targets = torch.from_numpy(np.stack([c.hits for c in cases]))
    dt = torch.tensor([c.dt for c in cases])
    torch.manual_seed(seed)
    net = dyn.Predictor()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.003)
    losses = []
    for _ in range(epochs):
        total = 0.
        for batch in torch.randperm(len(cases)).split(96):
            optimizer.zero_grad(set_to_none=True)
            loss = (weights[batch]*dyn.loss(net,x[batch],targets[batch],dt[batch])).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())*len(batch)
        losses.append(round(total/len(cases),6))
    return net.eval(),[losses[0],losses[-1]]


def cycle(prefix):
    """A strong non-neural reference, including the two-state blink case."""
    keys = [f.pixels for f in prefix]
    for length in range(1,len(keys)//2+1):
        if keys[-length:]==keys[-2*length:-length]:
            return keys[-length]
    return "unseen"


@torch.inference_mode()
def report(net,cases,known):
    bins = defaultdict(list)
    for start in range(0,len(cases),256):
        part = cases[start:start+256]
        logits,tt = net(torch.from_numpy(np.stack([c.features for c in part])))
        for case,prob,t in zip(part,torch.softmax(logits,1).tolist(),tt.tolist(),strict=True):
            prefix,nxt = case.prefix,case.after
            probs = dyn.distribution(prefix,prob)
            actual = nxt.pixels if nxt.pixels in probs else "unseen"
            answer = max(probs,key=probs.get)
            stats = dict(correct=int(answer==actual),last=int(prefix[-1].pixels==actual),
                         two_back=int(prefix[-2].pixels==actual),cycle=int(cycle(prefix)==actual),
                         nll=-math.log(max(probs[actual],1.e-9)),
                         other_brier=(probs["unseen"]-int(actual=="unseen"))**2,
                         predicted_novel=int(answer=="unseen"),novel=int(actual=="unseen"),
                         log_time_error=abs(t-case.dt),median_log_error=abs(case.dt))
            bins["all"].append(stats)
            bins[nxt.view].append(stats)
            if known.isdisjoint(case.keys()):
                bins["entirely_new_pixels"].append(stats)
            elif nxt.pixels not in known:
                bins["new_target_mixed_prefix"].append(stats)
            else:
                bins["target_seen_in_training"].append(stats)
            if len(set(case.keys()[:-1]))==2 and all(
                    a.pixels==b.pixels for a,b in zip(prefix,prefix[2:])):
                bins["alternating"].append(stats)
            else:
                bins["not_alternating"].append(stats)
    return {k:dict(count=len(v),**{name:round(sum(e[name] for e in v)/len(v),6)
                                    for name in v[0]}) for k,v in sorted(bins.items())}


def run(state,train_feed,later_feed,through,output):
    if train_feed==later_feed or through<=0 or output.exists():
        raise ValueError("use different feeds and a new private destination")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    db = sqlite3.connect((state/"control.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)
    try:
        db.execute("BEGIN")
        if db.execute("SELECT MAX(seq) FROM audit").fetchone()[0]<through:
            raise ValueError("training cutoff beyond official history")
        train,known,until,provenance = windows(db,train_feed,through)
        evaluate,_,_,holdout = windows(db,later_feed,through,since=until)
    finally:
        db.close()
    net,losses = fit(train)
    meta = dict(schema=dyn.FORMAT,vision=dyn.VISION,source=provenance,
                views=",".join(sorted({row.after.view for row in train})),
                train_through=repr(until),cases=str(len(train)),procedure="gru-24-v1")
    with output.open("xb") as f:
        f.write(save(net.state_dict(),metadata=meta))
    checked,revision,_ = dyn.load(output)
    result = dict(parameters=sum(p.numel() for p in net.parameters()),revision=revision,
                  train=len(train),patterns=len({c.keys() for c in train}),pixels=len(known),
                  training_loss=losses,holdout=holdout,through=through,train_digest=provenance,
                  test=report(checked,evaluate,known))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state",type=Path)
    p.add_argument("train_feed")
    p.add_argument("later_feed")
    p.add_argument("through",type=int)
    p.add_argument("output",type=Path)
    run(**vars(p.parse_args()))
