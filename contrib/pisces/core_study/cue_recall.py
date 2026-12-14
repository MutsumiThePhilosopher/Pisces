"""A causal comparison of two memory reads on the same projected images.

Every row is independent, all histories have fixed-length *visible* glimpses.
No part of the reader receives a topic index, semantic timestamp or answer.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from . import cards
from .frozen_probe import Core, checksum, collect, encoder_weights, read


PROTOCOL = dict(seeds=[4021,4051,4099],development=800207,held=801097,interruption=801113,
                reference_backgrounds=96,test_backgrounds=64,extra=16,storage=32,
                active=4,updates=0,scale=24.,half_life=4.,
                main="current fact correct under all four combinations of old and current values",
                setting="entire rendered card, text on a blank background, final cue only",
                readout="one class-mean contrast shared across groups, only from reference cases",
                metrics="retrieval mass and top index graded against facts after inference",
                status="designed comparison, synthetic pixels and fixed random projections")


def corpus():
    p = PROTOCOL
    ref = cards.timeline(p["development"],p["reference_backgrounds"])
    fresh = cards.timeline(p["held"],p["test_backgrounds"])
    busy = cards.interrupt(fresh,p["interruption"],p["extra"])
    for d in (ref,fresh,busy):
        if len(set(map(tuple,d.stream)))!=len(d.stream):
            raise ValueError("duplicate test")
        if not np.all(d.stream[::4,-1]==d.stream[3::4,-1]):
            raise ValueError("changed cue")
        if np.any((d.stream[::2]!=d.stream[1::2]).sum(1)!=1):
            raise ValueError("confirmation comparison altered unrelated history")
    if set(map(tuple,ref.stream)) & set(map(tuple,fresh.stream)):
        raise ValueError("reference overlap")
    base = cards.render(0,"base")
    held = cards.render(1,"base")
    # Test images for the same history under a change of location or font.
    return {"ref":(ref,base),"same_format":(fresh,base),"new_groups":(fresh,held),
            "interruption":(busy,held),"moved":(fresh,cards.render(1,"moved")),
            "font":(fresh,cards.render(1,"font"))}


@torch.inference_mode()
def recent(history, cue, size=32):
    """A separate FIFO with one projected image per row, no content extraction."""
    if not history.size(1) or size<1:
        raise ValueError("empty history")
    images = history[:,-size:]
    age = torch.arange(images.size(1)-1,-1,-1,device=images.device).to(cue)
    content = F.cosine_similarity(images,cue[:,None,:],dim=-1)
    match = PROTOCOL["scale"]*content
    age_bias = -np.log(2.)*age/PROTOCOL["half_life"]
    logits = {"mean":torch.zeros_like(content),"match":match,
              "age":age_bias[None].expand_as(match),"match_age":match+age_bias}
    attention = {key:x.softmax(-1) for key,x in logits.items()}
    weights = F.one_hot(torch.full((len(images),),images.size(1)-1,dtype=torch.long,device=images.device),
                        images.size(1)).to(images)
    attention["last"] = weights
    out = {"cue":cue}
    for name,a in attention.items():
        image = torch.einsum("bn,bnd->bd",a,images)
        out[name] = image
        out[name+"_change"] = image-cue
    return out,attention


def score(guess, plan):
    ok = guess==plan.after
    kept = plan.after==plan.before
    return dict(decisions=int(ok.sum()), confirmations=int(ok[kept].sum()), corrections=int(ok[~kept].sum()),
                pairs=int(ok.reshape(-1,2).all(1).sum()), groups=int(ok.reshape(-1,4).all(1).sum()),
                flips_for_old_only=int((guess.reshape(-1,2,2)[:,0]!=guess.reshape(-1,2,2)[:,1]).sum()))


def how_retrieved(attention, plan):
    result = {}
    for name,weights in attention.items():
        a = weights.numpy()
        offset = plan.stream.shape[1]-1-a.shape[1]
        selected = a.argmax(-1)+offset
        old = (plan.stream[:,:-1]//3==plan.stream[:,[-1]]//3).argmax(1)
        true = plan.index-offset
        available = true>=0
        row = np.where(available)[0]
        mass = float(a[row,true[row]].sum()/len(true))
        unique = (a==a.max(1,keepdims=True)).sum(1)==1
        result[name] = dict(in_window=int(available.sum()),current=int(((selected==plan.index)&unique).sum()),
                            previous=int(((selected==old)&unique).sum()),current_mass=round(mass,6),
                            ties=int((~unique).sum()))
    return result


def feature_sets(net, examples, bank, options):
    # Row order in the bank is arbitrary. The history itself is a sequence of vectors.
    projected = bank[examples.stream]
    cues,att = recent(projected[:,:-1],projected[:,-1],PROTOCOL["storage"])
    from types import SimpleNamespace
    blind = SimpleNamespace(histories=examples.stream)
    hidden = collect(net,blind,bank,options)
    combined = {"core_"+k:v for k,v in hidden.items()}
    combined.update({k:v.numpy() for k,v in cues.items()})
    return combined, how_retrieved(att,examples)


def report():
    torch.set_num_threads(2)
    batches = corpus()
    ref, _ = batches["ref"]
    result = {}
    for seed in PROTOCOL["seeds"]:
        torch.manual_seed(seed)
        net = Core().eval().requires_grad_(False)
        original = checksum(net)
        options = encoder_weights(net,seed)[1]
        table = {}
        for key,(part,images) in batches.items():
            bank = torch.from_numpy(cards.project(images,seed+62000))
            outcomes, retrieval = feature_sets(net,part,bank,options)
            if key=="ref":
                reference = outcomes
                continue
            # Group ids are hidden. Both vector arguments are constants.
            labels = {k:read(reference[k],ref.after,np.zeros_like(ref.after),x,
                             np.zeros(len(x),dtype=int)) for k,x in outcomes.items()}
            table[key] = dict(scores={k:score(y,part) for k,y in labels.items()}, retrieval=retrieval)
        if original!=checksum(net):
            raise RuntimeError("weight drift")
        result[seed] = dict(fingerprint=original, tests=table)
        print("checked",seed,file=sys.stderr,flush=True)
    hashes = {k:dict(events=cards.fingerprint(v.stream),pixels=cards.fingerprint(im))
              for k,(v,im) in batches.items()}
    files = ("network.py","cards.py","frozen_probe.py","cue_recall.py","../glyph_raster.py")
    return dict(protocol=PROTOCOL, results=result, inputs=hashes, torch=str(torch.__version__),
                software={k:hashlib.sha256((Path(__file__).parent/k).read_bytes()).hexdigest() for k in files})


if __name__ == "__main__":
    print(json.dumps(report(),indent=2,allow_nan=False))
