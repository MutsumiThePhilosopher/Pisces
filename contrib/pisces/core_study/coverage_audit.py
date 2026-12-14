"""Does visual memory return any evidence when a matching group was never seen?"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import cards
from .glimpse import PatchCode, TemporalRead
from .glimpse_study import PLAN, present, grade
from .top_read import distinct, support


SETTINGS = dict(held=903991,groups=64,other=904007,scales=[1.,.88,1.11],quantile=.05,
                seeds=[5323,5381,5419],updates=0,
                location="top left anchor, final group name only",
                scoring="one absent group per held background, same query for all four factual variants",
                condition="question shown at a different size from the visible history",
                primary="full groups correct and above positive-only reference similarity cutoff",
                rows="256 decisions, 64 independent underlying backgrounds per condition, shared across seeds")


def zoom(images,factor):
    x = torch.from_numpy(images).float()[:,None]/255
    if factor==1.:
        return x
    _,_,h,w = x.size()
    reduced = F.interpolate(x,size=(round(h*factor),round(w*factor)),mode="bilinear",
                            align_corners=False,antialias=True)
    return F.pad(reduced,(0,max(0,w-reduced.shape[-1]),0,max(0,h-reduced.shape[-2])))[:,:,:h,:w].contiguous()


def missing(plan,seed):
    rng = np.random.default_rng(seed)
    options = []
    for row in plan.stream[::4]:
        others = sorted(set(range(len(cards.GROUPS[1])))-set(row//3))
        options.extend([int(rng.choice(others))*3+2]*4)
    return np.array(options)


def disclose():
    a,b = (cards.render(1,k) for k in ("base","font"))
    return dict(header_changed_pixels=int((a[2::3]!=b[2::3]).sum()),
                card_changed_pixels=int((a!=b).sum()),
                earlier_title_control_valid=bool(np.all((a[2::3]!=b[2::3]).any((1,2)))))


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    base = cards.timeline(PLAN["reference"],PLAN["reference_groups"])
    trial = cards.timeline(SETTINGS["held"],SETTINGS["groups"])
    absent = missing(trial,SETTINGS["other"])
    if np.any(trial.stream//3==absent[:,None]//3):
        raise RuntimeError("negative query in history")
    ref_pixels = zoom(cards.render(0,"base"),1.)
    source = cards.render(1,"base")
    views = {x:zoom(source,x) for x in SETTINGS["scales"]}
    changed = {x:(v[2::3]!=views[1.0][2::3]).flatten(1).sum(1).tolist() for x,v in views.items()}
    if any(min(v)<=0 for k,v in changed.items() if k!=1.):
        raise RuntimeError("inactive size control")
    reports = {}
    for seed in SETTINGS["seeds"]:
        torch.manual_seed(seed)
        model = PatchCode().eval().requires_grad_(False)
        reader = TemporalRead()
        dev = model(ref_pixels)[base.stream]
        ref = distinct(dev,present(dev,reader)[1])
        cutoff = float(np.quantile(support(dev),SETTINGS["quantile"]))
        original = model(views[1.])[trial.stream]
        scores = {}
        for scale,images in views.items():
            book = model(images)
            seq = original.clone()
            seq[:,-1] = book[trial.stream[:,-1]]
            keys = present(seq,reader)[1]
            hard = distinct(seq,keys)
            known = support(seq)
            unseen = original.clone()
            unseen[:,-1] = book[absent]
            guessed = support(unseen)
            accepted = known>=cutoff
            early = keys["early"].argmax(-1).numpy()
            late = keys["late"].argmax(-1).numpy()
            first_event = (trial.stream[:,:-1]//3==trial.stream[:,[-1]]//3).argmax(1)
            correct_pair = (early==first_event)&(late==trial.index)
            from .frozen_probe import read
            def decode(part,truth):
                return read(ref[part],truth,np.zeros(len(truth)),hard[part],np.zeros(len(trial.after)))
            old,current = decode("early",base.before),decode("late",base.after)
            correct = (old==trial.before)&(current==trial.after)
            counters = grade(base,ref,trial,hard)["temporal"]
            if int(correct.sum())!=counters["both"]:
                raise ValueError("scoring disagreement")
            scores[scale] = dict(facts=counters,correct_sources=int(correct_pair.sum()),
                                 source_above_cut=int(accepted.sum()),
                                 both_correct_accepted=int((correct&accepted).sum()),
                                 groups_accepted_correct=int((correct&accepted).reshape(-1,4).all(1).sum()),
                                 wrong_among_accepted=int((~correct&accepted).sum()),
                                 absent_above_cut=int((guessed>=cutoff).sum()),
                                 wrong_source_accepted=int((~correct_pair&accepted).sum()),
                                 medians=[float(np.median(y)) for y in (known,guessed)])
        reports[seed] = dict(cutoff=cutoff,scores=scores)
    return dict(plan=SETTINGS,scaling_pixels_changed=changed,earlier=disclose(),results=reports,
                hashes={x:cards.fingerprint(v.numpy()) for x,v in views.items()},
                sources={p:hashlib.sha256((Path(__file__).parent/p).read_bytes()).hexdigest()
                         for p in ("coverage_audit.py","top_read.py","glimpse.py","cards.py")},
                torch=str(torch.__version__))


if __name__ == "__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
