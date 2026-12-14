"""Hold-out visual recall study, using no gradient updates or labelled object cues."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

from . import cards
from .cue_recall import how_retrieved, score
from .frozen_probe import read
from .glimpse import PatchCode, TemporalRead


PLAN = dict(seeds=[4903,4919,4931], reference=841219, evaluation=841321, filler=841391,
            reference_groups=96,test_groups=64,distractors=16,dim=64,capacity=32,kernel=13,
            draws=4,scale=24.,decay_half_life=4.,updates=0,
            readers="content average, fixed elapsed discount, first and last of four matching draws",
            key="64 linear spatial responses",value="64 spatial or 64 pooled convolutional responses",
            primary="both current and earlier facts correct in all four variants of each background",
            readout="two reference means for each read, shared across all names",
            status="untrained independent short-memory alternative, no live actions")


def scenarios():
    dev = cards.timeline(PLAN["reference"],PLAN["reference_groups"])
    case = cards.timeline(PLAN["evaluation"],PLAN["test_groups"])
    busy = cards.interrupt(case,PLAN["filler"],PLAN["distractors"])
    inputs = {"dev":(dev,0,"base"),"fresh":(case,1,"base"),
              "busy":(busy,1,"base"),"moved":(case,1,"moved"),
              "busy_moved":(busy,1,"moved"),"font":(case,1,"font")}
    if set(map(tuple,dev.stream)) & set(map(tuple,case.stream)):
        raise ValueError("overlap")
    for sample in (dev,case,busy):
        if len(set(map(tuple,sample.stream)))!=len(sample.stream):
            raise ValueError("duplicate")
    return inputs


@torch.inference_mode()
def present(sequence, reader):
    """The current observation is the cue. Only earlier ones can be recalled."""
    b = len(sequence)
    memory = reader.initial(sequence)
    observed = torch.ones(b,dtype=torch.bool)
    for visible in sequence[:,:-1].unbind(1):
        memory = reader.append(memory,visible,observed)
    cue = sequence[:,-1]
    rec = reader(memory,cue)
    base = cue[:,reader.dim:]
    predictions = {"early":rec.early-base,"late":rec.late-base,"average":rec.average-base}
    weights = {k:w for k,w in zip(("early","average","late"),rec.weights.unbind(1))}
    age = torch.arange(reader.capacity-1,-1,-1)
    adjust = (-np.log(2.)*age/PLAN["decay_half_life"]).exp()
    for name,coef in (("decay",adjust),("early_decay",adjust.flip(0))):
        w = weights["average"]*coef[None]
        weights[name] = w/w.sum(1,keepdim=True)
        predictions[name] = torch.einsum("bn,bnd->bd",weights[name],memory.entries[:,:,reader.dim:])-base
    # For grading only, align weight columns with the available prefix.
    return ({k:v.numpy() for k,v in predictions.items()},
            {k:v[:,-(sequence.size(1)-1):] for k,v in weights.items()})


def grade(dev, ref, case, features):
    def decode(arm, target):
        return read(ref[arm],target,np.zeros(len(target)),features[arm],np.zeros(len(case.after)))
    out = {}
    for name, late, early in (("temporal","late","early"),("decay","decay","early_decay"),
                               ("average","average","average")):
        new = decode(late,dev.after)
        old = decode(early,dev.before)
        both = (new==case.after)&(old==case.before)
        diff = new!=old
        changed = case.after!=case.before
        out[name] = dict(current=score(new,case),earlier=int((old==case.before).sum()),
                         both=int(both.sum()),full_groups=int(both.reshape(-1,4).all(1).sum()),
                         altered=int(diff[changed].sum()),false_alarm=int(diff[~changed].sum()))
    return out


@torch.inference_mode()
def study():
    torch.set_num_threads(2)
    tests = scenarios()
    cache = {(pool,style):cards.render(pool,style) for _,pool,style in tests.values()}
    output = {}
    for seed in PLAN["seeds"]:
        torch.manual_seed(seed)
        dim = PLAN["dim"]
        encoder = PatchCode(dim,PLAN["kernel"]).eval().requires_grad_(False)
        linear = torch.nn.Linear(40*128,dim,bias=False).eval().requires_grad_(False)
        reader = TemporalRead(dim,PLAN["capacity"],PLAN["draws"],PLAN["scale"])
        codes = {}
        for key,frames in cache.items():
            gray = torch.from_numpy(frames).float()[:,None]/255
            code = encoder(gray)
            flat = torch.nn.functional.adaptive_avg_pool2d(gray,(40,128)).flatten(1)
            codes[key] = {"local":code, "position":torch.cat([code[:,:dim],linear(flat)],dim=-1)}
        references = {}
        reports = {}
        for condition,(sample,pool,layout) in tests.items():
            trial = {}
            for mode,book in codes[pool,layout].items():
                # Nothing except a batch of anonymous projected image sequences goes in.
                features,weights = present(book[sample.stream],reader)
                if condition=="dev":
                    references[mode] = features
                    continue
                trial[mode] = grade(tests["dev"][0],references[mode],sample,features)
                if mode=="local":
                    trial["retrieval"] = how_retrieved(weights,sample)
            if condition!="dev":
                reports[condition] = trial
        output[seed] = reports
        print("checked",seed,file=sys.stderr,flush=True)
    return dict(plan=PLAN,results=output,torch=str(torch.__version__),
                bytes_per_bank=PLAN["capacity"]*(8*PLAN["dim"]+1),
                inputs={k:dict(events=cards.fingerprint(p.stream),pixels=cards.fingerprint(cache[pool,style]))
                        for k,(p,pool,style) in tests.items()},
                files={k:hashlib.sha256((Path(__file__).parent/k).read_bytes()).hexdigest()
                       for k in ("glimpse.py","glimpse_study.py","cue_recall.py","cards.py","frozen_probe.py")})


if __name__ == "__main__":
    print(json.dumps(study(),indent=2,allow_nan=False))
