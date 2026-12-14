"""Can fast reliability updates recover from temporarily unhelpful detail views?

Only *exposure* to a visibly different result is learned during the episode.
Time is synthetic, one second per opportunity. Source correctness is hidden
until independent evaluation. No improvement is inferred from a new pixel alone.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from core_study.glimpse import PatchCode,TemporalRead
from .details import PROTOCOL,decide,detail,look,losses,set_world
from .plastic import Matrix


STUDY = dict(model_seeds=[6521,6529,6551],episode_seeds=[934001,934017,934061,934091],
             seconds_per_occasion=1,stage=240,half_life=48.,write_strength=.25,
             contexts="bias plus 6 standardized visible similarity measures scaled by .25",
             changes="ordinary, detail returns unchanged content, ordinary again. Original pace and names hidden.",
             control="continuous ordinary operation using identical images",
             objective="minimize realized external task loss plus inspection cost",
             primary="compare paired cost vs frozen and a scalar moving estimate during each stage",
             limitations="no gradients, fixed gates, no autonomous problem generation. Repeated backgrounds across arms.")


def select(estimate,visible,reference,y_provider,mode):
    """y_provider(i) is called only AFTER deciding to inspect. No scoring truth."""
    n = len(estimate.direct)
    standard = (visible-reference.mean(0))/np.maximum(reference.std(0),1.e-6)
    x = np.column_stack([np.ones(n),.25*standard])
    if mode in ("scalar","frozen"):
        x = x[:,:1]
    memory = Matrix(1,x.shape[1],1)
    p0 = estimate.probability[:,2:].sum(1)
    reduction = np.maximum(estimate.direct_loss-estimate.after_loss,0)
    on_new = np.divide(reduction,p0,out=np.zeros_like(reduction),where=p0>0)
    rate,actions,asked,novel = np.zeros(n),estimate.direct.copy(),np.zeros(n,bool),np.zeros(n,bool)
    for i in range(n):
        memory.advance(STUDY["seconds_per_occasion"],STUDY["half_life"])
        cue = x[i:i+1]
        rate[i] = np.clip(p0[i]+memory.read(cue).item(),0.,1.)
        if rate[i]*on_new[i]<=PROTOCOL["cost"]:
            continue
        asked[i] = True
        y = y_provider(i)
        novel[i] = y>1
        if novel[i] and estimate.probability[i,y]>0:
            actions[i] = estimate.conditional[i,y]
        if mode!="frozen":
            memory.feedback(cue,[[int(novel[i])-p0[i]]],STUDY["write_strength"])
    return actions,asked,novel,rate


def grade(estimate,reference,trial,current,new,signal,mode):
    action,asked,novel,rate = select(estimate,current.visible,reference.visible,signal.__getitem__,mode)
    penalties = losses(trial,current,new)[np.arange(len(action)),action]
    costs = penalties+asked*PROTOCOL["cost"]
    # Brier score on all counterfactual returns for evaluation only.
    metrics = {"asked":asked,"changed_view":novel,"found":(action>0)&(penalties==0),"missed":penalties==1,
               "false":penalties==4,"cost":costs,"brier":(rate-(signal>1))**2}
    return {k:v.reshape(3,-1).sum(1).tolist() for k,v in metrics.items()}


def aggregate(rows):
    total = {}
    for mode in ("frozen","scalar","context"):
        stats = [r[mode] for r in rows]
        summary = {}
        for metric in stats[0]:
            x = np.array([s[metric] for s in stats])
            summary[metric] = (x/STUDY["stage"]).mean(0).round(5).tolist()
        total[mode] = summary
    for a,b in (("context","frozen"),("scalar","frozen"),("context","scalar")):
        d = np.array([np.subtract(r[a]["cost"],r[b]["cost"]) for r in rows])/STUDY["stage"]
        total[a+" minus "+b] = dict(mean=d.mean(0).round(5).tolist(),fewer=(d<0).sum(0).tolist(),
                                    same=(d==0).sum(0).tolist(),more=(d>0).sum(0).tolist())
    return total


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    conditions = {"stable":[],"temporary_failure":[]}
    cases = []
    for seed in STUDY["model_seeds"]:
        torch.manual_seed(seed)
        reader = TemporalRead()
        encoder = PatchCode().eval().requires_grad_(False)
        ref = set_world(encoder,False)
        past = look(ref.history,ref.first,reader)
        bounds = np.quantile(past.visible[:,0],[.25,.5,.75])
        second,observable = detail(ref,past,reader,bounds)
        for seed2 in STUDY["episode_seeds"]:
            config = dict(PROTOCOL,held=3*STUDY["stage"],test_seed=seed2)
            trial = set_world(encoder,True,config)
            current = look(trial.history,trial.first,reader)
            fixed = decide(ref,past,observable,second,current)
            cases.append([seed,seed2])
            for name,records in conditions.items():
                if name=="temporary_failure":
                    section = slice(STUDY["stage"],2*STUDY["stage"])
                    trial.detail[section] = trial.first[section]
                extra,y = detail(trial,current,reader,bounds)
                records.append({k:grade(fixed,past,trial,current,extra,y,k)
                                for k in ("frozen","scalar","context")})
    return dict(protocol=STUDY,base=PROTOCOL,order=cases,results=conditions,
                summary={name:aggregate(rows) for name,rows in conditions.items()},
                unit="per opportunity by stage. Twelve model-seed x episode-seed combinations, four independent streams.",
                source={k:hashlib.sha256((Path(__file__).parent/k).read_bytes()).hexdigest()
                        for k in ("plastic.py","epistemic.py","tool_shift.py","details.py")})


if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
