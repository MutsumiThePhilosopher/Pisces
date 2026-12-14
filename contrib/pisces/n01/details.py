"""A reversible, offline extra view: retrieve recent evidence, enlarge a title, or abstain.

We measure source choice, not the meaning of a message. Empirical forecasts
come from disjoint earlier runs. Only the grader and simulator see group ids.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from core_study import cards
from core_study.coverage_audit import zoom
from core_study.glimpse import PatchCode, TemporalRead
from core_study.glimpse_study import present
from core_study.top_read import support
from .epistemic import empirical


PROTOCOL = dict(reference_seed=908017,test_seed=908021,reference=960,held=480,seeds=[6043,6073,6101],
                missing=.25,returned=.7,unchanged=.2,k=80,cost=.15,
                ref_scales=[.86,.91,1.,1.,1.09,1.15],test_scales=[.88,1.,1.,1.11],
                hypotheses=["no matching title","both selected sources correct","other sources selected"],
                outcome="absent, identical or similarity quartile and agreement with first view",
                objective="correct or appropriately unknown 0, miss 1, false attribution 4, inspect .15",
                scores="retrieval of initial and latest evidence together, no interpretation of the time",
                estimator="nearest 80 earlier episodes. State IG only. No parameter IG.",
                primary="paired external cost difference vs never/always/matched frequency on the same held histories",
                observations="synthetic full-card luminance. No text labels. New held-out names and scales.")
COSTS = np.array([[0.,4.],[1.,0.],[1.,4.]])


@dataclass
class Glance:
    visible: np.ndarray
    chosen: np.ndarray


@dataclass
class Trial:
    history: torch.Tensor
    first: torch.Tensor
    detail: torch.Tensor
    available: np.ndarray
    actual: np.ndarray
    absent: np.ndarray
    scales: np.ndarray


def set_world(encoder,held,p=PROTOCOL):
    n = p["held"] if held else p["reference"]
    seed = p["test_seed"] if held else p["reference_seed"]
    pool = int(held)
    scale_set = p["test_scales"] if held else p["ref_scales"]
    rng = np.random.default_rng(seed+11)
    events = cards.timeline(seed,n)
    selected = 4*np.arange(n)+rng.integers(4,size=n)
    x = events.stream[selected]
    if len(set(map(tuple,x)))!=len(x):
        raise ValueError("repeated histories")
    first = (x[:,:-1]//3==x[:,[-1]]//3).argmax(1)
    correct = np.stack([first,events.index[selected]],1)
    absent = rng.random(n)<p["missing"]
    labels = x[:,-1].copy()
    for i in np.flatnonzero(absent):
        others = sorted(set(range(len(cards.GROUPS[pool])))-set(x[i]//3))
        labels[i] = rng.choice(others)*3+2
    sizes = rng.choice(scale_set,n)
    image = cards.render(pool,"base")
    table = {v:encoder(zoom(image,v)) for v in set(scale_set)}
    baseline = table[1.]
    cue = torch.stack([table[z][j] for z,j in zip(sizes,labels)])
    pulls = rng.random(n)
    details = torch.where(torch.from_numpy(pulls<p["returned"])[:,None],baseline[labels],cue)
    available = pulls<p["returned"]+p["unchanged"]
    return Trial(baseline[x[:,:-1]],cue,details,available,correct,absent,sizes)


def look(history,cue,reader):
    """Only physical features of the visible frames. No response, ids or score key."""
    seq = torch.cat([history,cue[:,None]],dim=1)
    _,weights = present(seq,reader)
    m = torch.nn.functional.cosine_similarity(history,cue[:,None,:],dim=-1)
    # Key-only scores are used for attention; the second measurement uses all features.
    features = np.column_stack([support(seq),m.topk(3,dim=1).values.numpy(),
                                *(weights[s].amax(1).numpy() for s in ("early","late"))])
    locations = np.stack([weights[k].argmax(1).numpy() for k in ("early","late")],axis=1)
    return Glance(features,locations)


def detail(trial,old,reader,bounds,*,repeat=False):
    """Inspecting yields only a second title or no view. Same inputs => same feedback."""
    visible = trial.first if repeat else trial.detail
    # A failed opening yields no new pixels. It cannot reveal a hidden title.
    actual = torch.where(torch.from_numpy(trial.available[:,None]),visible,trial.first)
    response = look(trial.history,actual,reader)
    same = (trial.first==actual).all(1).numpy()
    band = np.searchsorted(bounds,response.visible[:,0])
    agrees = (old.chosen==response.chosen).all(1)
    y = np.where(~trial.available,0,np.where(same,1,2+2*band+agrees))
    return response,y


def key(trial,view):
    correct = (view.chosen==trial.actual).all(1)
    return np.where(trial.absent,0,np.where(correct,1,2))


def losses(trial,old,new):
    before,after = key(trial,old),key(trial,new)
    return np.column_stack([COSTS[before],COSTS[after,1]])


def decide(ref,earlier,outcome,future,current):
    # No held-out state, response likelihood from the simulator or future success
    # is passed here. Earlier cases supply labels and per-branch outcomes.
    return empirical(current.visible,earlier.visible,key(ref,earlier),outcome,
                     losses(ref,earlier,future),COSTS,3,10,k=PROTOCOL["k"])


def interval(paired):
    rng = np.random.default_rng(8447)
    avg = rng.choice(paired,(2000,len(paired)),replace=True).mean(1)
    return [round(float(x),5) for x in [paired.mean(),*np.quantile(avg,[.025,.975])]]


def evaluate(estimate,test,current,response,y):
    n = len(test.absent)
    pre = estimate.direct
    contingent = estimate.conditional[np.arange(n),y]
    supported = estimate.probability[np.arange(n),y]>0
    # A non-response or literal duplicate cannot be counted as an independent observation.
    post = np.where((y>1)&supported,contingent,pre)
    cost = PROTOCOL["cost"]
    chosen = {"never":np.zeros(n,bool),"always":np.ones(n,bool),
              "task_only":estimate.choose(cost,0.),"efe":estimate.choose(cost)}
    loss = losses(test,current,response)
    report = {}
    external = {}
    for name,requests in chosen.items():
        action = np.where(requests,post,pre)
        penalty = loss[np.arange(n),action]
        total = penalty+requests*cost
        external[name] = total
        report[name] = dict(inspections=int(requests.sum()),informed_view=int((requests&(y>1)).sum()),
                            correct_evidence=int(((action!=0)&(penalty==0)).sum()),
                            correctly_unknown=int(((action==0)&test.absent).sum()),
                            missed=int((penalty==1).sum()),wrong=int((penalty==4).sum()),
                            false_match_absent=int(((penalty==4)&test.absent).sum()),
                            mean_cost=round(float(total.mean()),6))
        if name in ("task_only","efe"):
            # Expected cost of a uniform subset of the same size, not an optimized subset.
            same = (1.-requests.mean())*external["never"]+requests.mean()*external["always"]
            report[name]["difference"] = {k:interval(total-x) for k,x in
                (("never",external["never"]),("always",external["always"]),("matched_random",same))}
    true_state = key(test,current)
    return dict(n=n,missing=int(test.absent.sum()),scaled=int((test.scales!=1).sum()),results=report,
                estimates=dict(gain=float(estimate.gain.mean()),unsupported_outcomes=int((~supported).sum()),
                               prior_brier=float(((estimate.prior-np.eye(3)[true_state])**2).sum(1).mean())),
                difference_efe_task=interval(external["efe"]-external["task_only"]))


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    runs = {}
    for seed in PROTOCOL["seeds"]:
        torch.manual_seed(seed)
        encoder = PatchCode().eval().requires_grad_(False)
        reader = TemporalRead()
        ref = set_world(encoder,False)
        test = set_world(encoder,True)
        earlier = look(ref.history,ref.first,reader)
        bounds = np.quantile(earlier.visible[:,0],[.25,.5,.75])
        future,y0 = detail(ref,earlier,reader,bounds)
        current = look(test.history,test.first,reader)
        sealed = decide(ref,earlier,y0,future,current)
        output = {}
        for name in ("normal","detail_stopped_helping"):
            again,y = detail(test,current,reader,bounds,repeat=name!="normal")
            output[name] = evaluate(sealed,test,current,again,y)
        runs[seed] = output
    return dict(protocol=PROTOCOL,results=runs,
                files={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest()
                       for f in ("epistemic.py","details.py","../core_study/glimpse.py","../core_study/cards.py")},
                intervals="mean and paired percentile 95% CI for a fixed model. Shared test backgrounds across seeds.")


if __name__=="__main__":
    print(json.dumps(run(),allow_nan=False,indent=2))
