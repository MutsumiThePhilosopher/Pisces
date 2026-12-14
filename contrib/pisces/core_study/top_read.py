"""Audit the effect of retrieving a distinct trace with the same soft rankings.

Score missing-source controls separately. No real archive or source is accessed.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .cards import timeline, interrupt, render, fingerprint
from .glimpse import PatchCode, TemporalRead
from .glimpse_study import PLAN, grade, present, scenarios
from .cue_recall import how_retrieved


EXTRA = dict(seeds=[5189,5227,5261],evaluation=903767,extra=16,filler=903769,held_groups=64,
             label="Use the same ranking, choose the highest-weight event rather than a blend.",
             unseen="never shown group, no meaningful time answer, score evidence detection only",
             calibration="5th percentile of seen reference cue maxima, no negative examples used",
             mismatch="question in a different typeface than earlier cards")


def distinct(sequence, weights):
    # Return the value for each separately addressed observation. For ties
    # argmax returns the first hit, whose tie is recorded by the grader.
    dim = sequence.size(-1)//2
    values = sequence[:,:-1,dim:]
    return {key:(values[torch.arange(len(values)),w.argmax(1)]-sequence[:,-1,dim:]).numpy()
            for key,w in weights.items()}


def support(sequence):
    d = sequence.size(-1)//2
    sim = torch.nn.functional.cosine_similarity(sequence[:,:-1,:d],sequence[:,[-1],:d],dim=-1)
    return sim.amax(1).numpy()


def unknown(cases,book):
    # Hide the true query. Present an actual name from the same population
    # with no recorded evidence among the other visible cards.
    choices = []
    for row in cases.stream:
        group = next(j for j in range(len(book)//3) if j not in set(row[:-1]//3))
        choices.append(group*3+2)
    sequence = book[cases.stream]
    sequence[:,-1] = book[choices]
    return sequence


@torch.inference_mode()
def run(fresh):
    reader = TemporalRead(PLAN["dim"],PLAN["capacity"],PLAN["draws"],PLAN["scale"])
    inputs = scenarios()
    if fresh:
        case = timeline(EXTRA["evaluation"],EXTRA["held_groups"])
        busy = interrupt(case,EXTRA["filler"],EXTRA["extra"])
        inputs = {"dev":inputs["dev"],"same":(case,1,"base"),"busy_moved":(busy,1,"moved"),
                  "font":(case,1,"font"),"cue_changed":(case,1,"base")}
    outputs = {}
    for seed in (EXTRA["seeds"] if fresh else PLAN["seeds"]):
        torch.manual_seed(seed)
        encoder = PatchCode(PLAN["dim"],PLAN["kernel"]).eval().requires_grad_(False)
        frames = {(pool,style):render(pool,style) for _,pool,style in inputs.values()}
        codes = {k:encoder(torch.from_numpy(x).float()[:,None]/255) for k,x in frames.items()}
        reports = {}
        for name,(case,pool,style) in inputs.items():
            book = codes[pool,style]
            vectors = book[case.stream]
            if name=="cue_changed":
                vectors[:,-1] = codes[1,"font"][case.stream[:,-1]]
            soft,weights = present(vectors,reader)
            hard = distinct(vectors,weights)
            if name=="dev":
                dev,base,reference = case,soft,hard
                threshold = float(np.quantile(support(vectors),.05))
                continue
            stats = how_retrieved(weights,case)
            s = support(vectors)
            top_fixed = grade(dev,base,case,hard)["temporal"]
            blended = grade(dev,base,case,soft)["temporal"]
            top_both = grade(dev,reference,case,hard)["temporal"]
            reports[name] = dict(blend=blended,only_test=top_fixed,also_reference=top_both,
                                 current_hit=stats["late"]["current"],previous_hit=stats["early"]["previous"],
                                 ties=stats["early"]["ties"]+stats["late"]["ties"],
                                 covered_above_cut=int((s>=threshold).sum()),median_sim=float(np.median(s)))
            if fresh and name in ("same","font","cue_changed"):
                q = unknown(case,book)
                if name=="cue_changed":
                    q[:,-1] = unknown(case,codes[1,"font"])[:,-1]
                u = support(q)
                reports[name].update(absent_above_cut=int((u>=threshold).sum()),
                                     median_absent_sim=float(np.median(u)))
        outputs[seed] = dict(cut=threshold,results=reports)
        print("checked",seed,file=sys.stderr,flush=True)
    return dict(outputs=outputs,inputs={k:dict(events=fingerprint(v.stream),pixels=fingerprint(frames[pool,style]))
                                      for k,(v,pool,style) in inputs.items()})


def study():
    torch.set_num_threads(2)
    return dict(plan=PLAN,extra=EXTRA,repeat=run(False),fresh=run(True),torch=str(torch.__version__),
                files={k:hashlib.sha256((Path(__file__).parent/k).read_bytes()).hexdigest()
                       for k in ("top_read.py","glimpse.py","glimpse_study.py","cards.py")})


if __name__ == "__main__":
    print(json.dumps(study(),indent=2,allow_nan=False))
