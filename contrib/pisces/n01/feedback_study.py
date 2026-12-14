"""Rehearse changes in a tool over repeated independent probes.

Each simulated user history is a new background. Only trust in a tool may
persist across probes, with measured waiting and separate simulated gaps.
This is a controlled transfer test rather than a real lifetime transcript.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
import time

import numpy as np
import torch

from .backbone import file_id,resources
from .consult import Cost,expected,plan
from .consult_fit import restore
from .consult_score import interval
from .event_fit import load_model
from .feedback import Disclosure,Feedback,estimates
from .recheck import Decoder,judgments
from .semantic import read_file
from .service import Route,Status,generate


MODES = ("frozen","scalar","matrix","other_tool","lagged")
PHASES = ("normal","delayed_sync","local_repaired")


@torch.no_grad()
def prepare(decoder,policy,cases,cost):
    current = decoder.receive(cases)
    view = current.view
    model = decoder.model
    q = decoder.queries[[decoder.index[c.window.question] for c in cases]]
    query = model.questions(q[:,-model.c.rank:])
    _,_,action = judgments(model,current.context)
    beliefs = expected(policy(view),view)
    choices = plan(beliefs,view.permitted,cost)
    return (estimates(beliefs,choices,view.permitted,cost),query.numpy(),view.time[:,2].numpy(),
            action.numpy(),choices.route.numpy(),choices.adopt_if_changed.numpy())


def disclose(case,ticket,baseline,read):
    """Only this sandbox can obtain the selected visible response."""
    reply = case.execute(Route(ticket.route))
    option = read(reply.text) if reply.status==Status.RETURNED else baseline
    revise = bool(ticket.adopt and option!=baseline)
    chosen = option if revise else baseline
    receipt,ok = case.open_page(chosen)
    public = Disclosure(reply.status,revise,receipt["opened"],receipt["rows"] if receipt["opened"] else None)
    return public,reply.elapsed,ok


def replay(cases,prepared,read,mode,cost,spacing,gate,half_life):
    stats,query,age,original,initial_routes,adopt = prepared
    memo = Feedback(query.shape[1],mode,gate,half_life)
    rows = []
    for i,case in enumerate(cases):
        memo.age(float(spacing[i]))
        ticket = memo.propose(stats,i,query[i],age[i])
        if mode=="frozen" and (ticket.route!=int(initial_routes[i]) or
                (ticket.route and ticket.adopt!=bool(adopt[i,ticket.route-1]))):
            raise ValueError("base controller drift")
        observation,elapsed,final = disclose(case,ticket,int(original[i]),read)
        memo.age(elapsed)
        before = memo.updates
        memo.settle(ticket,observation)
        # The scorer alone sees unchosen outcomes, after writeback.
        _,base = case.open_page(int(original[i]))
        evidence = observation.replacement_evidence()
        fee = (cost.press[ticket.route-1] if ticket.route else 0.)+elapsed*cost.delay
        rows.append([1-final+fee,final,ticket.route>0,ticket.route==1,ticket.route==2,
                     final and not base,base and not final,memo.updates-before,
                     observation.switched,observation.switched and evidence is None,
                     ticket.route!=int(initial_routes[i]),0 if evidence is None else (evidence-ticket.estimated)**2,
                     evidence is not None])
    return np.asarray(rows,dtype=float),memo.memory.f.nbytes


def report(blocks,baseline):
    flat = blocks.reshape(-1,blocks.shape[-1])
    savings = (baseline[:,:,0]-blocks[:,:,0]).mean(1)
    return dict(n=len(flat),average_loss=float(flat[:,0].mean()),correct=int(flat[:,1].sum()),
                checks=int(flat[:,2].sum()),local=int(flat[:,3].sum()),refresh=int(flat[:,4].sum()),
                saved=int(flat[:,5].sum()),harm=int(flat[:,6].sum()),writes=int(flat[:,7].sum()),
                switched=int(flat[:,8].sum()),no_grounding=int(flat[:,9].sum()),changed_route=int(flat[:,10].sum()),
                selective_brier=float(flat[:,11].sum()/max(1,flat[:,12].sum())),
                savings=interval(torch.from_numpy(savings))|{"unit":"independent simulated service trace"})


def study(decoder,policy,seed,traces,length,gate,half_life,cost=Cost()):
    if traces<2 or length<1:
        raise ValueError("not enough histories")
    rows = {m:[] for m in MODES}
    sizes = {}
    for j in range(traces):
        rng = Random(seed+908357*j)
        cases = []
        for phase in PHASES:
            cases.extend(generate("dev",rng.randrange(1<<30),length,phase))
        # About six checks in a day of active use, with an overnight gap.
        spacing = [rng.randrange(1800,7200) if i%6 else rng.randrange(39600,61200) for i in range(len(cases))]
        prepared = prepare(decoder,policy,cases,cost)
        lookup = {}
        def inspect(line):
            # Lazy, frozen development encoding of a currently visible text.
            # A result depends only on its exact text, never the previous decision.
            if line not in lookup:
                z = decoder.read_return([line])
                lookup[line] = int(judgments(decoder.model,z)[-1].item())
            return lookup[line]
        for mode in MODES:
            values,size = replay(cases,prepared,inspect,mode,cost,spacing,gate,half_life)
            sizes[mode] = size
            rows[mode].append(values)
    curves = {k:np.stack(v) for k,v in rows.items()}
    summary = {}
    windows = {"all":slice(None)}
    for j,p in enumerate(PHASES):
        windows[p] = slice(j*length,(j+1)*length)
        windows[p+"_early"] = slice(j*length,j*length+max(1,length//4))
        windows[p+"_late"] = slice((j+1)*length-max(1,length//4),(j+1)*length)
    for phase,index in windows.items():
        group = {k:v[:,index,:] for k,v in curves.items()}
        summary[phase] = {k:report(v,group["frozen"]) for k,v in group.items()}
        delta = (group["scalar"][:,:,0]-group["matrix"][:,:,0]).mean(1)
        summary[phase]["matrix"]["vs_scalar"] = interval(torch.from_numpy(delta))|{
            "unit":"independent simulated service trace"}
    return dict(phases=summary,memory_bytes=sizes,
                detail="Positive savings favor the named model. Paired by trace. Brier only on observed, selected pages.")


def run(args):
    torch.set_num_threads(args.threads)
    now = time.perf_counter()
    data = read_file(args.development,"dev")
    net,base = load_model(args.resolver,data.revision)
    if base["dev_sha256"]!=file_id(args.development):
        raise ValueError("incompatible development corpus")
    decoder = Decoder(net,data)
    policy,spec = restore(args.prediction,args.resolver)
    result = study(decoder,policy,args.seed,args.traces,args.length,args.gate,args.half_life)
    return dict(sources={s:file_id(Path(__file__).with_name(s+".py")) for s in
                         ("feedback","feedback_study","plastic","service","consult","recheck")},
                data=file_id(args.development),resolver=file_id(args.resolver),policy=file_id(args.prediction),
                seed=args.seed,traces=args.traces,length=args.length,gate=args.gate,half_life=args.half_life,
                seconds=time.perf_counter()-now,resources=resources(),cost=asdict(Cost()),**result)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for name in ("resolver","prediction","development"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--seed",type=int,default=918371)
    cli.add_argument("--traces",type=int,default=24)
    cli.add_argument("--length",type=int,default=48)
    cli.add_argument("--gate",type=float,default=.22)
    cli.add_argument("--half-life",type=float,default=172800.)
    cli.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
