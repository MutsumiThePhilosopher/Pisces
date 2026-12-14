"""Distil the frozen, structured event capability with a fixed decoder.

All variants share the trained resolver. No score here concerns the large
model's open-vocabulary language generation. Development data may evaluate
mixed service, but the independent inference path uses no late teacher.
"""
import argparse
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch

from . import familiar,lexicon,lessons
from .backbone import file_id,resources
from .encounters import pool
from .event_data import evaluation,pack
from .event_fit import load_model,losses
from .event_score import Outcome,score
from .familiar import Local,small_inputs,route,state_input,anchored,distribution_loss
from .semantic import read_file


def sources():
    return {name:file_id(Path(__file__).with_name(name+".py")) for name in
            ("lexicon","familiar","familiar_fit","lessons","slate","event_data")}


def prepare(teacher,features,tokenizer,split):
    tokens = lexicon.encode(tokenizer,features.lines)
    count = len(pool(split)[0])
    kind = torch.arange(len(tokens))>=count
    golden = torch.cat((teacher.memory.project(features.rows[:count]),
                        teacher.memory.project(features.rows[count:],True)))
    return tokens,kind,golden


def restore(path,table,resolver):
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["protocol"])
    if (meta["table"]!=file_id(table) or meta["resolver"]!=file_id(resolver) or
            meta["sources"]["familiar"]!=file_id(familiar.__file__) or
            meta["sources"]["lexicon"]!=file_id(lexicon.__file__)):
        raise ValueError("different interpreting weights")
    decoder,_ = load_model(resolver,meta["revision"])
    local = Local(decoder.c,meta["width"])
    local.load_state_dict(load_file(str(path)),strict=True)
    return local.eval().requires_grad_(False),decoder,meta


def sample_training(data,rows,lex,encoder,teacher,objective,generator):
    active,kind,reference = data
    ids,inverse = torch.unique(torch.cat((rows.index.clamp_min(0),rows.question),1),return_inverse=True)
    ref = reference[ids]
    lens = (active[ids]>=0).sum(1)
    x = small_inputs(encoder,lex,active[ids,:int(lens.max())],kind[ids])
    r = rows._replace(index=inverse[:,:rows.index.size(1)].masked_fill(rows.index<0,-1),
                      question=inverse[:,rows.index.size(1):])
    mode = "alternating" if objective=="mixed" and torch.rand((),generator=generator)<.5 else "independent"
    result = teacher(*route(teacher,x,ref,r,mode,generator))
    hard = losses(result,rows).sum()
    if objective=="outcome":
        return hard,dict(hard=hard.detach())
    with torch.no_grad():
        target = teacher(*state_input(teacher,ref,r))
    soft = distribution_loss(result,target)
    coord = anchored(teacher,x,ref)
    if objective=="teacher":
        total = soft+2.*coord
    elif objective=="paired":
        total = hard+.5*soft
    elif objective=="anchored" or objective=="mixed":
        total = hard+.5*soft+2.*coord
    else:
        raise ValueError("unknown objective")
    return total,dict(hard=hard.detach(),soft=soft.detach(),coord=coord.detach())


@torch.no_grad()
def examine(local,teacher,lex,features,tokenizer,split,seed,pairs,all_arms):
    designs = list(evaluation(split,seed,pairs))
    data = pack(designs,features.index,teacher.c.slots)
    tokens,kind,reference = prepare(teacher,features,tokenizer,split)
    x = small_inputs(local,lex,tokens,kind)
    small_keys,_ = teacher.unpack(x)
    large_keys,_ = teacher.unpack(reference)
    similarity = (large_keys*small_keys).sum(-1).mean(0)
    results = {}
    rng = torch.Generator().manual_seed(seed+7)
    orders = ["independent","all_large","small_question","small_history","alternating"]
    if all_arms:
        orders += ["permuted","cut_time","cut_similarity","zero","twin"]
    for mode in orders:
        flags = {}
        if mode=="permuted":
            random = small_inputs(local,lex,tokens,kind,True)
            state,q = state_input(teacher,random,data)
        elif mode in ("cut_time","cut_similarity","zero","twin"):
            state,q = state_input(teacher,x,data)
            if mode=="zero":
                state.zero_()
            elif mode=="twin":
                state = state.unflatten(0,(-1,2)).flip(1).flatten(0,1)
            else:
                flags[mode[4:]] = False
        else:
            state,q = route(teacher,x,reference,data,mode,rng)
        called = teacher(state,q,**flags)
        results[mode] = score(designs,Outcome.from_network(called))
    return dict(conditions=results,key_cosines=similarity.tolist(),seed=seed,pairs=pairs,
                scope="Offline teacher features for mixed paths only. Coin drawn per row, not a wall-clock test.")


def run(args):
    if args.output.exists():
        raise FileExistsError("leave earlier students intact")
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    train = lessons.attach(args.lessons,read_file(args.training,"fit"))
    dev = read_file(args.development,"dev")
    lex,tokenizer,meta = lexicon.table(args.table,args.tokenizer)
    teacher,prior = load_model(args.resolver,train.revision)
    if (meta["revision"]!=train.revision or meta["resolver"]!=file_id(args.resolver) or
            prior["fit_sha256"]!=file_id(args.training) or prior["dev_sha256"]!=file_id(args.development)
            or prior["lesson_data"]!=file_id(args.lessons) or train.revision!=dev.revision):
        raise ValueError("wrong teaching pair")
    local = Local(teacher.c,args.width)
    data = prepare(teacher,train,tokenizer,"fit")
    n = 4096
    rows = pack(lessons.sampled(52171,n),train.index,teacher.c.slots)
    protocol = dict(sources=sources(),seed=args.seed,steps=args.steps,batch=args.batch,
                    episodes=n,history_seed=52171,table=file_id(args.table),resolver=file_id(args.resolver),
                    training=file_id(args.training),lesson=file_id(args.lessons),objective=args.objective,
                    width=args.width,revision=train.revision,rate=args.lr,
                    surface_parameters=sum(p.numel() for p in local.parameters()),
                    frozen_parameters=sum(p.numel() for p in teacher.parameters()),
                    all_resolver_bytes=args.resolver.stat().st_size,table_bytes=args.table.stat().st_size,
                    tokenizer_bytes=args.tokenizer.stat().st_size,state_bytes=teacher.c.bytes,
                    restriction="Shared frozen 8-class, forecast and action heads. No free language or pixels.")
    opt = torch.optim.AdamW(local.parameters(),lr=args.lr,weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=args.lr*.08)
    draws = torch.Generator().manual_seed(args.seed+21)
    coins = torch.Generator().manual_seed(args.seed+718)
    curve = []
    for step in range(1,args.steps+1):
        subset = rows.subset(torch.randint(0,n,(args.batch,),generator=draws))
        opt.zero_grad(set_to_none=True)
        loss,info = sample_training(data,subset,lex,local,teacher,args.objective,coins)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(local.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1,5,10,args.steps) or step%100==0:
            block = dict(step=step,loss=float(loss.detach()),parts={k:float(v) for k,v in info.items()},
                         elapsed=round(time.perf_counter()-start,3))
            print(step,round(block["loss"],3),block["elapsed"],file=sys.stderr,flush=True)
            curve.append(block)
    if any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError("teacher updated")
    save_file(local.state_dict(),str(args.output),metadata={"protocol":json.dumps(protocol)})
    local,teacher,_ = restore(args.output,args.table,args.resolver)
    seen = examine(local,teacher,lex,train,tokenizer,"fit",662043,96,False)
    development = examine(local,teacher,lex,dev,tokenizer,"dev",19081,96,True)
    return dict(protocol=protocol,curve=curve,seen=seen,development=development,resources=resources(),
                elapsed=time.perf_counter()-start,checkpoint=file_id(args.output),bytes=args.output.stat().st_size)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for field in ("resolver","table","tokenizer","training","lessons","development","output"):
        cli.add_argument(field,type=Path)
    cli.add_argument("--seed",type=int,default=8261)
    cli.add_argument("--objective",choices=("teacher","outcome","paired","anchored","mixed"),default="mixed")
    cli.add_argument("--steps",type=int,default=800)
    cli.add_argument("--batch",type=int,default=32)
    cli.add_argument("--width",type=int,default=64)
    cli.add_argument("--lr",type=float,default=.003)
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
