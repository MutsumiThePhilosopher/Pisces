"""Train variable internal depth on frozen calendar impressions."""
import argparse
import json
from pathlib import Path
from random import Random
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch.nn import functional as F

from .backbone import file_id,resources
from .consult_score import interval
from .centered import Neutral
from .event_fit import load_model
from .linked import build,explicit
from .reasoning import Clock,Iteration,labels,learning
from .semantic import read_file


STEPS = (0,1,8,32)


def train(net,fixed,scene,seed,steps,batch):
    rng = Random(seed)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0003)
    counts = {t:0 for t in STEPS}
    trace = []
    for i in range(1,steps+1):
        ids = torch.randint(0,len(scene.target),(batch,))
        k = rng.choice(STEPS)
        counts[k] += 1
        guess,_ = net(fixed,scene.inputs.subset(ids),k)
        outcome = scene.target[ids]
        parts = learning(guess,outcome)
        opt.zero_grad(set_to_none=True)
        parts.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i==1 or i%100==0 or i==steps:
            rec = dict(step=i,internal=k,loss=parts.detach().tolist(),joint=int(labels(guess,outcome).sum()))
            trace.append(rec)
            print(i,k,round(sum(rec["loss"]),4),rec["joint"],file=sys.stderr,flush=True)
    return counts,trace


def score(guess,data,used,seconds):
    y = data.queried(data.target)
    depth = data.queried(data.depth)
    joint = labels(guess,y)
    calibration = (guess.confidence.sigmoid()-joint.float()).square()
    word = guess.word.softmax(1)
    answer = word.argmax(1)==y
    pages = F.one_hot(y,8)[:,:7]
    def metric(mask):
        return dict(n=int(mask.sum()),joint=int(joint[mask].sum()),answer=int(answer[mask].sum()),
                    action=int((guess.action[mask].argmax(-1)==y[mask]).sum()),
                    wrong_over_90=int((~joint[mask]&(guess.confidence[mask].sigmoid()>.9)).sum()),
                    word_brier=float(((word[mask]-F.one_hot(y[mask],8)).square().sum(1)).mean()),
                    pages_brier=float((guess.pages[mask].sigmoid()-pages[mask]).square().mean()),
                    validity_brier=float(calibration[mask].mean()),
                    steps=float(used[mask].float().mean()) if used is not None else None)
    short = (used<depth) if used is not None else torch.zeros_like(depth,dtype=torch.bool)
    return dict(total=metric(torch.ones_like(y,dtype=torch.bool)),seconds=seconds,
                stopped_before_ancestor=int(short.sum()),
                confident_before_ancestor=int((short&(guess.confidence.sigmoid()>.9)).sum()),
                groups={i:metric(depth==i) for i in sorted(set(depth.tolist()))}),joint


@torch.no_grad()
def evaluate(net,fixed,data):
    start = data.inputs
    snapshot = tuple(x.clone() for x in start)
    net.eval()
    stats,paired = {},{}
    def run_arm(tag,compute):
        times = []
        for _ in range(4):
            before = time.perf_counter()
            result,cost = compute()
            times.append(time.perf_counter()-before)
        seconds = sorted(times[1:])[1]
        stats[tag],paired[tag] = score(result,data,cost,seconds)
    def step(k,reset=False):
        guess,state = net(fixed,start,k,Clock(777.,16),restart=reset)
        if state.clock!=Clock(777.,16,k):
            raise ValueError("external time drift")
        return data.selected(guess),torch.full_like(data.desired,k)
    for k in STEPS:
        run_arm(str(k),lambda:step(k))
    run_arm("reset8",lambda:step(8,True))
    run_arm("adaptive",lambda:net.adaptive(fixed,start,data.desired))
    run_arm("explicit",lambda:(data.selected(explicit(fixed,start)),None))
    if not all(torch.equal(x,y) for x,y in zip(start,snapshot,strict=True)):
        raise ValueError("input mutated")
    differences = {}
    for k in ("0","1","reset8","32","adaptive","explicit"):
        differences["8_minus_"+k] = interval(paired["8"].float()-paired[k].float())
    return dict(arms=stats,paired=differences,evidence_unchanged=True,
                timing="Median of three after one warmup. Frozen semantic encoding excluded.",
                score="One requested appointment per independently generated background.")


def programs():
    return {name:file_id(Path(__file__).with_name(name+".py")) for name in ("reasoning","reasoning_fit","linked","centered")}


def restore(path,base):
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["config"])
    if (meta["base"]!=file_id(base) or meta["sources"]["reasoning"]!=programs()["reasoning"]):
        raise ValueError("different operator or backbone")
    neutral = meta.get("neutral",False)
    if neutral and meta["sources"]["centered"]!=programs()["centered"]:
        raise ValueError("different neutral update")
    net = (Neutral if neutral else Iteration)(meta["hidden"])
    net.load_state_dict(load_file(str(path)),strict=True)
    return net.eval().requires_grad_(False),meta


def run(args):
    if args.output.exists():
        raise FileExistsError("preserve checkpoints")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    bank = read_file(args.training,"fit")
    dev = read_file(args.development,"dev")
    model,source = load_model(args.resolver,bank.revision)
    if file_id(args.training)!=source["fit_sha256"] or file_id(args.development)!=source["dev_sha256"]:
        raise ValueError("different feature banks")
    net = (Neutral if args.neutral else Iteration)(model.c.hidden)
    training = build(model,bank,"fit",713473,args.histories,3)
    counts,trace = train(net,model,training,args.seed,args.steps,args.batch)
    meta = dict(sources=programs(),base=file_id(args.resolver),hidden=model.c.hidden,neutral=args.neutral,
                seed=args.seed,steps=args.steps,unroll=counts,train_examples=args.histories,train_seed=713473,
                dev_examples=args.trials,dev_seed=86707,batch=args.batch,train_depth=3,dev_depth=5,
                optimized=sum(p.numel() for p in net.parameters()),threads=args.threads,
                scope="Explicit references and relation types, learned continuous operators. Eight-class readout.")
    save_file(net.state_dict(),str(args.output),metadata={"config":json.dumps(meta)})
    fixed,_ = restore(args.output,args.resolver)
    evaluation = build(model,dev,"dev",meta["dev_seed"],args.trials,5)
    report = evaluate(fixed,model,evaluation)
    return dict(config=meta,development=report,resources=resources(),trace=trace,
                seconds=time.perf_counter()-start,digest=file_id(args.output))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for name in ("resolver","training","development","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--seed",type=int,default=47627)
    cli.add_argument("--histories",type=int,default=2048)
    cli.add_argument("--trials",type=int,default=768)
    cli.add_argument("--batch",type=int,default=24)
    cli.add_argument("--steps",type=int,default=800)
    cli.add_argument("--threads",type=int,default=1)
    cli.add_argument("--neutral",action="store_true")
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
