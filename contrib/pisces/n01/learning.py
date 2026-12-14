"""T1a. Fit a separate read/write interface with a frozen causal backbone.

An episode supplies two forwards. The second has no old tokens or cached keys.
Only events on a tiny offline calendar are used. This file has no live adapter.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from .backbone import choice_ids, file_id, load, reset, resources
from .bridge import Bridge, Layout, Passage
from .schedule import DAYS, evaluation, training


def targets(batch,tokens,device):
    label = torch.tensor([e.truth for e in batch],device=device)
    desired = torch.tensor([e.options.index(DAYS[e.truth]) for e in batch],device=device)
    return torch.tensor(tokens,device=device)[label],desired


def question(adapter,pipe,carry,questions,options,*,read=True):
    result = pipe.question(adapter,carry,questions,stem="",read=read)
    return pipe.choices(adapter,result,options)


def forward(adapter,pipe,batch):
    n = len(batch)
    # The encoder gets only observations, never an Episode or its answer key.
    written = pipe.write(adapter,adapter.initial(n),[e.notice for e in batch])
    # No teacher forcing. Suffix and option order are independent of the answer.
    return question(adapter,pipe,written.submitted,[e.question for e in batch],[e.options for e in batch])


def loss_of(out,language,action):
    y = F.one_hot(action,2).float()
    text = F.cross_entropy(out.logits,language)
    forecast = F.binary_cross_entropy_with_logits(out.prediction,y)
    policy = F.cross_entropy(out.policy,action)
    return text,forecast,policy


def counts(out,language,action,tokens):
    raw = out.logits.argmax(-1)==language
    two = torch.tensor(tokens,device=language.device)[out.logits[:,tokens].argmax(-1)]==language
    predicted = ((out.prediction>0)==F.one_hot(action,2).bool()).all(1)
    selected = out.policy.argmax(1)==action
    return [int(v.sum()) for v in (raw,two,predicted,selected,raw&predicted&selected)]


def save(folder,bridge,step,info):
    name = f"adapter-{step:05d}.safetensors"
    partial = folder/(name+".partial")
    save_file(bridge.state_dict(),str(partial),metadata={"model":info["backend"]["revision"],
                                                       "layout":json.dumps(asdict(bridge.c)),
                                                       "step":str(step)})
    partial.replace(folder/name)
    return name,file_id(folder/name)


def run(args):
    torch.manual_seed(args.seed)
    proc,model,backend = load(args.model,threads=args.threads)
    reset(model)
    pipe = Passage(model,proc.tokenizer)
    layout = Layout(backend["width"],scale=pipe.scale)
    bridge = Bridge(layout)
    tokens = choice_ids(proc.tokenizer,DAYS)
    # Fail early if upstream tokenization changes sequence buckets.
    for batch in training(args.seed+1,args.steps):
        pipe.tokens([e.notice for e in batch])
    for split in ("dev","test"):
        for batch in evaluation(split):
            pipe.tokens([e.notice for e in batch])
    folder = Path(args.output)
    folder.mkdir(mode=0o700,exist_ok=False)
    optimizer = torch.optim.AdamW(bridge.parameters(),lr=args.lr,weight_decay=.01)
    record = dict(backend=backend,layout=asdict(layout),seed=args.seed,learning_rate=args.lr,
                  steps=args.steps,interval=args.every,examples_per_step=2,objective=[1,.75,.75],
                  sources={x:file_id(Path(__file__).with_name(x)) for x in
                           ("bridge.py","backbone.py","schedule.py","learning.py")},
                  scored=["raw","two","both_outcomes","selected","joint"],
                  task="T1a first or latest weekday of one group. No visual input or real actions.",
                  training_only=True,checkpoint="bridge weights only, no optimizer or continuation claim")
    (folder/"protocol.json").write_text(json.dumps(record,indent=2))
    summaries = []
    t = time.perf_counter()
    history = []
    saved = [save(folder,bridge,0,record)]
    for i,batch in enumerate(training(args.seed+1,args.steps),1):
        optimizer.zero_grad(set_to_none=True)
        reset(model)
        out = forward(bridge,pipe,batch)
        language,action = targets(batch,tokens,pipe.device)
        terms = loss_of(out,language,action)
        total = sum(w*v for w,v in zip(record["objective"],terms))
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(bridge.parameters(),1.,error_if_nonfinite=True)
        if any(w.grad is not None for w in model.parameters()):
            raise RuntimeError("base gradients")
        measured = counts(out,language,action,tokens)
        optimizer.step()
        history.append(dict(losses=[round(float(x.detach()),6) for x in terms],
                            gradient_norm=round(float(norm),4),correct=measured,latest=batch[0].latest))
        if i<=3 or i%10==0:
            print(i,"loss",history[-1]["losses"],"correct",measured,"seconds",round(time.perf_counter()-t,1),
                  file=sys.stderr,flush=True)
        if i%args.every==0 or i==args.steps:
            saved.append(save(folder,bridge,i,record))
            subset = history[-((i-1)%args.every+1):]
            summaries.append(dict(step=i,elapsed=round(time.perf_counter()-t,2),total=2*len(subset),
                                  correct=[sum(col) for col in zip(*(r["correct"] for r in subset))],
                                  costs=resources()))
            (folder/"partial.json").write_text(json.dumps(dict(scores=summaries,checkpoints=saved,steps=history)))
    return dict(protocol=record,scores=summaries,checkpoints=saved,resources=resources())


if __name__=="__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("output")
    cli.add_argument("--seed",type=int,default=6121)
    cli.add_argument("--steps",type=int,default=120)
    cli.add_argument("--every",type=int,default=30)
    cli.add_argument("--threads",type=int,default=3)
    cli.add_argument("--lr",type=float,default=.0003)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
