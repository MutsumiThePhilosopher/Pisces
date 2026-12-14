"""Continue from a T1 checkpoint. Answer two later questions using the same write."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import os
import sys
import time

import torch
from .closed import mount
from .backbone import choice_ids,file_id,resources
from .curriculum import paired,shared_answers
from .learning import counts,loss_of,save,targets
from .schedule import DAYS


def run(args):
    torch.manual_seed(args.seed)
    pipe,bridge,parent = mount(args.model,args.adapter,args.threads)
    bridge.train().requires_grad_(True)
    tokens = choice_ids(pipe.tokenizer,DAYS)
    for a,b in paired(args.seed,args.steps):
        pipe.tokens([event.notice for event in a])
    folder = Path(args.output)
    folder.mkdir(mode=0o700,exist_ok=False)
    info = dict(parent=parent["adapter"],previous_steps=parent["step"],backend=parent["base"],
                layout=asdict(bridge.c),seed=args.seed,steps=args.steps,rate=args.rate,block=args.block,
                new_optimizer="AdamW",n=4,questions=2,objective=[1,.75,.75],score=[
                    "answer","forced","both_outcomes","open_success","joint"],
                changed="Ask about both versions for the same four impressions in every update. "
                        "Start a fresh optimizer at lower rate. Counterbalance listed days and omit them "
                        "on half of updates. Retain original interface.",
                programs={name:file_id(Path(__file__).with_name(name)) for name in (
                    "two_questions.py","curriculum.py","bridge.py","learning.py","schedule.py")})
    (folder/"protocol.json").write_text(json.dumps(info,indent=2))
    opt = torch.optim.AdamW(bridge.parameters(),lr=args.rate,weight_decay=.01)
    begin = time.perf_counter()
    steps,blocks,checkpoints = [],[],[]
    for i,groups in enumerate(paired(args.seed,args.steps),1):
        opt.zero_grad(set_to_none=True)
        outputs = shared_answers(bridge,pipe,groups)
        losses,counters = [],[]
        for result,batch in zip(outputs,groups):
            y,u = targets(batch,tokens,pipe.device)
            terms = loss_of(result,y,u)
            losses.append(sum(w*t for w,t in zip(info["objective"],terms)))
            counters.append(counts(result,y,u,tokens))
        loss = sum(losses)/len(losses)
        loss.backward()
        size = torch.nn.utils.clip_grad_norm_(bridge.parameters(),1.,error_if_nonfinite=True)
        if any(p.grad is not None for p in pipe.language.parameters()):
            raise RuntimeError("frozen backbone changed")
        opt.step()
        steps.append(dict(step=i,losses=[round(float(x.detach()),5) for x in losses],
                          grad_norm=round(float(size),5),counts=counters))
        if i<=2 or i%10==0:
            print(i,steps[-1]["losses"],counters,round(time.perf_counter()-begin,1),file=sys.stderr,flush=True)
        if i%args.block==0 or i==args.steps:
            group = steps[-((i-1)%args.block+1):]
            aggregate = [[sum(z) for z in zip(*(x["counts"][k] for x in group))] for k in range(2)]
            checkpoints.append(save(folder,bridge,i,info))
            blocks.append(dict(step=i,examples_per_question=len(group)*4,answers=aggregate,
                               seconds=round(time.perf_counter()-begin,3),usage=resources()))
            (folder/"log.json").write_text(json.dumps(dict(steps=steps,blocks=blocks,checkpoints=checkpoints)))
    return dict(metadata=info,blocks=blocks,checkpoints=checkpoints,usage=resources())


if __name__=="__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("adapter")
    cli.add_argument("output")
    cli.add_argument("--seed",type=int,default=6607)
    cli.add_argument("--steps",type=int,default=120)
    cli.add_argument("--block",type=int,default=30)
    cli.add_argument("--threads",type=int,default=3)
    cli.add_argument("--rate",type=float,default=.00015)
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
