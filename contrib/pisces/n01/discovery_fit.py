"""Fit consequence predictors from bounded local trials; never read a test condition."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from . import discovery, discovery_tools, lexicon
from .backbone import file_id, resources
from .discovery import Forecast, strings
from .discovery_tools import MODES, histories


def interpreter():
    return dict(net=file_id(discovery.__file__),surface=file_id(lexicon.__file__),
                environment=file_id(discovery_tools.__file__))


def setup(table,tokenizer):
    if table is None and tokenizer is None:
        return None,None,{}
    if not table or not tokenizer:
        raise ValueError("use both lexical inputs")
    frozen,vocab,metadata = lexicon.table(table,tokenizer)
    return frozen,vocab,dict(lexicon=file_id(table),tokenizer=file_id(tokenizer),revision=metadata["revision"])


def restore(path,table=None,tokenizer=None):
    frozen,vocab,signature = setup(table,tokenizer)
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["protocol"])
    if meta["interpreter"]!=interpreter() or meta["signature"]!=signature:
        raise ValueError("unfamiliar surface or experiment")
    model = Forecast(len(MODES),frozen,meta["hidden"])
    missing,extra = model.load_state_dict(load_file(path),strict=False)
    if extra or any(not name.startswith("vocabulary.") for name in missing):
        raise ValueError("incomplete checkpoint")
    return model.eval().requires_grad_(False),vocab,meta


def dataset(split,seed,n,vocab):
    probes,obs = histories(split,seed,n)
    digest = hashlib.sha256(json.dumps([[p.target,p.expression,row] for p,row in zip(probes,obs,strict=True)],
                                     separators=(",",":")).encode()).hexdigest()
    ids = strings(probes,vocab)
    return ids,torch.tensor(obs,dtype=torch.float32),dict(rows=n,seed=seed,calls=n*len(MODES),digest=digest)


@torch.no_grad()
def diagnostic(model,inputs,truth):
    model.eval()
    outputs = [model(inputs.index(rows)) for rows in torch.arange(len(truth)).split(128)]
    logits = torch.cat(outputs,0)
    def by_scale(t):
        p = (logits/t).sigmoid()
        return dict(temperature=t,brier=float((p-truth).square().mean()),
                    nll=float(F.binary_cross_entropy_with_logits(logits/t,truth)))
    result = min((by_scale(t) for t in (.7,1.,1.3,1.6,2.)),key=lambda r:r["nll"])
    exact = (logits>0)==truth.bool()
    changes = truth.min(1).values!=truth.max(1).values
    result.update(correct=exact.sum(0).tolist(),joint=int(exact.all(1).sum()),different=int(changes.sum()),
                  exact_on_differences=int(exact[changes].all(1).sum()))
    return result


def run(args):
    if args.output.exists() or min(args.rows,args.steps,args.batch,args.dev)<=0:
        raise ValueError("fresh output and positive training dimensions")
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    frozen,vocab,sig = setup(args.table,args.tokenizer)
    x,y,training = dataset("fit",args.data,args.rows,vocab)
    val,target,development = dataset("dev",args.data+1,args.dev,vocab)
    print("examples",time.monotonic()-start,file=sys.stderr,flush=True)
    model = Forecast(len(MODES),frozen)
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    trace = []
    for i in range(1,args.steps+1):
        model.train()
        rows = torch.randint(len(y),(args.batch,))
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(x.index(rows)),y[rows])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if i%200==0 or i==args.steps:
            dev = diagnostic(model,val,target)
            record = dict(step=i,training=float(loss.detach()),dev=dev,seconds=round(time.monotonic()-start,3))
            trace.append(record)
            print(i,round(dev["brier"],5),dev["joint"],record["seconds"],file=sys.stderr,flush=True)
    protocol = dict(source=file_id(__file__),interpreter=interpreter(),signature=sig,seed=args.seed,
                    training=training,development=development,steps=args.steps,batch=args.batch,
                    hidden=model.hidden,scale=trace[-1]["dev"]["temperature"],
                    parameters=sum(p.numel() for p in model.parameters()))
    trained = {k:v for k,v in model.state_dict().items() if not k.startswith("vocabulary.")}
    save_file(trained,str(args.output),metadata={"protocol":json.dumps(protocol)})
    return dict(protocol=protocol,trace=trace,weights=file_id(args.output),resources=resources(),
                python=sys.version.split()[0],torch=str(torch.__version__))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    cli.add_argument("--table",type=Path)
    cli.add_argument("--tokenizer",type=Path)
    cli.add_argument("--rows",type=int,default=8192)
    cli.add_argument("--dev",type=int,default=1024)
    cli.add_argument("--data",type=int,default=9875)
    cli.add_argument("--batch",type=int,default=80)
    cli.add_argument("--steps",type=int,default=1200)
    cli.add_argument("--seed",type=int,default=98419)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
