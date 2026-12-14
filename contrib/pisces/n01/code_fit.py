"""Learn contextual association from refactor success, with no per-token labels."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from random import Random
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch.nn import functional as F

from . import code_scene,code_memory
from .backbone import file_id, resources
from .code_memory import Notebook,encode,features,pieces,quantize,unpack


@dataclass
class Unit:
    content: list
    texts: torch.Tensor
    prompts: list
    outcomes: torch.Tensor
    partners: list
    code: str
    size: int

    def coordinates(self,width,salt):
        keys = encode(self.content,width,salt)
        query = encode([p for q in self.prompts for p in q],width,salt).reshape(-1,3,width)
        return keys,query

    def projections(self,width,salt):
        if width:
            keys,q = self.coordinates(width,salt)
            match = keys @ q[:,0].T
            contrast = keys @ (q[:,2]-q[:,1]).T
        else:
            # Orthogonal feature limit. An efficient implementation of the
            # projected loss, never an additional label for a gate.
            codes = {p:i for i,p in enumerate(set(self.content))}
            ids = torch.tensor([codes[p] for p in self.content])[:,None]
            other = torch.tensor([[codes.get(p,-1) for p in q] for q in self.prompts])
            row = ids[:,:,None]==other[None,:,:]
            match,contrast = row[:,:,0].float(),row[:,:,2].float()-row[:,:,1].float()
        return match,contrast


def material(root,split,seed):
    if split not in ("fit","dev"):
        raise ValueError("test programs must be handled in cold processes")
    examples = []
    for text,questions in code_scene.files(root,split,seed):
        body = pieces(text)
        x = features(body)
        payload = text.encode()
        examples.append(Unit(body,x,[q.visible() for q in questions],
                             torch.tensor([q.choice for q in questions],dtype=torch.float32),
                             [q.partner for q in questions],code_scene.checksum(payload),len(payload)))
    if not examples:
        raise ValueError("missing source data")
    return sorted(examples,key=lambda u:len(u.content))


def practice(model,units,width,salt):
    n,m = max(len(x.content) for x in units),max(len(x.prompts) for x in units)
    x = torch.zeros(len(units),n,model.input_size)
    y = torch.full((len(units),m),-1.)
    live = torch.zeros(len(units),n,dtype=torch.bool)
    match = torch.zeros(len(units),n,m)
    contrast = torch.zeros_like(match)
    for i,u in enumerate(units):
        a,b = len(u.content),len(u.prompts)
        x[i,:a] = u.texts
        y[i,:b] = u.outcomes
        live[i,:a] = True
        p,r = u.projections(width,salt+i)
        match[i,:a,:b] = p
        contrast[i,:a,:b] = r
    seen = y>=0
    logits = model.projected_training(match,contrast,x,live)
    return F.binary_cross_entropy_with_logits(logits[seen],y[seen])


@torch.no_grad()
def examine(model,units,width,salt):
    results,both,brier,proportion,activity = [],[],[],[],[]
    model.eval()
    for unit in units:
        keys,questions = unit.coordinates(width,salt)
        mask = torch.ones(1,len(keys),dtype=torch.bool)
        state = model.impression(keys[None],unit.texts[None],mask)
        packed,scale = quantize(state)
        logits = model.project(unpack(packed,scale),questions[None])[0]
        probs = logits.softmax(1)[:,1]
        ok = logits.argmax(1)==unit.outcomes
        results.extend(ok.tolist())
        brier.extend((probs-unit.outcomes).square().tolist())
        both.extend(bool(ok[i] and ok[j]) for i,j in enumerate(unit.partners) if j>i)
        proportion.append((width*width+4)/unit.size)
        a,b = model.gates(unit.texts[None],mask)
        activity.append([float(a.sum()),float(b.sum())])
    return dict(ok=sum(results),total=len(results),both=sum(both),pairs=len(both),brier=sum(brier)/len(results),
                ratio_median=float(torch.tensor(proportion).median()),mean_mass=torch.tensor(activity).mean(0).tolist())


def corpus(items):
    return dict(modules=len(items),queries=sum(len(u.prompts) for u in items),
                source_bytes=sum(u.size for u in items),segments=sum(len(u.content) for u in items),
                digest=hashlib.sha256("".join(sorted(u.code for u in items)).encode()).hexdigest())


def restore(path):
    with safe_open(path,framework="pt") as fp:
        meta = json.loads(fp.metadata()["protocol"])
    if meta["reader"]!=file_id(code_memory.__file__):
        raise ValueError("changed network")
    model = Notebook()
    model.load_state_dict(load_file(path),strict=True)
    return model.eval().requires_grad_(False),meta


def run(args):
    start = time.monotonic()
    if args.output.exists() or args.steps<1 or args.batch<1:
        raise ValueError("new output and positive budget required")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = Random(args.seed+7001)
    training = material(args.root,"fit",args.corpus)
    dev = material(args.root,"dev",args.corpus)
    if {u.code for u in training}&{u.code for u in dev}:
        raise ValueError("shared module")
    model = Notebook()
    opt = torch.optim.AdamW(model.parameters(),lr=.006)
    trace = []
    for step in range(args.steps):
        # Nearby lengths reduce padding. Vary key geometry independently
        # of source identity so exact memorization of codes cannot help.
        start_id = rng.randrange(len(training))
        index = min(start_id,len(training)-args.batch)
        group = training[index:index+args.batch]
        width = 0 if (args.schedule=="exact" or args.schedule=="mixed" and (
            step<args.steps//3 or step%4==0)) else args.width
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = practice(model,group,width,rng.randrange(10**8))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm):
            raise ValueError("unstable gates")
        opt.step()
        if (step+1)%60==0 or step+1==args.steps:
            result = examine(model,dev,args.width,args.salt)
            trace.append(dict(step=step+1,loss=float(loss.detach()),dev=result,elapsed=time.monotonic()-start))
            print(step+1,result["ok"],result["both"],round(result["brier"],4),
                  [round(k,2) for k in result["mean_mass"]],round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    protocol = dict(reader=file_id(code_memory.__file__),world=file_id(code_scene.__file__),training=corpus(training),
                    development=corpus(dev),seed=args.seed,corpus_seed=args.corpus,steps=args.steps,batch=args.batch,
                    schedule=args.schedule,parameters=sum(p.numel() for p in model.parameters()),
                    width=args.width,salt=args.salt,trainer=file_id(__file__))
    save_file(model.state_dict(),str(args.output),metadata={"protocol":json.dumps(protocol)})
    return dict(meta=protocol,trace=trace,output=file_id(args.output),resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--batch",type=int,default=4)
    cli.add_argument("--steps",type=int,default=360)
    cli.add_argument("--width",type=int,default=64)
    cli.add_argument("--seed",type=int,default=18803)
    cli.add_argument("--corpus",type=int,default=851201)
    cli.add_argument("--salt",type=int,default=37039)
    cli.add_argument("--schedule",choices=("exact","mixed","finite"),default="mixed")
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
