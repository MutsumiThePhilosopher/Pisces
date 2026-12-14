"""Two-stage transition and a late preference, from unparsed observed features.

This control merges independently encoded observations in a small network.
The semantic backbone does not see earlier events in this arm.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
import time
from typing import NamedTuple

from safetensors import safe_open
from safetensors.torch import save_file,load_file
import torch
from torch import nn
from torch.nn import functional as F

from . import file_scene,file_cues
from .backbone import file_id,resources


class Choice(NamedTuple):
    word: torch.Tensor
    forecast: torch.Tensor
    action: torch.Tensor


class Project(nn.Module):
    """Whiten the scale of each frozen channel without any access to dev data."""
    def __init__(self,channels,input_width,d):
        super().__init__()
        self.register_buffer("origin",torch.zeros(1,channels,input_width))
        self.map = nn.Sequential(nn.Linear(channels*input_width,d),nn.LayerNorm(d),nn.SiLU())

    @torch.no_grad()
    def center(self,x):
        self.origin.copy_(x.mean(0,keepdim=True))

    def forward(self,x):
        x = x-self.origin
        return self.map((F.normalize(x,dim=-1)*x.shape[-1]**.5).flatten(1))


class Outputs(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.word = nn.Linear(d,4)
        self.forecast = nn.Linear(d,2)
        self.action = nn.Sequential(nn.Linear(2*d+2,d),nn.SiLU(),nn.Linear(d,3))

    def forward(self,state,preference):
        word = self.word(state)
        forecast = self.forecast(state)
        action = self.action(torch.cat((state,preference,forecast.sigmoid()),1))
        return Choice(word,forecast,action)


class Cell(nn.Module):
    def __init__(self,channels,input_width,d=64):
        super().__init__()
        self.d = d
        self.project = nn.ModuleList(Project(channels,input_width,d) for _ in range(3))
        self.memory = nn.GRUCell(d,d)
        self.norm = nn.LayerNorm(d)
        self.head = Outputs(d)

    def center(self,features,sizes):
        for part,bucket in zip(self.project,features.split(sizes),strict=True):
            part.center(bucket)

    def first(self,x):
        return self.memory(self.project[0](x))

    def later(self,previous,notice):
        return self.memory(self.project[1](notice),previous)

    def choose(self,final,query,*,read=True):
        q = self.project[2](query)
        return self.head(self.norm(final),q if read else torch.zeros_like(q))

    def forward(self,one,two,question):
        return self.choose(self.later(self.first(one),two),question)


@dataclass
class Desks:
    texts: list
    labels: Choice
    conditions: tuple

    @classmethod
    def record(cls,cases,conditions=()):
        captured,truth = [],[]
        for case in cases:
            words,fact,_ = file_scene.experiment(case)
            captured.append(words)
            truth.append(fact)
        if not captured or (conditions and len(captured)!=2*len(conditions)):
            raise ValueError("expected observations")
        labels = Choice(torch.tensor([v.language for v in truth]),
                        torch.tensor([v.paths for v in truth],dtype=torch.float32),
                        torch.tensor([v.action for v in truth]))
        return cls(captured,labels,tuple(conditions))

    @classmethod
    def course(cls,seed,n):
        rng = Random(seed)
        return cls.record(file_scene.sample("fit",rng) for _ in range(n))

    @classmethod
    def dev(cls,seed,n):
        scenarios = list(file_scene.pairs("dev",seed,n))
        return cls.record((case for _,entry in scenarios for case in entry),
                          [kind for kind,_ in scenarios])

    def indices(self,ids):
        return torch.tensor([[ids[v] for v in row] for row in self.texts]).T.contiguous()


def select(labels,idx):
    return Choice(*(y[idx] for y in labels))


def objective(out,labels):
    return (F.cross_entropy(out.word,labels.word)
            +F.binary_cross_entropy_with_logits(out.forecast,labels.forecast)
            +F.cross_entropy(out.action,labels.action))


def matches(out,labels):
    ok = torch.stack([out.word.argmax(1)==labels.word,
                      ((out.forecast>0)==labels.forecast.bool()).all(1),
                      out.action.argmax(1)==labels.action],1)
    return torch.cat((ok,ok.all(1,keepdim=True)),1)


def assess(out,labels,conditions):
    ok = matches(out,labels)
    paired = ok.reshape(-1,2,4).all(1)
    active = torch.tensor([c!="irrelevant" for c in conditions])
    if len(paired)!=len(conditions):
        raise ValueError("pair count mismatch")
    active_scores = paired[active].sum(0).tolist()
    both = labels.forecast.sum(1)==2
    empty = labels.forecast.sum(1)==0
    return dict(count=len(ok),totals=ok.sum(0).tolist(),
                active=int(active.sum()),paired=active_scores,
                conditions={kind:[int(rows.sum()),int(paired[rows,-1].sum())]
                            for kind in file_scene.INTERVENTIONS
                            for rows in [torch.tensor([s==kind for s in conditions])]},
                both_preference=[int(both.sum()),int(ok[both,2].sum())],
                none_wait=[int(empty.sum()),int(ok[empty,2].sum())],
                brier=float((out.forecast.sigmoid()-labels.forecast).square().mean()))


@torch.no_grad()
def evaluate(model,features,ids,dev):
    x,y,q = features[dev.indices(ids)]
    former = model.first(x)
    last = model.later(former,y)
    r = model.later(torch.zeros_like(former),y)
    other = torch.arange(len(x))^1
    outputs = dict(full=model.choose(last,q),
                   notice_only=model.choose(r,q),
                   no_notice=model.choose(former,q),
                   swap_prior=model.choose(model.later(former[other],y),q),
                   no_question=model.choose(last,q,read=False),
                   clear=model.choose(torch.zeros_like(last),q))
    return {k:assess(v,dev.labels,dev.conditions) for k,v in outputs.items()}


def version():
    return dict(cell=file_id(__file__),cues=file_id(file_cues.__file__),scene=file_id(file_scene.__file__))


def restore(path,encoder):
    with safe_open(path,framework="pt") as f:
        config = json.loads(f.metadata()["config"])
    if config["version"]!=version() or config["encoder"]!=encoder:
        raise ValueError("mismatched adapter, task or feature encoder")
    model = Cell(**config["shape"])
    model.load_state_dict(load_file(str(path)))
    if any(not torch.isfinite(x).all() for x in model.state_dict().values()):
        raise ValueError("bad adapter tensors")
    return model.eval().requires_grad_(False),config


def run(args):
    start = time.perf_counter()
    torch.set_num_threads(1)
    if args.output.exists() or min(args.steps,args.batch,args.samples,args.width)<1:
        raise ValueError("new target and positive dimensions required")
    torch.manual_seed(args.seed)
    fit,ids,train_config = file_cues.read(args.fit,"fit")
    dev,dev_ids,dev_config = file_cues.read(args.dev,"dev")
    encoder = train_config["encoder"]
    if dev_config["encoder"]!=encoder:
        raise ValueError("incompatible feature tables")
    desks = Desks.course(args.seed+51,args.samples)
    held = Desks.dev(373553,96)
    index = desks.indices(ids)
    shape = dict(channels=fit.size(1),input_width=fit.size(2),d=args.width)
    model = Cell(**shape)
    model.center(fit,train_config["lengths"])
    opt = torch.optim.AdamW(model.parameters(),lr=args.rate)
    track = []
    for step in range(1,args.steps+1):
        idx = torch.randint(args.samples,(args.batch,))
        x,y,q = fit[index[:,idx]]
        result = model(x,y,q)
        labels = select(desks.labels,idx)
        loss = objective(result,labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in (1,10,30,80,args.steps) or step%100==0:
            track.append(dict(step=step,loss=float(loss.detach()),grad=float(norm),
                              train=matches(result,labels).sum(0).tolist(),
                              dev=evaluate(model,dev,dev_ids,held)["full"]))
    config = dict(encoder=encoder,version=version(),shape=shape,seed=args.seed,fit=file_id(args.fit),
                  steps=args.steps,samples=args.samples,batch=args.batch,rate=args.rate,
                  bytes_between_stages=4*model.d,parameters=sum(p.numel() for p in model.parameters()))
    save_file(model.state_dict(),str(args.output),metadata={"config":json.dumps(config)})
    fresh,_ = restore(args.output,encoder)
    return dict(config=config,weights=file_id(args.output),training=track,dev_seed=373553,
                columns=["class","both forecasts","selection","all"],
                development=evaluate(fresh,dev,dev_ids,held),dev_input=file_id(args.dev),
                scope="development only. Choice checked against actual local file readings; no extra execution.",
                elapsed=time.perf_counter()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("fit",type=Path)
    cli.add_argument("dev",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--seed",type=int,default=21401)
    cli.add_argument("--width",type=int,default=64)
    cli.add_argument("--samples",type=int,default=3072)
    cli.add_argument("--batch",type=int,default=48)
    cli.add_argument("--rate",type=float,default=.002)
    cli.add_argument("--steps",type=int,default=300)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
