"""Fit only the mapper from actual WRITE to updated latent. No language retraining."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
import sys
import time

import torch
from torch.nn import functional as F

from . import revision,revision_capture,revision_news
from .backbone import file_id,resources
from .event_data import pack,training
from .event_fit import load_model,projected
from .file_grains import Glyphs
from .semantic import read_file


@dataclass
class Examples:
    initial: torch.Tensor
    former: torch.Tensor
    basis: torch.Tensor
    update: torch.Tensor
    target: torch.Tensor
    words: tuple
    table: torch.Tensor
    kinds: tuple

    def __post_init__(self):
        self.glyph = Glyphs()(self.words)
        if (len(self.table)!=17 or self.table.shape[1]!=len(self.words) or
                len(self.initial)!=len(self.former) or self.target.shape!=self.former.shape):
            raise ValueError("inconsistent revision experience")

    def material(self,mode,idx,cut=False):
        which = self.update[idx]
        if mode=="strict":
            where = self.basis[idx]
            if cut:
                where = torch.full_like(where,-1)
            return self.table[where,which],None
        if mode not in ("glyph","late"):
            raise ValueError("unknown pathway")
        data = self.glyph[which] if mode=="glyph" else self.table[-1,which]
        old = self.initial[idx]
        return data,torch.zeros_like(old) if cut else old


@torch.no_grad()
def prepare(dataset,reader,centers,table,split,n=2048):
    if split=="fit":
        design = list(training(551411,n))
        lookup = [next(j for j,q in enumerate(questions) if q.role==1) for h,questions in design]
        conditions = ()
    elif split=="dev":
        paired = list(revision_news.pairs("dev",112743,96))
        events = [p for _,rows in paired for p in rows]
        design = [(e.scene,[e.question]) for e in events]
        lookup = [0]*len(events)
        conditions = tuple(k for k,_ in paired)
    else:
        raise ValueError("no held inputs during training")
    batch = pack(design,dataset.index,reader.c.slots)
    q = projected(reader,dataset)
    latent = []
    for ids in torch.arange(len(lookup)).split(64):
        state,queries = batch.subset(ids).inputs(*q,reader.memory)
        z = reader(state,queries).context
        latent.append(z[torch.arange(len(ids)),torch.tensor(lookup)[ids]])
    old = torch.cat(latent)
    values = batch.target[torch.arange(len(lookup)),torch.tensor(lookup)]
    words = tuple(revision_news.alphabet(split))
    mapping = {s:i for i,group in enumerate(revision_news.inventory(split)) for s in group}
    if split=="fit":
        # Full cross of observed training histories with six families
        # of ordinary utterances. The model receives no family IDs.
        g = Random(299183)
        edits = [g.choice(group) for _ in lookup for group in revision_news.COURSE]
        width = len(revision_news.COURSE)
        old = old.repeat_interleave(width,0)
        values = values.repeat_interleave(width)
    else:
        edits = [e.text for e in events]
    updated = torch.tensor([revision_news.shifted(y,mapping[t]) for y,t in zip(values.tolist(),edits,strict=True)])
    text = torch.tensor([words.index(t) for t in edits])
    where = revision_capture.nearest(old,centers)
    return Examples(old,values,where,text,updated,words,table,conditions)


def loss(reader,latent,y,prototypes):
    p = revision.decode(reader,latent)
    truth = F.one_hot(y,8)[:,:7].float()
    return (F.cross_entropy(p.word,y)+F.cross_entropy(p.action,y)
            +F.binary_cross_entropy_with_logits(p.pages,truth,pos_weight=torch.full((7,),4.))
            +.6*F.mse_loss(latent,prototypes[y]))


def correct(reader,z,target):
    proposal = revision.decode(reader,z)
    return revision.all_right(proposal.word.argmax(1),proposal.pages.sigmoid(),proposal.action.argmax(1),target)


def evaluate(ok,kinds):
    if len(ok)!=2*len(kinds):
        raise ValueError("paired evaluation only")
    paired = ok.reshape(len(kinds),2,4).all(1)
    active = torch.tensor([k in ("prior","notice") for k in kinds])
    return dict(n=len(ok),correct=ok.sum(0).tolist(),physical=paired[active].sum(0).tolist(),
                grouped={key:paired[torch.tensor([v==key for v in kinds])].sum(0).tolist()
                         for key in sorted(set(kinds))})


@torch.no_grad()
def diagnose(reader,net,dev):
    def grade(x):
        return evaluate(correct(reader,x,dev.target),dev.kinds)
    index = torch.arange(len(dev.former))
    x,prior = dev.material(net.c.kind,index)
    previous = correct(reader,dev.initial,dev.former)
    result = net(x,prior)
    return dict(updated=grade(result),unread=grade(net(*dev.material(net.c.kind,index,True))),
                unchanged=grade(dev.initial),before=previous.sum(0).tolist(),
                retained=int((previous[:,-1]&correct(reader,result,dev.target)[:,-1]).sum()))


def train(args,reader,train,dev,seed,mode,identity):
    start = time.monotonic()
    torch.manual_seed(seed)
    c,d = train.material(mode,torch.arange(2))[0].shape[1:]
    net = revision.Transition(revision.Shape(mode,c,d))
    if mode=="glyph":
        net.center(train.glyph)
    else:
        net.center(train.table[:-1].flatten(0,1) if mode=="strict" else train.table[-1])
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.012)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.steps,eta_min=.0003)
    candidates = torch.stack([train.initial[train.former==i].mean(0) for i in range(8)])
    if not candidates.isfinite().all():
        raise ValueError("insufficient calibration")
    history = []
    g = torch.Generator().manual_seed(seed+81)
    for step in range(args.steps):
        subset = torch.randint(len(train.target),(64,),generator=g)
        truth = train.target[subset]
        state = net(*train.material(mode,subset))
        error = loss(reader,state,truth,candidates)
        optimizer.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step==0 or (step+1)%100==0 or step+1==args.steps:
            with torch.no_grad():
                hit = correct(reader,state,truth).sum(0).tolist()
                z = net(*dev.material(mode,torch.arange(len(dev.target))))
                counts = evaluate(correct(reader,z,dev.target),dev.kinds)
                history.append(dict(step=step+1,loss=float(error.detach()),train=hit,dev=counts["physical"]))
    path = args.output/f"{mode}-{seed}.safetensors"
    record = dict(identity=identity,trainer=file_id(__file__),samples=len(train.target),
                  seed=seed,steps=args.steps,parameters=sum(p.numel() for p in net.parameters()))
    checksum = revision.save(net,path,record)
    loaded,_ = revision.restore(path,identity)
    result = diagnose(reader,loaded,dev)
    print(seed,mode,result["updated"]["physical"],round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    return dict(model=mode,settings=record,checkpoint=checksum,history=history,dev=result,
                elapsed=time.monotonic()-start)


def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    args.output.mkdir(mode=0o700)
    fit = read_file(args.fit,"fit")
    dev = read_file(args.dev,"dev")
    reader,source = load_model(args.resolver,fit.revision)
    if (file_id(args.fit)!=source["fit_sha256"] or file_id(args.dev)!=source["dev_sha256"]
            or fit.revision!=dev.revision or args.steps<=0):
        raise ValueError("wrong prior observations")
    centers = revision_capture.codebook(args.directions,args.resolver)
    tables,meta = revision_capture.cached(args.features,"fit")
    other,meta2 = revision_capture.cached(args.features,"dev")
    pin = meta["identity"]
    if (meta!=meta2 or pin["directions"]!=file_id(args.directions) or pin["resolver"]!=file_id(args.resolver)
            or pin["revision"]!=fit.revision):
        raise ValueError("wrong read bank")
    course = prepare(fit,reader,centers,tables,"fit")
    practice = prepare(dev,reader,centers,other,"dev")
    main = [train(args,reader,course,practice,seed,mode,pin)
            for seed in (27073,27077) for mode in ("strict","late","glyph")]
    from_prior = correct(reader,practice.initial,practice.former)
    quantized = correct(reader,centers[practice.basis],practice.former)
    return dict(conditions=main,fields=["category","all seven pages","operation","joint"],
                first=from_prior.sum(0).tolist(),quantized=quantized.sum(0).tolist(),
                used=course.basis.bincount(minlength=16).tolist(),captures=file_id(args.features),
                medium=revision.version(),resources=resources(),elapsed=time.monotonic()-start)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for key in ("fit","dev","resolver","directions","features","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--steps",type=int,default=480)
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
