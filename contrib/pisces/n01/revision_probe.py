"""Development-only readout probes. These labels are never sent to a live model."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import revision_capture,revision_news
from .backbone import file_id,resources
from .file_grains import Glyphs


def matrices(x,y):
    if x.shape[1:]!=y.shape[1:]:
        raise ValueError("feature shape")
    def adjust(z):
        return F.normalize(z-x.mean(0,keepdim=True),dim=-1).flatten(1).double()/x.size(1)**.5
    return adjust(x),adjust(y)


def classify(train,test,target,truth,n):
    a,b = matrices(train,test)
    gram = a@a.T
    values = F.one_hot(target,n).double()
    offset = values.mean(0,keepdim=True)
    solution = torch.linalg.solve(gram+.12*torch.eye(len(gram)),values-offset)
    logits = b@a.T@solution+offset
    guess = logits.argmax(1)
    table = torch.bincount(truth*n+guess,minlength=n*n).reshape(n,n)
    return dict(samples=len(truth),correct=int((guess==truth).sum()),confusion=table.tolist())


def classes(split):
    tagged = {word:k for k,group in enumerate(revision_news.inventory(split)) for word in group}
    return torch.tensor([tagged[s] for s in revision_news.alphabet(split)])


def inspect(path):
    torch.set_num_threads(1)
    x,meta = revision_capture.cached(path,"fit")
    v,_ = revision_capture.cached(path,"dev")
    centers = len(x)-1
    bases = torch.arange(centers)
    train,dev = classes("fit"),classes("dev")
    earlier = classify(x[:-1].flatten(0,1),v[:-1].flatten(0,1),
                       bases.repeat_interleave(len(train)),bases.repeat_interleave(len(dev)),centers)
    current = {}
    for label,a,b in (("paired",x[:-1],v[:-1]),("independent",x[-1:],v[-1:]),
                      ("mid",x[:-1,:,:1],v[:-1,:,:1]),("end",x[:-1,:,1:],v[:-1,:,1:]),
                      ("characters",Glyphs()(revision_news.alphabet("fit"))[None],
                       Glyphs()(revision_news.alphabet("dev"))[None])):
        current[label] = classify(a.flatten(0,1),b.flatten(0,1),train.repeat(len(a)),dev.repeat(len(b)),6)
    return dict(source=file_id(__file__),material=file_id(path),revision=meta["identity"]["revision"],
                previous_cluster=earlier,notice=current,labels=["earlier2","earlier1","later1","later2","same","unset"],
                resources=resources(),limits="Labeled diagnostic only. Every phrase is repeated for the same 16 training directions.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("file",type=Path)
    print(json.dumps(inspect(cli.parse_args().file),allow_nan=False,indent=2))
