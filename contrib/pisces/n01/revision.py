"""Compact neural write of an amended view, with controlled late fusion paths."""
from dataclasses import dataclass,asdict
import json
from typing import NamedTuple

from safetensors import safe_open
from safetensors.torch import save_file,load_file
import torch
from torch import nn
from torch.nn import functional as F

from . import file_grains,revision_capture
from .backbone import file_id


class Votes(NamedTuple):
    word: torch.Tensor
    pages: torch.Tensor
    action: torch.Tensor


def decode(reader,state):
    page = reader.predict(state)
    return Votes(reader.word(state),page,reader.policy(torch.cat((state,page.sigmoid()),-1)))


def all_right(word,pages,action,y):
    present = F.one_hot(y,8)[:,:7].bool()
    ok = torch.stack([word==y,((pages>.5)==present).all(-1),action==y],-1)
    return torch.cat([ok,ok.all(-1,keepdim=True)],-1)


@dataclass(frozen=True)
class Shape:
    kind: str
    channels: int
    width: int
    hidden: int = 64
    layer: int = 96


class Transition(nn.Module):
    """A shared gated transform with frozen, previously learned answer heads.

    The strict variant is not passed a prior, question, answer label,
    reordering key, indication of change or observable token sequence.
    """
    def __init__(self,c):
        super().__init__()
        if c.kind not in ("strict","late","glyph") or min(c.channels,c.width,c.hidden,c.layer)<1:
            raise ValueError("transition specification")
        self.c = c
        d,h,m = c.channels*c.width,c.hidden,c.layer
        self.register_buffer("origin",torch.zeros(1,c.channels,c.width))
        self.inspect = nn.Sequential(nn.Linear(d,m*2),nn.LayerNorm(m*2))
        if c.kind!="strict":
            self.earlier = nn.Sequential(nn.LayerNorm(h),nn.Linear(h,m*2),nn.LayerNorm(m*2))
        self.interaction = nn.Sequential(nn.Linear(m*3,m*2),nn.SiLU(),nn.LayerNorm(m*2),nn.Linear(m*2,h))

    @torch.no_grad()
    def center(self,writes):
        if writes.shape[1:]!=self.origin.shape[1:] or not torch.isfinite(writes).all():
            raise ValueError("training-only centering")
        self.origin.copy_(writes.mean(0))

    def forward(self,writes,old=None):
        if writes.shape!=(len(writes),self.c.channels,self.c.width):
            raise ValueError("wrong observation width")
        if self.c.kind=="strict" and old is not None:
            raise ValueError("strict WRITE-only path")
        if self.c.kind!="strict" and (old is None or old.shape!=(len(writes),self.c.hidden)):
            raise ValueError("missing previous impression")
        centered = F.normalize(writes-self.origin,dim=-1)*self.c.width**.5
        x = self.inspect(centered.flatten(1))
        if self.c.kind=="strict":
            left,right = x.chunk(2,dim=1)
        else:
            a,b = self.earlier(old).chunk(2,dim=1)
            c,d = x.chunk(2,dim=1)
            left = a+b.sigmoid()*c
            right = d+d.sigmoid()*b
        return self.interaction(torch.cat((left,right,left*right),1))


def version():
    return dict(model=file_id(__file__),percept=file_id(revision_capture.__file__),
                glyphs=file_id(file_grains.__file__))


def save(model,path,training):
    if path.exists():
        raise FileExistsError("new state transition required")
    info = dict(shape=asdict(model.c),version=version(),training=training)
    save_file(model.state_dict(),path,metadata={"configuration":json.dumps(info,allow_nan=False)})
    return file_id(path)


def restore(path,identity):
    with safe_open(path,framework="pt") as f:
        info = json.loads(f.metadata()["configuration"])
    if info["version"]!=version() or info["training"]["identity"]!=identity:
        raise ValueError("wrong write channel")
    model = Transition(Shape(**info["shape"]))
    model.load_state_dict(load_file(str(path)))
    if not all(a.isfinite().all() for a in model.state_dict().values()):
        raise ValueError("nonfinite transition")
    return model.requires_grad_(False).eval(),info
