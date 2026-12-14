"""Observation code, practice objective and readout for short subsequent cues."""
import json

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from . import hearing
from .hearing import FEATURES, WIDTH, digest


class Binding(nn.Module):
    """Learn a single space for a passage and its separately recalled fragments."""
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(2,FEATURES))
        self.register_buffer("rotation",torch.empty(WIDTH,FEATURES))
        nn.init.orthogonal_(self.rotation)
        # Retain a broad initial similarity prior when learning from few books.
        self.adapter = nn.Sequential(nn.Linear(FEATURES,64,bias=False),nn.SiLU(),
                                     nn.Linear(64,WIDTH,bias=False))
        nn.init.zeros_(self.adapter[-1].weight)

    @torch.no_grad()
    def calibrate(self,x):
        if x.ndim!=3 or x.shape[1:]!=(3,FEATURES):
            raise ValueError("full passages with two disjoint excerpts")
        self.center[0] = x[:,0].mean(0)
        self.center[1] = x[:,1:].mean((0,1))

    def representation(self,x,query=False,mode="bound"):
        if x.ndim!=2 or x.size(1)!=FEATURES or not torch.isfinite(x).all():
            raise ValueError("unusable feature")
        u = x-self.center[int(query)]
        sem = F.normalize(u[:,:WIDTH],dim=1)
        words = F.normalize(u[:,WIDTH:],dim=1)
        a = torch.cat([sem,.75*words],1)
        if mode=="semantic":
            return sem
        if mode=="lexical":
            a = torch.cat([torch.zeros_like(sem),words],1)
        elif mode=="without_words":
            a = torch.cat([sem,torch.zeros_like(words)],1)
        elif mode not in ("bound","untrained"):
            raise ValueError("wrong representation")
        raw = F.linear(a,self.rotation)
        if mode in ("bound","without_words"):
            raw = raw+self.adapter(a*FEATURES**.5)*.08
        return F.normalize(raw,dim=1)


def objective(cell,x,sections,dropout=.12):
    if x.ndim!=3 or x.shape[1:]!=(3,FEATURES) or sections.ndim!=1 or len(sections)!=len(x):
        raise ValueError("unpaired examples")
    z = cell.representation(x[:,0])
    sign = (z>0).float()*2.-1.
    # A one-bit impression during practice, straight-through gradients.
    code = z+(sign/WIDTH**.5-z).detach()
    cues = cell.representation(x[:,1:].flatten(0,1),True).unflatten(0,(-1,2))
    cues = F.normalize(F.dropout(cues,dropout,training=cell.training),dim=2)
    score = cues@code.T
    labels = torch.arange(len(x),device=x.device)
    # Same-section negatives are more relevant than different books.
    own = sections[:,None]==sections[None,:]
    single = F.cross_entropy((score*23).flatten(0,1),labels.repeat_interleave(2))
    pair = F.cross_entropy((score.mean(1)*35.).masked_fill(~own,-1.e4),labels)
    return single+pair


def restore(path,manifest):
    with safe_open(path,framework="pt") as saved:
        meta = json.loads(saved.metadata()["protocol"])
    if (meta["cell"]!=digest(__file__) or meta["features"]!=digest(hearing.__file__)
            or manifest!=meta["weights"]):
        raise ValueError("frozen code and features required")
    net = Binding()
    net.load_state_dict(load_file(path),strict=True)
    return net.eval().requires_grad_(False)
