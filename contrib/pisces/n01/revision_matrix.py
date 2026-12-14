"""Factor the effect of an utterance from the current belief, using observed outcomes.

The rollout bank is disposable. All that survives training is a set of
linear projections and a low-order tensor predicting the next belief. The
module never loads source texts, offsets or an edit identifier at use time.
"""
from dataclasses import dataclass,asdict
import json

from safetensors import safe_open
from safetensors.torch import save_file,load_file
import torch
from torch import nn
from torch.nn import functional as F

from . import revision_capture
from .backbone import file_id


def grouping(receipts):
    """Look for equivalence under the observed interventions, not string overlap."""
    if (receipts.ndim!=3 or receipts.dtype!=torch.bool or min(receipts.shape)<1
            or (receipts.sum(-1)>1).any()):
        raise ValueError("one collection of observed page results per utterance")
    return receipts.flatten(1).long().unique(dim=0,return_inverse=True)[1]


class LinearRead(nn.Module):
    def __init__(self,channels,width,outputs):
        super().__init__()
        self.register_buffer("origin",torch.zeros(1,channels,width))
        self.register_buffer("weight",torch.zeros(channels*width,outputs))
        self.register_buffer("average",torch.zeros(1,outputs))

    def features(self,x):
        if x.ndim!=3 or x.shape[1:]!=self.origin.shape[1:] or not x.isfinite().all():
            raise ValueError("invalid input vectors")
        return F.normalize(x-self.origin,dim=-1).flatten(1)/x.size(1)**.5

    @torch.no_grad()
    def calibrate(self,x,y):
        if x.size(0)!=y.size(0) or y.ndim!=1 or y.dtype!=torch.long:
            raise ValueError("unaligned training labels")
        self.origin.copy_(x.mean(0))
        rows = self.features(x).double()
        values = F.one_hot(y,self.weight.size(1)).double()
        self.average.copy_(values.mean(0))
        loss = values-values.mean(0)
        self.weight.copy_(rows.T@torch.linalg.solve(rows@rows.T+.12*torch.eye(len(rows)),loss))

    def forward(self,x):
        return ((self.features(x)@self.weight+self.average)*12).softmax(-1)


@dataclass(frozen=True)
class Size:
    anchors:int
    effects:int
    width:int
    latent:int
    glyphs:int=1024


class Dynamics(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c = c
        self.recover = LinearRead(2,c.width,c.anchors)
        self.semantic = LinearRead(2,c.width,c.effects)
        self.context_free = LinearRead(2,c.width,c.effects)
        self.lexical = LinearRead(1,c.glyphs,c.effects)
        self.register_buffer("directions",torch.zeros(c.anchors,c.latent))
        self.register_buffer("outcome",torch.zeros(c.anchors,c.effects,c.latent))
        self.register_buffer("shuffled",torch.zeros(c.anchors,c.effects,c.latent))

    def mix(self,history,change,*,shuffle=False):
        if history.shape!=(len(change),self.c.anchors) or change.shape!=(len(history),self.c.effects):
            raise ValueError("incompatible inferred states")
        return torch.einsum("ni,nj,ijd->nd",history,change,self.shuffled if shuffle else self.outcome)

    def strict(self,writes):
        return self.mix(self.recover(writes),self.semantic(writes))

    def controls(self,writes,neutral,old,characters):
        prior = self.recover(writes)
        operation = self.semantic(writes)
        stripped = self.recover(neutral)
        simple = self.lexical(characters)
        distance = F.normalize(old,dim=-1)@F.normalize(self.directions,dim=-1).T
        independent = F.one_hot(distance.argmax(1),self.c.anchors).float()
        return dict(matrix=self.mix(prior,operation),
                    matrix_cut=self.mix(stripped,self.semantic(neutral)),
                    matrix_no_message=self.mix(prior,torch.full_like(operation,1/self.c.effects)),
                    matrix_shuffled=self.mix(prior,operation,shuffle=True),
                    joint_lexical=self.mix(prior,simple),late_lexical=self.mix(independent,simple),
                    late_semantic=self.mix(independent,self.context_free(neutral)))


@torch.no_grad()
def calibrate(directions,table,glyphs,receipts,old_groups,successors):
    """Use only old cluster assignments and experienced after-states."""
    n = len(directions)
    ids = grouping(receipts)
    count = int(ids.max())+1
    if (table.shape[:3]!=(n+1,len(ids),2) or successors.shape!=(len(ids),len(old_groups),directions.size(1))
            or len(glyphs)!=len(ids) or len(old_groups)!=receipts.size(1)):
        raise ValueError("mismatched training effects")
    c = Size(n,count,table.size(-1),directions.size(1),glyphs.size(-1))
    net = Dynamics(c)
    net.directions.copy_(directions)
    inputs = table[:-1].flatten(0,1)
    net.recover.calibrate(inputs,torch.arange(n).repeat_interleave(len(ids)))
    net.semantic.calibrate(inputs,ids.repeat(n))
    net.context_free.calibrate(table[-1],ids)
    net.lexical.calibrate(glyphs,ids)
    order = torch.randperm(successors.size(1),generator=torch.Generator().manual_seed(18181))
    for i in range(n):
        select = old_groups==i
        if not select.any():
            raise ValueError("no observed effect for an old direction")
        for j in range(count):
            values = successors[ids==j]
            net.outcome[i,j].copy_(values[:,select].mean((0,1)))
            net.shuffled[i,j].copy_(values[:,order[select]].mean((0,1)))
    return net.eval()


def save(net,path,record):
    if path.exists() or not all(x.isfinite().all() for x in net.state_dict().values()):
        raise ValueError("invalid model or occupied path")
    setup = dict(source=file_id(__file__),shape=asdict(net.c),course=record)
    save_file(net.state_dict(),path,metadata={"fit":json.dumps(setup,allow_nan=False)})
    return dict(weights=file_id(path),config=setup)


def restore(path,pin):
    with safe_open(path,framework="pt") as f:
        config = json.loads(f.metadata()["fit"])
    if config["source"]!=file_id(__file__) or config["course"]["identity"]!=pin:
        raise ValueError("incompatible training")
    n = Dynamics(Size(**config["shape"]))
    n.load_state_dict(load_file(str(path)))
    if not all(x.isfinite().all() for x in n.state_dict().values()):
        raise ValueError("bad learned weights")
    return n.requires_grad_(False).eval()
