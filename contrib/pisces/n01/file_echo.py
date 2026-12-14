"""A strict, recurrent READ → current visible text → WRITE transition.

During the receipt turn the only outgoing signal is a learned projection
of causal WRITE activations, without a residual path from the old state.
The first turn and late action readout reuse a chosen small controller.
"""
from collections import defaultdict
from dataclasses import asdict,dataclass
import json

from safetensors import safe_open
from safetensors.torch import save_file,load_file
import torch
from torch import nn
from torch.nn import functional as F

from . import semantic
from .backbone import file_id
from .semantic import Survey


@dataclass(frozen=True)
class Spec:
    d: int
    width: int
    scale: float
    seed: int
    probes: int = 4
    strength: float = .75


class Exchange(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c = c
        g = torch.Generator().manual_seed(c.seed)
        self.survey = Survey(c.width,c.scale,c.probes).requires_grad_(False)
        self.expand = nn.Linear(c.d,c.width*c.probes,bias=False)
        with torch.no_grad():
            self.expand.weight.normal_(std=c.d**-.5,generator=g)
        self.register_buffer("origin",torch.zeros(1,2,c.width))
        self.reduce = nn.Linear(2*c.width,c.d)

    def read(self,before):
        c = self.c
        if before.ndim!=2 or before.shape[1]!=c.d:
            raise ValueError("wrong prior")
        norm = F.layer_norm(before,(c.d,))
        bridge = self.expand(norm).reshape(len(before),c.probes,c.width)
        return self.survey.initial+c.scale*c.strength*bridge

    def capture(self,pipe,before,notices):
        if len(before)!=len(notices):
            raise ValueError("state and observation batch mismatch")
        # WORD and OBS channels are discarded. Only the two WRITE channels leave.
        return self.survey(pipe,notices,self.read(before))[:,2:].contiguous()

    def normalize(self,traces):
        if traces.shape[1:]!=(2,self.c.width):
            raise ValueError("only the frozen WRITE directions are admissible")
        return F.normalize(traces-self.origin,dim=-1).flatten(1)

    def forward(self,pipe,before,notices):
        return self.reduce(self.normalize(self.capture(pipe,before,notices)))

    @torch.no_grad()
    def regress(self,traces,targets,penalty):
        if (len(traces)!=len(targets) or targets.shape[1:]!=(self.c.d,) or
                not torch.isfinite(targets).all() or not torch.isfinite(traces).all() or penalty<=0):
            raise ValueError("need aligned finite teaching states")
        self.origin.copy_(traces.mean(0,keepdim=True))
        x = self.normalize(traces).double()
        y = targets.double()
        x0,y0 = x.mean(0),y.mean(0)
        x -= x0
        y -= y0
        gram = x@x.T
        reg = penalty*gram.diag().mean()
        if not reg>0:
            raise ValueError("no signal")
        matrix = x.T@torch.linalg.solve(gram+torch.eye(len(x),dtype=x.dtype)*reg,y)
        self.reduce.weight.copy_(matrix.T)
        self.reduce.bias.copy_(y0-x0@matrix)
        return float((x@matrix-y).square().mean()/y.square().mean().clamp_min(1.e-12))


def examples(first,k):
    """Diverse anchors without using labels, actions or any later message."""
    if first.ndim!=2 or not 1<=k<=len(first) or not first.isfinite().all():
        raise ValueError("invalid design matrix")
    selected = []
    distances = (first-first.mean(0)).square().sum(-1)
    for _ in range(k):
        center = int(distances.argmax())
        selected.append(center)
        nxt = (first-first[center]).square().sum(-1)
        distances = torch.minimum(distances,nxt) if len(selected)>1 else nxt
        distances[selected] = -1.
    return torch.tensor(selected)


def chunks(pipe,before,lines,batch):
    if batch<1 or not len(lines) or len(lines)!=len(before):
        raise ValueError("nonempty matching batches")
    groups = defaultdict(list)
    for i,line in enumerate(lines):
        groups[pipe.tokens([line]).size(1)].append(i)
    for key in sorted(groups):
        rows = groups[key]
        for start in range(0,len(rows),batch):
            ids = rows[start:start+batch]
            yield ids,before[ids],[lines[i] for i in ids]


@torch.no_grad()
def encode(net,pipe,before,lines,batch,*,capture=False):
    # Compute exact duplicates once. This cache is local to this invocation.
    if len(before)!=len(lines) or not before.isfinite().all():
        raise ValueError("invalid states")
    index,subset,reverse = {},[],[]
    for i,line in enumerate(lines):
        key = (line,tuple(before[i].tolist()))
        if key not in index:
            index[key] = len(subset)
            subset.append(i)
        reverse.append(index[key])
    rows = [None]*len(subset)
    call = net.capture if capture else net
    for ids,old,parts in chunks(pipe,before[subset],[lines[i] for i in subset],batch):
        encoded = call(pipe,old,parts)
        for i,row in zip(ids,encoded,strict=True):
            rows[i] = row.clone()
    data = torch.stack(rows)
    if not data.isfinite().all():
        raise ValueError("invalid semantic update")
    return data[reverse],len(subset)


def preserve(net,path,version,parent,extra):
    if path.exists():
        raise FileExistsError("new checkpoint expected")
    config = dict(spec=asdict(net.c),program=file_id(__file__),survey=file_id(semantic.__file__),
                  teacher=file_id(parent),revision=version,training=extra)
    save_file(net.state_dict(),str(path),metadata={"config":json.dumps(config)})
    return dict(digest=file_id(path),config=config)


def restore(path,version,parent):
    with safe_open(path,framework="pt") as f:
        config = json.loads(f.metadata()["config"])
    if (config["revision"]!=version or config["teacher"]!=file_id(parent) or
            config["program"]!=file_id(__file__) or config["survey"]!=file_id(semantic.__file__)):
        raise ValueError("incompatible backbone, handoff, state or previous learner")
    net = Exchange(Spec(**config["spec"]))
    net.load_state_dict(load_file(str(path)))
    if not all(t.isfinite().all() for t in net.state_dict().values()):
        raise ValueError("invalid checkpoint")
    return net.eval().requires_grad_(False),config
