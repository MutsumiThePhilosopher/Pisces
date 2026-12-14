"""Pay for at most one later screen if it may improve the predicted outcome."""
from dataclasses import asdict
import json
from typing import NamedTuple

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch import nn

from . import file_cell,sight
from .backbone import file_id
from .file_cell import Choice,Project

PRICE = .10


def votes(before,after,requested):
    if requested.ndim!=1 or len(requested)!=len(before.word) or requested.dtype!=torch.bool:
        raise ValueError("a binary acquisition per observation required")
    return Choice(*(torch.where(requested[:,None],b,a) for a,b in zip(before,after,strict=True)))


class Glimpse(NamedTuple):
    memory: torch.Tensor
    current: torch.Tensor
    features: torch.Tensor


def indicators(visible,motion,elapsed):
    """No future pixels and no access to the asker at acquisition time."""
    if (elapsed.ndim!=1 or len(elapsed)!=len(motion) or not torch.isfinite(elapsed).all()
            or (elapsed<0).any() or not torch.isfinite(motion).all() or (motion<0).any()):
        raise ValueError("expected elapsed seconds and nonnegative visual change")
    confidence = visible.word.softmax(1)
    peaked = confidence.topk(2,dim=1).values
    entropy = -(confidence*confidence.clamp_min(1.e-9).log()).sum(-1)
    doubt = (1-2*(visible.forecast.sigmoid()-.5).abs()).max(-1).values
    return torch.stack([torch.log1p(10*elapsed),entropy,doubt,1-peaked[:,0]+peaked[:,1],
                        torch.log1p(motion.sum(1)*10),torch.log1p(motion.norm(dim=1)*25),
                        torch.log1p(motion.amax(1)*40)],1)


class Risk(nn.Module):
    """Kernel ridge on held-out gains. Not allowed to see filenames or row numbers."""
    def __init__(self,count):
        super().__init__()
        for name,shape in (("mean",(1,7)),("scale",(1,7)),("points",(count,7)),("coef",(count,))):
            self.register_buffer(name,torch.ones(shape))

    @staticmethod
    def kernel(a,b):
        # Squared distance of very small fixed observations. Avoid stack-size
        # dependent matrix roundoff on the single-example decision path.
        distance = ((a[:,None,:]-b[None,:,:])**2).mean(-1)
        return torch.exp(-distance)+.10

    @torch.no_grad()
    def fit(self,examples,delta):
        n = len(self.points)
        if (examples.shape!=self.points.shape or delta.shape!=(n,) or n<2
                or not torch.isfinite(examples).all() or not torch.isfinite(delta).all()
                or delta.abs().max()>1):
            raise ValueError("invalid counterfactuals")
        self.mean.copy_(examples.mean(0))
        self.scale.copy_(examples.std(0).clamp_min(.15))
        self.points.copy_(((examples-self.mean)/self.scale).clamp(-4,4))
        gram = self.kernel(self.points,self.points)
        self.coef.copy_(torch.linalg.solve(gram+.40*torch.eye(n),delta.float()))

    def forward(self,x):
        basis = self.kernel(((x-self.mean)/self.scale).clamp(-4,4),self.points)
        estimate = (basis*self.coef).sum(-1).clamp(-1,1)
        if not torch.isfinite(estimate).all():
            raise ValueError("invalid value estimate")
        return estimate


class Observer(nn.Module):
    def __init__(self,core,count):
        super().__init__()
        self.core = core
        core.requires_grad_(False)
        core.front.requires_grad_(True)
        core.cell.requires_grad_(True)
        self.fresh = Project(1,core.c.cells,core.c.width)
        self.risk = Risk(count)

    def initial(self,a):
        return self.core.sense(a)

    def early(self,past,b,elapsed):
        update = self.core.sense(b,past)
        # Ask no question here, even a randomly sampled one. The action
        # preference never reaches the common word and outcome readouts.
        normalized = self.core.norm(update)
        read = Choice(self.core.head.word(normalized),self.core.head.forecast(normalized),None)
        return Glimpse(past,update,indicators(read,b[:,1],elapsed))

    def freshen(self,past,frame):
        if frame.shape!=(len(past),1,self.core.c.cells):
            raise ValueError("one fresh view required")
        return self.core.cell(self.fresh(frame),past)

    def decide(self,x,pref):
        return self.core.decide(x,pref)


def version():
    return dict(eye=file_id(sight.__file__),readout=file_id(file_cell.__file__),review=file_id(__file__))


def save(net,path,recipe):
    if path.exists():
        raise FileExistsError("new model required")
    meta = dict(source=version(),shape=asdict(net.core.c),recipe=recipe,
                size=len(net.risk.points),cost=PRICE)
    save_file(net.state_dict(),path,metadata={"config":json.dumps(meta)})
    return file_id(path)


def read(path):
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["config"])
    if meta["source"]!=version() or meta["cost"]!=PRICE or meta["shape"]!=asdict(sight.Eye()):
        raise ValueError("incompatible observer")
    if type(meta["size"])!=int or not 1<=meta["size"]<=4096:
        raise ValueError("invalid risk size")
    observer = Observer(sight.Viewer(),meta["size"])
    observer.load_state_dict(load_file(str(path)))
    if (not all(x.isfinite().all() for x in observer.state_dict().values())
            or not (observer.risk.scale>0).all()):
        raise ValueError("invalid weights")
    return observer.eval().requires_grad_(False),meta
