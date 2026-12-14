"""All-screen RGB and local motion. No text, click positions or app signals."""
from dataclasses import dataclass,asdict
import json

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch import nn
from torch.nn import functional as F

from . import file_cell
from .backbone import file_id
from .file_cell import Outputs,Project


def retina(before,after):
    """Pool every pixel on a regular grid; no annotation or selected crop."""
    if (before.shape!=after.shape or before.dtype!=np.uint8 or after.dtype!=np.uint8 or
            before.ndim!=3 or before.shape[-1]!=3 or min(before.shape[:2])<32 or max(before.shape[:2])>4096):
        raise ValueError("two matching RGB frames required")
    a,b = torch.tensor(np.stack([before,after])).float().permute(0,3,1,2)/255
    return F.adaptive_avg_pool2d(torch.stack([a,(b-a).abs()]),(20,32)).flatten(1)


@dataclass(frozen=True)
class Eye:
    width: int = 32
    cells: int = 20*32*3


class Viewer(nn.Module):
    def __init__(self,c=Eye()):
        super().__init__()
        self.c = c
        self.front = nn.ModuleList(Project(2,c.cells,c.width) for _ in range(2))
        self.cell = nn.GRUCell(c.width,c.width)
        self.ask = nn.Embedding(2,c.width)
        self.norm = nn.LayerNorm(c.width)
        self.head = Outputs(c.width)

    def center(self,a,b):
        self.front[0].center(a)
        self.front[1].center(b)

    def sense(self,frame,old=None,*,motion=True,scene=True):
        if (frame.ndim!=3 or frame.shape[1:]!=(2,self.c.cells)
                or (old is not None and old.shape!=(len(frame),self.c.width))):
            raise ValueError("only two pooled directions per tile and a declared memory")
        branch = self.front[int(old is not None)]
        mask = torch.tensor([scene,motion],dtype=torch.bool)[None,:,None]
        projected = branch(torch.where(mask,frame,branch.origin))
        return self.cell(projected,old)

    def decide(self,state,preference,*,read=True):
        if preference.ndim!=1 or len(preference)!=len(state) or (preference<0).any() or (preference>1).any():
            raise ValueError("one late preference per scene")
        late = self.ask(preference)
        return self.head(self.norm(state),late if read else torch.zeros_like(late))

    def forward(self,a,b,preference):
        return self.decide(self.sense(b,self.sense(a)),preference)


def save(viewer,path,recipe):
    if path.exists():
        raise FileExistsError("keep previous weights")
    meta = dict(version=file_id(__file__),outputs=file_id(file_cell.__file__),
                shape=asdict(viewer.c),recipe=recipe)
    save_file(viewer.state_dict(),str(path),metadata={"config":json.dumps(meta)})
    return dict(config=meta,digest=file_id(path))


def read(path):
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["config"])
    if meta["version"]!=file_id(__file__) or meta["outputs"]!=file_id(file_cell.__file__):
        raise ValueError("incompatible sensory weights")
    model = Viewer(Eye(**meta["shape"]))
    model.load_state_dict(load_file(str(path)))
    if not all(torch.isfinite(x).all() for x in model.state_dict().values()):
        raise ValueError("invalid coefficients")
    return model.eval().requires_grad_(False),meta
