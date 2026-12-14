"""A small recurrent reader with attention to local order and bounded familiarity.

The inputs are Unicode characters. Gates and attention receive no role,
filename or word span annotations. The action preference is read late.
"""
from dataclasses import dataclass,asdict
import json

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch import nn
from torch.nn import functional as F

from . import file_cell,file_order_data
from .backbone import file_id


@dataclass(frozen=True)
class Size:
    model: str = "ordered"
    hidden: int = 64
    local: int = 32
    attention: int = 4
    sketch: int = 509
    alphabet: int = 4093


class Sequence(nn.Module):
    def __init__(self,c):
        super().__init__()
        d = c.local
        self.count = c.attention
        self.map = nn.Linear(d+4,d)
        self.steps = nn.ModuleList(nn.Conv1d(d,d*2,5,padding=2*k,dilation=k) for k in (1,1,2))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in self.steps)
        self.scores = nn.Linear(d,c.attention)
        self.compress = nn.Sequential(nn.Linear(c.attention*d,c.hidden),nn.LayerNorm(c.hidden),nn.SiLU())
        self.salience = nn.Linear(d,1)

    def forward(self,features,valid,echo):
        pos = valid.long().cumsum(1).float()/valid.long().sum(1,keepdim=True)
        waves = torch.stack([pos,torch.sin(pos*3.14159265),torch.cos(pos*6.28318531),echo],2)
        y = self.map(torch.cat((features,waves),2))
        for kernel,norm in zip(self.steps,self.norms):
            normalized = norm(y)*valid[:,:,None]
            branch = F.glu(kernel(normalized.transpose(1,2)).transpose(1,2),dim=-1)
            y = y+branch
        weights = self.scores(y).masked_fill(~valid[:,:,None],-torch.inf).softmax(1)
        state = weights.transpose(1,2)@y
        keep = self.salience(y).squeeze(2).sigmoid()*valid
        return self.compress(state.flatten(1)),keep


class Controller(nn.Module):
    def __init__(self,c):
        super().__init__()
        if c.model not in ("ordered","local","bag") or min(c.local,c.hidden,c.attention)<1 or c.alphabet<2 or c.sketch<1:
            raise ValueError("invalid model")
        self.c = c
        if c.model=="bag":
            self.maps = nn.ModuleList(nn.Sequential(nn.Linear(c.sketch,c.hidden),
                                                      nn.LayerNorm(c.hidden),nn.SiLU()) for _ in range(3))
        else:
            self.letters = nn.Embedding(c.alphabet+1,c.local,padding_idx=0)
            self.maps = nn.ModuleList(Sequence(c) for _ in range(3))
        self.memory = nn.GRUCell(c.hidden,c.hidden)
        self.head = file_cell.Outputs(c.hidden)
        self.norm = nn.LayerNorm(c.hidden)

    def observation(self,text,role,before=None):
        c = self.c
        if (text.ndim!=2 or text.dtype!=torch.long or text.size(1)>160 or not text.size(1)
                or (text[:,0]<=0).any() or (text<0).any() or (text>1114111).any()
                or ((text[:,1:]!=0)&(text[:,:-1]==0)).any()):
            raise ValueError("plain code points with optional right padding")
        mask = text>0
        index = text.remainder(c.sketch)
        if c.model=="bag":
            # Exactly invariant, including accumulation order.
            counts = torch.zeros(len(text),c.sketch,device=text.device).scatter_add(1,index,mask.float())
            return self.maps[role](counts),None
        embedded = self.letters((1+text.remainder(c.alphabet))*mask)
        echo = embedded.new_zeros(mask.shape) if before is None else before.gather(1,index)
        vector,keep = self.maps[role](embedded,mask,echo)
        extra = None
        if role==0 and c.model=="ordered":
            extra = torch.zeros(len(text),c.sketch,device=text.device).scatter_add(1,index,keep)
        return vector,extra

    @property
    def carried(self):
        return self.c.hidden+(self.c.sketch if self.c.model=="ordered" else 0)

    def first(self,text):
        vector,trace = self.observation(text,0)
        state = self.memory(vector)
        return state if trace is None else torch.cat((state,trace),1)

    def second(self,before,text,*,recall=True):
        if before.shape!=(len(text),self.carried):
            raise ValueError("prior width mismatch")
        d = self.c.hidden
        trace = before[:,d:] if recall and self.c.model=="ordered" else None
        vector,_ = self.observation(text,1,trace)
        return self.memory(vector,before[:,:d])

    def last(self,state,text,*,read=True):
        if state.shape!=(len(text),self.c.hidden):
            raise ValueError("current state width mismatch")
        preference,_ = self.observation(text,2)
        return self.head(self.norm(state),preference if read else torch.zeros_like(preference))

    def forward(self,x,y,q):
        return self.last(self.second(self.first(x),y),q)


def pack(model,path,info):
    if path.exists():
        raise FileExistsError("new checkpoint required")
    config = dict(shape=asdict(model.c),training=info,source=file_id(__file__),
                  outputs=file_id(file_cell.__file__),data=file_order_data.version())
    save_file(model.state_dict(),str(path),metadata={"config":json.dumps(config)})
    return dict(digest=file_id(path),config=config)


def restore(path):
    with safe_open(path,framework="pt") as f:
        entry = json.loads(f.metadata()["config"])
    if (entry["source"]!=file_id(__file__) or entry["outputs"]!=file_id(file_cell.__file__)
            or entry["data"]!=file_order_data.version()):
        raise ValueError("wrong version")
    now = Controller(Size(**entry["shape"]))
    now.load_state_dict(load_file(str(path)))
    if any(not p.isfinite().all() for p in now.parameters()):
        raise ValueError("invalid parameters")
    return now.requires_grad_(False).eval(),entry
