"""A small permutation-equivariant reader of references into active memory.

The text adapter finds exact mentions of caller-supplied handles. The neural
scorer sees one shared placeholder, not the handles or the order of options.
A read returns a proposal over the current handles and an insufficient-evidence
alternative. It has no evidence-writing or executing authority.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from .reference import Query


SIZE = 4096
PAD,START,NAME,ASK,STOP = range(5)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def spans(query):
    """Longest exact span first at each location. This IS an input prior."""
    ids = {s:i for i,s in enumerate(query.candidates)}
    pattern = "|".join(map(re.escape,sorted(ids,key=lambda x:(-len(x),x))))
    def scan(text):
        cursor = 0
        for match in re.finditer(pattern,text):
            for char in text[cursor:match.start()]:
                yield char,-1
            yield None,ids[match.group()]
            cursor = match.end()
        for char in text[cursor:]:
            yield char,-1
    return tuple(scan(query.report)),tuple(scan(query.question))


def sequence(query):
    first,last = spans(query)
    row = [(START,-1,0,0)]
    for section,(part,other) in enumerate(((first,last),(last,first))):
        if section:
            row.append((ASK,-1,section,0))
        seen = {c for c,j in other if j<0}
        for symbol,j in part:
            key = NAME if symbol is None else 5+ord(symbol)%(SIZE-5)
            row.append((key,j,section,int(symbol in seen)))
    row.append((STOP,-1,1,0))
    return row


def batch(queries):
    if not 1<=len(queries)<=4096 or not all(isinstance(q,Query) for q in queries):
        raise ValueError("bounded queries required")
    parts = [torch.tensor(sequence(q),dtype=torch.long) for q in queries]
    counts = torch.tensor([len(q.candidates) for q in queries])
    return nn.utils.rnn.pad_sequence(parts,batch_first=True),counts


class Reader(nn.Module):
    """One tied scorer for each key and a separate abstention score."""
    def __init__(self,width=32):
        super().__init__()
        self.width = width
        self.alphabet = nn.Embedding(SIZE,width,padding_idx=PAD)
        self.region = nn.Embedding(4,width)
        self.blocks = nn.ModuleList([nn.Conv1d(width,width,3,dilation=d,padding=d) for d in (1,2,4,8)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in self.blocks])
        self.pool = nn.Linear(width,2)
        self.null = nn.Parameter(torch.randn(width)*.05)
        self.out = nn.Sequential(nn.Linear(3*width+1,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,words,count):
        ids,link,part,repeat = words.unbind(-1)
        mask = ids.ne(PAD).unsqueeze(-1)
        x = self.alphabet(ids)+self.region(2*part+repeat)
        for layer,norm in zip(self.blocks,self.norms):
            update = layer((mask*x).transpose(1,2)).transpose(1,2)
            x = norm(x+F.silu(update))
        # Shared report/question summary. No dynamic key is associated with
        # a learned row, an ordinal input feature or an action channel.
        global_code = self.pool(x).masked_fill(~mask,-torch.inf).softmax(1).transpose(1,2)@x
        keys = torch.arange(int(count.max())+1,device=x.device)
        reject = keys==count[:,None]
        matches = ((link[:,:,None]==keys)&mask&(ids==NAME)[:,:,None]).to(x.dtype)
        mass = matches.sum(1).unsqueeze(-1)
        local = matches.transpose(1,2)@x/mass.clamp_min(1.)
        local = torch.where(reject[:,:,None],self.null,local)
        context = global_code.flatten(1)[:,None].expand(-1,len(keys),-1)
        value = torch.cat([local,context,mass.log1p()],-1)
        return self.out(value).squeeze(-1).masked_fill(keys>count[:,None],-torch.inf)

    @torch.inference_mode()
    def propose(self,query):
        scores = self(*batch([query]))[0].softmax(-1)
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite interpretation")
        return tuple(scores.tolist())


def save(path,reader,provenance):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError("new reader destination required")
    meta = dict(width=reader.width,implementation=digest(__file__),practice=provenance)
    save_file(reader.state_dict(),str(path),metadata={"info":json.dumps(meta,sort_keys=True)})
    return dict(meta,digest=digest(path))


@dataclass(frozen=True)
class Adapter:
    model: Reader
    revision: str

    def __call__(self,query):
        return self.model.propose(query)


def load(path):
    with safe_open(path,framework="pt") as store:
        info = json.loads(store.metadata()["info"])
        if info["implementation"]!=digest(__file__) or not 4<=info["width"]<=128:
            raise ValueError("incompatible weights")
        with torch.random.fork_rng(devices=[]):
            reader = Reader(info["width"])
        reader.load_state_dict({k:store.get_tensor(k) for k in store.keys()})
    if not all(p.isfinite().all() for p in reader.parameters()):
        raise ValueError("nonfinite parameters")
    return Adapter(reader.requires_grad_(False).eval(),digest(path))
