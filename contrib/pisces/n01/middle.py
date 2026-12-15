"""One item-conditioned intervention at the output of Qwen block 16.

The only owner of facts, authority and time is still the journal. Both
ordinary generation and consolidation use SlotBank.forward and Middle.read.
No attention tensors or recurrent state survive a change of prefix.
"""
from dataclasses import dataclass
from hashlib import sha256
import math

import torch
from torch import nn
from torch.nn import functional as F

from .conjecture import digest


VERSION = "pisces-middle/1"
WIDTH, DIM, HEADS, CUT = 2560, 256, 4, 16
CAPACITY, MAX_SLOTS = 32, 64
MATRIX = "mlp.down_proj.weight"
ROLES = ("observation","claim","support","revision","issue","thought","action","receipt",
         "question","document","percept","world")
STATUS = ("observed","proposed","tentative","confirmed","contested","deferred","reported")
FEATURES = 2+len(ROLES)+len(STATUS)


def fingerprint(tensor):
    t = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return sha256(t.numpy().tobytes()).hexdigest()


def validate_backbone(model):
    layers = model.model.language_model.layers
    if (len(layers)!=32 or model.config.text_config.hidden_size!=WIDTH or
            tuple(layers[CUT].mlp.down_proj.weight.shape)!=(WIDTH,9216) or
            any(layer.layer_type!=model.config.text_config.layer_types[i]
                for i,layer in enumerate(layers))):
        raise ValueError("unrecognised decoder geometry")
    return layers[CUT].mlp.down_proj


def item(role,source,version,at,text,status="observed",*,roots=(),until=None):
    if (role not in ROLES or status not in STATUS or not source or not version
            or type(at)!=int or at<0 or (until is not None and (type(until)!=int or until<=at))
            or not isinstance(text,str) or not text.strip() or len(text)>1200):
        raise ValueError("invalid versioned memory item")
    return dict(role=role,source=source,version=version,at=at,until=until,text=text,
                status=status,roots=sorted(set(roots or [source])))


def content(record):
    # Source labels and conditions belong in the memory, not in the query.
    # Structural IDs (e.g. hashes) are preserved for provenance outside it.
    return record["text"].replace("<|","＜｜")


def features(record,when):
    if (record["at"]>when or record["until"] is not None and record["until"]<=when):
        raise ValueError("slot is not valid at this frontier")
    return ([float(record["role"]==tag) for tag in ROLES]+
            [float(record["status"]==tag) for tag in STATUS]+
            [math.log1p((when-record["at"])/1.e6)/16,min(1.,len(record["roots"])/8)])


def summarize(hidden):
    """Sufficient frozen input to the writer, never an already learned slot."""
    if hidden.ndim!=2 or hidden.size(-1)!=WIDTH or not hidden.size(0):
        raise ValueError("empty item")
    return torch.stack((hidden.float().mean(0),hidden[-1].float())).to(torch.bfloat16)


def norm(x):
    return F.rms_norm(x.float(),(x.size(-1),),eps=1.e-6)


@dataclass
class Memory:
    slots: torch.Tensor
    mask: torch.Tensor


class SlotBank(nn.Module):
    """Each independent item's local encoding is recomputed through a writer."""
    def __init__(self):
        super().__init__()
        self.pool = nn.Linear(WIDTH,1,bias=False)
        self.write = nn.Linear(WIDTH,DIM,bias=False)
        self.context = nn.Linear(FEATURES,DIM,bias=False)
        self.temporal = nn.GRUCell(48,48)
        self.local = nn.Linear(48,DIM,bias=False)
        self.scale = nn.LayerNorm(DIM)

    def forward(self,packed,metadata,mask=None,state=None):
        # A local state supplements independently encoded content. It cannot
        # reconstruct a set of items from a pooled controller vector.
        if (packed.ndim!=4 or packed.shape[2:]!=(2,WIDTH) or
                metadata.shape!=(*packed.shape[:2],FEATURES)):
            raise ValueError("item geometry")
        x = norm(packed)
        weighted = (self.pool(x).softmax(-2)*x).sum(-2)
        slots = self.write(weighted)+self.context(metadata.float())
        if mask is None:
            mask = torch.ones(slots.shape[:2],dtype=torch.bool,device=slots.device)
        if mask.dtype!=torch.bool or mask.shape!=slots.shape[:2]:
            raise ValueError("bad memory mask")
        if state is not None:
            if state.shape!=(len(slots),2,48):
                raise ValueError("two causal local states required")
            earlier,now = state.float().unbind(1)
            update = self.temporal(norm(now),earlier)
            slots = torch.cat((slots,self.local(norm(now+update))[:,None]),1)
            mask = torch.cat((mask,mask.new_ones((len(mask),1))),1)
        if slots.size(1)>MAX_SLOTS:
            raise ValueError("excessive slot count")
        return Memory(self.scale(slots),mask)


class Middle(nn.Module):
    def __init__(self):
        super().__init__()
        self.writer = SlotBank()
        self.q = nn.Linear(WIDTH,DIM,bias=False)
        self.k = nn.Linear(DIM,DIM,bias=False)
        self.v = nn.Linear(DIM,DIM,bias=False)
        self.o = nn.Linear(DIM,WIDTH,bias=False)
        self.gate = nn.Parameter(torch.tensor(0.))

    def read(self,hidden,bank):
        if bank is None or bank.slots.size(1)==0 or not bank.mask.any():
            return hidden
        if hidden.ndim!=3 or hidden.shape[0]!=bank.slots.size(0) or hidden.size(-1)!=WIDTH:
            raise ValueError("incompatible queries")
        def heads(x):
            return x.reshape(len(x),-1,HEADS,DIM//HEADS).transpose(1,2)
        # One frozen bank per generation segment, fresh queries on every token.
        x = hidden.float()
        q = heads(self.q(norm(x)))
        k,v = heads(self.k(bank.slots)),heads(self.v(bank.slots))
        value = F.scaled_dot_product_attention(q,k,v,attn_mask=bank.mask[:,None,None,:])
        out = self.o(value.transpose(1,2).reshape(len(x),-1,DIM))
        scale = x.detach().square().mean(-1,keepdim=True).clamp_min(1.e-12).sqrt()
        delta = self.gate.tanh()*out*scale
        return torch.where(bank.mask.any(1)[:,None,None],x+delta,x).to(hidden.dtype)


def text_ids(tokenizer,entry,limit=128):
    ids = tokenizer.encode(content(entry),add_special_tokens=False)
    if not ids:
        raise ValueError("unencodable item")
    return ids[:limit],len(ids)


@torch.no_grad()
def encode_items(model,tokenizer,records,cache,identity,*,limit=128):
    """Encode separately. No question, later evidence or answer enters H16."""
    from .middle_forward import prefix
    keys,blocks,manifests = [],[],[]
    for entry in records:
        ids,n = text_ids(tokenizer,entry,limit)
        bound = dict(encoder=identity,tokens=digest(ids),processed=len(ids),original=n,
                     grid=[],positions="local-0",attention="causal",shift=None)
        key = digest(bound)
        if key not in cache:
            tensor = torch.tensor([ids],device=model.device)
            cache[key] = summarize(prefix(model,tensor).h[0]).cpu().clone()
            if len(cache)>512:
                del cache[next(iter(cache))]
        keys.append(key)
        blocks.append(cache[key])
        manifests.append(dict(item=digest(entry),source=entry["source"],version=entry["version"],
                              role=entry["role"],at=entry["at"],status=entry["status"],
                              roots=entry["roots"],valid_until=entry["until"],encoding=key,
                              processed=len(ids),original=n))
    if not keys:
        return torch.empty((0,2,WIDTH),device=model.device),manifests
    return torch.stack(blocks).to(model.device),manifests
