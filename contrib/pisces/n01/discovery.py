"""Forecast tool behavior from impressions; infer the current behavior from outcomes.

The latent alternatives correspond to past groups of actual receipts,
not predicates about search syntax. A seventh alternative accounts for
unpredictable returns. No hypothetical observation may enter experience.
"""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class TextPair(NamedTuple):
    path: torch.Tensor
    pattern: torch.Tensor

    def index(self, rows):
        return TextPair(*(a[rows] for a in self))


def strings(samples, tokenizer=None):
    from .lexicon import encode
    def encode_text(text):
        if tokenizer is not None:
            return encode(tokenizer,text)
        rows = [torch.tensor(list(t.encode("utf-8")),dtype=torch.long) for t in text]
        return nn.utils.rnn.pad_sequence(rows,batch_first=True,padding_value=-1)
    if not samples:
        raise ValueError("empty experiment")
    return TextPair(encode_text([p.target for p in samples]),encode_text([p.expression for p in samples]))


class Forecast(nn.Module):
    """One shared encoder, separate predictive activations for historical settings."""
    def __init__(self, channels, vocabulary=None, hidden=40):
        super().__init__()
        self.vocabulary = vocabulary
        self.hidden = hidden
        self.channels = channels
        if vocabulary is not None:
            self.input = nn.Linear(vocabulary.codes.size(1), hidden, bias=False)
        else:
            self.input = nn.Embedding(256,hidden)
        self.near = nn.Conv1d(hidden,hidden,3,padding=1)
        self.fuse = nn.Sequential(nn.Linear(hidden*2+4,hidden),nn.SiLU(),nn.LayerNorm(hidden))
        self.far = nn.Conv1d(hidden,hidden,3,padding=1)
        self.predict = nn.Sequential(nn.LayerNorm(hidden*6+2),nn.Linear(hidden*6+2,96),
                                     nn.SiLU(),nn.Dropout(.08),nn.Linear(96,channels))

    def embed(self, ids):
        mask = ids>=0
        if self.vocabulary is None:
            x = self.input(ids.clamp_min(0))
        else:
            items,_,_ = self.vocabulary(ids,torch.zeros(len(ids),dtype=torch.bool))
            x = self.input(F.layer_norm(items,(items.shape[-1],)))
        x = x*mask[:,:,None]
        y = x+F.silu(self.near(x.transpose(1,2)).transpose(1,2))
        return y*mask[:,:,None],mask

    def match(self, x, y, mask, other):
        weight = torch.bmm(F.normalize(x,dim=-1),F.normalize(y,dim=-1).transpose(1,2))
        keep = weight.masked_fill(~other[:,None], -1.e4)
        peak = keep.amax(-1)
        context = torch.bmm((keep*5).softmax(-1),y)
        pos = torch.arange(x.size(1),device=x.device)[None].expand_as(mask)
        end = mask.sum(1,keepdim=True)-1-pos
        signals = torch.stack([peak,(pos==0).float(),(end==0).float(),1./(pos+1)],-1)
        observed = self.fuse(torch.cat((x,context,signals),-1))*mask[:,:,None]
        f = observed+F.silu(self.far(observed.transpose(1,2)).transpose(1,2))
        length = mask.sum(1,keepdim=True).float()
        avg = (f*mask[:,:,None]).sum(1)/length
        summary = f.masked_fill(~mask[:,:,None],-torch.inf).amax(1)
        return torch.cat((avg,summary,f[:,0],length.log()),1)

    def forward(self, token_pair):
        x,a = self.embed(token_pair.path)
        y,b = self.embed(token_pair.pattern)
        representation = torch.cat((self.match(x,y,a,b),self.match(y,x,b,a)),1)
        return self.predict(representation)


def likelihood(logits, *, temperature=1.):
    if logits.ndim!=2 or not torch.isfinite(logits).all() or not 0.1<=temperature<=10:
        raise ValueError("invalid forecast logits")
    return torch.cat(((logits/temperature).sigmoid().clamp(.01,.99),
                      logits.new_full((len(logits),1),.5)),1)


def entropy(x):
    p = x.clamp(1.e-7,1.-1.e-7)
    return -p*p.log2()-(1.-p)*(1.-p).log2()


def alternatives(mass, forecasts):
    """Observable probability, distribution after success, after failure."""
    if (mass.ndim!=1 or forecasts.ndim!=2 or len(mass)!=forecasts.shape[1]
            or not ((forecasts>0)&(forecasts<1)).all() or not (mass>=0).all()
            or not torch.allclose(mass.sum(),mass.new_tensor(1.))):
        raise ValueError("invalid predictive distribution")
    yes, no = mass[None]*forecasts, mass[None]*(1.-forecasts)
    return yes.sum(1),F.normalize(yes,p=1,dim=1),F.normalize(no,p=1,dim=1)


def gain(mass, forecasts):
    """Information about alternative hypotheses, and about future candidate outcomes.

    No further receipts are used. Both branches are internally imagined
    and the mean improvement in expected Brier loss excludes the query itself.
    """
    p,yes,no = alternatives(mass,forecasts)
    learnable = entropy(p)-entropy(forecasts)@mass
    y,n = yes@forecasts.T,no@forecasts.T
    improvement = p[:,None]*(y-p[None]).square()+(1.-p[:,None])*(n-p[None]).square()
    improvement.fill_diagonal_(0.)
    expected = improvement.sum(1)/max(1,len(p)-1)
    return p,learnable.clamp_min(0),expected


@dataclass(frozen=True)
class Experience:
    event: int
    row: torch.Tensor
    found: bool


class Belief:
    """A bounded fast posterior, without words, engine ID, or a result directory."""
    def __init__(self, size, drift=.06):
        if not 0<=drift<=1 or not 2<=size<=64:
            raise ValueError("unknown change model")
        self.mass = torch.full((size,),1./size)
        self.drift = drift
        self.recent = ()
        self.surprise = 0.

    def uncertain(self):
        self.mass = (1.-self.drift)*self.mass+self.drift/len(self.mass)

    def observe(self, result):
        if (not isinstance(result, Experience) or type(result.found) is not bool or
                type(result.event) is not int or not 0<result.event<2**63 or
                result.row.shape!=self.mass.shape or result.row.dtype!=self.mass.dtype or
                result.row.requires_grad):
            raise ValueError("one independent observation required")
        if result.event in self.recent:
            return False
        p,yes,no = alternatives(self.mass,result.row[None])
        prob = p if result.found else 1.-p
        self.surprise = float(-prob.log2().item())
        self.mass = (yes if result.found else no)[0].clone()
        self.recent = (self.recent+(result.event,))[-64:]
        return True
