"""Learn which fragments of an ordinary string remain useful across time.

All messages and questions use the same write function. The first two
statistics are weighted projections of single characters and neighbours.
Their weights and a third semantic key are learned from local context.
No discrete words, indices or source lookup survive in the recurrent state.
The existing value space, policy, predictions and answers are frozen.
"""
from dataclasses import dataclass
from hashlib import shake_256
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .lexicon import encode
from .rivals import Rivals,consume


@dataclass(frozen=True)
class Fragments:
    characters: torch.Tensor
    adjacent: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    words: torch.Tensor

    def gather(self,index):
        a,b = self.characters[index],self.adjacent[index]
        return self.left[a],self.right[b],self.words[a],a>0,b>0


def codes(pieces,width):
    wire = b"".join(shake_256(c.encode()).digest(width//8) for c in pieces)
    octets = np.frombuffer(wire,dtype=np.uint8).reshape(len(pieces),width//8)
    rows = np.unpackbits(octets,axis=1).astype(np.float32)*2.-1.
    return torch.from_numpy(rows)


@torch.no_grad()
def material(agent,items):
    if (not items or any(type(t) is not str or not 1<=len(t)<=256 for t in items)
            or agent.decoder.c.sketch%8 or len(agent.decoder.c.channels)!=4):
        raise ValueError("expected short observations and a known state format")
    words = [unicodedata.normalize("NFKC",text).casefold() for text in items]
    limit = max(map(len,words))
    if limit>256:
        raise ValueError("normalized text too long")
    order = []
    for n in (1,2):
        parts = [[""]+[t[i:i+n] for i in range(len(t)-n+1)] for t in words]
        vocab = sorted({t for row in parts for t in row})
        pos = {token:i for i,token in enumerate(vocab)}
        ids = torch.tensor([[pos[t] for t in row[1:]]+[0]*(limit-len(row)+1) for row in parts])
        order.append((vocab,ids))
    (chars,c),(pairs,p) = order
    d = agent.decoder.c.sketch
    single,both = codes(chars,d),codes(pairs,2*d)
    single[0].zero_()
    both[0].zero_()
    ids = encode(agent.tokenizer,chars[1:])
    x,_,_ = agent.lex(ids,torch.zeros(len(ids),dtype=torch.bool))
    summaries = F.normalize(x[:,:,:64].sum(1),dim=1)*8
    return Fragments(c,p,single,both,F.pad(summaries,(0,0,1,0)))


class Write(nn.Module):
    def __init__(self,spec,width=32):
        super().__init__()
        self.c = spec
        self.start = nn.Linear(65,width)
        self.local = nn.Conv1d(width,width,3,padding=1)
        self.wide = nn.Conv1d(width,width,3,padding=2,dilation=2)
        self.attend = nn.Linear(width,2)
        self.style = nn.Linear(2*width,spec.sketch)
        nn.init.zeros_(self.attend.weight)
        nn.init.zeros_(self.attend.bias)

    def forward(self,fragments,index,asking,prior,*,uniform=False):
        u,v,w,valid,adjacent = fragments.gather(index)
        if (asking.shape!=index.shape or asking.dtype!=torch.bool or
                prior.shape!=(len(index),self.c.rank) or not valid.any(1).all()):
            raise ValueError("one text per imprint")
        x = F.silu(self.start(torch.cat((w,asking.float()[:,None,None].expand(-1,w.size(1),1)),-1)))
        for layer in (self.local,self.wide):
            x = x*valid[:,:,None]
            x = x+F.silu(layer(x.transpose(1,2)).transpose(1,2))
        x = x*valid[:,:,None]
        score = self.attend(x)
        weight = torch.ones_like(score) if uniform else 2*score.sigmoid()
        a,b = weight.unbind(-1)
        def pool(values,importance,mask):
            return F.normalize(((importance*mask)[:,:,None]*values).sum(1),dim=-1)
        mean = x.sum(1)/valid.sum(1,keepdim=True)
        peak = x.masked_fill(~valid[:,:,None],-1.e4).amax(1)
        style = F.normalize(self.style(torch.cat((mean,peak),-1)),dim=-1)
        return torch.cat((pool(u,a,valid),pool(v,b,adjacent)*2.**.5,style,prior),-1)


class Recall(nn.Module):
    def __init__(self,spec):
        super().__init__()
        self.c = spec
        self.compare = Rivals(spec)
        self.map = nn.Linear(spec.sketch,spec.rank)

    def forward(self,decoder,state,questions,*,ordered=True,content=True,meaning=True,prior=True):
        keys,old = decoder.unpack(state[:,:,:-2])
        sought,new = decoder.unpack(questions)
        def semantic(words,style):
            x = F.layer_norm(words,(words.size(-1),)) if prior else torch.zeros_like(words)
            return x+self.map(style)*self.c.sketch**.5 if meaning else x
        x = self.compare.events(semantic(old,keys[:,:,-1]))[:,None]
        y = self.compare.questions(semantic(new,sought[:,:,-1]))[:,:,None]
        match = torch.einsum("bshd,bkhd->bksh",keys,sought)*self.c.sketch**.5
        channels = match.new_tensor([int(content)]*3+[int(meaning)])
        signal = torch.cat((x.expand(-1,y.size(1),-1,-1),y.expand(-1,-1,x.size(2),-1),x*y,
                            match*channels),-1)
        scores = self.compare.compare(self.compare.links(signal),state[:,:,-1].bool(),
                                      state[:,:,-2],temporal=ordered)
        return consume(decoder,state,scores,match)


class Model(nn.Module):
    def __init__(self,spec):
        super().__init__()
        self.c = spec
        self.write = Write(spec)
        self.read = Recall(spec)

    def imprint(self,agent,items,question=False,uniform=False):
        if type(question) is not bool:
            raise ValueError("source of observation")
        prior = agent.vector(items,question=question)[:,-self.c.rank:]
        pieces = material(agent,items)
        asking = torch.full((len(items),),question,dtype=torch.bool)
        return self.write(pieces,torch.arange(len(items)),asking,prior,uniform=uniform)
