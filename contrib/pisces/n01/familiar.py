"""A cheap, text-only route into a frozen shared calendar readout.

The small encoder can receive, ask, forecast and choose without running
a transformer language model. It uses the original tokenizer's segmentation,
a fixed int8 sketch of word vectors and a learned local convolution. The
output is a compressed event, never an index into a history look-up table.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Local(nn.Module):
    def __init__(self,spec,width=64):
        super().__init__()
        self.c = spec
        d = spec.sketch+spec.rank
        r = spec.row-2-spec.sketch
        self.expand = nn.Sequential(nn.Linear(d,width),nn.SiLU())
        self.mix = nn.Conv1d(width,width,3,padding=1)
        self.join = nn.Sequential(nn.LayerNorm(d+2*width+2),nn.Linear(d+2*width+2,2*width),nn.SiLU(),
                                  nn.Linear(2*width,r))
        self.task = nn.Parameter(torch.zeros(2,r))

    def forward(self,tokens,mask,origin,kind):
        s = self.c
        if (tokens.ndim!=3 or mask.shape!=tokens.shape[:2] or origin.shape!=tokens[:,0].shape or
                len(kind)!=len(tokens) or kind.dtype!=torch.bool or mask.dtype!=torch.bool or
                not mask.any(1).all() or tokens.size(-1)!=s.sketch+s.rank):
            raise ValueError("invalid surface")
        mask = mask.unsqueeze(2)
        n = mask.sum(1)
        x = tokens.masked_fill(~mask,0.)
        # Estimate the original mean embedding norm from its random projection.
        mean = x.sum(1)/n
        scale = mean[:,:s.sketch].square().mean(1,keepdim=True).sqrt().clamp_min(1.e-4)
        centered = mean/scale-origin
        lexical = F.normalize(centered[:,:s.sketch],dim=1)
        hidden = self.expand(x)*mask
        context = self.mix(hidden.transpose(1,2)).transpose(1,2)
        values = hidden+F.silu(context)
        features = ((values*mask).sum(1)/n,values.masked_fill(~mask,-torch.inf).amax(1),centered,
                    kind.float().unsqueeze(1),n.float().log())
        response = self.join(torch.cat(features,1))+self.task[kind.long()]
        keys = response[:,:-s.rank].unflatten(-1,(len(s.channels)-1,s.sketch))
        return torch.cat((lexical,F.normalize(keys,dim=-1).flatten(1),response[:,-s.rank:]),1)


def state_input(resolver,x,rows):
    visible = rows.index>=0
    state = resolver.memory.packed(x[rows.index.clamp_min(0)],rows.dt,visible)
    return state,x[rows.question]


def small_inputs(net,lexicon,encoded,kind,permuted=False):
    args = lexicon(encoded,kind,permuted=permuted)
    return net(*args,kind)


def route(resolver,x,teacher,rows,method,random=None):
    """Only the called path can write. No later re-encoding of forgotten text."""
    if method=="independent":
        return state_input(resolver,x,rows)
    if teacher is None:
        raise ValueError("requested absent semantic computation")
    large = state_input(resolver,teacher,rows)
    if method=="all_large":
        return large
    fast = state_input(resolver,x,rows)
    if method=="small_question":
        return large[0],fast[1]
    if method=="small_history":
        return fast[0],large[1]
    if method=="alternating":
        if random is None:
            raise ValueError("need a private trial RNG")
        # Selection is made without outcome or role information. Each tick
        # and later question gets its own coin, independently of its content.
        return tuple(torch.where(torch.rand(*a.shape[:2],1,generator=random)<.5,a,b)
                     for a,b in zip(fast,large))
    raise ValueError("unknown intervention")


def distribution_loss(actual,teacher):
    def cross(student,target):
        p = (target/2.).softmax(-1)
        loss = F.kl_div((student/2.).log_softmax(-1),p,reduction="none").sum(-1)
        return loss.mean()*4.
    pages = F.binary_cross_entropy_with_logits(actual.forecast,teacher.forecast.sigmoid())
    return (cross(actual.word,teacher.word)+cross(actual.policy,teacher.policy)+pages+
            cross(actual.scores,teacher.scores))


def anchored(resolver,small,reference):
    """Both coordinates are consumed by the same immutable resolver."""
    a,b = resolver.unpack(small)
    c,d = resolver.unpack(reference)
    cos = (1.-(a*c).sum(-1)).mean()
    value = (b-d).square().sum(-1).mean()
    return cos+value
