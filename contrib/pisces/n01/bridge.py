"""A bounded differentiable state between otherwise independent causal segments.

Only the state may be passed from write() to answer(). A checkpoint contains
the bridge and version metadata, never the weights of the frozen backbone.
"""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Layout:
    hidden: int
    width: int = 128
    slots: int = 8
    read: int = 8
    write: int = 8
    heads: int = 4
    layers: int = 2
    scale: float = .02

    @property
    def state_bytes(self):
        return self.width*self.slots*4


class Step(NamedTuple):
    prior: torch.Tensor
    submitted: torch.Tensor
    write_hidden: torch.Tensor
    read_embeddings: torch.Tensor
    answer_hidden: torch.Tensor | None


class Decision(NamedTuple):
    logits: torch.Tensor
    prediction: torch.Tensor
    policy: torch.Tensor


class Cross(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.context = nn.LayerNorm(d)
        self.mix = nn.MultiheadAttention(d,heads,batch_first=True,dropout=0.)
        self.out = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))

    def forward(self,q,features):
        bank = self.context(features)
        x = q+self.mix(self.ln(q),bank,bank,need_weights=False)[0]
        return x+self.out(x)


class Bridge(nn.Module):
    def __init__(self,c: Layout):
        super().__init__()
        self.c = c
        d = c.width
        self.position = nn.Parameter(torch.randn(1,c.slots,d)*.1)
        self.probes = nn.Parameter(torch.randn(1,c.read,d)*.2)
        self.reader = nn.ModuleList(Cross(d,c.heads) for _ in range(c.layers))
        self.expand = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,c.hidden,bias=False),nn.LayerNorm(c.hidden))
        self.queries = nn.Parameter(torch.randn(1,c.write,c.hidden))
        self.compress = nn.Sequential(nn.LayerNorm(c.hidden),nn.Linear(c.hidden,d))
        self.writer = Cross(d,c.heads)
        self.gate = nn.Linear(2*d,d)
        self.after = nn.LayerNorm(d)
        self.action = nn.Linear(c.hidden,d,bias=False)
        self.scene = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.SiLU())
        self.dynamics = nn.Sequential(nn.Linear(3*d,d),nn.SiLU(),nn.Linear(d,1))
        self.value = nn.Sequential(nn.Linear(3*d+1,d),nn.SiLU(),nn.Linear(d,1))

    def initial(self,n):
        return self.position.new_zeros((n,self.c.slots,self.c.width))

    def read_state(self,state):
        if state.shape[1:]!=(self.c.slots,self.c.width):
            raise ValueError("invalid state geometry")
        x = self.probes.expand(len(state),-1,-1)
        for layer in self.reader:
            x = layer(x,state+self.position)
        return self.expand(x)*self.c.scale

    def propose_write(self,old,hidden):
        change = self.writer(old+self.position,self.compress(hidden.float()))
        mix = self.gate(torch.cat([old,change],-1)).sigmoid()
        return torch.lerp(old,self.after(change),mix)

    def segment(self,language,state,prefix,observed,suffix=None,*,read=True,write=True):
        """No teacher tokens, previous ids, caches or external memory allowed.

        Inputs are unpadded token embeddings from equal-length examples. Any
        suffix is an answer-independent language cue, appended *after* WRITE.
        """
        n = len(state)
        old = state
        # Cutting READ hides state from the semantic backbone only. The
        # independent transition is still entitled to its declared old state.
        cue = self.read_state(old if read else torch.zeros_like(old))
        queries = self.queries.expand(n,-1,-1)*self.c.scale
        seq = [prefix,cue.to(observed.dtype),observed,queries.to(observed.dtype)]
        start = sum(x.size(1) for x in seq[:-1])
        if suffix is not None:
            seq.append(suffix)
        result = language(inputs_embeds=torch.cat(seq,dim=1),past_key_values=None,
                          use_cache=False,return_dict=True)
        if getattr(result,"past_key_values",None) is not None:
            raise RuntimeError("unexpected cross-segment cache")
        h = result.last_hidden_state
        # A clone avoids retaining a view into a complete segment for inspection.
        w = h[:,start:start+self.c.write].clone()
        submitted = self.propose_write(old,w) if write else old
        return Step(old,submitted,w,cue,None if suffix is None else h[:,-1].clone())

    def decisions(self,step,head,actions):
        """Score outcomes for each available action before choosing any action."""
        logit = head(step.answer_hidden).float()
        a = self.action(F.layer_norm(actions.float(),(self.c.hidden,)))
        state = self.scene(step.submitted.mean(1))[:,None].expand_as(a)
        features = torch.cat((a,state,a*state),dim=-1)
        prediction = self.dynamics(features)
        policy = self.value(torch.cat([features,prediction.sigmoid()],-1))
        return Decision(logit,prediction.squeeze(-1),policy.squeeze(-1))


class Passage:
    """Frozen text subnetwork; its public forward uses no multimodal position cache."""
    def __init__(self,model,tokenizer):
        self.language = model.model.language_model
        self.head = model.lm_head
        self.tokenizer = tokenizer
        self.embed = model.get_input_embeddings()
        self.device = self.embed.weight.device
        self.prefix = "<|im_start|>user\n"
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.scale = float(self.embed.weight[:1024].float().square().mean().sqrt())
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("freeze backbone before mounting the interface")

    def tokens(self,strings):
        rows = [self.tokenizer.encode(s,add_special_tokens=False) for s in strings]
        if len({len(row) for row in rows})!=1:
            raise ValueError("bucket examples by token count. No unreported padding.")
        return torch.tensor(rows,dtype=torch.long,device=self.device)

    def embeddings(self,strings):
        return self.embed(self.tokens(strings))

    def write(self,bridge,old,events,*,write=True):
        return bridge.segment(self.language,old,self.embeddings([self.prefix]*len(events)),
                              self.embeddings(events),write=write)

    def question(self,bridge,state,questions,*,stem="星期",read=True):
        n = len(questions)
        return bridge.segment(self.language,state,self.embeddings([self.prefix]*n),
                              self.embeddings(questions),self.embeddings([self.suffix+stem]*n),read=read)

    def choices(self,bridge,step,options):
        # Embeddings for both alternatives are independent of the correct label.
        a = torch.stack([self.embeddings(row).mean(1) for row in options])
        return bridge.decisions(step,self.head,a)
