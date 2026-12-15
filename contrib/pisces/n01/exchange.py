"""A bounded, trainable read/write interface to one frozen causal language model.

A writer gets the semantic comparison of two observed values at each
reference, then the *actual* outcome. It cannot see a later question.
A reader receives current comparisons and recalled values in the order
of the current references. The original report, receipts, text, token IDs
and KV state are not part of the retained numeric state.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import choice_ids,reset


WIDTH = 12
BASIS = 48
LENGTH = 3


class Link(nn.Module):
    """One set of parameters across a variable number of fields, objects and tools."""
    def __init__(self):
        super().__init__()
        d = WIDTH
        self.key = nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,d))
        self.write = nn.Sequential(nn.Linear(2*d+1,2*d),nn.SiLU(),nn.Linear(2*d,d),nn.Tanh())
        self.update = nn.GRUCell(d,d)
        self.match = nn.Sequential(nn.Linear(3*d,2*d),nn.SiLU(),nn.Linear(2*d,d))
        self.read = nn.Sequential(nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))
        self.forecast = nn.Linear(d,1)
        self.to_language = nn.Linear(d,LENGTH*BASIS)
        nn.init.normal_(self.to_language.weight,std=.035)
        nn.init.zeros_(self.to_language.bias)

    def remember(self,prior,features,result,*,write=True):
        if (features.ndim!=3 or features.size(-1)!=WIDTH or prior.shape!=features.shape
                or result.shape!=(features.size(0),) or result.dtype!=torch.bool):
            raise ValueError("expected aligned features and actual binary receipts")
        if not write:
            return prior
        key = self.key(features)
        signal = (result.float()*2-1)[:,None,None].expand(-1,key.size(1),1)
        change = self.write(torch.cat((key,signal,key*signal),-1))
        return self.update(change.flatten(0,1),prior.flatten(0,1)).reshape_as(prior)

    def anticipate(self,prior,current,*,read=True):
        if current.ndim!=3 or current.shape!=prior.shape or current.size(-1)!=WIDTH:
            raise ValueError("references need alignment before reading")
        state = prior if read else torch.zeros_like(prior)
        key = self.key(current)
        matches = self.match(torch.cat((state,key,state*key),-1))
        context = self.read(matches.mean(1))
        return self.forecast(context).squeeze(-1),context

    def vectors(self,context,base,scale):
        # The basis is a deterministic set of directions, independent of the answer words.
        codes = self.to_language(context).reshape(len(context),LENGTH,BASIS)
        raw = codes@base
        return F.layer_norm(raw,(raw.size(-1),))*scale


def compare_text(title,field,left,right,style=0):
    if style==0:
        return f"{title}。原{field}是{left}，现{field}是{right}。前后{field}是否相同？只答是或否。"
    if style==1:
        return f"办理{title}时，新单的{field}填了{right}，已登记的是{left}。二者一致吗？回答是或否。"
    raise ValueError("unknown form")


def fields(view,index,style=0):
    return tuple(compare_text(view.title,k,x,y,style) for k,x,y in
                 zip(view.fields,view.first,view.offered[index],strict=True))


def describe(view,entry):
    return "，".join(k+"="+v for k,v in zip(view.fields,entry,strict=True))


def report(view,outcomes,form):
    if len(view.offered)!=len(outcomes) or not all(type(x)==bool for x in outcomes):
        raise ValueError("earlier observations missing")
    if form=="retrieval":
        parts = [view.title+"时，表中已有"+describe(view,view.first)+"。"]
        for item,value in zip(view.offered,outcomes,strict=True):
            parts.append("我曾尝试登记"+describe(view,item)+"，结果"+("成功" if value else "失败")+"。")
        return "".join(parts)
    if form=="structured":
        parts = ["表头 "+"/".join(view.fields),"已有 "+"/".join(view.first)]
        for item,value in zip(view.offered,outcomes,strict=True):
            parts.append(("通过 " if value else "拒绝 ")+"/".join(item))
        return "\n".join(parts)
    raise ValueError("unknown representation")


def forecast_text(view,index,source="",style=0):
    prompt = "同一制度，换一张独立的新表。"
    if source:
        prompt = "前次记录如下。\n"+source+"\n"+prompt
    seen = describe(view,view.first)
    wish = describe(view,view.offered[index])
    if style==0:
        return prompt+view.title+"，表中只有"+seen+"。再登记"+wish+"能成功吗？请只答是或否。"
    if style==1:
        return prompt+"现在想办"+view.title+"，申请是"+wish+"。已存一笔"+seen+"。这次可以办成吗？答是或否。"
    raise ValueError("unknown form")


def noise(size,width,seed,device):
    # Generate on CPU so checkpoint reloads use the same basis on both devices.
    rng = torch.Generator().manual_seed(seed)
    return torch.randn((size,width),generator=rng).to(device)


class Frozen:
    """Both directions use this same instance. No inter-prompt cache or teacher labels."""
    def __init__(self,processor,model):
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("freeze the backbone")
        self.model = model
        self.language = model.model.language_model
        self.tokenizer = processor.tokenizer
        self.embed = model.get_input_embeddings()
        self.device = self.embed.weight.device
        width = self.embed.weight.size(-1)
        self.scale = float(self.embed.weight[:1024].float().square().mean().sqrt())
        self.index = choice_ids(self.tokenizer,("否","是"))
        self.probes = noise(WIDTH-1,width,76134,self.device)/math.sqrt(width)
        self.basis = noise(BASIS,width,81047,self.device)
        self.prefix = self.tokenizer.encode("<|im_start|>user\n",add_special_tokens=False)
        self.suffix = self.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                            add_special_tokens=False)
        self.real = self.padded = self.calls = 0

    def forward(self,texts,cue=None):
        batch = len(texts)
        if not 1<=batch<=48 or cue is not None and cue.size(0)!=batch:
            raise ValueError("unmatched batch")
        words = [self.prefix+self.tokenizer.encode(s,add_special_tokens=False) for s in texts]
        limit = max(map(len,words))
        if not 1<=limit<=448:
            raise ValueError("narrow the visible work set")
        matrix = torch.full((batch,limit),self.tokenizer.pad_token_id,dtype=torch.long)
        mask = torch.zeros_like(matrix)
        for i,row in enumerate(words):
            matrix[i,-len(row):] = torch.tensor(row)
            mask[i,-len(row):] = 1
        start = self.embed(matrix.to(self.device))
        end = self.embed(torch.tensor(self.suffix,device=self.device))[None].expand(batch,-1,-1)
        seq = [start,end] if cue is None else [start,cue.to(start.dtype),end]
        embed = torch.cat(seq,1)
        weights = F.pad(mask,(0,embed.size(1)-limit),value=1)
        self.real += int(weights.sum())
        self.padded += weights.numel()
        self.calls += 1
        reset(self.model)
        out = self.language(inputs_embeds=embed,attention_mask=weights.to(self.device),
                            past_key_values=None,use_cache=False,return_dict=True)
        if out.past_key_values is not None:
            raise ValueError("unexpected retained language state")
        hidden = out.last_hidden_state[:,-1].float().contiguous()
        # Only conditional odds within two reply tokens. No free-generation claim.
        logits = F.linear(hidden,self.model.lm_head.weight[self.index].float())
        margin = logits[:,1]-logits[:,0]
        if not torch.isfinite(margin).all():
            raise ValueError("invalid semantic output")
        return margin,hidden

    @torch.no_grad()
    def see(self,texts):
        odds,h = self.forward(texts)
        h = F.layer_norm(h,(h.size(1),))
        return torch.cat([(odds/4).tanh()[:,None],(h@self.probes.T).tanh()*.3],1)

    def read(self,link,context,texts):
        return self.forward(texts,link.vectors(context,self.basis,self.scale))[0]


@dataclass(frozen=True)
class Impression:
    """Stable references are outside the learned coordinates. Keep only a bounded tensor."""
    keys: tuple[str,...]
    state: torch.Tensor
    revision: str

    def select(self,keys,revision):
        if (revision!=self.revision or len(keys)!=len(self.keys) or len(set(keys))!=len(keys)
                or set(keys)!=set(self.keys) or self.state.shape!=(1,len(keys),WIDTH)):
            raise ValueError("missing references or incompatible state version")
        return self.state[:,[self.keys.index(key) for key in keys]].clone()
