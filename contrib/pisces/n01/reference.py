"""Frozen semantic prior over references supplied by the current evidence.

All candidate strings and the question come from the caller. No list of
applications, relationships, physical outcomes, or actions is in this reader.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from time import monotonic

import torch

from .backbone import choice_ids,prompt,reset


@dataclass(frozen=True)
class Query:
    candidates: tuple[str,...]
    report: str
    question: str

    def __post_init__(self):
        if (type(self.candidates)!=tuple or not 1<=len(self.candidates)<=12
                or len(set(self.candidates))!=len(self.candidates)):
            raise ValueError("distinct, bounded references required")
        for s in (*self.candidates,self.report,self.question):
            if type(s)!=str or not 0<len(s)<=512 or not s.strip():
                raise ValueError("bounded evidence required")

    def render(self):
        menu = "\n".join(chr(65+i)+" "+s for i,s in enumerate(self.candidates))
        return ("阅读记录，找出问题所指的那一项。注意区分旧说法与更正、猜测与确认。"
                "只答一项的字母。无法确定、没有符合的选项或证据不够时只答 Z。\n"
                +"记录\n"+self.report+"\n问题\n"+self.question+"\n"+menu
                +"\nZ 记录不足或没有可确定的答案")

    def key(self):
        payload = json.dumps([self.candidates,self.report,self.question],ensure_ascii=False,
                             separators=(",",":"))
        return sha256(payload.encode()).hexdigest()


@torch.inference_mode()
def interpret(processor,model,questions,batch=8,notify=None):
    """One forward per batch, no cache. Retain conditional scores and total recorded mass."""
    if not 1<=batch<=32 or not questions:
        raise ValueError("bounded batch required")
    device = next(model.parameters()).device
    start = monotonic()
    ids = choice_ids(processor.tokenizer,tuple("ABCDEFGHIJKLZ"))
    items = []
    for i,q in enumerate(questions):
        tensor = prompt(processor,q.render()).input_ids
        if tensor.size(0)!=1 or not 20<=tensor.size(1)<=448:
            raise ValueError("out of range")
        items.append((tensor.size(1),i,tensor[0]))
    items.sort(key=lambda x:x[0])
    responses = [None]*len(items)
    padding = processor.tokenizer.pad_token_id
    calls = actual = 0
    for begin in range(0,len(items),batch):
        selected = items[begin:begin+batch]
        length = selected[-1][0]
        matrix = torch.full((len(selected),length),padding,dtype=torch.long)
        mask = torch.zeros_like(matrix)
        for row,(n,_,words) in enumerate(selected):
            matrix[row,-n:] = words
            mask[row,-n:] = 1
        reset(model)
        result = model(input_ids=matrix.to(device),attention_mask=mask.to(device),
                       use_cache=False,logits_to_keep=1)
        if result.past_key_values is not None:
            raise RuntimeError("unexpected persistent state")
        logits = result.logits[:,-1].float()
        if not torch.isfinite(logits).all():
            raise ValueError("invalid forecast")
        total = logits.logsumexp(1).cpu()
        top = logits.argmax(1).cpu().tolist()
        menu = logits[:,ids].cpu()
        for row,(_,i,_) in enumerate(selected):
            k = len(questions[i].candidates)
            relevant = torch.cat([menu[row,:k],menu[row,-1:]])
            probability = relevant.softmax(0)
            mass = float((relevant.logsumexp(0)-total[row]).exp().clamp_max(1.))
            responses[i] = dict(scores=probability.tolist(),mass=mass,
                                outside=top[row] not in ids[:k]+ids[-1:])
        reset(model)
        calls += 1
        actual += matrix.numel()
        if notify is not None and (calls==1 or calls%16==0 or begin+batch>=len(items)):
            notify(calls,min(begin+batch,len(items)),round(monotonic()-start,2))
    return dict(responses=responses,real_tokens=sum(x[0] for x in items),tokens=actual,
                calls=calls,seconds=monotonic()-start)
