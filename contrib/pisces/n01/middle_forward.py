"""Frozen H16 prefill and differentiable Qwen suffix for consolidation.

An encoding is a one-question, one-version training input. It contains no
KV, DeltaNet state or decoder state suitable for resuming generation.
"""
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import middle as mid
from .conjecture import digest


@dataclass
class Prefix:
    h: torch.Tensor
    pos: torch.Tensor
    rotary: tuple
    mask: torch.Tensor|None
    linear: torch.Tensor|None


def layer_args(index,piece,model):
    config = model.config.text_config
    return dict(position_embeddings=piece.rotary,position_ids=piece.pos,
                attention_mask=piece.linear if config.layer_types[index]=="linear_attention"
                               else piece.mask,past_key_values=None,use_cache=False)


@torch.no_grad()
def prefix(model,ids,*,embeddings=None,positions=None,attention=None):
    from transformers.masking_utils import create_causal_mask
    if ids.ndim!=2 or len(ids)!=1 or not ids.shape[1]:
        raise ValueError("one nonempty stream required")
    net = model.model.language_model
    h = net.embed_tokens(ids) if embeddings is None else embeddings
    if positions is None:
        if embeddings is not None:
            raise ValueError("visual inputs require explicit multimodal positions")
        positions = torch.arange(h.size(1),device=h.device).view(1,1,-1).expand(4,len(h),-1)
    if positions.shape!=(4,1,h.size(1)):
        raise ValueError("incomplete positions")
    pos = positions[0]
    causal = create_causal_mask(config=net.config,inputs_embeds=h,attention_mask=attention,
                              past_key_values=None,position_ids=pos)
    out = Prefix(h,pos,net.rotary_emb(h,positions[1:]),causal,
                 net._update_linear_attn_mask(attention,None))
    for i,layer in enumerate(net.layers[:mid.CUT]):
        out.h = layer(out.h,**layer_args(i,out,model))
    return out


def suffix(model,reader,bank,piece,*,master=None,recompute=True):
    """Gradient flows through the whole suffix, including frozen attention."""
    net = model.model.language_model
    h = reader.read(piece.h,bank)
    for i,layer in enumerate(net.layers[mid.CUT:],mid.CUT):
        args = layer_args(i,piece,model)
        def run(x,block=layer,kw=args,idx=i):
            if master is not None and idx==mid.CUT:
                return torch.func.functional_call(block,{mid.MATRIX:master.to(x.dtype)},(x,),kw)
            return block(x,**kw)
        if recompute and torch.is_grad_enabled():
            h = checkpoint(run,h,use_reentrant=False,preserve_rng_state=False)
        else:
            h = run(h)
    return net.norm(h)


def question(tokenizer,text,target,*,thinking=False):
    """Teacher-forced answer with a next-token shift across the prompt boundary."""
    if not text.strip() or "<|" in text or not target or "<|" in target:
        raise ValueError("untrusted template input")
    prompt = tokenizer.apply_chat_template([dict(role="user",content=text)],
                add_generation_prompt=True,enable_thinking=thinking,tokenize=False)
    before = tokenizer.encode(prompt,add_special_tokens=False)
    answer = tokenizer.encode(target,add_special_tokens=False)+[tokenizer.eos_token_id]
    return before+answer[:-1],len(before)-1,answer


def signature(identity,tokens,start,frontier):
    return digest(dict(encoder=identity,input_ids=tokens,positions="text-0",grid=[],
                       mask="causal",shift=start,frontier=frontier))


def logits(model,out,start,n):
    if start<0 or n<1 or start+n>out.size(1):
        raise ValueError("invalid supervision bounds")
    return model.lm_head(out[0,start:start+n]).float()


def loss(model,out,start,targets):
    y = torch.as_tensor(targets,device=out.device,dtype=torch.long)
    pred = logits(model,out,start,len(y))
    return F.cross_entropy(pred,y),int((pred.argmax(-1)==y).sum().detach())
