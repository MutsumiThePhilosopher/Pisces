"""T1b language and action readback from a single latent.

A question first arrives without old inputs. Its semantic result controls a
working read from the bounded episode. The frozen native causal LM receives
the resulting continuous READ, the question and continuous WRITE. No
class prediction or answer token is inserted into that pass. Its write can
revise the working features that drive outcomes and the offline action.
"""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn


@dataclass(frozen=True)
class NativeSpec:
    width: int
    hidden: int
    scale: float
    read: int = 6
    write: int = 4


class Readback(NamedTuple):
    logits: torch.Tensor
    prediction: torch.Tensor
    policy: torch.Tensor
    read_vectors: torch.Tensor
    write_vectors: torch.Tensor
    revised: torch.Tensor


class Interface(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c = c
        h,d = c.hidden,c.width
        self.up = nn.Sequential(nn.LayerNorm(h),nn.Linear(h,c.read*d))
        self.unit = nn.LayerNorm(d)
        self.writers = nn.Parameter(torch.randn(1,c.write,d))
        self.down = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,h))
        self.gate = nn.Linear(2*h,h)
        nn.init.constant_(self.gate.bias,-2.)

    def project(self,x):
        c = self.c
        return self.unit(self.up(x).view(len(x),c.read,c.width))*c.scale

    def forward(self,resolver,pipe,latent,text,*,read=True,revise=True):
        c = self.c
        n = len(latent)
        if latent.shape!=(n,c.hidden) or n!=len(text):
            raise ValueError("one question and working state per example")
        # Ask without listing either the dates or the identity of the requested source.
        cue = [q+"请只写星期几，无法确定就写未知。" for q in text]
        prefix = pipe.embeddings([pipe.prefix]*n)
        visible = pipe.embeddings(cue)
        suffix = pipe.embeddings([pipe.suffix]*n)
        vectors = self.project(latent if read else torch.zeros_like(latent))
        writers = self.writers.expand(n,-1,-1)*c.scale
        start = prefix.size(1)+vectors.size(1)+visible.size(1)
        seq = torch.cat([prefix,vectors.to(visible.dtype),visible,writers.to(visible.dtype),suffix],1)
        output = pipe.language(inputs_embeds=seq,past_key_values=None,use_cache=False,return_dict=True)
        if output.past_key_values is not None:
            raise RuntimeError("unexpected native cache")
        h = output.last_hidden_state
        revision = h[:,start:start+c.write].clone()
        logits = pipe.head(h[:,-1]).float()
        changes = self.down(revision.float().mean(1))
        gain = self.gate(torch.cat((changes,latent),1)).sigmoid()
        scene = latent+gain*changes if revise else latent
        prediction = resolver.predict(scene)
        policy = resolver.policy(torch.cat([scene,prediction.sigmoid()],-1))
        return Readback(logits,prediction,policy,vectors,revision,scene)


def checkpoint(model,pipe):
    if any(getattr(layer,"p",0)>0 for layer in pipe.language.modules() if isinstance(layer,nn.Dropout)):
        raise ValueError("nonzero dropout in recomputed backbone")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    pipe.language.train()
