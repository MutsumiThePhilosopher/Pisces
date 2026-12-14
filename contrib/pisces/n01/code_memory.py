"""A finite associative state over unlabelled text. No language parser or symbol table.

Two learned gates select a running context and a memory update. At test
time the only per-document object given to the later query is a signed
quantized matrix and one scale. Keys are public random features of pieces.
"""
import hashlib
import math
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


PART = re.compile(r"\w+|[ \t]+|\r\n|.",re.DOTALL)


def pieces(raw):
    text = PART.findall(raw)
    if not text or "".join(text)!=raw:
        raise ValueError("incomplete text")
    return text


def encode(parts,width,salt):
    if width%8 or not 8<=width<=512 or not parts:
        raise ValueError("invalid features")
    prefix = int(salt).to_bytes(8,"little",signed=False)
    # Per-item codes are public and can be recomputed for a later question.
    # The temporary map only avoids repeated hash computations in this call.
    lookup = {}
    values = []
    for p in parts:
        if p not in lookup:
            lookup[p] = hashlib.shake_256(prefix+p.encode()).digest(width//8)
        values.append(lookup[p])
    bits = np.frombuffer(b"".join(values),dtype=np.uint8)
    data = np.unpackbits(bits).reshape((len(parts),width)).astype(np.float32)
    return torch.from_numpy((2*data-1)/math.sqrt(width))


def inclusive(signal,gate):
    """All h_t = (1-g_t)h_(t-1) + g_t e_t, evaluated by associative scan."""
    if signal.ndim!=3 or gate.shape!=signal.shape[:2]+(1,):
        raise ValueError("invalid stream")
    h = signal*gate
    a = 1.-gate
    step = 1
    while step<signal.size(1):
        h = torch.cat((h[:,:step],h[:,step:]+a[:,step:]*h[:,:-step]),1)
        a = torch.cat((a[:,:step],a[:,step:]*a[:,:-step]),1)
        step *= 2
    return h


class Notebook(nn.Module):
    def __init__(self,input_size=48,hidden=24):
        super().__init__()
        self.input_size = input_size
        self.hidden = hidden
        self.start = nn.Linear(input_size,hidden)
        self.local = nn.Conv1d(hidden,hidden,5,padding=2)
        self.timing = nn.Conv1d(hidden,2,5,padding=2)
        with torch.no_grad():
            self.timing.bias[:] = torch.tensor([-5.,-2.])
        self.log_temp = nn.Parameter(torch.tensor(1.3))

    def gates(self,signal,live):
        if signal.ndim!=3 or signal.shape[:2]!=live.shape or live.dtype!=torch.bool:
            raise ValueError("bad reading mask")
        h = self.start(signal)*live[:,:,None]
        h = h.transpose(1,2)
        summary = F.silu(self.local(h))*live[:,None]
        timing = self.timing(summary).transpose(1,2).sigmoid()
        return (timing*live[:,:,None]).split(1,-1)

    def impression(self,keys,signal,live):
        a,b = self.gates(signal,live)
        track = inclusive(keys,a)
        return torch.bmm(track.transpose(1,2),b*keys)

    def project(self,memory,questions):
        # Query shape B x Q x 3 x D. Option order is randomized.
        if (memory.ndim!=3 or memory.size(1)!=memory.size(2) or questions.ndim!=4 or
                questions.shape[2:]!=(3,memory.size(-1)) or len(memory)!=len(questions)):
            raise ValueError("expected paired query")
        read = torch.bmm(questions[:,:,0],memory.transpose(1,2))
        return (questions[:,:,1:]*read[:,:,None]).sum(-1)*self.log_temp.clamp(-1,4).exp()

    def projected_training(self,match,contrast,signal,live):
        # Algebraically project the training loss before allocating the
        # full matrix. Both gates still receive only the unmarked stream.
        a,b = self.gates(signal,live)
        candidates = inclusive(contrast,a)
        return (candidates*b*match).sum(1)*self.log_temp.clamp(-1,4).exp()


def features(text):
    return encode(text,48,8753)*math.sqrt(48)


def quantize(memory):
    if memory.ndim!=3 or not torch.isfinite(memory).all():
        raise ValueError("invalid matrix")
    step = memory.abs().amax((1,2),keepdim=True).clamp_min(1.e-10)/127.
    return (memory/step).round().clamp(-127,127).to(torch.int8),step.float()


def unpack(values,scale):
    if (values.dtype!=torch.int8 or values.ndim!=3 or values.size(1)!=values.size(2)
            or scale.shape!=(len(values),1,1) or scale.dtype!=torch.float32
            or not torch.isfinite(scale).all() or (scale<=0).any() or (values==-128).any()):
        raise ValueError("unrecognized memory format")
    return values.float()*scale
