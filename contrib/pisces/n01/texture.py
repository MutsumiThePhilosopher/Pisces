"""A position-free surface signal for novel repeated strings.

Replace some fixed-width keys, keeping the same state shape and values.
No vocabulary, task keys, person list, dictionary, text or index persists.
The hash seed and receptive fields are shared across all histories.
"""
import hashlib
import unicodedata

import numpy as np
import torch
from torch.nn import functional as F


def fingerprint(text,width,scale):
    if type(text) is not str or not text or len(text)>2048:
        raise ValueError("bounded observation required")
    if not 16<=width<=1024 or width%8 or not 1<=scale<=5:
        raise ValueError("unsupported projection")
    source = unicodedata.normalize("NFKC",text).casefold()
    pieces = set()
    for i in range(len(source)-scale+1):
        gram = source[i:i+scale]
        if all(c.isalnum() for c in gram):
            pieces.add(gram)
    if not pieces:
        return torch.zeros(width)
    wire = b"".join(hashlib.shake_256(g.encode()).digest(width//8) for g in sorted(pieces))
    rows = np.frombuffer(wire,dtype=np.uint8).reshape(len(pieces),-1)
    bits = np.unpackbits(rows,axis=1).astype(np.float32)*2.-1.
    return F.normalize(torch.from_numpy(bits.sum(0)),dim=0)


def decorate(x,items,spec,mode):
    if len(items)!=len(x) or x.size(1)!=spec.row-2 or len(spec.channels)!=4:
        raise ValueError("unknown state layout")
    d = spec.sketch
    if mode=="short":
        value = torch.stack([fingerprint(t,d,2) for t in items])
        return torch.cat([value,x[:,d:]],1)
    if mode=="mixed":
        value = torch.stack([fingerprint(t,2*d,2) for t in items])
        return torch.cat([value.reshape(len(items),2,d).mul(2.**.5).flatten(1),x[:,2*d:]],1)
    if mode=="surface":
        a,b = [torch.stack([fingerprint(t,2*d,n) for t in items]) for n in (1,2)]
        return torch.cat([a*2.**.5,b*2.**.5,x[:,4*d:]],1)
    raise ValueError("unexpected surface signal")


class WithTexture:
    def __init__(self,stream,mode):
        self.stream = stream
        self.mem = stream.mem
        self.decoder = stream.decoder
        self.mode = mode

    def vector(self,items,*,question=False):
        x = self.stream.vector(items,question=question)
        return decorate(x,items,self.decoder.c,self.mode)
