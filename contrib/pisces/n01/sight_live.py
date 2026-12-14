"""Short offline stream of RGB pairs and a late preference, with no desktop handle."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image
import torch

from . import sight


class Actor:
    """The only mutable history in a trial is one bounded recurrent state."""
    def __init__(self,net):
        self.net = net
        self.state = None
        self.turn = 0

    @torch.inference_mode()
    def receive(self,x):
        if self.turn not in (0,1):
            raise ValueError("preference expected")
        next_state = self.net.sense(x[None],self.state)
        if not torch.isfinite(next_state).all():
            raise ValueError("invalid update")
        self.state = next_state.contiguous().clone()
        self.turn += 1
        return self.state.numel()*self.state.element_size()

    @torch.inference_mode()
    def select(self,prefer):
        if self.turn!=2 or type(prefer)!=int or prefer not in (0,1):
            raise ValueError("two segments and a late choice required")
        answer,forecast,decision = self.net.decide(self.state,torch.tensor([prefer]))
        if any(not x.isfinite().all() for x in (answer,forecast,decision)):
            raise ValueError("nonfinite read")
        self.turn,self.state = 0,None
        return dict(answer=int(answer.argmax()),forecast=forecast.sigmoid()[0].tolist(),
                    selected=int(decision.argmax()),p=decision.softmax(-1)[0].tolist())


def frame(source):
    length = struct.unpack(">I",source.read(4))[0]
    if not 1<=length<=4096*1024:
        raise ValueError("frame bound")
    chunk = source.read(length)
    if len(chunk)!=length:
        raise EOFError("incomplete frame")
    with Image.open(BytesIO(chunk),formats=("PNG",)) as img:
        if img.mode!="RGB" or max(img.size)>2048:
            raise ValueError("RGB only")
        return np.asarray(img)


def stream(actors,source,reply):
    if not actors:
        raise ValueError("at least one observer")
    reply(dict(ready=len(actors)))
    while True:
        marker = source.read(1)
        if marker==b"":
            if any(a.turn for a in actors):
                raise EOFError("partial trial")
            return
        if marker==b"F":
            # Both raw images and the tile tensor expire before the next input.
            vector = sight.retina(frame(source),frame(source))
            reply(dict(bytes=[a.receive(vector) for a in actors]))
            del vector
        elif marker in (b"0",b"1"):
            reply(dict(proposals=[a.select(int(marker)) for a in actors]))
        else:
            raise ValueError("unsupported input")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("weights",type=Path,nargs="+")
    args = cli.parse_args()
    torch.set_num_threads(1)
    group = []
    for p in args.weights:
        net,meta = sight.read(p)
        if meta["recipe"]["model"]!="all":
            raise ValueError("not a streaming model")
        group.append(Actor(net))
    stream(group,sys.stdin.buffer,lambda obj:print(json.dumps(obj,allow_nan=False),flush=True))
