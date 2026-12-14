"""Single-policy offline protocol. Refuse unrequested observations and early questions."""
import argparse
import json
from pathlib import Path
import struct
import sys

import torch

from . import second,second_data,sight
from .sight_live import Actor,frame


class Standby(Actor):
    """After inspecting the early screen retain just the applicable 128 B."""
    def __init__(self,model):
        super().__init__(model.core)
        self.model = model

    def receive(self,x):
        if self.turn:
            raise ValueError("first segment only")
        return super().receive(x)

    @torch.inference_mode()
    def decide(self,b,elapsed):
        if self.turn!=1:
            raise ValueError("an early observation must follow the initial segment")
        glance = self.model.early(self.state,b[None],torch.tensor([elapsed],dtype=torch.float32))
        potential = self.model.risk(glance.features)
        request = bool(potential[0]>second.PRICE)
        if request:
            self.turn = 3
        else:
            self.state = glance.current.contiguous().clone()
            self.turn = 2
        if not self.state.isfinite().all():
            raise ValueError("invalid early observation")
        return dict(requested=request,value=float(potential[0]),bytes=self.state.numel()*self.state.element_size())

    @torch.inference_mode()
    def update(self,x):
        if self.turn!=3:
            raise ValueError("unrequested view")
        self.state = self.model.freshen(self.state,x[None]).contiguous().clone()
        if not self.state.isfinite().all():
            raise ValueError("invalid late observation")
        self.turn = 2
        return self.state.numel()*self.state.element_size()


def stream(observer,source,reply):
    reply(dict(ready=1))
    while True:
        tag = source.read(1)
        if tag==b"":
            if observer.turn:
                raise EOFError("incomplete exchange")
            return
        if tag==b"F" and observer.turn==0:
            reply(dict(bytes=observer.receive(sight.retina(frame(source),frame(source)))))
        elif tag==b"E" and observer.turn==1:
            elapsed = struct.unpack(">d",source.read(8))[0]
            reply(observer.decide(sight.retina(frame(source),frame(source)),elapsed))
        elif tag==b"V" and observer.turn==3:
            reply(dict(bytes=observer.update(second_data.fresh(frame(source)))))
        elif tag in (b"0",b"1") and observer.turn==2:
            reply(dict(proposals=[observer.select(int(tag))]))
        else:
            raise ValueError("unexpected frame, label or premature choice")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("weights",type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    net,_ = second.read(args.weights)
    stream(Standby(net),sys.stdin.buffer,lambda obj:print(json.dumps(obj,allow_nan=False),flush=True))
