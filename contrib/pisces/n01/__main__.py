"""Run the shared sensory loop on an offline stream. No device access here."""
import argparse
import base64
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import basis,futures,optics,world_fit
from .joint_trace import Trajectory,encode
from .world_loop import Condition,Loop,fingerprint


def picture(encoded):
    if type(encoded)!=str or len(encoded)!=64000:
        raise ValueError("expected one bounded RGB field")
    raw = base64.b64decode(encoded,validate=True)
    if len(raw)!=160*100*3:
        raise ValueError("bad frame")
    return torch.from_numpy(np.frombuffer(raw,np.uint8).copy().reshape(1,100,160,3))


def conditions(rows):
    return tuple(Condition(basis.literal(row["literal"]),row["at"],row.get("who","self")) for row in rows)


class Session:
    def __init__(self,net,revision,replay_limit=64):
        self.owner = Loop(net,revision,replay_limit)
        self.last = None

    def status(self):
        return dict(self.owner.status(),frame=fingerprint(self.last) if self.last is not None else None,
                    view_bytes=self.last.numel() if self.last is not None else 0)

    @torch.inference_mode()
    def __call__(self,request):
        o = self.owner
        match request:
            case ["begin",raw]:
                image = picture(raw)
                o.begin(optics.expose(image))
                self.last = image
                return self.status()
            case ["predict",actions,horizon]:
                return o.forecast(torch.tensor(actions,dtype=torch.float32),float(horizon))
            case ["evidence",record]:
                return o.commit(basis.parse(record))
            case ["ask",expression,at,who,known,budget]:
                return asdict(o.history.ask(basis.literal(expression),at,who,known,budget))
            case ["imagine",hypothesis,expression,at,who,budget]:
                branch = o.history.imagine(basis.parse(hypothesis))
                result = branch.ask(basis.literal(expression),at,who,limit=budget)
                return {"hypothetical":True,"answer":asdict(result)}
            case ["occurrence",uid,who,known]:
                value = o.history.read(uid,who,known)
                return None if value is None else asdict(value)
            case ["predict",actions,horizon,require,attribute]:
                return o.forecast(torch.tensor(actions,dtype=torch.float32),float(horizon),
                                  required=conditions(require),attribute=conditions(attribute))
            case ["probability",ticket,candidate,points,expression,given]:
                offered = o.check(ticket).predictions
                if type(candidate)!=int or not 0<=candidate<len(offered):
                    raise ValueError("invalid proposal")
                joint = futures.sensory(offered[candidate],points)
                return asdict(joint.ask(expression,given))
            case ["goal",ticket,raw,price]:
                o.check(ticket)
                target,weight = optics.compare(self.last,picture(raw))
                return o.goal(ticket,target,weight,price)
            case ["release",ticket,index]:
                return o.release(ticket,index)
            case ["denied",ticket]:
                return o.denied(ticket)
            case ["cancel",ticket]:
                return o.cancel(ticket)
            case ["receipt",ticket,motor,raw,elapsed]:
                o.check(ticket,released=True)
                im = picture(raw)
                reading,mask = optics.compare(self.last,im)
                out = o.receive(ticket,torch.tensor([motor],dtype=torch.float32),
                                optics.expose(im),reading,mask,float(elapsed))
                self.last = im
                return out
            case ["status"]:
                return self.status()
        raise ValueError("unknown request")


def playback(net,revision,stream,replay_limit=64):
    """Verify all outputs and derive the live state. No command is dispatched."""
    check = Session(net,revision,replay_limit)
    expected = None
    pairs = 0
    for kind,value in stream.scan():
        if expected is None and kind=="input":
            expected = encode(check(value))
        elif expected is not None and kind=="output" and encode(value)==expected:
            expected = None
            pairs += 1
        else:
            raise ValueError("trajectory mismatch at "+str(pairs))
    if expected is not None:
        raise ValueError("incomplete exchange")
    return check,dict(pairs=pairs,replayed_effects=0,head=stream.parent,
                      snapshot=sha256(encode(check.status()).encode()).hexdigest())


def serve(net,revision,trajectory,source,send,replay_limit=64):
    active = Session(net,revision,replay_limit)
    while True:
        line = source.readline(70700)
        if not line:
            return
        if not line.endswith("\n") or len(line.encode())>70001:
            raise ValueError("oversized message")
        request = json.loads(line)
        if request==["reconstruct"]:
            if not trajectory:
                raise ValueError("need an isolated trajectory")
            restored,proof = playback(net,revision,trajectory,replay_limit)
            if restored.status()!=active.status():
                raise ValueError("state drift")
            active = restored
            send(proof)
            continue
        if trajectory:
            request = trajectory.append("input",request)
        response = active(request)
        if trajectory:
            response = trajectory.append("output",response)
        send(response)


def main():
    if sys.argv[1:2]==["regression"]:
        from . import joint_run
        print(encode(joint_run.run(joint_run.parser().parse_args(sys.argv[2:]))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("--trajectory",type=Path,help="new empty Headlong home for generated inputs only")
    parser.add_argument("--replay-limit",type=int,default=64,help="retained derived steps for local credit revision")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,info = world_fit.load(args.weights)
    trail = Trajectory(args.trajectory) if args.trajectory else None
    serve(net,info["digest"],trail,sys.stdin,lambda value:print(encode(value),flush=True),args.replay_limit)


if __name__=="__main__":
    main()
