"""Run the shared sensory loop on an offline stream. No device access here."""
import argparse
import base64
from collections import OrderedDict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import basis,futures,interpretation,optics,world_fit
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


def adapter(path,device="cpu"):
    if path.is_dir():
        from .reference_cache import Live
        return Live(path,device=device)
    if path.suffix==".json":
        from .reference_cache import load
    else:
        from .reference_student import load
    return load(path)


class Session:
    def __init__(self,net,revision,replay_limit=64,reader=None):
        self.owner = Loop(net,revision,replay_limit)
        self.last = None
        self.motion_cache = OrderedDict()
        self.reader = reader
        self.workspace = None
        self.adaptation = None
        self.expose = getattr(net,"expose",optics.expose)

    def measured_motion(self,image):
        """Memoize exact optical comparisons only, never state or forecasts."""
        key = (fingerprint(self.last),fingerprint(image))
        value = self.motion_cache.pop(key,None)
        if value is None:
            value = optics.compare(self.last,image,weighted_only=True)
        self.motion_cache[key] = value
        if len(self.motion_cache)>256:
            self.motion_cache.popitem(last=False)
        return tuple(q.clone() for q in value)

    def status(self):
        return dict(self.owner.status(),frame=fingerprint(self.last) if self.last is not None else None,
                    view_bytes=self.last.numel() if self.last is not None else 0)

    @torch.inference_mode()
    def __call__(self,request):
        o = self.owner
        match request:
            case ["begin",raw]:
                image = picture(raw)
                o.begin(self.expose(image))
                self.last = image
                return self.status()
            case ["anchor",raw,uid,at]:
                image = picture(raw)
                o.open_field(self.expose(image),uid,at)
                self.last = image
                return self.status()
            case ["end-observation",ticket,uid,at]:
                return o.retire_passive(ticket,uid,at)
            case ["observe",uid,at,raw,elapsed,broken,horizon]:
                image = picture(raw)
                reading,mask = (self.measured_motion(image) if self.last is not None and not broken
                                else (None,None))
                result = o.observe(self.expose(image),uid,at,reading,mask,elapsed,broken,horizon)
                if not result.get("duplicate"):
                    self.last = image
                return result
            case ["predict",actions,horizon]:
                return o.forecast(torch.tensor(actions,dtype=torch.float32),float(horizon))
            case ["outlook",entry]:
                from .assimilation import Exchange
                # Only this small, local adapter admits gradients. The
                # sensory predictor and the language model remain frozen.
                with torch.inference_mode(False),torch.enable_grad():
                    if self.adaptation is None:
                        self.adaptation = Exchange()
                    return self.adaptation.advance(o,entry)
            case ["evidence" | "intake",record]:
                from .theory import STAMP
                entry = basis.parse(record)
                if (entry.speaker==STAMP or any(a.mode==STAMP for reason in entry.reasons
                                                for a in (reason.conclusion,*reason.needs))):
                    raise ValueError("reserved experimental record")
                return o.contextualize(entry) if request[0]=="intake" else o.commit(entry)
            case ["study","retain",uid,now,context,initial,confirmed,style]:
                from .exchange_session import Workspace
                if self.workspace is None:
                    self.workspace = Workspace()
                return self.workspace.retain(o,self.reader,uid,now,context,initial,confirmed,style)
            case ["study","anticipate",ticket,uid,context,initial,targets,style,mode]:
                if self.workspace is None:
                    raise ValueError("no earlier impressions")
                return self.workspace.anticipate(o,self.reader,ticket,uid,context,initial,targets,style,mode)
            case ["study","weigh",ticket,uid,now,source,windows,targets,style,mode,price]:
                from .reconcile import weigh
                return weigh(o,self.workspace,self.reader,ticket,uid,now,source,windows,targets,style,mode,price)
            case ["study","follow",uid]:
                from .reconcile import follow
                return follow(o.history,uid)
            case ["study","agenda",limit]:
                from .reconcile import agenda
                return agenda(o.history,limit)
            case ["study","receipt",ticket,motor,raw,elapsed,now,ok]:
                from .research import paired_receipt
                o.check(ticket,released=True)
                im = picture(raw)
                reading,mask = optics.compare(self.last,im)
                out = paired_receipt(o,ticket,torch.tensor([motor],dtype=torch.float32),
                                     self.expose(im),reading,mask,float(elapsed),now,ok)
                self.last = im
                return out
            case ["study",*parts]:
                from .research import dispatch
                return dispatch(o,parts,self.reader)
            case ["interpret",uid,now,report,inventory,question]:
                reading = interpretation.interpret(o.history,self.reader,report,inventory,question)
                return dict(o.commit(reading.record(uid,now)),reading=asdict(reading))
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
            case ["predict",actions,horizon,require,attribute,uid]:
                scope,reading = interpretation.restore(o.history,uid,self.reader)
                return o.forecast(torch.tensor(actions,dtype=torch.float32),float(horizon),
                                  required=conditions(require),attribute=conditions(attribute),
                                  interpretation=(uid,scope,reading))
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
            case ["locate",ticket,inventory,labels,source,cost,coverage]:
                from .remembered import locate
                return locate(o,ticket,inventory,labels,source,self.reader,cost,coverage)
            case ["investigate",ticket,raw,cost,coverage]:
                o.check(ticket)
                target,weight = optics.compare(self.last,picture(raw))
                return o.investigate(ticket,target,weight,cost,coverage)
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
                                self.expose(im),reading,mask,float(elapsed))
                self.last = im
                return out
            case ["status"]:
                return self.status()
        raise ValueError("unknown request")


def playback(net,revision,stream,replay_limit=64,reader=None):
    """Verify all outputs and derive the live state. No command is dispatched."""
    check = Session(net,revision,replay_limit,reader)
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


def serve(net,revision,trajectory,source,send,replay_limit=64,reader=None):
    active = Session(net,revision,replay_limit,reader)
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
            restored,proof = playback(net,revision,trajectory,replay_limit,reader)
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
    parser.add_argument("--reader",type=Path,help="optional frozen dynamic-reference weights")
    parser.add_argument("--device",choices=("cpu","cuda","cuda:0"),default="cpu")
    parser.add_argument("--link",type=Path,help="trained state interface for the same offline reader")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,info = world_fit.load(args.weights)
    reader = adapter(args.reader,args.device) if args.reader else None
    if args.link:
        if not args.reader or not args.reader.is_dir():
            parser.error("--link requires an offline model directory via --reader")
        from .exchange_session import Linked
        reader = Linked(reader,args.link)
        torch.set_num_threads(1)
    trail = Trajectory(args.trajectory) if args.trajectory else None
    serve(net,info["digest"],trail,sys.stdin,lambda value:print(encode(value),flush=True),args.replay_limit,reader)


if __name__=="__main__":
    main()
