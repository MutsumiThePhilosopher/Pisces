"""Run a small neural observer across bounded simultaneous calendar workspaces.

No answer keys, scene indices, future observations or application handles
are sent to this process. Release only actual choices to the environment.
"""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from random import Random
import sys

import torch

from .backbone import file_id,resources
from .continuity import Request,fingerprint
from .initiative import encode
from .relay import Loop,Result
from .relay_run import load,parser
from .service import Meter,Receipt,Status


def token(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def bid(models,loops,candidates,policy,key):
    """One shared opportunity. The random control changes the target only."""
    if not candidates:
        return None,0
    selected = [loops[i].life for i,_ in candidates]
    values = torch.cat([r.state for r in selected])
    rights = torch.cat([r.rights() for r in selected])
    signals = encode(models.stream.decoder,values,rights)
    prices = torch.tensor([float(v) for i,v in candidates])
    if not torch.isfinite(prices).all() or (prices<0).any():
        raise ValueError("bad fee")
    score = models.curiosity(signals).estimate()-prices[:,None]
    if not torch.isfinite(score).all():
        raise ValueError("nonfinite priority")
    bids = score.masked_fill(~rights,-torch.inf)
    wins = int((bids.amax(1)>0).sum())
    if wins==0 or policy=="quiet":
        return None,wins
    room,slot = divmod(int(bids.argmax()),bids.size(1))
    if policy=="random":
        # Same time, same room, same price. Randomize within legal targets.
        slot = Random(key).choice(torch.where(rights[room])[0].tolist())
    return (candidates[room][0],slot),wins


class Desk:
    def __init__(self,models,rooms,policy="active"):
        if type(rooms)!=int or not 1<=rooms<=32 or policy not in ("active","quiet","random","forget","frozen"):
            raise ValueError("invalid desk configuration")
        self.models = models
        self.policy = policy
        self.loops = [Loop(models,"frozen" if policy=="frozen" else "scalar") for _ in range(rooms)]
        self.now = 0.
        self.tick = -1
        self.closed = [True]*rooms
        self.used = [False]*rooms
        self.last = -1
        self.ticket = None

    def _room(self,i):
        if type(i)!=int or not 0<=i<len(self.loops):
            raise ValueError("invalid channel")
        return self.loops[i]

    def _live(self,i):
        loop = self._room(i)
        if self.closed[i]:
            raise ValueError("channel not active")
        return loop

    def _advance(self,tick,now):
        if (type(tick)!=int or tick!=self.tick+1 or type(now) not in (int,float)
                or not math.isfinite(now) or not self.now<=now<=1.e7):
            raise ValueError("non-monotone clock")
        for a in self.loops:
            a.wait(now-self.now)
        self.now,self.tick = now,tick

    def _open(self,i):
        a = self._room(i)
        if not self.closed[i] or (self.ticket and self.ticket[0]==i):
            raise ValueError("overlapping activity")
        a.new_activity(0.)
        self.used[i] = self.closed[i] = False

    def _observe(self,i,identity,text,allowed):
        return self._live(i).observe(identity,text,0.,allowed)

    def _propose(self,candidates,key,ttl):
        if self.ticket or self.last==self.tick or len({i for i,_ in candidates})!=len(candidates):
            raise ValueError("one opportunity per sample")
        for i,_ in candidates:
            self._live(i)
            if self.used[i]:
                raise ValueError("repeat lookup")
        self.last = self.tick
        chosen,wins = bid(self.models,self.loops,candidates,self.policy,key)
        if chosen is None:
            return dict(competing=wins,request=None)
        i,slot = chosen
        ticket = self.loops[i].life.propose(slot,ttl)
        self.ticket = (i,ticket)
        self.used[i] = True
        return dict(competing=wins,request=[i,ticket.target,ticket.sequence])

    def _check(self,i,identity,sequence):
        if not self.ticket or (i,identity,sequence)!=(self.ticket[0],self.ticket[1].target,self.ticket[1].sequence):
            raise ValueError("wrong request")
        a = self._room(i)
        return not self.closed[i] and a.life.allowed(self.ticket[1])

    def _finish(self,i,identity,sequence,status=None,event=None,text=None):
        ok = self._check(i,identity,sequence)
        if not ok:
            if any(x is not None for x in (status,event,text)):
                raise ValueError("do not deliver obsolete evidence")
            result = "obsolete"
        else:
            result = self._live(i).returned(self.ticket[1],0.,Status(status),event,text)
        self.ticket = None
        return result

    def _revoke(self,i):
        a = self._live(i)
        if a.life.marks:
            a.revoke([m.event for m in a.life.marks])
        else:
            a._cancel()
        self.closed[i] = True
        if a.life.pending or a.decision or a.life.rights().any():
            raise ValueError("revocation failed")

    def _ask(self,i,text,meter,uncovered):
        a = self._live(i)
        meter["permitted"] = tuple(meter["permitted"])
        if self.policy=="forget":
            a.new_activity(0.)
        q = a.ask(text,Meter(**meter),uncovered)
        return dict(route=q.choice.route,target=q.request.target if q.request else None,prior=asdict(q.guess))

    def _accept(self,i,status,event,text):
        # The synchronous service is contained within a single clock sample.
        a = self._live(i)
        ready = a.answer(a.held,Receipt(Status(status),0.,text),event)
        if not a.eligible(ready):
            raise ValueError("decision unavailable")
        return asdict(ready.outcome)

    def _commit(self,i,opened,count,relations):
        a = self._live(i)
        a.settle(a.decision,opened,count,0.)
        result,steps = a.follow(relations)
        self.closed[i] = True
        return dict(answer=asdict(result),steps=steps)

    def _describe(self):
        return dict(contract=self.models.contract,now=self.now,tick=self.tick,policy=self.policy,
                    closed=self.closed,used=self.used,last=self.last,
                    ticket=[self.ticket[0],asdict(self.ticket[1])] if self.ticket else None,
                    rows=[dict(life=a.life.digest(),operations=a.operations,updates=a.trust.updates,
                               feedback=fingerprint(torch.from_numpy(a.trust.memory.f)),
                               published=fingerprint(a.published) if a.published is not None else None)
                          for a in self.loops])

    def _report(self):
        return dict(digest=token(self._describe()),updates=sum(a.trust.updates for a in self.loops),
                    versions=sum(a.life.version for a in self.loops),
                    internal=sum(a.life.internal for a in self.loops),now=self.now,
                    reads=sum(a.operations for a in self.loops),open=sum(not c for c in self.closed),
                    pending=bool(self.ticket))

    def process(self,name,*args):
        call = dict(advance=self._advance,open=self._open,observe=self._observe,propose=self._propose,
                    check=self._check,finish=self._finish,revoke=self._revoke,ask=self._ask,
                    accept=self._accept,commit=self._commit,report=self._report).get(name)
        if call is None:
            raise ValueError("unrecognized operation")
        return call(*args)

    def save(self,root):
        state = self._describe()
        root.mkdir(mode=0o700,exist_ok=False)
        bundles = [a.save(root/str(i)) for i,a in enumerate(self.loops)]
        path = root/"index.json"
        path.write_text(json.dumps(dict(version=file_id(__file__),state=state,bundles=bundles),
                                   sort_keys=True,allow_nan=False))
        return file_id(path)

    @classmethod
    def resume(cls,models,root,digest):
        path = root/"index.json"
        if file_id(path)!=digest:
            raise ValueError("index mismatch")
        payload = json.loads(path.read_bytes())
        state = payload["state"]
        if payload["version"]!=file_id(__file__) or state["contract"]!=models.contract:
            raise ValueError("checkpoint contract mismatch")
        result = cls(models,len(payload["bundles"]),state["policy"])
        result.loops = [Loop.resume(models,root/str(i),key) for i,key in enumerate(payload["bundles"])]
        for attr in ("now","tick","closed","used","last"):
            setattr(result,attr,state[attr])
        if state["ticket"]:
            i,t = state["ticket"]
            result.ticket = (i,Request(**t))
            if result._live(i).life.pending!=result.ticket[1]:
                raise ValueError("lost request")
        if result._describe()!=state or any(abs(a.life.seconds-result.now)>1.e-6 for a in result.loops):
            raise ValueError("cold recovery changed state")
        return result


def respond(row):
    print(json.dumps(row,allow_nan=False),flush=True)


@torch.inference_mode()
def serve(args):
    torch.set_num_threads(1)
    models = load(args)
    if args.restore:
        desk = Desk.resume(models,args.root/str(args.after),args.restore)
        if desk.tick!=args.after:
            raise ValueError("unexpected checkpoint")
    else:
        desk = Desk(models,args.rooms)
    respond(dict(ready=desk._report(),interpreter=file_id(__file__),model=models.contract))
    for line in sys.stdin:
        operation,*values = json.loads(line)
        if operation=="save" and not values:
            digest = desk.save(args.root/str(desk.tick))
            respond(dict(index=digest,summary=desk._report()))
        elif operation=="final" and not values:
            respond(dict(state=desk._report(),resources=resources()))
            return
        else:
            respond(desk.process(operation,*values))
    raise EOFError("missing end of trial")


if __name__=="__main__":
    cli = parser()
    cli.add_argument("--rooms",type=int,required=True)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--restore")
    cli.add_argument("--after",type=int)
    serve(cli.parse_args())
