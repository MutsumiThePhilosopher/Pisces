"""A bounded real-world stream for the same N02 Session. Passive input, no GUI control.

A resident can continue collecting while a separate, resource-gated reader
works. Record what the device delivered, including recording gaps, delayed
catch-up, physical clock and controller cost. No simulated events.
"""
import argparse
import base64
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic,time

import numpy as np
import torch

from . import homeostasis,physiology,private_stream,vantage,world_fit,perceptual_stream
from .conjecture import canonical
from .private_stream import Resident


WAIT = [0.]*7
SOURCE = "passive-x11-output/v1"


def decode(packet,previous):
    data = packet["view"]
    raw = private_stream.unpack(data,48000) if data else previous
    if raw is not None and len(raw)!=48000:
        raise ValueError("wrong pixel field")
    key = packet["sha256"]
    if key is None:
        return None
    if raw is None or sha256(raw).hexdigest()!=key:
        raise ValueError("missing base frame or inconsistent sampled field")
    return raw


def field(raw):
    return np.frombuffer(raw,np.uint8).reshape(100,160,3)


def read_senses(item,prev):
    dt = item["t"]-prev["t"] if prev else item["t"]
    frames = item["frames"]-(prev["frames"] if prev else 0)
    audio = (item["blocks"]-(prev["blocks"] if prev else 0))*.02
    errors = item["failures"]-(prev["failures"] if prev else 0)
    if min(audio,frames,errors)<0 or not 0<dt<=3600:
        raise ValueError("invalid capture interval")
    now = round(item["utc"]*1.e6)
    sensed = []
    for key,scope in (("process","capture-process"),("reaped","capture-finished-children")):
        sensed.append(physiology.InteroceptionEvent("cpu",scope,"seconds",item[key],now,source=SOURCE))
    sound = item["features"]
    if any(len(entry)!=3 or len(entry[2])!=12 or not all(physiology.amount(v) for v in entry[2])
           for entry in sound):
        raise ValueError("malformed acoustic feature")
    # Lag energy is a descriptor, not a notification identity.
    texture = (np.mean([entry[2] for entry in sound],0).round(4).tolist() if sound else None)
    covered = (not errors and item["sha256"] is not None and item["gap"]<=2.5
               and item["monitor"] and (dt<1 or audio>=.80*dt))
    reading = dict(frames=frames,gap=item["gap"],view_missing=not item["sha256"],
                errors=errors,audio_seconds=round(audio,3) if item["monitor"] or audio else None,
                active=len(sound),texture=texture,audio_peak=item["peak"] if audio else None,
                monitor=item["monitor"],covered=covered,interval=round(dt,5))
    if "detail_batch" in item:
        reading["fine"] = item["detail_batch"]
        reading["acquired"] = perceptual_stream.measured_at(item)
        reading["visual_covered"] = (not errors and bool(item["sha256"]) and
               item["gap"]<=2.5 and not item["detail_batch"]["reasons"].get("incomplete"))
        reading["covered"] &= reading["visual_covered"]
    return reading,sensed


def file_rows(path,bound):
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise PermissionError("private local source required")
    with path.open("rb") as f:
        partial = b""
        quiet = monotonic()
        n = 0
        while True:
            chunk = f.readline(perceptual_stream.LINE_LIMIT)
            if not chunk:
                if monotonic()-quiet>bound:
                    raise TimeoutError("passive feed interrupted")
                import select
                select.select([],[],[],.2)
                continue
            quiet = monotonic()
            partial += chunk
            if len(partial)>perceptual_stream.LINE_LIMIT:
                raise ValueError("oversized raw message")
            if not partial.endswith(b"\n"):
                continue
            row = json.loads(partial)
            if row["seq"]!=n:
                raise ValueError("event gap")
            yield row,sha256(partial).hexdigest()
            partial = b""
            n += 1
            if row["terminal"]:
                break


class Living:
    def __init__(self,resident,folder,feedback=None):
        self.host = resident
        self.folder = folder
        self.feedback = feedback
        self.policy = homeostasis.Situation()
        self.image = self.ref = self.prev = self.plan = self.ticket = self.last_frame = None
        self.outcomes = Counter()
        self.start = physiology.Cost.start()
        self.thoughts = 0

    def integrate(self,item,raw,late):
        """Use the standard action-conditioned pre-observation forecast, or explicitly mark a gap."""
        if raw is None or item["frames"]==(self.prev["frames"] if self.prev else 0):
            return None,None,None
        view = base64.b64encode(raw).decode("ascii")
        host = self.host
        if self.image is None:
            host.call("begin",view)
            physical = "physical:0"
            movement = error = None
        else:
            movement = vantage.regions(field(self.image),field(raw)) if raw!=self.image else None
            elapsed = item["timestamp"]-self.last_frame
            receipt = host.call("receipt",self.ticket,WAIT,view,elapsed)
            physical = "physical:"+self.ticket
            error = dict(score=receipt["score"],information=receipt["revision_nats"],
                         live=not late and self.issued_utc<perceptual_stream.measured_at(item),
                         elapsed=elapsed)
            self.ticket = None
        self.last_frame,self.image = item["timestamp"],raw
        return physical,error,movement

    def feedback_received(self):
        """Reader reports are provisional data. They cannot grant permissions or run commands."""
        if self.feedback is None:
            return []
        receipts = []
        while (path:=self.feedback/(str(self.thoughts)+".json")).is_file():
            if path.is_symlink() or path.stat().st_size>7000 or path.stat().st_mode&0o077:
                raise ValueError("invalid report channel")
            report = json.loads(path.read_bytes())
            index = self.thoughts
            parents = report["refs"]
            if (report["id"]!=index or not 1<=len(parents)<=16 or
                    not all(self.host.session.owner.history.read(k) is not None for k in parents)):
                raise ValueError("unbound or duplicate claim")
            uid = "reader-"+str(index)
            self.host.record(uid,time(),"derived","private-reader/v1",report,parents)
            self.thoughts += 1
            receipts.append(uid)
        return receipts

    def step(self,item,seal):
        cpu = physiology.Cost.start()
        delay = time()-item["utc"]
        late = delay>5 or delay< -1
        raw = decode(item,self.image)
        senses,measures = read_senses(item,self.prev)
        physical,error,moved = self.integrate(item,raw,late)
        if self.image is None:
            raise ValueError("first capture unavailable")
        n = item["seq"]
        host = self.host
        ref = "sensed-"+str(n)
        record = dict(interval=senses,frame=item["sha256"],source=seal,at=item["utc"],
                      emitted=item["t"],received=time(),delay=delay,moved=moved,forecast=error,
                      metrics=physiology.encoded(measures))
        host.record(ref,item["utc"],"observation",SOURCE,record)
        active = [ref]+([physical] if physical else [])
        if self.plan is not None:
            # Intervening time is not optional research time. The cost covers
            # observation and maintenance of the controller, not the whole machine.
            cost = self.interval.until_now()
            result = dict(activity=self.activity,spent=cost.__dict__,delayed=late,
                          outcome="new_sample" if physical else "no_new_frame",covered=senses["covered"])
            host.record("outcome-"+str(n),time(),"derived","activity-receipt/v1",result,
                        [self.plan,*active])
            self.outcomes[("catchup" if late else self.activity)] += 1
        readings = physiology.resources(self.folder)
        body = "body-"+str(n)
        host.record(body,time(),"observation",physiology.VERSION,physiology.encoded(readings))
        situation = self.policy.update(body,item["utc"],readings,senses,moved,senses["interval"],late,ref)
        thought = self.feedback_received()
        inference = "condition-"+str(n)
        parents = list(dict.fromkeys([*active,*self.policy.readings]))
        host.record(inference,time(),"derived",homeostasis.POLICY,situation,parents)
        if not item["terminal"]:
            if self.ticket is None:
                forecast = host.call("predict",[WAIT],10.)
                self.ticket = forecast["ticket"]
                host.call("release",self.ticket,0)
                self.issued_utc = time()
            self.plan = "next-"+str(n)
            self.activity = self.policy.passive(situation)
            host.record(self.plan,time(),"derived","observer-plan/v1",
                        dict(activity=self.activity,ticket=self.ticket,source="observer-policy",
                             horizon=10.,catchup=late),[inference])
            self.interval = physiology.Cost.start()
        self.prev = item
        self.ref = ref
        state = host.sync()
        self.issued_utc = time()
        return dict(seq=n,utc=item["utc"],observed=item["t"],now=self.issued_utc,ref=ref,context=inference,
                    cover=senses["covered"],visual=moved,sound=senses["active"],message=thought,
                    fine=senses.get("fine"),acquired=perceptual_stream.measured_at(item),
                    queued=self.thoughts,live_forecast=bool(error and error["live"]),
                    after=situation,activity=self.activity if not item["terminal"] else None,
                    score=error,handled=cpu.until_now().__dict__,status=state)

    def finish(self):
        return dict(state=self.host.sync(),cost=self.start.until_now().__dict__,
                    counted=dict(self.outcomes),reader=self.thoughts,terminal=self.prev["terminal"])


def main(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,meta = world_fit.load(args.weights)
    args.where.mkdir(mode=0o700)
    feedback = args.where/"incoming"
    feedback.mkdir(mode=0o700)
    with closing(Resident(args.where/"history.bin",net,meta["digest"])) as host:
        agent = Living(host,args.where,feedback)
        with (args.where/"index.jsonl").open("x") as audit, (args.where/"changes.jsonl").open("xb") as trace:
            for packet,seal in perceptual_stream.group(file_rows(args.source,60),trace):
                step = agent.step(packet,seal)
                print(canonical(step),file=audit,flush=True)
        return agent.finish()


if __name__=="__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights","source","where"):
        p.add_argument(key,type=Path)
    print(canonical(main(p.parse_args())))
