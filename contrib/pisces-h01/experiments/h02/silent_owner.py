"""Real monotonic offline research clock; no native thinker, provider or delivery.

This is an explicit *test harness* invoking the same DynamicsOwner.tick as the
Cognition project's existing clock, with signed hard local-only grant. It does
not certify native H03 runtime boot or production operation.
"""
import argparse, asyncio, contextlib, json, os, resource, sys, time
from pathlib import Path
from dataclasses import asdict
from pisces_h01.codec import millis, Rejected
from pisces_h01.config import Control
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.policy import Grant, Controls, Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from sandbox.native import Native
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tests"))
from continuity_fixture import invoke
from test_multi_reflections import two

class ForbiddenProvider:
    external=False
    version="h02-zero-provider"
    def __init__(self,profile):
        self.profile=profile
        self.calls=0
    async def run(self,*args):
        self.calls+=1
        raise AssertionError("provider reached in local-only grant")
    async def interrupt(self,*args): raise AssertionError("provider interrupt")

async def run(out,seconds,interval):
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    logs=(out/"ticks.jsonl").open("x",buffering=1)
    def record(x):
        logs.write(json.dumps(x,sort_keys=True)+"\n")
        logs.flush(); os.fsync(logs.fileno())
    async with contextlib.AsyncExitStack() as stack:
        gates=[]
        for label in ("grounded","black_room"):
            home=out/label
            native=Native(home)
            stack.callback(native.stop)
            ctl=Control.create(home/"private",native.id,native.root,dict(h01_enabled=True))
            profiles=(Backend("codex","gpt-offline-terra","codex_ephemeral",1,("synthetic",),max_output=1024),
                      Backend("deepseek","deepseek-flash","text",1,("synthetic",),max_output=1024))
            grant=Grant(uuid4(),millis()+int((seconds+30)*1000),int((seconds+30)*1000),2,
                      "codex",profiles,mode="active",receive=1024,
                      scheduling=Scheduling(image_cognition=True,image_recall=False,
                                 h02_dynamics=True,h02_local_only=True))
            j=Journal(ctl)
            stack.enter_context(j.owner("h02-silent",grant.id,domain="synthetic",
                                        policy=dict(fingerprint=grant.fingerprint)))
            p={b.provider:ForbiddenProvider(b) for b in profiles}
            g=await stack.enter_async_context(Gateway(j,Controls(grant),p,workspace=True,
                                                common_attention=True,multi_reflections=True))
            t=Threads(j).open("Synthetic control")
            if label=="grounded": two(j,t)
            else: Threads(j).transition(t,1,"archived","empty control")
            try: await g.submit(invoke(t))
            except Rejected as exc: assert str(exc)=="h02_local_only"
            else: raise AssertionError("unexpected provider admission")
            assert g.image_cognition.idle() is None
            gates.append((label,j,g,p))
        start=time.monotonic()
        # No input/send/model calls after this exact boundary.
        baseline={label:g.ledger.report() for label,j,g,p in gates}
        k=0
        while True:
            elapsed=time.monotonic()-start
            for label,j,g,p in gates:
                s=g.dynamics.tick()
                if s is None: raise RuntimeError(f"tick denied {label} at {elapsed}")
                assert all(x.calls==0 for x in p.values())
                assert g.ledger.report()==baseline[label] and not g.ledger.pending()
                if label=="black_room":
                    assert not s.nodes and not g.image_cognition.idle_candidates()
                record(dict(tick=k,label=label,wall_s=elapsed,local_elapsed=s.elapsed,
                            nodes=[asdict(n) for n in s.nodes],load=s.load,risk=s.risk,
                            candidates=[(x[-1].id,g.dynamics.score(x[-1])) for x in g.image_cognition.idle_candidates()],
                            cpu_s=time.process_time(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            ledger_remaining=g.ledger.remaining(),provider_calls=0))
            k+=1
            if elapsed>=seconds: break
            if sum(f.stat().st_size for f in out.rglob("*") if f.is_file() and not f.is_symlink())>128*1024**2:
                raise RuntimeError("disk bound")
            await asyncio.sleep(max(.001,min(interval,seconds-elapsed)))
        results={}
        for label,j,g,p in gates:
            final=g.dynamics.read()
            prior=j.get("cursor",g.dynamics.id).ref
            g.controls.stop("pause")
            assert g.dynamics.tick() is None and j.get("cursor",g.dynamics.id).ref==prior
            assert replay(j.control).checksum()==j.checksum()
            results[label]=dict(elapsed=final.elapsed,ticks=k,state=asdict(final),
                                stopped=True,checksum=j.checksum(),provider_calls=0)
        record(dict(terminal=True,result=results,wall_s=time.monotonic()-start,cpu_s=time.process_time()))
    logs.close()

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--seconds",type=int,required=True)
    a.add_argument("--interval",type=float,default=30.)
    args=a.parse_args()
    if not 1<=args.seconds<=7200 or not 1<=args.interval<=60:
        a.error("bounded local experiment")
    resource.setrlimit(resource.RLIMIT_CPU,(300,310))
    asyncio.run(run(args.out.resolve(),args.seconds,args.interval))
