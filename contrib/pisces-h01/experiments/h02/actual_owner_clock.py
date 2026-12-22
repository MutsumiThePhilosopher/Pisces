"""Two real Cognition.run loops under signed synthetic-only/no-provider leases.

Uses a fail-fast synthetic host boundary: no native thinker, model or messaging.
The existing owner project/maintenance/board/clock paths are unmodified.
"""
import argparse, asyncio, contextlib, json, os, resource, sys, time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from pisces_h01.codec import millis,Rejected
from pisces_h01.config import Control
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal,replay,uuid4
from pisces_h01.continuity.policy import Grant,Controls,Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from sandbox.native import Native
from silent_owner import ForbiddenProvider
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tests"))
from continuity_fixture import invoke
from test_multi_reflections import two

async def run(out,seconds,interval,projection_ms=30000,cpu_limit=300):
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (out/"owner-ticks.jsonl").open("x",buffering=1) as logs:
        def record(x):
            logs.write(json.dumps(x,sort_keys=True)+"\n"); logs.flush(); os.fsync(logs.fileno())
        record(dict(protocol="h02-actual-owner/1",seconds=seconds,interval=interval,projection_ms=projection_ms,
                    cpu_limit=cpu_limit,rss_limit_kib=128*1024,disk_limit_bytes=128*1024**2,
                    clock="real_monotonic",provider="forbidden",started_utc_ms=millis()))
        async with contextlib.AsyncExitStack() as stack:
            gates=[]
            for label in ("grounded","black_room"):
                native=Native(out/label); stack.callback(native.stop)
                ctl=Control.create(out/label/"private",native.id,native.root,dict(h01_enabled=True))
                profiles=(Backend("codex","gpt-offline-terra","codex_ephemeral",1,("synthetic",),max_output=1024),
                          Backend("deepseek","deepseek-flash","text",1,("synthetic",),max_output=1024))
                # Explicit finite lease includes at most60s setup/cleanup.
                grant=Grant(uuid4(),millis()+(seconds+60)*1000,(seconds+60)*1000,2,
                    "codex",profiles,mode="active",receive=1024,
                    scheduling=Scheduling(image_cognition=True,image_recall=False,h02_dynamics=True,
                        h02_local_only=True,exploration=False,projection_ms=min(projection_ms,seconds*1000//2)))
                j=Journal(ctl)
                stack.enter_context(j.owner("h02-owner-clock",grant.id,domain="synthetic",
                                             policy=dict(fingerprint=grant.fingerprint)))
                providers={b.provider:ForbiddenProvider(b) for b in profiles}
                g=await stack.enter_async_context(Gateway(j,Controls(grant),providers,workspace=True,
                                      common_attention=True,multi_reflections=True))
                t=Threads(j).open("Synthetic control")
                if label=="grounded": two(j,t)
                else: Threads(j).transition(t,1,"archived","empty control")
                try:await g.submit(invoke(t))
                except Rejected as exc: assert str(exc)=="h02_local_only"
                else: raise AssertionError("provider admitted")
                async def step(_): raise AssertionError("native thinker started")
                async def stop():pass
                h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,launches={},
                                  wake=asyncio.Event(),step=step,broker=SimpleNamespace(running={},stop=stop))
                owner=Cognition(h)
                gates.append((label,j,g,providers,owner))
            start=time.monotonic()
            tasks=[asyncio.create_task(item[-1].run()) for item in gates]
            status="complete"
            try:
                while True:
                    elapsed=time.monotonic()-start
                    child=resource.getrusage(resource.RUSAGE_CHILDREN)
                    own=resource.getrusage(resource.RUSAGE_SELF)
                    cpu=own.ru_utime+own.ru_stime+child.ru_utime+child.ru_stime
                    # Bound combined *observed* CPU and RSS, with no permanent
                    # child process permitted. RLIMIT_CPU is a second guard.
                    disk=sum(f.stat().st_size for f in out.rglob("*") if f.is_file() and not f.is_symlink())
                    for (label,j,g,providers,owner),task in zip(gates,tasks):
                        with j._mutex:
                            row=j.get("cursor",g.dynamics.id)
                            s=g.dynamics.read()
                            assert not any(p.calls for p in providers.values())
                            assert not j.items("unit") and not g.ledger.pending() and owner.started==0
                            if label=="black_room":assert not s.nodes
                            record(dict(label=label,wall_s=elapsed,state=asdict(s),cursor=row.ref if row else None,
                                owner=owner.status(),provider_calls=0,cpu_total_s=cpu,self_rss_kib=own.ru_maxrss,
                                child_rss_peak_kib=child.ru_maxrss,disk_bytes=disk))
                        if task.done():
                            raise RuntimeError(f"owner ended early: {label} {task.result()}")
                    if cpu>cpu_limit or own.ru_maxrss+child.ru_maxrss>128*1024 or disk>128*1024**2:
                        raise RuntimeError("resource bound")
                    if elapsed>=seconds:break
                    await asyncio.sleep(max(.001,min(interval,seconds-elapsed)))
            except BaseException as exc:
                status="partial"
                record(dict(error=type(exc).__name__,detail=str(exc),wall_s=time.monotonic()-start))
                raise
            finally:
                # This is a bounded experiment operation, not a new scheduler:
                # send the existing signed control at the agreed wall boundary.
                for _,_,g,_,_ in gates:
                    if not g.controls.status(): await g.control("pause")
                results=await asyncio.gather(*tasks,return_exceptions=True)
                for (label,j,g,p,owner),result in zip(gates,results):
                    if isinstance(result,BaseException):
                        record(dict(label=label,terminal_error=type(result).__name__));continue
                    row=j.get("cursor",g.dynamics.id)
                    ticks=sum(1 for ref in j.order if j.events[ref]["kind"]=="runtime.clock"
                         and j.detail(ref)["facts"].get("h02_dynamics"))
                    assert not any(x.calls for x in p.values()) and not j.items("unit")
                    assert replay(j.control).checksum()==j.checksum()
                    assert g.dynamics.tick() is None and j.get("cursor",g.dynamics.id)==row
                    record(dict(label=label,terminal=True,status=status,wall_s=time.monotonic()-start,
                               actual_owner_ticks=ticks,phase=result["phase"],report=result,
                               state=asdict(g.dynamics.read()),checksum=j.checksum(),provider_calls=0))

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True)
    a.add_argument("--seconds",type=int,required=True);a.add_argument("--interval",type=float,default=60.)
    a.add_argument("--projection-ms",type=int,choices=(30000,60000),default=30000)
    a.add_argument("--cpu-limit",type=int,choices=(300,600),default=300)
    x=a.parse_args()
    if not 2<=x.seconds<=7200 or not 1<=x.interval<=60:a.error("bounded experiment")
    resource.setrlimit(resource.RLIMIT_CPU,(x.cpu_limit,x.cpu_limit+10))
    asyncio.run(run(x.out.resolve(),x.seconds,x.interval,x.projection_ms,x.cpu_limit))
