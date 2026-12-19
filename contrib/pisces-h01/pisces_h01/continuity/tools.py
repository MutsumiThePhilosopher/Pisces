"""Real provider-native results. No model-controlled syscall surface in the supervisor."""
from __future__ import annotations

import asyncio
import re
import tempfile
from dataclasses import replace

from .. import belief
from ..codec import Rejected, canonical, hashed, one, public_data, require
from ..runtime import session
from .actions import Result, limited
from .providers.deep_wire import TOOLS,correctable
from .policy import MIXED
from .stage import content, stamp


def read(c,kind,value):
    if kind=="memory_read":
        directory=c.identity/"memories"
        require(directory.resolve(strict=True)==directory,"memory_store")
        ids=sorted(p.stem for p in directory.glob("*.md") if p.is_file() and not p.is_symlink()
                   and re.fullmatch("[a-zA-Z0-9_-]{1,96}",p.stem))
        if value=="index":
            result=dict(ids=ids[-32:],omitted=max(0,len(ids)-32))
        elif value in ids:
            data=content(directory/(value+".md"))
            result=dict(id=value,text=limited(data,6144),truncated=len(data)>6144,hash=stamp(data))
        else:
            result=dict(id=value,status="unknown")
    else:
        one(kind,("world_query",))
        with session(c) as r:
            r.drain()
            result=belief.query(r.db,dict(entity=value))
    answer=public_data(canonical(result))
    require(len(answer.encode())<=24576,"read_too_large")
    return Result(0,stdout=answer).raw()


async def execute(launch,unit,item):
    b=launch.host.broker
    kind=one(item["name"],TOOLS)
    value=item["value"]
    code=value if kind=="sandbox_job" else canonical(dict(query=kind,argument=value))
    ident=await b.propose(unit["request"],launch.run,code,call_id=item["id"])
    launch.jobs.append(ident)
    if kind=="sandbox_job":
        with tempfile.TemporaryDirectory(dir=b.n.home/"tmp",prefix="shellm-run.") as directory:
            script="set -x\n"+code+"\nset +x\n"
            receipt=await b.execute(ident,launch.run,code,directory,script)
    else:
        try:
            b.check(unit)
            await b.record(ident,"running",capability=kind,attempts=1,started=b.j.clock())
            receipt=await asyncio.to_thread(read,b.c,kind,value)
            b.check(unit)
        except Rejected:
            await b.record(ident,"cancelled",reason="read_denied",ended=b.j.clock())
            raise
        await b.record(ident,"finished",rc=0,result=hashed(receipt),ended=b.j.clock())
    return ident,receipt


async def native_tools(launch, outcome, invocation):
    """A previous permit has settled. Reacquire for every follow-up, never for a tool."""
    g,j=launch.g,launch.j
    segment=invocation.segment
    while outcome.receipt.tools or correctable(outcome.receipt.wire()):
        unit=j.get("unit",outcome.id,required=True).data
        require(launch.role==unit["role"]=="monolith" and unit["segment"]==segment
                and unit["mode"]=="tools" and unit["provider"]=="deepseek"
                and (g.grant.purpose=="synthetic" or g.grant.policy_version==MIXED)
                and launch.run,"tool_binding")
        if not outcome.usable:
            # No tool frames from this reply enter the transcript or broker.
            # A new opportunity includes a typed failure and uses its own permit.
            launch.check("monolith")
            if (invocation.invalid_proposal or not g.valid(unit,allow_pending=True)
                    or not g.controls.room("monolith") or not g.ledger.remaining()
                    or g.draining or not g.ledger.report()["providers"]["deepseek"]["left"]):
                return launch.yield_proposal(unit)
            invocation=replace(invocation,invalid_proposal=unit["request"])
            outcome=await g.submit(invocation)
            launch.units.append(outcome.id)
            latest=j.get("unit",outcome.id,required=True).data
            launch.latest["monolith"]=latest
            if not outcome.usable and not correctable(latest["receipt"]):
                from .native import terminal_limit
                if terminal_limit(latest):
                    return launch.truncate(latest)
                launch.finish="stale" if outcome.state=="completed" or latest.get("accounting")=="withdrawn" else outcome.state
                raise Rejected("correction_withheld")
            continue
        provider=g.providers["deepseek"]
        proofs=[]
        refs=[]
        for item in outcome.receipt.tools:
            launch.check("monolith")
            require(g.valid(unit),"stale_tool")
            ident,receipt=await execute(launch,unit,item)
            proofs.append((ident,receipt))
            refs.append(j.get("action",ident,required=True).ref)
        provider.feedback(g,outcome.id,proofs)
        await asyncio.to_thread(g.sessions.sync,j.get("unit",outcome.id),
                                provider.checkpoint(unit["session"]))
        launch.check("monolith")
        if (not g.ledger.remaining() or g.draining or
                not g.ledger.report()["providers"]["deepseek"]["left"]):
            launch.finish="drain" if g.draining else "budget"
            raise Rejected("tool_budget_boundary")
        invocation=replace(invocation,invalid_proposal=None,sources=tuple(dict.fromkeys([*invocation.sources,*refs])))
        outcome=await g.submit(invocation)
        launch.units.append(outcome.id)
        latest=j.get("unit",outcome.id,required=True).data
        launch.latest["monolith"]=latest
        if not outcome.usable and not correctable(latest["receipt"]):
            launch.finish=("stale" if outcome.state=="completed" or
                           latest.get("accounting")=="withdrawn" else outcome.state)
            from .native import terminal_limit
            if terminal_limit(latest):
                return launch.truncate(latest)
            raise Rejected("tool_continuation_withheld")
    return dict(request=outcome.id,response=outcome.receipt.response,role="monolith",
                effective=outcome.receipt.effort,elapsed_ms=latest["elapsed_ms"],usage=outcome.receipt.usage)
