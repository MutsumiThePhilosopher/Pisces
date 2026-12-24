"""Real provider-native results. No model-controlled syscall surface in the supervisor."""
from __future__ import annotations

import asyncio
import re
import tempfile
from dataclasses import replace

from .. import belief, meter
from ..codec import Rejected, canonical, hashed, key, one, public_data, require
from ..runtime import session
from .actions import Result, tool_script, verified_denial, verified_timeout
from .providers.deep_wire import TOOLS,correctable,selector
from .policy import MIXED
from .stage import content, stamp


# A cold provider conversation no longer has the preceding tool-call frame.
# Carry the requested selector on the verified user-side observation. Never
# replicate a general script, inline payload, URL or protocol-only field.
_SELECTOR=re.compile(
    r"(?:(?:cat|head|tail)(?: -n [0-9]{1,5})? (?:-- )?(?:\./)?[\w][\w./-]{0,95}"
    r"|(?:pisces-h01 )?(?:shelf (?:info|read)|files (?:read|list)|mem (?:show|list)"
    r"|traj (?:tail|show))(?: [\w.,=-]{1,96}){0,8})"
)


def operation(item):
    value=item["value"].strip()
    if item["name"]=="desktop_io":
        return "desktop operation "+hashed(value)[:12]
    if item["name"] in ("world_query","memory_read"):
        return value
    if (len(value.encode())<=192 and ".." not in value and _SELECTOR.fullmatch(value)):
        return value
    return "sandbox job "+hashed(value)[:12]


def memory(directory,value,profile):
    require(directory.resolve(strict=True)==directory,"memory_store")
    ids=sorted(p.stem for p in directory.glob("*.md") if p.is_file() and not p.is_symlink()
               and re.fullmatch("[a-zA-Z0-9_-]{1,96}",p.stem))
    which,start,count,expected=selector(value)
    if which=="index":
        rows,version,field=ids,hashed(ids),"ids"
    elif which in ids:
        raw=content(directory/(which+".md"))
        rows,version,field=raw.decode(),stamp(raw),"text"
    else:
        return dict(id=which,status="unknown")
    if expected and expected!=version:
        return dict(id=which,status="version_changed",version=version)
    require(0<=start<max(1,len(rows)),"memory_offset")
    # Decode before slicing. Keep enough space even for another layer of JSON
    # escaping in the assistant/tool exchange. Actual requests are metered again.
    end=min(len(rows),start+count)
    wide=profile is not None and profile.target
    def result(pos):
        item=dict(id=which,offset=start,total=len(rows),version=version,truncated=pos<len(rows),
                  next=f"{which}@{pos},{count},{version}" if pos<len(rows) else None)
        item[field]=rows[start:pos]
        if field=="ids":
            item["omitted"]=len(rows)-pos
        else:
            item["hash"]=version
        return item
    from .capacity import counter
    def fits(pos):
        encoded=canonical(result(pos))
        if not wide:
            return len(encoded.encode())<=6144
        return len(encoded.encode())<meter.FIELD//2 and (
            counter(profile.provider).text(encoded)<(min(profile.verified_window_tokens or profile.target,
                profile.target)-profile.max_output)*3//4)
    if not fits(end):
        lo,hi=start,end
        while lo<hi:
            mid=(lo+hi+1)//2
            if fits(mid):
                lo=mid
            else:
                hi=mid-1
        end=lo
        require(end>start,"memory_too_large")
    return result(end)


def read(c,kind,value,profile=None):
    if kind=="memory_read":
        result=memory(c.identity/"memories",value,profile)
    else:
        one(kind,("world_query",))
        with session(c) as r:
            r.drain()
            result=belief.query(r.db,dict(entity=value))
    answer=public_data(canonical(result))
    require(len(answer.encode())<=(meter.FIELD if profile and profile.target else 24576),"read_too_large")
    return Result(0,stdout=answer).raw()


async def execute(launch,unit,item):
    b=launch.host.broker
    kind=one(item["name"],TOOLS)
    value=item["value"]
    code=value if kind=="sandbox_job" else canonical(dict(query=kind,argument=value))
    ident=await b.propose(unit["request"],launch.run,code,call_id=item["id"])
    launch.jobs.append(ident)
    if kind=="desktop_io":
        from .desktop_bridge import execute as execute_desktop
        receipt=await execute_desktop(launch,unit,item,ident)
    elif kind=="sandbox_job":
        with tempfile.TemporaryDirectory(dir=b.n.home/"tmp",prefix="shellm-run.") as directory:
            script=tool_script(code)
            receipt=await b.execute(ident,launch.run,code,directory,script)
    else:
        try:
            b.check(unit)
            await b.record(ident,"running",capability=kind,attempts=1,started=b.j.clock())
            if kind=="memory_read" and getattr(launch.host,"parked_read_enabled",False):
                # Event set/cleared in the physical reader thread, not on the
                # delayed journal terminal. No lease survives read completion.
                from threading import Event
                from .parked_read import Park
                row=b.j.get("action",ident,required=True)
                park=Park(launch,ident,row.ref,unit,Event())
                loop=asyncio.get_running_loop()
                launch.host.read_parks[ident]=park
                def physical_read():
                    park.physical.set()
                    loop.call_soon_threadsafe(launch.host.wake.set)
                    try:
                        return read(b.c,kind,value,launch.g.grant.backends[unit["provider"]])
                    finally:
                        park.physical.clear()
                        loop.call_soon_threadsafe(launch.host.wake.set)
                try:
                    receipt=await asyncio.to_thread(physical_read)
                finally:
                    launch.host.read_parks.pop(ident,None)
            else:
                receipt=await asyncio.to_thread(read,b.c,kind,value,launch.g.grant.backends[unit["provider"]])
            b.check(unit)
        except Rejected as exc:
            reason="action_stale" if str(exc)=="action_stale" else "read_denied"
            await b.record(ident,"cancelled",reason=reason,ended=b.j.clock())
            raise
        await b.record(ident,"finished",rc=0,result=hashed(receipt),ended=b.j.clock())
    return ident,receipt


def stale_action(launch,unit,item):
    """A cancelled proposal is not a tool reply, even if the broker returned exit 125."""
    ident=key("proposal",unit["request"],item["id"])
    row=launch.j.get("action",ident,required=True)
    a=row.data
    require(a["call"]==item["id"] and a["role"]==unit["role"]=="monolith"
            and a["run"]==launch.run and a["id"]==ident
            and a["request"]==unit["request"] and a["grant"]==unit["grant"]
            and a["epoch"]==unit["epoch"] and a["thread"]==unit["thread"],"tool_binding")
    if (a["state"],a.get("reason")) not in (("cancelled","action_stale"),
                                             ("rejected","stale_at_proposal")):
        return False
    require(not a.get("effects") and not a.get("pending") and not a.get("partial")
            and not a.get("refusals"),"unverified_tool")
    if ident not in launch.jobs:
        launch.jobs.append(ident)
    return True


async def native_tools(launch, outcome, invocation):
    """Return each verified group to the original shellm run, even at a budget boundary."""
    g,j=launch.g,launch.j
    segment=invocation.segment
    while outcome.receipt.tools or correctable(outcome.receipt.wire()):
        unit=j.get("unit",outcome.id,required=True).data
        require(not unit["manifest"].get("side_draft"),"side_draft_no_tools")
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
                from .native import terminal_limit, terminal_refusal
                if terminal_limit(latest):
                    return launch.truncate(latest)
                if terminal_refusal(latest):
                    return launch.yield_proposal(latest)
                launch.finish="stale" if outcome.state=="completed" or latest.get("accounting")=="withdrawn" else outcome.state
                raise Rejected("correction_withheld")
            continue
        provider=g.providers["deepseek"]
        proofs=[]
        refs=[]
        batch=outcome.receipt.tools
        final=None
        stale=False
        for item in batch:
            launch.check("monolith")
            if not g.valid(unit):
                stale=True
                break
            try:
                ident,receipt=await execute(launch,unit,item)
            except Rejected as exc:
                if (str(exc) not in ("stale_at_proposal","action_stale") or
                        not stale_action(launch,unit,item)):
                    raise
                stale=True
                break
            if stale_action(launch,unit,item):
                stale=True
                break
            proofs.append((ident,receipt))
            recorded=j.get("action",ident,required=True)
            refs.append(recorded.ref)
            if (recorded.data["state"] not in ("finished","failed") and
                    not verified_denial(recorded.data,receipt)):
                # Never execute a possibly dependent suffix before the model
                # has seen the error. A worker's own exit 124 is not proof.
                require(verified_timeout(recorded.data,receipt),"unverified_tool")
                break
            if receipt["rc"]==0 and receipt.get("final") is not None:
                require(item["name"]=="sandbox_job","tool_terminal_source")
                final=receipt["final"]
                break
        skipped=tuple(item["id"] for item in batch[len(proofs):])
        if stale:
            # Keep the verified prefix in the native log, never invent tool rows for
            # the cancelled operation or its suffix. Pending protocol frames cannot
            # be reused. DeepSeek rolls them over on the next independent request.
            from .providers.deepseek import verified_results
            launch.check("monolith")
            verified_results(g,unit,g.grant.backends["deepseek"],unit["manifest"]["domains"],proofs)
            await asyncio.to_thread(g.sessions.sync,j.get("unit",outcome.id),None)
        else:
            provider.feedback(g,outcome.id,proofs,skipped=skipped)
            await asyncio.to_thread(g.sessions.sync,j.get("unit",outcome.id),
                                    provider.checkpoint(unit["session"]))
        # The same, networkless result verifier authorizes the provider feedback
        # and the native record. No free-form assistant or reasoning fields enter it.
        from .parts import link
        outputs=[]
        commands=[]
        for item,(ident,raw),ref in zip(batch[:len(proofs)],proofs,refs,strict=True):
            action=j.get("action",ident,required=True)
            require(action.ref==ref and action.data["call"]==item["id"],"tool_origin")
            # Like a text block in shellm, record only the submitted Bash
            # command as the native assistant step. This is never populated
            # from provider reasoning, an unexecuted suffix or tool stdout.
            if (item["name"]=="sandbox_job" and action.data["state"] in ("finished","failed")
                    and action.data.get("result")==hashed(raw) and not action.data.get("refusals")):
                code=public_data(item["value"])
                require(stamp(code.encode())==action.data["code"],"command_binding")
                step=await asyncio.to_thread(launch.host.n.append,"reasoning",run_id=launch.run,
                    cmd=code,action_ref=ref,request_ref=outcome.id)
                commands.append(step)
                launch.verified_rows[step]=link("assistant",item["id"],raw,code)
            record={"run_id":launch.run,"tool":item["name"],"action_ref":ref,
                    "operation":operation(item),
                    "request_ref":outcome.id,"result_ref":hashed(raw),
                    "stdout":raw["stdout"],"stderr":raw["stderr"],"exit":raw["rc"]}
            sid=await asyncio.to_thread(launch.host.n.append,"shell-output",**record)
            outputs.append(sid)
            launch.verified_rows[sid]=link("user",item["id"],raw,None,record)
        if stale:
            launch.finish="stale"
            return dict(request=outcome.id,boundary="proposal_rejected",role="monolith",
                        effective=outcome.receipt.effort,elapsed_ms=unit["elapsed_ms"],
                        usage=outcome.receipt.usage)
        if final is not None:
            # Only the settled receipt can close this run. Nothing in stdout,
            # private protocol fields or a failed worker can do so.
            launch.check("monolith")
            await asyncio.to_thread(launch.host.n.append,"final",run_id=launch.run,
                content=final.rstrip("\n"),action_ref=refs[-1],request_ref=outcome.id,
                output_ref=outputs[-1],unexecuted=len(skipped))
            return dict(request=outcome.id,boundary="tool_final",role="monolith",
                        effective=outcome.receipt.effort,elapsed_ms=unit["elapsed_ms"],
                        usage=outcome.receipt.usage)
        launch.tool_refs=tuple(refs+commands+outputs)
        return dict(request=outcome.id,boundary="tool_observed",outputs=outputs,role="monolith",
                    effective=outcome.receipt.effort,elapsed_ms=unit["elapsed_ms"],usage=outcome.receipt.usage)
    return dict(request=outcome.id,response=outcome.receipt.response,role="monolith",
                effective=outcome.receipt.effort,elapsed_ms=latest["elapsed_ms"],usage=outcome.receipt.usage)
