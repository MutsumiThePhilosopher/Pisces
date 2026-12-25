"""Flash on the existing single permit. Only the parent starts a fixed credential worker.

The controller receives completed text or a closed proposal, never the native
protocol transcript. A successful tool result must make the reverse trip via
the trusted broker and match the outstanding call order. The simulation
branch has neither a service process nor an external credential.
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
import os
import runpy
import time

from pisces_h01 import meter
from pisces_h01.codec import fields,parse,require,uid
from pisces_h01.continuity.policy import MIXED
from pisces_h01.continuity.providers import secure_http as wire
from pisces_h01.continuity.providers.deep_history import inspect
from pisces_h01.continuity.providers.deepseek import (DeepSeek,HTTPResult,SKIPPED,SKIPPED_TIMEOUT,
                                                      verified_results)
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.threads import feedback_note_actions
from .native import BASE


class Link:
    """Second handle to the same channel and reader. Never creates a second slot."""
    external=False
    version=DeepSeek.version

    def __init__(self,remote,profile):
        self.remote,self.profile=remote,profile
        self.meta={}

    async def run(self,packet,activity):
        result=await self.remote.run(packet,activity)
        if result.state=="completed":
            sid=packet.envelope["session"]
            self.meta[sid]=dict(schema="deepseek.volatile/1",sequence=result.protocol["segment"],
                through=packet.envelope["seq"],waiting=len(result.tools),
                expires=time.monotonic()+self.profile.buffer_seconds,
                manifest=result.protocol["manifest"]["hash"])
        return result

    def checkpoint(self,sid):
        value=self.meta.get(sid)
        # No durable session-restoration promise. A stop or a volatile miss is a cold start.
        if value and time.monotonic()<value["expires"]:
            return {k:v for k,v in value.items() if k!="expires"}
        return None

    def feedback(self,gate,request,proofs,*,skipped=()):
        e=gate.j.get("unit",request,required=True).data
        sid=e["session"]
        require(gate is self.remote.gate and gate.grant.policy_version==MIXED
                and sid in self.meta and self.meta[sid]["sequence"]==e["receipt"]["protocol"]["segment"]
                and self.meta[sid]["through"]==e["seq"]
                and self.meta[sid]["waiting"]==len(proofs)+len(skipped) and proofs,
                "feedback_scope")
        rows=verified_results(gate,e,self.profile,e["manifest"]["domains"],proofs,skipped=skipped)
        # Only the networkless broker can attest to a refusal. A command
        # returning 125 on its own must never be attributed to file policy.
        refusals=[]
        with suppress(Exception):
            from pisces_h01.continuity.actions import verified_denial
            for i,(ident,raw) in enumerate(proofs):
                record=gate.j.get("action",ident,required=True).data
                if verified_denial(record,raw):
                    refusals.append([i,record["reason"]])
        notes=feedback_note_actions(gate.j,proofs)
        self.remote.io.write("flash.results",request=uid(request),grant=e["grant"],
                             epoch=e["epoch"],session=sid,rows=rows,refusals=refusals,
                             **({"note_actions":notes} if notes else {}))
        self.meta[sid]["waiting"]=0
        if rows[-1]["content"]==SKIPPED or not self.checkpoint(sid):
            del self.meta[sid]

    async def withdraw(self,packet):
        return await self.remote.withdraw(packet)

    async def interrupt(self,request):
        return await self.remote.interrupt(request)

    async def close(self):
        self.meta.clear()


def feedback(authority,row):
    fields(row,("op","request","grant","epoch","session","rows"),("refusals","note_actions"))
    require(authority.grant.policy_version==MIXED and row["grant"]==authority.grant.id
            and row["epoch"]==authority.admission["epoch"]+1 and
            type(row["rows"]) is list and row["rows"],"feedback_authority")
    authority.controls.check("monolith")
    flash=authority.providers["deepseek"]
    sid=uid(row["session"])
    limit=meter.INPUT_FRAME if authority.grant.native_history else 16384
    for msg in row["rows"]:
        fields(msg,("role","tool_call_id","content"))
        require(msg["role"]=="tool" and type(msg["content"]) is str and len(msg["content"].encode())<=limit,"feedback_content")
    names=flash.accept_feedback(sid,uid(row["request"]),row["rows"],note_actions=row.get("note_actions", ()))
    # Publish only the capability and exit status of matched, executed tools.
    # A missing projection never changes control flow or a provider receipt.
    with suppress(Exception):
        from pisces_h01.codec import hashed
        request=row["request"]
        n=authority.ordinals[request]
        actions=[]
        for name,msg in zip(names,row["rows"],strict=True):
            if msg["content"] in (SKIPPED,SKIPPED_TIMEOUT):
                continue
            data=parse(msg["content"],limit)
            rc=data.get("rc")
            actions.append([name,rc if type(rc) is int and 0<=rc<=255 else None])
        item=dict(grant=authority.grant.id,request=request,receipt=authority.totals[n-1],
                  actions=actions,proof=hashed(actions))
        if row.get("refusals"):
            with suppress(Exception):
                from pisces_h01.continuity.actions import stage_denial
                notes=row["refusals"]
                require(0<len(notes)<=len(actions) and len({i for i,_ in notes})==len(notes),
                        "refusal_count")
                for i,reason in notes:
                    require(type(i) is int and 0<=i<len(actions) and actions[i]==["sandbox_job",125]
                            and parse(row["rows"][i]["content"],16384)==stage_denial(reason),
                            "refusal_binding")
                item.update(refusals=notes,refusal_proof=hashed([item,notes]))
        authority.p.record(f"actions-{n:03}",item)


class Service:
    def __init__(self,authority):
        self.a=authority
        g=authority.grant
        self.bound=g.fingerprint
        self.external=authority.p.real
        self.closed=False
        self.wire=None
        self.seen=set()
        self.fixture=None
        self.previewing=None
        require(self.approved(g),"mixed_scope")
        if not self.external:
            # Load only from the immutable test tree for an offline synthetic grant.
            self.fixture=runpy.run_path(str(BASE/"tests/paired-flash"))["Synthetic"]()

    def approved(self,g):
        return (not self.closed and self.a.grant==g and g.fingerprint==self.bound
                and g.policy_version==MIXED and g.mode=="active" and g.paired_dm
                and self.external==(g.purpose=="private") and
                (not self.external or not os.geteuid()) and
                g.backends["deepseek"]==companion(g.backends["deepseek"].limit,g.purpose,
                    live=self.external,money=g.flash_paid_micro is not None,
                    extended=g.terra_spent is not None,output=g.backends["deepseek"].max_output,
                    target=g.backends["deepseek"].target))

    def verified_input(self,request,wire_hash):
        require(self.wire and self.wire[:2]==(request,wire_hash),"wire_mismatch")
        return self.wire[2]

    def bind(self,request,body,profile,opts):
        g=self.a.grant
        item=self.a.active
        require(item and self.approved(g) and item.e["request"]==uid(request) and
                item.e["provider"]=="deepseek" and item.e["mode"]=="tools"
                and item.e["role"]=="monolith" and not self.wire and
                profile==g.backends["deepseek"] and request not in self.seen
                and len(self.seen)<profile.limit and self.a.counts["deepseek"]==len(self.seen)+1+self.a.flash_withdrawn
                and self.a.hold<=profile.cost_cap and
                opts==dict(enabled=True,stream=True,effort=item.e["effort"],max_tokens=item.e["receive"]),
                "flash_authority")
        wide=opts["max_tokens"]>wire.OUTPUT
        require(1<=opts["max_tokens"]<=g.choices("deepseek","monolith")["receive"] and
                (not wide or g.terra_spent is not None and profile.max_output in (wire.FLASH_LONG,wire.PAIRED_OUTPUT)),
                "bounded_flash")
        native=item.sending()
        meta=dict(unit=request,wire=inspect(body,profile,**opts),options=opts,
                  grant=self.bound,profile=wire.PAIRED_LONG if wide else profile.mode)
        if profile.target:
            name=wire.PAIRED_NATIVE if wide else wire.PAIRED_STANDARD
            if profile.max_output==wire.PAIRED_OUTPUT:
                require(opts["max_tokens"]==wire.PAIRED_OUTPUT,"bounded_flash")
                name=wire.PAIRED_50K
            meta.update(profile=name,context_target_tokens=profile.target)
        wire.verify(meta,body,live=self.external)
        data=parse(body,profile.wire_bytes)
        last=parse(data["messages"][-1]["content"],profile.wire_bytes)
        actual=last["input"][-1]
        if profile.target:
            from pisces_h01.continuity.providers.increment import confirmed
            actual=confirmed(data["messages"])
        require(last["segment"]==item.e["segment"] and last["through"]==item.e["seq"]
                and actual==native["messages"][-1],"last_input")
        from pisces_h01.continuity.policy import PublicGrant
        if type(g) is PublicGrant:
            from pisces_h01.public_choices import guided
            item.public_guide_wire=meta["wire"] if guided(actual) else None
        self.seen.add(request)
        item.flash_bound=True
        self.wire=(request,meta["wire"],actual["content"])
        return meta

    def preview(self,request,parts):
        projection=self.a.observer
        if projection.enabled:
            # Borrow the decoder's list until the bound receipt, even if the
            # response has no usable answer and won't enter a model session.
            projection.current=(request,parts)
        if (projection.enabled and time.monotonic()>=projection.next
                and (not self.previewing or self.previewing.done())):
            self.previewing=asyncio.create_task(asyncio.to_thread(projection.write,request,tuple(parts)))

    async def exchange(self,request,body,profile,opts,fence,sent,feed):
        meta=self.bind(request,body,profile,opts)
        worker=None
        try:
            fence()
            if not self.external:
                if self.a.grant.managed_image:
                    await self.a.active.refresh_sources()
                    fence()
                await sent()
                feed(self.fixture.respond(body))
                return HTTPResult(200)
            cap=min(1000,max(1,self.a.controls.left()//1000))
            worker=await asyncio.create_subprocess_exec(*wire.unit_command(cap),
                     stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,
                     stderr=asyncio.subprocess.DEVNULL,env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"})
            await wire.transmit(worker.stdin,b"M",meta)
            await wire.transmit(worker.stdin,b"N" if meta["profile"] in wire.NATIVE else b"B",body)
            unit=request.encode()
            require(await wire.receive(worker.stdout)==(b"R",unit),"no_tls_ready")
            if self.a.grant.managed_image:
                await self.a.active.refresh_sources()
            fence()
            require(self.approved(self.a.grant) and self.wire[:2]==(request,meta["wire"]),"changed")
            # After release a missing response is unknown, never an automatic retry.
            worker.stdin.write(wire.encode(b"S",unit))
            await sent()
            await worker.stdin.drain()
            size=0
            while True:
                tag,chunk=await wire.receive(worker.stdout)
                if tag==b"E":
                    status=fields(parse(chunk),("status","retry_after"))
                    require(await worker.wait()==0,"worker_exit")
                    return HTTPResult(**status)
                size+=len(chunk)
                maximum=wire.LONG_WIRE if meta["profile"] in wire.LONG else wire.WIRE
                require(tag==b"D" and size<=maximum,"service_frame")
                feed(chunk)
        finally:
            self.wire=None
            if self.previewing:
                await asyncio.gather(self.previewing,return_exceptions=True)
                self.previewing=None
            if worker and worker.returncode is None:
                with suppress(ProcessLookupError):
                    worker.terminate()
                with suppress(Exception):
                    await asyncio.wait_for(worker.wait(),3)

    async def close(self):
        self.closed=True
        self.wire=None


def attach(authority):
    g=authority.grant
    require(g.policy_version==MIXED and g.primary=="codex" and authority.mail,"paired_route")
    service=Service(authority)
    return DeepSeek(g.backends["deepseek"],service,stream=True)
