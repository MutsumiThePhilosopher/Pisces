"""Private, bounded v2 control channel from the sealed controller to the slot owner.

The gateway inside the existing sealed namespace verifies the native origin,
compiles input and handles effects. Only the parent can reserve the outer
budget or start a provider. Fixed socketpair, never an address or a service.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import asdict
import socket
import struct

from pisces_h01.codec import (Rejected, canonical, fields, hashed, millis, name, one, parse,
                              require, uid)
from pisces_h01.continuity.context import Packet, native_request
from pisces_h01.continuity.journal import digest, integer
from pisces_h01.continuity.ledger import Receipt,bound_receipt,generation_drain_witness,generation_release,metered_refusal
from pisces_h01.continuity.policy import Controls,MIXED
from pisces_h01.continuity.providers.deep_wire import correctable,metered_limit

from pisces_h01.meter import OUTER_FRAME as MAX_FRAME


def _withdrawal(packet):
    return bound_receipt(packet,"rejected",reason="changed_before_send",
                         activity=None,usage=None,calls=0)


class Port:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer

    @classmethod
    async def connect(cls, sock):
        require(sock.family==socket.AF_UNIX and sock.type==socket.SOCK_STREAM, "control_descriptor")
        sock.set_inheritable(False)
        return cls(*(await asyncio.open_connection(sock=sock,limit=MAX_FRAME)))

    async def read(self):
        count,=struct.unpack("!I",await self.reader.readexactly(4))
        require(0<count<=MAX_FRAME, "control_length")
        row=parse(await self.reader.readexactly(count),MAX_FRAME)
        require(type(row) is dict and name(row.get("op")), "control_header")
        return row

    def write(self, op, **data):
        raw=canonical(dict(op=op,**data)).encode()
        require(0<len(raw)<=MAX_FRAME and not self.writer.is_closing()
                and self.writer.transport.get_write_buffer_size()<=MAX_FRAME,"control_length")
        self.writer.write(struct.pack("!I",len(raw))+raw)

    async def send(self, op, **data):
        self.write(op,**data)
        await self.writer.drain()

    async def close(self):
        self.writer.close()
        await self.writer.wait_closed()


class Remote:
    """Inside the networkless controller. No CLI, network address, approval or secret."""
    version="stdio.v2-0.179.0"
    external=False

    def __init__(self, port, profile):
        self.io, self.profile=port,profile
        self.wait=asyncio.Queue(maxsize=8)
        self.active=self.listener=self.gate=self.mail=None
        self.closed=False

    async def listen(self):
        try:
            while not self.closed:
                frame=await self.io.read()
                op=frame["op"]
                if op=="control":
                    reason=one(frame["reason"],("force","drain","stop","pause","expired"))
                    if reason=="drain":
                        await self.gate.drain()
                    else:
                        await self.gate.control(reason)
                elif op in ("mail.input","mail.result"):
                    require(self.mail is not None,"mail_unavailable")
                    self.mail.receive(frame)
                elif op=="progress":
                    a=self.active
                    if a and not a.terminal:
                        a.progress(frame["request"],frame["kind"],frame["offset"])
                else:
                    self.wait.put_nowait(frame)
        except Exception:
            self.closed=True
            self.gate.controls.stop("ownership_loss")
            if self.mail:
                self.mail.lost()
            if self.active:
                self.active.signal.set()
            if not self.wait.full():
                self.wait.put_nowait(dict(op="lost"))

    async def receive(self, request, *allowed):
        row=await asyncio.wait_for(self.wait.get(),max(.001,self.gate.controls.left()/1000))
        require(row["op"] in allowed and row["request"]==request and
                row["grant"]==self.gate.j.grant and row["epoch"]==self.gate.j.epoch, "control_binding")
        return row

    async def reserve(self, packet):
        native=packet.validate(self.gate.grant.backends[packet.envelope["provider"]])
        require(not self.active and not self.closed,"transport_busy")
        await self.io.send("reserve",envelope=packet.envelope,manifest=packet.manifest,native=native)
        row=await self.receive(packet.envelope["request"],"reserved")
        require(row["hash"]==packet.envelope["payload_hash"],"mirror_hash")
        return dict(ordinal=integer(row["ordinal"],1,self.gate.grant.calls),request=row["request"])

    async def withdraw(self,packet):
        """The outer process positively witnesses that submit has never been received."""
        e=packet.envelope
        require(not self.active and not self.closed,"transport_busy")
        await self.io.send("withdraw",request=e["request"],grant=e["grant"],epoch=e["epoch"])
        ack=await self.receive(e["request"],"withdrawn")
        rec=_withdrawal(packet)
        require(ack["proof"]==hashed(rec.wire()),"withdrawal_mismatch")
        return rec

    async def run(self, packet, activity):
        try:
            activity.sending()
            # Socket submission is not actual generation release. The outer
            # adapter independently checks its actual writer boundary.
            generation_release(activity)
        except Rejected:
            return await self.withdraw(packet)
        request=packet.envelope["request"]
        self.active=activity
        try:
            timing = (dict(idle_since=int(activity.start*1000))
                      if packet.envelope["mode"]=="codex_ephemeral" else {})
            await self.io.send("submit",request=request,**timing)
            while True:
                row=await self.receive(request,"present","terminal","sources.check")
                if row["op"]=="sources.check":
                    from . import period_sources
                    await period_sources.respond(self,packet,activity,row)
                    continue
                if row["op"]=="present":
                    await activity.present(digest(row["digest"]))
                    continue
                raw=row["receipt"]
                e=packet.envelope
                require(raw["request"]==request and raw["provider"]==e["provider"] and
                        type(raw["tools"]) is list and (not raw["tools"] or
                        self.gate.grant.policy_version==MIXED and e["provider"]=="deepseek" and
                        e["mode"]=="tools" and e["role"]=="monolith" and not raw["response"]
                        and raw["state"]=="completed"),"unexpected_result")
                result=Receipt(**dict(raw,tools=tuple(raw["tools"])))
                require(row["proof"]==hashed(result.wire()),"terminal_mismatch")
                return result
        finally:
            self.active=None

    async def interrupt(self, request):
        if not self.active or self.closed:
            return "unknown"
        await self.io.send("interrupt",request=uid(request),
                           idle=self.active.interruption=="inactivity")
        # No synchronizing the reader with itself. Only a terminal settles a unit.
        return "unknown"

    async def close(self):
        self.closed=True
        if self.mail:
            self.mail.lost()
        self.listener.cancel()
        await asyncio.gather(self.listener,return_exceptions=True)


class Outgoing:
    """Adapter notifications scoped to one packet. Suppress repeated progress values."""
    def __init__(self, owner, packet):
        self.gate,self.packet=owner,packet
        self.e=packet.envelope
        self.provider=owner.providers[self.e["provider"]]
        self.start=owner.controls.monotonic()
        self.seen={}
        self.last=0
        self.presented=self.stopped=False
        self.source_query=self.source_segment=None
        self.source_withdrawal=self.flash_bound=False
        self.public_guide_wire=None
        self.binding=dict(request=self.e["request"],grant=self.e["grant"],epoch=self.e["epoch"])

    async def check_sources(self,segment):
        from . import period_sources
        self.source_segment=segment
        return await period_sources.query(self,segment)

    async def refresh_sources(self):
        if self.gate.grant.managed_image:
            segment=self.source_segment
            witness=await self.check_sources(segment)
            if segment is not None and not witness.matches(segment):
                self.invalidate_sources()

    def expire_input(self,segment):
        # Exact source instance, before handoff to the HTTP writer. A
        # provider error string or a late timeout cannot release a hold.
        require(self.gate.grant.managed_image and self.source_segment is segment
                and self.gate.active is self and not self.presented
                and time.monotonic()>=segment.expiry,"image_request")
        self.source_withdrawal=True
        raise Rejected("source_changed")

    def invalidate_sources(self):
        # Only a verified negative challenge at a pre-dispatch fence calls this.
        # A worker terminal carrying the same text cannot release any funds.
        require(not self.presented and self.gate.active is self,"image_request")
        self.source_withdrawal=True
        raise Rejected("source_changed")

    def sending(self):
        require(not self.stopped and self.gate.active is self,"stale_outgoing")
        self.gate.controls.check(self.e["role"],self.e["fence"])
        return self.packet.validate(self.provider.profile)

    async def present(self, wire_hash):
        require(not self.presented,"double_submit")
        self.presented=True
        self.last=millis()
        if self.public_guide_wire and self.public_guide_wire==wire_hash and self.gate.web:
            self.gate.web.guides+=1
        if self.gate.mail:
            posts=self.gate.mail.confirm_input(self.packet,wire_hash)
            if posts:
                await asyncio.to_thread(self.gate.p.record,f"paired-view-{self.gate.p.used:03}",
                         dict(**self.binding,posts=posts,at=self.last,wire=digest(wire_hash)))
        await self.gate.port.send("present",**self.binding,digest=digest(wire_hash))

    def progress(self, request, kind, position):
        if (self.stopped or request!=self.e["request"] or not self.presented or
                integer(position)<=self.seen.get(kind,0)):
            return False
        self.seen[kind]=position
        self.last=millis()
        self.gate.port.write("progress",**self.binding,kind=kind,offset=position)
        return True


class Authority:
    """Constructed by Connected for exactly one authenticated operator grant."""
    def __init__(self, owner, port, grant, provider, admission, *, store=None):
        self.p,self.port,self.grant,self.provider=owner,port,grant,provider
        self.controls=Controls(grant,guard=self.permitted)
        self.admission=admission
        self.active=self.operation=None
        self.seen=set()
        self.draining=False
        self.totals=[]
        self.ordinals={}
        from .period_status import Pulse
        self.pulse=Pulse(self)
        self.phase=None
        self.mail=self.web=None
        require(grant.paired_dm==(store is not None),"mail_scope")
        if store is not None:
            from .period_mail import Mailbox
            self.mail=Mailbox(self,store)
        self.providers={grant.primary:provider}
        self.counts={k:0 for k in grant.backends}
        carry=getattr(owner,"carry",{})
        self.hold=integer(carry.get("prior_hold",0))
        self.tokens=grant.terra_spent
        if self.tokens is not None:
            require(carry.get("terra_spent")==self.tokens and carry.get("span"),"token_binding")
        self.flash_withdrawn=0
        from .period_observer import Projection
        self.observer=Projection(self)
        if owner.real:
            from .period_epoch import check_agency
            span=getattr(getattr(owner,"continuity",None),"span",None)
            check_agency(span.obj if span else {},carry,grant)
        if grant.scheduling.image_cognition:
            from pisces_h01.continuity.policy import OWL
            require(grant.managed_image and (not owner.real or
                    carry.get("owl")==OWL and admission.get("pair_digest")
                    and owner.continuity.span and owner.continuity.span.obj.get("owl")==OWL
                    and owner.continuity.span.obj["pair"]==admission["pair_digest"]
                    and owner.continuity.span.stamp==carry.get("authority")
                    ==hashed(owner.continuity.span.obj)),"image_cognition_authority")
            if owner.real:
                from . import period_cadence
                period_cadence.match(owner.continuity.span.obj, grant)
        if grant.flash_paid_micro is not None:
            require(grant.purpose=="synthetic" or (carry.get("monetary") is True and
                    carry.get("prior_peak")==grant.flash_paid_micro),"carry_meter")
            self.hold=grant.flash_paid_micro
        if grant.policy_version==MIXED:
            from .period_flash import attach
            self.providers["deepseek"]=attach(self)
        require(set(self.providers)==set(grant.backends),"provider_scope")

    def attach_web(self,worker):
        from .web_gate import Reads, PairedReads
        from pisces_h01.continuity.policy import PublicGrant
        if type(self.grant) is PublicGrant:
            require(type(worker) is PairedReads and worker.authority is self,"public_handoff")
        else:
            require(type(worker) is Reads and worker.limit>0 and self.grant.policy_version!=MIXED,
                    "web_scope")
        require(self.p.real and self.grant.purpose=="private" and self.mail and not self.web
                and not worker.trial and worker.base==self.p.base and worker.info==self.p.info
                and (worker.bound() if type(worker) is PairedReads else worker.available())
                and worker.limit==self.grant.web_reads, "web_scope")
        self.web=worker

    def permitted(self):
        return (self.p.active and not (self.p.path/"halt").exists() and self.p.cause() in ("","requests") and self.p.left()>0 and
                self.p.used<=self.grant.calls and self.p.used<=self.p.requests)

    async def reserve(self,row):
        fields(row,("op","envelope","manifest","native"))
        require(not self.draining and not self.active and not self.p.cause() and
                self.p.used<self.grant.calls and self.p.used==len(self.totals)==len(self.seen)
                and self.p.active,"outer_budget")
        e=row["envelope"]
        p=Packet(e,canonical(row["native"]).encode(),row["manifest"])
        from pisces_h01.continuity.common_workspace import policy_bound
        policy_bound(self.grant,p.manifest)
        b=self.providers[one(e["provider"],self.providers)].profile
        block=p.validate(b)
        native_request(block,extended=self.grant.native_history)
        request=e["request"]
        require(e["grant"]==self.grant.id and e["policy"]==self.grant.fingerprint and
                e["epoch"]==self.admission["epoch"]+1 and e["identity"]==self.admission["root"]
                and e["instance"]==self.p.info["instance"] and e["provider"]==b.provider
                and b==self.grant.backends[e["provider"]] and request not in self.seen
                and e["retry_of"] is None and e["role"] in b.roles and
                self.counts[b.provider]<b.limit and not p.manifest.get("read_test"), "outer_binding")
        require(not self.grant.scheduling.unified_agency or e["role"]!="responder","unified_author")
        require(not self.grant.event_dm or e["role"] not in ("responder","notes"),"event_dm_scope")
        expected=self.grant.choices(e["provider"],e["role"])
        require(all(e[k]==v for k,v in expected.items() if k!="receive") and
                e["receive"]<=expected["receive"],"outer_limits")
        expected["receive"]=e["receive"]
        if self.grant.managed_image and e["role"]=="monolith":
            expected["owl_workspace"]=any(x["kind"]=="image_workspace"
                                          for x in p.manifest["included"])
        self.controls.check(e["role"],e["fence"])
        item=self.active=Outgoing(self,p)
        held=b.price(b.max_input,e["receive"])
        if b.provider=="deepseek":
            require(self.grant.policy_version==MIXED and held and self.hold+held<=b.cost_cap,
                    "flash_cap")
            self.hold+=held
        if self.tokens is not None:
            from pisces_h01.continuity.policy import TERRA_HOLD,TERRA_TOTAL
            require(self.tokens+TERRA_HOLD<=TERRA_TOTAL,"token_cap")
            if b.provider=="codex":
                self.tokens+=TERRA_HOLD
        self.counts[b.provider]+=1
        self.seen.add(request)
        self.p.used+=1
        self.ordinals[request]=self.p.used
        receipt=dict(**item.binding,ordinal=self.p.used,hash=e["payload_hash"])
        await asyncio.to_thread(self.p.record,f"reservation-{self.p.used:03}",
              dict(receipt,policy=self.grant.fingerprint,bytes=len(p.raw),role=e["role"],
                   segment=uid(e["segment"]),at=millis(),provider=b.provider,model=b.model,held=held,**expected))
        item.sending()
        await self.port.send("reserved",**receipt)

    def settle_flash(self,item,proof):
        """Release only the unused portion of a durably recorded, bound reservation."""
        if item.e["provider"]!="deepseek":
            return
        withdrawn=proof.get("reason")=="changed_before_send" and proof.get("calls")==0
        if withdrawn:
            require(not item.presented and not proof["usage"] and proof["state"]=="rejected"
                    and not proof.get("activity_hash") and proof["remote_end"] and proof["harness_end"],
                    "withdrawal_denied")
            if not item.flash_bound:
                self.flash_withdrawn+=1
        if self.grant.flash_paid_micro is None:
            return
        b=self.grant.backends["deepseek"]
        held=b.price(b.max_input,item.e["receive"])
        use=proof["usage"] or {}
        if withdrawn:
            actual=0
        elif metered_limit(proof,item.e["receive"]) and use["in_tok"]<=b.max_input:
            # A billed provider overrun is still a rejected response. Charge
            # the reported amount including the excess. Never exceed a hold.
            actual=b.price(use["in_tok"],use["out_tok"],use["cached"])
            if actual>held:
                self.draining=True
                return
        elif ((proof["state"]=="completed" or correctable(proof)
               or metered_refusal(proof,item.e["receive"]))
                and proof["remote_end"] and proof["harness_end"]
                and proof["calls"]==1 and proof["retries"] in (None,0)
                and 0<use.get("in_tok",0)<=b.max_input and 0<use.get("out_tok",0)<=item.e["receive"]
                and "cached" in use and use["cached"]+use.get("uncached",-1)==use["in_tok"]):
            actual=b.price(use["in_tok"],use["out_tok"],use["cached"])
        else:
            # Missing or inconsistent metering holds the full reservation. Never buy a retry.
            self.draining=True
            return
        require(0<=actual<=held and self.grant.flash_paid_micro+held<=self.hold<=b.cost_cap,
                "flash_meter")
        self.hold+=actual-held

    async def run_one(self,item):
        rec=await item.provider.run(item.packet,item)
        require(type(rec) is Receipt and all(getattr(rec,k)==v for k,v in item.binding.items())
                and rec.provider==item.e["provider"] and rec.model==item.e["model"]
                and (not rec.tools or rec.provider=="deepseek" and rec.state=="completed"
                     and item.e["mode"]=="tools" and not rec.response),"outer_terminal")
        from pisces_h01.continuity.gateway import check_native
        if item.source_withdrawal:
            require(self.grant.managed_image and not item.presented and rec.state=="rejected"
                    and rec.reason=="source_changed" and not rec.usage and not rec.calls
                    and not rec.activity and rec.remote_end and rec.harness_end,"withdrawal_denied")
            rec=_withdrawal(item.packet)
        withdrawn=rec.reason=="changed_before_send" and rec.calls==0
        if withdrawn:
            # An already-submitted outer item needs this exact owner's
            # trusted pre-writer witness (or the existing source witness).
            # Never release a hold based only on matching receipt text.
            witnessed=item.source_withdrawal or generation_drain_witness(item)
            require(witnessed and not item.presented
                    and canonical(asdict(rec))==canonical(asdict(_withdrawal(item.packet))),
                    "withdrawal_denied")
        rec=check_native(rec,item.e)
        proof=rec.wire()
        await asyncio.to_thread(self.p.record,f"receipt-{self.p.used:03}",proof)
        self.settle_flash(item,proof)
        if self.tokens is not None and item.e["provider"]=="codex":
            from pisces_h01.continuity.policy import TERRA_HOLD,TERRA_TOTAL
            use=proof.get("usage") or {}
            if withdrawn:
                self.tokens-=TERRA_HOLD
            elif (proof["remote_end"] and proof["harness_end"] and proof["state"]!="unknown"
                    and proof["retries"]==0 and {"in_tok","out_tok"}<=use.keys()):
                self.tokens+=use["in_tok"]+use["out_tok"]-TERRA_HOLD
                if self.tokens>TERRA_TOTAL:
                    self.draining=True
            else:
                self.draining=True
        if self.observer.enabled:
            await asyncio.to_thread(self.observer.finish,item,proof)
        if rec.state=="unknown" or not rec.remote_end or not rec.harness_end or (
                not rec.usage and not withdrawn):
            self.draining=True
        if self.mail and item.presented and not self.draining and not item.stopped and not item.source_withdrawal:
            self.mail.authorize(item.packet,rec)
        self.totals.append(hashed(proof))
        self.active=None
        await self.port.send("terminal",**item.binding,receipt=asdict(rec),proof=self.totals[-1])

    async def withdraw(self,row):
        fields(row,("op","request","grant","epoch"))
        item=self.active
        require(item and not self.operation and not item.presented and not item.stopped
                and all(row[k]==v for k,v in item.binding.items())
                and self.p.used==len(self.totals)+1,"withdrawal_denied")
        proof=_withdrawal(item.packet).wire()
        await asyncio.to_thread(self.p.record,f"receipt-{self.p.used:03}",proof)
        self.settle_flash(item,proof)
        if self.tokens is not None and item.e["provider"]=="codex":
            from pisces_h01.continuity.policy import TERRA_HOLD
            self.tokens-=TERRA_HOLD
        self.totals.append(hashed(proof))
        self.active=None
        await self.port.send("withdrawn",**item.binding,proof=self.totals[-1])

    async def control(self):
        cause="operator_stop" if (self.p.path/"halt").exists() else self.p.cause()
        if not self.controls.reason:
            if cause not in ("requests","") or not self.controls.left():
                reason="pause" if cause=="operator_pause" else (
                    "stop" if cause=="operator_stop" else "expired")
                self.controls.stop(reason)
                await self.port.send("control",reason=reason)
            elif not self.draining and ((self.p.control/"drain").exists() or (self.p.path/"drain").exists()
                    or getattr(self.p,"span_control",None) and (self.p.span_control/"drain").exists()):
                self.draining=True
                await self.port.send("control",reason="drain")

    async def serve(self):
        reading=None
        try:
            while True:
                await self.control()
                await self.pulse.write()
                if self.mail:
                    self.mail.clean()
                reading=reading or asyncio.create_task(self.port.read())
                waits=[reading]+([self.operation] if self.operation else [])
                await asyncio.wait(waits,timeout=.08,return_when=asyncio.FIRST_COMPLETED)
                if self.operation and self.operation.done():
                    self.operation.result()
                    self.operation=None
                if not reading.done():
                    continue
                row=reading.result()
                reading=None
                op=row["op"]
                if op=="status":
                    require(row["grant"]==self.grant.id and row["epoch"]==self.admission["epoch"]+1,
                            "report_binding")
                    self.phase=name(row["phase"])
                    self.pulse.update(row)
                elif op=="display":
                    require(row["grant"]==self.grant.id and row["epoch"]==self.admission["epoch"]+1,
                            "report_binding")
                    await self.pulse.display(row)
                elif op in ("mail","mail.ack"):
                    require(self.mail is not None,"unpaired")
                    self.mail.receive(row)
                elif op=="sources.checked":
                    from . import period_sources
                    period_sources.receive(self.active,row)
                elif op=="flash.results":
                    from .period_flash import feedback
                    feedback(self,row)
                elif op=="reserve":
                    await self.reserve(row)
                elif op=="withdraw":
                    await self.withdraw(row)
                elif op in ("submit","interrupt"):
                    # A final receipt can cross cancellation on the duplex channel.
                    # There is nothing to stop only for this exact settled request.
                    if (op=="interrupt" and self.active is None and self.p.used
                            and self.ordinals.get(row["request"])==self.p.used==len(self.totals)):
                        continue
                    require(self.active and row["request"]==self.active.e["request"],"not_reserved")
                    if op=="submit":
                        require(not self.operation,"single_operation")
                        if self.active.e["mode"]=="codex_ephemeral":
                            self.active.idle_since=min(integer(row["idle_since"],1),
                                                       int(self.active.start*1000))
                        self.operation=asyncio.create_task(self.run_one(self.active))
                    else:
                        self.active.stopped=True
                        if row.get("idle") is True:
                            self.active.interruption="inactivity"
                        await self.active.provider.interrupt(row["request"])
                else:
                    require(op=="closed" and not self.operation and not self.active and
                            row["grant"]==self.grant.id and row["proof"]==self.totals and
                            len(self.totals)==self.p.used,"outer_reconcile")
                    if self.mail:
                        row["mail"]=self.mail.audit()
                    await self.pulse.write(final=True)
                    return row
        finally:
            if self.mail:
                await self.mail.close()
            jobs=[q for q in (self.operation,reading) if q]
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs,return_exceptions=True)
            await asyncio.gather(*(b.close() for b in self.providers.values()))
