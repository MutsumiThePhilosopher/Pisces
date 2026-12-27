"""One completion per permit, with no automatic retry or transfer of provider protocol material."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time

from ...codec import Fault, Rejected, canonical, flag, hashed, parse, require, unique_ids
from ...codex_rpc import native_reply
from ..journal import integer
from ..policy import MIXED, FLASH_STREAMS, FLASH_OUTPUT, PAIRED_OUTPUT
from ..ledger import GenerationDrain, generation_drain_witness, generation_release, bound_receipt, unknown
from ..capacity import flash_size
from ..context_budget import ContextBudget
from .deep_history import Transcript, inspect, scope, summary, payload, world_bindings, world_live
from .deep_wire import Decoder, MODELS


def retained_sources_live(segment, gate):
    inbox = getattr(gate, "inbox", None)
    return segment.recall_live(getattr(gate, "j", None), pending=inbox.deps.pending if inbox else ())


@dataclass(frozen=True)
class HTTPResult:
    status: int
    retry_after: int|None=None


class DeepSeek:
    version="chat.completions-2026-12-20.protocol3"
    def __init__(self,profile,service,*,stream=True):
        require(profile.provider=="deepseek" and profile.model in MODELS,"deepseek_model")
        self.profile,self.service=profile,service
        self.stream=flag(stream)
        self.external=service.external
        self.active=None
        self.transcripts={}
        # One-shot routing evidence. A tool can finish after the provider
        # history is gone. Never keep its script, arguments or message here.
        self.awaiting={}
        self.retired={}
        self.revoked=False
        self.seen=set()
        self.sequence=0
        self.cooldown=0
        self.cap=dict(stream="documented",tool_calls="documented",reasoning_history="documented",
                      steer="unsupported",remote_cancel="unsupported",interrupt="unsupported",
                      prefix="unsupported",resume="unsupported",effort="documented")
        self.evidence=[]

    def approved(self,g):
        return (not self.revoked and (g.purpose=="synthetic" or g.policy_version==MIXED)
                and g.backends.get("deepseek")==self.profile
                and self.service.approved(g))

    @staticmethod
    def retirement(old,reason):
        # Diagnostics must survive expiry without keeping any protocol fields.
        return dict(reason=reason,sequence=old.sequence,
                    messages=len(old.messages),through=old.watermark,
                    unfinished=len(old.pending),input_tokens=old.last_tokens,
                    cached=old.cached,recoverable="explicit_only")

    def drop(self,sid,expected=None,reason=None):
        old=self.transcripts.get(sid)
        if reason!="expired" and (expected is None or old and expected==old.sequence):
            self.awaiting.pop(sid,None)
        if old and (expected is None or expected==old.sequence):
            self.transcripts.pop(sid)
            if reason and self.profile.target:
                self.retired[sid]=self.retirement(old,reason)
            old.clear()

    def replace_scope(self,old,new):
        """Retire the protocol on the owning event loop, including its timer."""
        require(self.profile.target and old!=new and new not in self.transcripts,"scope_change")
        self.drop(old,reason="scope_changed")
        info=self.retired.pop(old,None)
        if info:
            self.retired[new]=dict(info,reason="scope_changed")

    def new(self,packet,enabled):
        self.sequence+=1
        now=time.monotonic()
        limit=getattr(self.profile,"segment_age_seconds",None)
        return Transcript(scope(packet,self.version),now+self.profile.buffer_seconds,
                          enabled,tuple(packet.manifest["domains"]),self.sequence,
                          age_limit=now+limit if limit else None)

    def select(self,packet,native,*,gate=None,witness=None):
        e=packet.envelope
        sid=e["session"]
        enabled=self.profile.mode=="tools" and e["role"]=="monolith" and not packet.manifest.get("side_draft")
        old=self.transcripts.get(sid)
        reason=None
        if old:
            if old.withdrawal_version!=packet.manifest.get("withdrawal_version",0):
                reason="source_withdrawn"
            elif old.bound!=scope(packet,self.version) or old.tools!=enabled:
                reason="scope_changed"
            elif time.monotonic()>=old.expiry:
                reason="expired"
            elif old.pending:
                reason="feedback_incomplete"
            elif not (witness.recalls if witness else retained_sources_live(old,gate)):
                reason="recall_source_revised"
            elif not (witness.world if witness else world_live(gate,old.world_sources,e,retained=True)):
                reason="world_source_revised"
            elif old.age_limit is not None and time.monotonic()>=old.age_limit:
                reason="segment_age"
        if reason:
            self.drop(sid,reason=reason)
            old=None
        # A new request for this session supersedes any abandoned call
        # group (e.g. a stale cancelled proposal with no provider reply).
        self.awaiting.pop(sid,None)
        segment=old or self.new(packet,enabled)
        messages,checks=segment.delta(packet,native)
        def encode():
            obj=payload(self.profile.model,e["effort"],e["receive"],messages,
                        stream=self.stream,enabled=enabled)
            body=canonical(obj).encode()
            limit=self.profile.wire_bytes
            stats=None
            if self.profile.target:
                stats=flash_size(self.profile,obj)
            return body,stats,len(body)<=limit and (not stats or stats["fits"])
        body,size,ok=encode()
        cold_from=None
        if not ok and old:
            # Never delete part of an assistant turn, tool sequence or reasoning field to fit.
            reason="context_boundary"
            # Keep the acknowledged segment under its original expiry until
            # its replacement is accepted. Scope changes, stale evidence and
            # incomplete tool sequences still invalidate it immediately above.
            cold_from=len(body)
            segment=self.new(packet,enabled)
            messages,checks=segment.delta(packet,native)
            body,size,ok=encode()
        require(ok,"provider_input_limit")
        limit=size["effective_tokens"] if size else self.profile.context_window
        d=ContextBudget(self.profile.wire_bytes,limit,
                        e["receive"]).diagnostic(body,cold_from_bytes=cold_from)
        if size:
            d["estimated_input_tokens"]=size["input_tokens"]
        d["capacity"]=size
        retired=self.retired.get(sid)
        if retired:
            reason=retired["reason"]
        return segment,messages,checks,body,reason,d

    async def run(self,packet,activity):
        e=packet.envelope
        ident,sid=e["request"],e["session"]
        segment=None
        submitted=terminal=committed=False
        first=None
        result=dict(activity=None,usage=None,effective=None,effort_basis="unknown")
        def progress(kind,n):
            nonlocal first
            if activity.progress(ident,kind,n) and first is None:
                first=max(0,int((activity.gate.controls.monotonic()-activity.start)*1000))
        decoder=Decoder(self.profile.model,self.stream,progress,
                 long_stream=self.profile.max_output in FLASH_STREAMS and e["receive"]>FLASH_OUTPUT,
                 paired_stream=self.profile.max_output==e["receive"]==PAIRED_OUTPUT)
        try:
            require(not self.active and not self.revoked,"provider_unavailable")
            self.active=ident
            require(time.monotonic()>=self.cooldown,"cooldown")
            native=activity.sending()
            witness=None
            if activity.gate.grant.managed_image:
                witness=await activity.check_sources(self.transcripts.get(sid))
            segment,messages,checks,body,reason,measurement=self.select(
                packet,native,gate=activity.gate,witness=witness)
            if witness:
                activity.source_segment=segment
            audit=summary(messages)
            options=dict(stream=self.stream,enabled=segment.tools,max_tokens=e["receive"],
                         effort=e["effort"])
            wire=inspect(body,self.profile,**options)
            require(len(self.evidence)<180,"history_limit")
            sent_meta=dict(segment=segment.sequence,presentation=wire,manifest=audit,
                           rollover=reason,effort_field="reasoning_effort",
                           input_kind="delta" if segment.messages else "cold")
            size=measurement.pop("capacity")
            sent_meta["context_budget"]=measurement
            if size:
                from ..capacity import counter
                count=counter("deepseek")
                prior=self.retired.get(sid)
                previous=self.transcripts.get(sid)
                if previous is not None and previous is not segment:
                    prior=self.retirement(previous,reason)
                prefix=dict(previous=prior,reused_messages=len(segment.messages),
                    reused_content_tokens=sum(count.message(x) for x in segment.messages),
                    rows=checks[2],after=segment.watermark,through=e["seq"],
                    retained_seconds=self.profile.buffer_seconds,age_seconds=self.profile.segment_age_seconds,
                    previous_cached=segment.cached if not prior else prior.get("cached"),
                    prefix_id=segment.anchor,origin="local_exact_messages")
                sent_meta.update(capacity=size,wire_bytes=measurement["wire_bytes"],prefix=prefix)
            current_world=world_bindings(packet.manifest)
            def fence():
                activity.sending()
                if self.profile.buffer_seconds and time.monotonic()>=segment.expiry:
                    # Only this local pre-write fence may attest non-delivery.
                    if not submitted and activity.gate.grant.managed_image and hasattr(activity,"expire_input"):
                        activity.expire_input(segment)
                    raise Rejected("buffer_expired")
                self.profile.allows(segment.domains,e["role"])
                require(not self.revoked and self.active==ident and scope(packet,self.version)==segment.bound
                        and (not self.external or self.approved(activity.gate.grant))
                        and (witness.matches(segment) if witness else
                             retained_sources_live(segment,activity.gate)
                             and world_live(activity.gate,segment.world_sources,e,retained=True)
                             and world_live(activity.gate,current_world,e))
                        and (not segment.messages or (segment.anchor==hashed(segment.messages)
                             and messages[:-1]==segment.messages))
                        and inspect(body,self.profile,**options)==wire,"egress_changed")
                # Both pipe writers execute this fence again immediately
                # before the bound S release token; no ACK is awaited here.
                generation_release(activity)
            async def sent():
                nonlocal submitted
                require(not submitted,"repeat_submission")
                submitted=True
                self.evidence.append(dict(profile=self.profile.mode,segment=segment.sequence,body=wire,
                                          bytes=len(body),history=audit,scope=segment.bound,
                                          effort=e["effort"],stream=self.stream,rollover=reason))
                await activity.present(wire)
            fence()
            def consume(chunk):
                decoder.feed(chunk)
                # Only the dedicated, approved local adapter can expose a filtered
                # prefix of this provider field. The broker still needs a full reply.
                if activity.gate.grant.flash_paid_micro is not None and hasattr(self.service,"preview"):
                    self.service.preview(ident,decoder.parts["reasoning_content"])
            response=await self.service.exchange(ident,body,self.profile,options,fence,sent,consume)
            require(type(response) is HTTPResult and submitted,"http_receipt")
            status=integer(response.status,100,599)
            if status!=200:
                terminal=status in (400,401,402,403,404,405,413,422,429)
                if status==429:
                    after=60 if response.retry_after is None else integer(response.retry_after,0,86400)
                    self.cooldown=time.monotonic()+after
                    result["protocol"]=dict(retry_after=after)
                raise Rejected("http_"+str(status))
            decoder.finish()
            terminal=True
            result.update(activity=decoder.id,usage=decoder.usage,calls=1,retries=0,
                          effective=e["effort"],effort_basis="request_ack",first_ms=first,
                          protocol={**decoder.diagnostic(),**sent_meta})
            if self.profile.target:
                result["protocol"]["response_wire_bytes"]=decoder.n
            if decoder.id in self.seen:
                decoder.usage=None
                raise Rejected("duplicate_completion")
            self.seen.add(decoder.id)
            require(decoder.usage and "in_tok" in decoder.usage and
                    decoder.usage.get("out_tok",0)>0,"usage_incomplete")
            # A server reporting more than its requested max_tokens violates
            # the negotiated limit. Reject it separately from absent usage.
            require(decoder.usage["out_tok"]<=e["receive"],"output_limit")
            msg,tools=decoder.accepted(segment.tools)
            response=None
            if not tools:
                response=native_reply(dict(response=msg["content"]),e["receive"],
                            shared=e["role"]=="monolith",measured=decoder.usage["out_tok"])
            require(not self.revoked,"revoked")
            if self.profile.buffer_seconds and time.monotonic()>=segment.expiry:
                # The already submitted response is complete and metered.
                # Expiry discards the protocol cache, not the actual receipt.
                self.drop(sid,reason="expired")
                if self.profile.target and sid not in self.retired:
                    self.retired[sid]=self.retirement(segment,"expired")
            elif self.profile.buffer_seconds:
                segment.commit(packet,messages,checks,msg)
                segment.last_tokens=decoder.usage["in_tok"]
                segment.cached=decoder.usage.get("cached")
                if not segment.timer:
                    segment.timer=asyncio.get_running_loop().call_later(
                        max(0,segment.expiry-time.monotonic()),self.drop,sid,segment.sequence,"expired")
                previous=self.transcripts.get(sid)
                self.transcripts[sid]=segment
                self.retired.pop(sid,None)
                if previous is not None and previous is not segment:
                    previous.clear()
                committed=True
            if tools:
                self.awaiting[sid]=(ident,segment.sequence,hashed([x["id"] for x in tools]),
                                     tuple(x["name"] for x in tools))
            return bound_receipt(packet,"completed",response=response,tools=tools,**result)
        except (Exception,asyncio.CancelledError) as error:
            # A trusted typed rejection *at our pre-writer fence* plus our
            # independent submitted flag is positive zero-generation proof.
            # A similar string, transport loss or late ACK is not.
            from ..parked_read import ReadLoanRevoked, revocation_witness
            if isinstance(error,ReadLoanRevoked) and revocation_witness(activity) and not self.external and not submitted:
                return bound_receipt(packet,"rejected",reason="changed_before_send",activity=None,usage=None,calls=0)
            if (isinstance(error,GenerationDrain) and generation_drain_witness(activity)
                    and not submitted):
                return bound_receipt(packet,"rejected",reason="changed_before_send",
                                     activity=None,usage=None,calls=0)
            reason=str(error) if isinstance(error,(Fault,Rejected)) else "transport"
            result.setdefault("protocol",decoder.diagnostic())
            if submitted:
                result.update(activity=decoder.id,usage=decoder.usage,first_ms=first,calls=1)
                if self.profile.target:
                    result["protocol"].update(sent_meta,response_wire_bytes=decoder.n)
                if not terminal:
                    if self.profile.target:
                        # The server might have accepted this request. Forget
                        # volatile context now. Ledger reconciliation, never a
                        # retry, is required before another permit can issue.
                        self.drop(sid,reason="transport_uncertain")
                    return unknown(packet,reason,**result)
            return bound_receipt(packet,"rejected",reason=reason,**result)
        finally:
            self.active=None
            if segment and not committed:
                # Only fully acknowledged boundaries are reusable in wide mode.
                # A partial response is never appended. Unknown requests still block admission.
                if self.transcripts.get(sid) is not segment:
                    segment.clear()
                if self.revoked:
                    self.drop(sid)

    def feedback(self,gate,request,proofs,*,skipped=()):
        """A tool result can come only from a settled action with a matching origin and data hash."""
        row=gate.j.get("unit",request,required=True)
        e=row.data
        gate.controls.check(e["role"],e["fence"])
        require(not self.revoked and e["provider"]=="deepseek" and e["state"]=="completed"
                and e["epoch"]==gate.j.epoch and e["grant"]==gate.grant.id
                and gate.sessions.current(e),"feedback_authority")
        rows=verified_results(gate,e,self.profile,e["manifest"]["domains"],proofs,skipped=skipped)
        from ..threads import feedback_note_actions
        self.accept_feedback(e["session"],request,rows,note_actions=feedback_note_actions(gate.j,proofs))

    def accept_feedback(self,sid,request,rows,*,note_actions=()):
        """Settle the exact group once even if its private transcript has expired.

        Call only with broker-verified results. Preserve the proof in the
        native trajectory. A cold rebuild can use explicit observations but
        must never resurrect a protocol-only assistant/tool sequence.
        """
        binding=self.awaiting.get(sid)
        require(not self.revoked and binding and binding[0]==request and rows
                and all(m.get("role")=="tool" and type(m.get("content")) is str for m in rows)
                and hashed([m.get("tool_call_id") for m in rows])==binding[2],"feedback_scope")
        segment=self.transcripts.get(sid)
        if segment:
            require(segment.sequence==binding[1] and segment.origin==request and segment.pending,
                    "feedback_scope")
            if time.monotonic()>=segment.expiry:
                self.drop(sid,segment.sequence,"expired")
            else:
                segment.receipts(request,rows,note_actions=unique_ids(list(note_actions),len(rows)))
                if rows[-1]["content"]==SKIPPED:
                    self.drop(sid,segment.sequence)
        self.awaiting.pop(sid,None)
        return binding[3]

    def checkpoint(self,session):
        segment=self.transcripts.get(session)
        if not segment or time.monotonic()>=segment.expiry:
            return None
        return dict(schema="deepseek.volatile/1",scope=segment.bound,sequence=segment.sequence,
                    through=segment.watermark,waiting=len(segment.pending),**summary(segment.messages))

    async def interrupt(self,request):
        # A closed socket is not evidence of remote termination.
        return "unsupported"

    async def retire(self,session):
        self.drop(session)

    async def revoke(self):
        self.revoked=True
        self.awaiting.clear()
        self.retired.clear()
        for sid in tuple(self.transcripts):
            self.drop(sid)

    async def close(self):
        await self.revoke()
        await self.service.close()


def paired_effect_feedback(action, raw):
    """Summarize only the broker effects joined to this verified tool result."""
    from ..stage import verified_publication

    if action["capability"] != "staged_local" or action["state"] != "finished" or raw["rc"] != 0:
        return {}
    publication = verified_publication(action)
    files = publication["files"] if publication else (None if action.get("published") else 0)
    posts = [effect for effect in action.get("effects", ()) if effect["operation"] == "slack"]
    simulated = 0 if not posts else None
    if len(posts) == 1:
        try:
            delivery = parse(raw["stdout"], 8192)
            parts = delivery["parts"]
            if (posts[0]["receipt"] == hashed(delivery) and delivery["simulation"] is True
                    and type(parts) is list and all(type(part) is str for part in parts)):
                simulated = parts.count("simulated")
        except (Rejected, KeyError, TypeError):
            pass
    return dict(verified_effects=dict(committed_files=files, simulated_deliveries=simulated))


def verified_results(gate,e,profile,domains,proofs,*,skipped=()):
    """Resolve tool results only at the trusted, networkless journal owner."""
    request=e["request"]
    gate.controls.check(e["role"],e["fence"])
    require(e["provider"]=="deepseek" and e["state"]=="completed"
            and e["epoch"]==gate.j.epoch and e["grant"]==gate.grant.id
            and gate.sessions.current(e),"feedback_authority")
    from ..actions import verified_denial, verified_timeout
    rows=[]
    timed_out=False
    for key,raw in proofs:
        require(not timed_out,"unverified_tool_end")
        action=gate.j.get("action",key,required=True)
        v=action.data
        timed_out=verified_timeout(v,raw)
        ordinary=(v["state"] in ("finished","failed") and not v.get("pending")
                  and v.get("result")==hashed(raw))
        require(v["id"]==key and v.get("call") and v["role"]==e["role"]=="monolith"
                and v["request"]==request and v["grant"]==e["grant"] and v["thread"]==e["thread"]
                and v["epoch"]==e["epoch"] and
                (ordinary or verified_denial(v,raw) or timed_out),
                "unverified_tool")
        profile.allows(set(domains)|set(action.domains),e["role"])
        effect_feedback = {}
        if (ordinary and gate.grant.event_dm and gate.grant.purpose == "synthetic"
                and (set(domains) | set(action.domains)) == {"synthetic"}):
            effect_feedback = paired_effect_feedback(v, raw)
        payload=canonical(dict(raw, **effect_feedback))
        if not profile.target and len(payload.encode())>8192:
            payload=canonical(dict(truncated=True,rc=raw["rc"],hash=hashed(raw),
                              prefix=canonical(raw).encode()[:4096].decode("utf-8","ignore"),
                              **effect_feedback))
        rows.append(dict(role="tool",tool_call_id=v["call"],content=payload))
    if skipped:
        # Resolve outstanding call IDs explicitly. A final retires the buffer.
        # A timeout stays visible to the next authorized turn of this session.
        require(rows and len(rows)+len(skipped)<=4 and (timed_out or
                (v["state"]=="finished" and v["capability"]=="staged_local"
                 and v["rc"]==raw["rc"]==0 and type(raw.get("final")) is str and ordinary)),
                "unverified_tool_end")
        suffix=SKIPPED_TIMEOUT if timed_out else SKIPPED
        rows.extend(dict(role="tool",tool_call_id=i,content=suffix) for i in skipped)
    return rows


SKIPPED=canonical(dict(executed=False,reason="prior_final"))
SKIPPED_TIMEOUT=canonical(dict(executed=False,reason="prior_tool_timeout"))
