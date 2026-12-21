"""Separate Codex App Server adapter. Does not alter the single-turn v1 client.

A Codex conversation is a revocable protocol optimization. Its history never
authenticates an observation, a permission or a proposed shell command.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import time

from ...codec import (Fault, Rejected, canonical, fields, hashed, name, one, parse,
                      public_data, require)
from ...codex_rpc import NATIVE_RULE, TEXT_SCHEMA, native_reply
from ..journal import integer
from ..context_budget import ContextBudget
from ..ledger import (Cumulative, GenerationDrain, bound_receipt,
                      generation_drain_witness, generation_release, unknown)
from .app_policy import DISABLED, FLAGS, check_config
from .native_history import native_delta
from .app_rpc import AppRPC, PROGRESS, MAX_FRAME


def tokens(spec):
    require(type(spec) is dict,"usage_format")
    keys = dict(in_tok="inputTokens",out_tok="outputTokens",think_tok="reasoningOutputTokens",
                cached="cachedInputTokens")
    return {k:integer(spec[v]) for k,v in keys.items() if v in spec}


def binding(p, version):
    e = p.envelope
    bound=[e[k] for k in ("grant","epoch","identity","provider","model","role",
                        "thread","session","generation","policy")]+[version,p.manifest["domains"],p.manifest["system_hash"]]
    from ..dynamics_view import scope_binding
    lineage=scope_binding(p.manifest)
    if lineage:
        bound.append(("h02_source_lineage",lineage))
    return hashed(bound)


@dataclass
class Conversation:
    thread: str
    profile: str
    expiry: float
    usage: Cumulative = field(default_factory=lambda:Cumulative(fresh=True))
    prior: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    watermark: int = 0
    segment: str | None = None
    needs_resume: bool = False
    last: str | None = None

    def verified(self, response):
        """Reject a truncated, mutated or silently extended resume. No content in a pointer."""
        turns = response["thread"].get("turns")
        require(not response.get("turnsBackwardsCursor") and isinstance(turns,list)
                and len(turns)==len(self.trace) and self.trace, "resume_coverage")
        for row, prior in zip(turns,self.trace):
            require(row.get("id")==prior["turn"] and row.get("status")=="completed","resume_turn")
            items = row.get("items",[])
            require(all(i.get("type") in ("agentMessage","userMessage","reasoning","plan")
                        for i in items), "resume_item")
            text = [hashed(i["text"]) for i in items if i.get("type")=="agentMessage"]
            queries = [hashed(v["text"]) for i in items if i.get("type")=="userMessage"
                       for v in i.get("content",[]) if v.get("type")=="text"]
            require(text==[prior["agent"]] and queries==prior["input"], "resume_history")
        return True

    def delta(self, packet, native):
        """Watermark and new portions of the native run. Keep distinct repeated deliberate input."""
        e = packet.envelope
        items = native["messages"]
        origin, continuity = items[:-1],items[-1]
        latest,checks = native_delta(origin,self.prior,same_segment=self.segment==e["segment"])
        latest = latest+[continuity]
        info = dict(after=self.watermark,through=e["seq"],revision=e["revision"],
                    segment=e["segment"],role=e["role"],input=latest)
        return canonical(info),checks


@dataclass
class Turn:
    activity: object
    conversation: Conversation
    rpc: AppRPC
    active: bool = False
    ended: bool = False
    extra: list = field(default_factory=list)
    interrupting: bool = False


class Codex:
    version = "stdio.v2-0.179.0"
    def __init__(self, profile, launcher):
        require(profile.provider=="codex","provider")
        self.profile, self.launcher = profile,launcher
        self.external = launcher.external
        self.persist = profile.mode=="codex_session"
        self.rpc = None
        self.dialogs = {}
        self.current = {}
        self.cap = dict(schema="probed",authenticated="unsupported",tools="unsupported",
                        interrupt="unsupported",steer="unsupported",resume="unsupported",
                        terminal_cancel="unsupported",remote_cancel="unsupported",
                        hidden_resume="unsupported",effective_effort="unsupported")
        self.levels = []
        self.resets = []
        self.sequence = 0

    def approved(self, grant):
        return self.launcher.approved(grant) and grant.backends.get("codex")==self.profile

    async def connect(self):
        if self.rpc and not self.rpc.broken:
            return self.rpc
        if self.rpc:
            await self.restart()
        process = await self.launcher.start(FLAGS,MAX_FRAME)
        rpc = self.rpc = AppRPC(process)
        await rpc.send("initialize",dict(clientInfo=dict(name="pisces_h01_session",title="Pisces",
                       version="1.1.0"),capabilities=dict(experimentalApi=False)))
        await rpc.send("initialized",{})
        cfg = await rpc.send("config/read",dict(cwd=self.launcher.cwd,includeLayers=False))
        check_config(cfg["config"])
        mcp = await rpc.send("mcpServerStatus/list",dict(limit=100))
        require(mcp["data"]==[] and not mcp.get("nextCursor"),"unexpected_mcp")
        models = await rpc.send("model/list",dict(limit=100))
        choices = [m for m in models["data"] if m["model"]==self.profile.model and not m.get("hidden")]
        require(len(choices)==1,"model_absent")
        self.levels = sorted({s["reasoningEffort"] for s in choices[0]["supportedReasoningEfforts"]})
        self.cap.update(authenticated="probed" if self.external else "unsupported",
                        catalog="probed",levels=self.levels)
        return rpc

    async def policy(self, rpc, response, *, resumed=False):
        t = response["thread"]
        require(response["modelProvider"]=="openai" and response["model"]==self.profile.model
                and response["approvalPolicy"]=="never" and
                response["sandbox"]==dict(type="readOnly",networkAccess=False)
                and t["ephemeral"] is (not self.persist) and not response.get("instructionSources")
                and response.get("cwd",self.launcher.cwd)==self.launcher.cwd
                and t.get("cwd",self.launcher.cwd)==self.launcher.cwd
                and not t.get("parentThreadId") and not t.get("forkedFromId"), "provider_policy")
        if not resumed:
            require(not t.get("turns"),"unexpected_history")
        thread = name(t["id"],160)
        flags = {}
        cursor = None
        for _ in range(8):
            features = await rpc.send("experimentalFeature/list",
                        dict(threadId=thread,limit=500,**({"cursor":cursor} if cursor else {})))
            for v in features["data"]:
                require(v["name"] not in flags and type(v["enabled"]) is bool,"feature_page")
                flags[v["name"]] = v["enabled"]
            cursor = features.get("nextCursor")
            if not cursor:
                break
        unsafe = sorted(k for k in DISABLED if flags.get(k) is not False)
        self.cap.update(contradictions=unsafe)
        # config/read alone is insufficient. A failure here occurs before any
        # history or task goes to turn/start. Never relax a flag to get resume.
        require(not cursor and not unsafe, "effective_tools_unproven")
        self.cap["safety_profile"]="probed"
        return thread

    async def open(self, packet, native, rpc):
        p,e = self.profile, packet.envelope
        scope = binding(packet,self.version)
        instructions = NATIVE_RULE + native["system"] + ("\nYour input has an input field and "
            "a signed-runtime watermark. Use the current working materials if history differs.")
        params = dict(model=p.model,modelProvider="openai",cwd=self.launcher.cwd,
                      sandbox="read-only",approvalPolicy="never",baseInstructions=instructions,
                      config=dict(features={k:False for k in DISABLED}))
        sid = e["session"]
        previous = self.dialogs.get(sid)
        reason = None
        if previous:
            if previous.profile!=scope:
                reason="scope_changed"
            elif time.monotonic()>=previous.expiry:
                reason="retention_expired"
            elif previous.thread in rpc.compactions:
                reason="compaction"
            elif previous.needs_resume:
                try:
                    resumed = await rpc.send("thread/resume",dict(params,threadId=previous.thread,
                                                                   excludeTurns=False))
                    check = await self.policy(rpc,resumed,resumed=True)
                    require(check==previous.thread,"wrong_resume")
                    previous.verified(resumed)
                    previous.needs_resume = False
                    self.cap["resume"]="probed"
                except Rejected as exc:
                    if str(exc) in ("effective_tools_unproven","provider_policy","wrong_resume",
                                    "feature_page","unexpected_history"):
                        raise
                    reason="resume_unverified"
        if reason:
            self.resets.append(dict(cause=reason,session=sid,at=e["seq"]))
            self.dialogs.pop(sid,None)
            previous=None
        if previous:
            return previous,reason
        info = await rpc.send("thread/start",dict(params,ephemeral=not self.persist))
        thread = await self.policy(rpc,info)
        current = Conversation(thread,scope,time.monotonic()+p.checkpoint_seconds)
        if self.persist:
            self.dialogs[sid]=current
        return current,reason

    async def run(self,packet,activity):
        e = packet.envelope
        ident,sid = e["request"],e["session"]
        result = dict(usage=None,activity=None,effective=None,effort_basis="unknown")
        submitted, received, done = False, False, False
        pending, rpc, handle = None, None, None
        try:
            require(not self.current, "permit_reentry")
            require(not self.external or self.approved(activity.gate.grant),"provider_unverified")
            native = activity.sending()
            rpc = await self.connect()
            one(e["effort"],self.levels,"effort_unsupported")
            conv,reason = await self.open(packet,native,rpc)
            native = activity.sending()
            text,checks = conv.delta(packet,native)
            # The whole text has already been classified. Verify the actual
            # serialized request once more, including the incremental route.
            public_data(text.replace("<redacted:card>","[MASKED_CARD]"))
            input_payload = native["system"].encode() + text.encode()
            budget = ContextBudget(self.profile.max_input, self.profile.context_window, e["receive"])
            result["protocol"] = dict(context_budget=budget.diagnostic(input_payload),
                                      rollover=reason)
            require(budget.accepts_wire(input_payload), "protocol_budget")
            rpc.attach(conv.thread)
            handle = self.current[ident] = Turn(activity,conv,rpc)
            params = dict(threadId=conv.thread, effort=e["effort"], outputSchema=TEXT_SCHEMA,
                          input=[dict(type="text",text=text)])
            async def on_send(digest):
                nonlocal submitted
                submitted = True
                await activity.present(digest)
            def release():
                activity.sending()
                generation_release(activity)
            reply = await rpc.send("turn/start",params,check=release,dispatch=on_send)
            tid = rpc.turn
            require(reply["turn"]["id"]==tid, "wrong_activity")
            handle.active = True
            result.update(activity=tid,effective=e["effort"],effort_basis="request_ack",
                          protocol=dict(usage_basis="turn_delta",rollover=reason,
                            input_kind="delta" if conv.trace else "cold",wire_bytes=len(text.encode()),
                            effort_field="turn/start.effort",
                            context_budget=result["protocol"]["context_budget"]))
            texts,seen = [],{}
            progress = {"content":0,"reasoning":0}
            retries,first,last_error=0,None,None
            while True:
                method,event = await rpc.event()
                if method=="error":
                    last_error = event["category"]
                    retries += int(event["retry"])
                    if event["retry"]:
                        handle.interrupting=True
                        # Do not authorize another backend submission on a retry notice.
                        raise Fault("provider_internal_retry")
                elif method in PROGRESS:
                    kind=event["kind"]
                    progress[kind]+=event["bytes"]
                    if activity.progress(ident,kind,progress[kind]) and first is None:
                        first=max(0,int((activity.gate.controls.monotonic()-activity.start)*1000))
                elif method=="item/completed":
                    tag = event["item"]
                    require(tag not in seen or seen[tag]==hashed(event["text"]),"changed_item")
                    if tag not in seen:
                        seen[tag]=hashed(event["text"])
                        texts.append(event["text"])
                elif method=="thread/tokenUsage/updated":
                    total = tokens(event["total"])
                    last = tokens(event["last"]) if event.get("last") else None
                    conv.usage.note(tid,total,last=last)
                    current = total["out_tok"]-((conv.usage.prior or {}).get("out_tok",0))
                    activity.progress(ident,"output_tokens",current)
                elif method=="turn/completed":
                    handle.ended, handle.active, received = True, False, True
                    state = one(event["status"],("completed","interrupted","failed"))
                    result.update(usage=conv.usage.finish(tid),calls=None,retries=retries,first_ms=first)
                    result["protocol"]["tail"]=state
                    if state!="completed" or last_error:
                        reason = last_error or ("interrupted" if state=="interrupted" else "failed")
                        # The App Server terminal authenticates its own lifecycle. There is
                        # no matching remote cancellation or billing guarantee.
                        return bound_receipt(packet,"cancelled" if state=="interrupted" else "failed",
                                             reason=reason,remote_end=False,harness_end=True,**result)
                    break
            require(len(texts)==1 and result["usage"], "incomplete_turn")
            require(0<result["usage"].get("out_tok",0)<=e["receive"], "output_limit")
            answer = native_reply(parse(texts[0],65536),e["receive"],shared=e["role"]=="monolith")
            require(conv.thread not in rpc.compactions,"compacted_during_turn")
            conv.prior,conv.segment,conv.watermark=checks,e["segment"],e["seq"]
            conv.trace.append(dict(turn=tid,agent=hashed(texts[0]),input=[hashed(text),*handle.extra]))
            conv.last=ident
            done=True
            return bound_receipt(packet,"completed",response=answer,**result)
        except (Exception,asyncio.CancelledError) as exc:
            why = str(exc) if isinstance(exc,(Fault,Rejected)) else "provider_protocol"
            if (isinstance(exc,GenerationDrain) and not submitted
                    and generation_drain_witness(activity)):
                return bound_receipt(packet,"rejected",reason="changed_before_send",
                                     activity=None,usage=None,calls=0)
            if submitted and not received:
                return unknown(packet,why,**result)
            return bound_receipt(packet,"rejected",reason=why,**result)
        finally:
            self.current.pop(ident,None)
            if rpc and rpc.events is not None:
                rpc.release()
            if not done:
                self.dialogs.pop(sid,None)
            if not self.persist or not done:
                await self.restart()

    async def steer(self, request, ident, record):
        if self.external and self.cap["steer"]!="verified":
            return "unsupported"
        h = self.current.get(request)
        if not h or not h.active or h.ended or h.interrupting or not self.persist:
            return "raced"
        p = h.activity.packet
        obs = record.data["observation"]
        self.profile.allows(record.domains,p.envelope["role"])
        require(set(record.domains)<=set(p.manifest["domains"]) and
                time.monotonic()<h.conversation.expiry,"scope_change")
        delta = canonical(dict(event=ident, revision=obs["revision"],
                               untrusted_observation=public_data(obs["content"])))
        def current():
            h.activity.gate.controls.check(h.activity.e["role"],h.activity.e["fence"])
            require(not h.ended and not h.interrupting and h.active and
                    h.activity.gate.sessions.current(h.activity.e),"late_steer")
        try:
            target = h.rpc.turn
            reply = await h.rpc.send("turn/steer", dict(threadId=h.conversation.thread,
                       expectedTurnId=target, input=[dict(type="text",text=delta)]),check=current)
            require(reply["turnId"]==target,"steer_wrong_turn")
            if h.ended or not h.active:
                return "unknown"
            h.extra.append(hashed(delta))
            self.cap["steer"]="probed"
            return "accepted"
        except Rejected as err:
            return "unknown" if str(err)=="steer_wrong_turn" else "raced"

    async def interrupt(self, request):
        h = self.current.get(request)
        if not h or not h.active or h.ended:
            return "raced"
        h.interrupting=True
        reply = await h.rpc.send("turn/interrupt",dict(threadId=h.conversation.thread,turnId=h.rpc.turn))
        fields(reply, ())
        self.cap["interrupt"]="probed"
        return "accepted" if not h.ended else "raced"

    def checkpoint(self, session):
        item=self.dialogs.get(session)
        if not item or time.monotonic()>=item.expiry:
            return None
        return dict(schema="codex.pointer/1",conversation=hashed(item.thread),
                    binding=item.profile,tail=hashed(item.trace),turns=len(item.trace),
                    usage=item.usage.prior,through=item.watermark)

    async def retire(self, ident):
        self.dialogs.pop(ident,None)

    async def restart(self):
        if self.rpc:
            await self.rpc.close()
        self.rpc=None
        for c in self.dialogs.values():
            c.needs_resume=True

    async def close(self):
        await self.restart()
        self.dialogs.clear()
        await self.launcher.close()
