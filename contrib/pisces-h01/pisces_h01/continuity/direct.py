"""Independent receipt and single-use delivery within one paired DM.

The operator object never crosses into the native or Bash processes. A grant
enables only that pairing. No channels, webhook or generic API are available.
"""
from __future__ import annotations

import asyncio
import os
import threading

from sandbox import slack_api as api, slack_gate as slack, slack_native as native
from .communication import ACK, CONVERSATION, parse_product, protect
from .inbox import Observation
from .outbound import Outbound, revoke
from .journal import change, uuid4
from .threads import Threads
from .. import experience
from ..codec import Fault, Rejected, hashed, key, require, uid
from ..runtime import session
from ..store import value

IN_FLIGHT = ("composing","composed","delivering")
DEAD = ("failed","dropped","unknown","no_reply","simulated","sent","skipped")


def origin(n, c, g, body, *, event=False):
    """Recover each durable stage before moving the Slack transport cursor."""
    with session(c) as r:
        r.drain()
        require(r.control.identity.name=="pisces" and r.cfg["identity_scope"]=="single_user" and
                not experience.quarantined(r.db), "inbox_scope")
        anchor = r.signal(native.transport(g)+(".incoming" if event else ".reply"),
                          g["address"],"received" if event else "reserved",
                          instance=g["instance"])
    def messages():
        return [x for x in n.rows("message") if x.get("key")=="slack."+anchor]
    if not messages():
        n.call("chat","send","--from",g["address"],"--to",n.name,
               "--key","slack."+anchor,data=body)
    rows = messages()
    require(len(rows)==1, "message_repeated")
    row = rows[0]
    require(row["source"]=="chat" and row["from"]==g["address"] and row["to"]==n.name
            and row["content"]==body, "unverified_sender")
    with session(c) as r:
        r.drain()
        sid = uid(row["step_id"])
        if not value(r.db, "SELECT 1 FROM messages WHERE step=?",(sid,)):
            r.attest(sid,native.transport(g),g["address"])
        r.drain()
        require(value(r.db,"SELECT 1 FROM messages WHERE step=? AND account=?",
                      (sid,native.account(g))),"attestation_mismatch")
    return anchor, row


class Paired:
    def __init__(self, host, store, period_start, *, real=False, route=None, after_durable=None,
                 link=None, synthetic_unified=False):
        self.host, self.g, self.j = host,host.g,host.g.j
        self.n, self.c = host.n,host.c
        self.store, self.start, self.real = store,period_start,real
        self.route = route or self.recent_focus
        self.after_durable = after_durable
        self.reader = slack.Inbox()
        self.writer = slack.Inbox()
        self.serial = threading.Lock()
        self.polling = asyncio.Lock()
        self.change = asyncio.Lock()
        self.acting = asyncio.Lock()
        self.queued = asyncio.Event()
        self.outbound_event = asyncio.Event()
        self.link=link
        self.synthetic_unified=synthetic_unified
        require(type(synthetic_unified) is bool, "unified_scope")
        if synthetic_unified:
            from .unified_reply import scope
            scope(self)
        self.allowed()
        require(type(real) is bool and self.g.grant.paired_dm and type(period_start) is int and
                self.c.cfg["identity_scope"]=="single_user" and self.n.name=="pisces" and
                not self.c.cfg["external_delivery_enabled"] and
                real==(self.g.grant.purpose=="private"), "dm_grant")
        if link:
            from sandbox.period_mail import Client
            require(type(link) is Client and link.b.gate is self.g and store is None and
                    not link.dm and not route and not after_durable, "dm_channel")
            link.dm=self
        else:
            require(store and ((not real and store.rpc is not api.https) or (real and
                    store.rpc is api.https and os.geteuid()==0 and store.root==slack.slack_pair.ROOT)),
                    "dm_grant")
        self.thread = key("operator.private",self.c.root,self.j.instance)
        self.private = bool(any(v.data.get("grant")==self.j.grant
                                for v in self.j.items("reply").values()))
        if self.g.grant.event_dm:
            self.private |= any("received_version" in v.data and self.j.events[v.ref]["grant"] == self.j.grant
                                for v in self.j.items("inbox").values())
        self.error = None
        self.polls = 0
        self.pending_dm = False
        self.unanswered = self.crossed = None
        self.outbound = Outbound(self)
        require(not self.host.broker.messenger,"delivery_owner")
        self.host.broker.messenger=self.outbound

    def allowed(self):
        self.g.controls.check("responder")
        require(not getattr(getattr(self,"outbound",None),"blocked",False),"receipt_unknown")
        require(self.g.grant.paired_dm,"slack_disabled")
        if self.link:
            self.link.check()
        else:
            require(self.store and not os.path.lexists(self.store.disabled),"slack_disabled")

    def recent_focus(self, _):
        """A DM can inform current work. It is not itself a command to change that work."""
        focus = self.j.get("runtime",self.j.grant)
        prior = focus.data.get("subject") if focus else None
        ids = [job.thread for job in self.host.launches.values() if job.role=="monolith"]
        ids.extend(x["thread"] for x in self.outbound.ready() if x["thread"] not in ids)
        if prior and prior not in ids:
            ids.append(prior)
        return tuple(ids[:15]), ()

    def web_allowed(self):
        # Be conservative across disabled readers and cursor gaps.
        return not self.private and not self.pending_dm and not self.error

    def before_claim(self):
        self.pending_dm = self.private = True
        self.allowed()

    def _poll(self, loop):
        def durable(grant, text, when, state):
            fut = asyncio.run_coroutine_threadsafe(self.ingest(grant,text,when,state), loop)
            fut.result(timeout=max(1,min(60,self.g.controls.left()/1000)))
            if self.after_durable:
                self.after_durable()
        with self.serial, self.store.locked():
            self.allowed()
            self.polls += 1
            reader = slack.Exchange(self.store,self.j.instance,self.allowed,real=self.real)
            item = reader.begin("reply",period_start=self.start,inbox=self.reader,
                                before_claim=self.before_claim,durable=durable,revisions=True)
            return item[0]["instance"] if item else None

    async def poll(self):
        async with self.polling:
            try:
                if self.link:
                    result=await self.link.poll()
                else:
                    result = await asyncio.to_thread(self._poll,asyncio.get_running_loop())
                self.error = None
                was_pending = self.pending_dm
                self.pending_dm = False
                if self.unanswered:
                    await self.reauthorize()
                if self.g.grant.event_dm and (was_pending or result):
                    # The durable receive can wake the owner before the poll
                    # is acknowledged. Make the ordinary opportunity visible
                    # again once the transport's pending guard has cleared.
                    self.host.wake.set()
                elif not self.g.grant.event_dm and (result or self.ready() or self.outbound.ready()):
                    self.queued.set()
                return result
            except (Fault,Rejected) as e:
                if str(e)!="cooldown":
                    self.error = str(e)
                raise

    async def collect(self):
        """An absolute lower bound on each poll. Never page past a history gap."""
        # A late correction can still revoke a pending effect on the last call.
        while not self.g.draining and self.g.controls.status("responder") is None:
            try:
                await self.poll()
            except (Fault,Rejected) as exc:
                category = str(exc)
                if category not in ("cooldown","slack_busy"):
                    await asyncio.to_thread(self.j.emit, "inbox.gap",facts=dict(source="paired.dm",
                                             reason=category,coverage="missing"))
                    if category in ("binding_changed","different_identity","slack_disabled",
                                    "history_gap","scope_mismatch"):
                        break
            try:
                await asyncio.wait_for(self.g.drain_requested.wait(), timeout=slack.INTERNAL_POLL)
            except TimeoutError:
                pass

    async def receive_event(self, grant, text, when, state):
        """Acknowledge storage at the normal input boundary. No reply lease."""
        from .inbox import PairedEvent
        from sandbox.slack_changes import DELETE, UNAVAILABLE
        binding = hashed(grant["address"])
        if not self.real and self.g.compiler.pair_digest is None:
            self.g.compiler.pair_digest = binding
        require(binding == self.g.compiler.pair_digest, "feedback_pairing")
        phase, segment = state["phase"], state["segment"]
        private = "slack" if self.real else "synthetic"
        keys = (CONVERSATION,)
        deps = self.g.inbox.deps
        deps.begin(keys)
        try:
            if phase in ("deleted", "gap"):
                old = self.j.get("stream", key("segment", "paired.dm", segment))
                require(phase != "deleted" or old, "unseen_tombstone")
                body = DELETE if phase == "deleted" else UNAVAILABLE
                if old and old.data["revision"] == state["revision"]:
                    # Preserve the original causal edge on a repeated input.
                    prior = self.j.get("inbox", old.data["id"], required=True)
                    refs = tuple(prior.data["observation"]["refs"])
                else:
                    refs = (old.ref,) if old else ()
            else:
                body = api.safe_text(text)
                anchor, row = await asyncio.to_thread(origin, self.n, self.c, grant, body, event=True)
                refs = (anchor, row["step_id"])
            obs = PairedEvent("paired.dm", segment, state["revision"], when, body, private,
                              phase=phase, effects=keys, refs=refs, pair_digest=binding,
                              coverage="missing" if phase in ("deleted","gap") else "sample")
            await self.g.inbox.receive(obs)
        finally:
            deps.end(keys)
        # The inbox projection can wake before this outer receive fence releases.
        self.host.wake.set()
        return grant["instance"]

    async def ingest(self, ticket, text, when, state=None):
        self.allowed()
        grant = slack.ticket(ticket,self.real)
        ident = uid(grant["instance"])
        state=state or dict(segment=ident,phase="final",revision=1)
        phase,segment=state["phase"],uid(state["segment"])
        require((phase=="final" and ident==segment and state["revision"]==1) or
                (phase in ("edited","deleted","gap") and ident!=segment and state["revision"]>1),
                "revision")
        self.private = True
        if self.g.grant.event_dm:
            return await self.receive_event(grant, text, when, state)
        threads, effects = self.route(grant["instance"])
        keys = tuple(dict.fromkeys([CONVERSATION,*effects]))
        deps = self.g.inbox.deps
        deps.begin(keys)
        # Never await model work or hold the H01 writer while authenticating a sender.
        try:
            if not self.j.get("thread", self.thread):
                await asyncio.to_thread(Threads(self.j).open, tid=self.thread)
            if phase in ("deleted","gap"):
                await self.tombstone(phase,segment,state["revision"],when,keys,threads)
                return ident
            anchor, row = await asyncio.to_thread(origin,self.n,self.c,grant,api.safe_text(text))
            if self.g.compiler.workspace:
                self.g.compiler.workspace.associations[self.thread] = native.account(grant)
            if self.j.get("reply",ident):
                existing = self.j.get("reply",ident).data
                require(existing["incoming"]==row["step_id"] and existing["ticket"]==grant,
                        "cursor_mismatch")
                return ident
            obs = Observation("paired.dm",segment,state["revision"],when,text,
                "slack" if self.real else "synthetic",phase=phase,effects=keys,
                threads=tuple(dict.fromkeys([self.thread,*threads])),refs=(anchor,row["step_id"]))
            eid = await self.g.inbox.receive(obs)
            item = self.j.get("inbox",eid,required=True)
            if phase=="edited":
                await self.supersede(segment,phase)
            async with self.change:
                data = dict(id=ident, grant=self.j.grant, epoch=self.j.epoch, thread=self.thread,
                            ticket=grant, anchor=anchor, incoming=row["step_id"], source=eid,
                            segment=segment,revision=state["revision"],
                            created=self.j.clock(), received=item.data["received"], state="queued",
                            version=deps.version(CONVERSATION), lease=None, ordinal=item.data["ordinal"])
                if self.g.cfg.unified_agency:
                    data["author"]=next((tid for tid in threads if tid!=self.thread and
                                         not self.j.get("followup",tid)),None)
                await asyncio.to_thread(self.j.emit,"reply.queued", [change("reply",ident,None,data)],
                    [anchor,row["step_id"],item.ref], dict(id=ident))
            self.host.wake.set()
            return ident
        finally:
            deps.end(keys)

    async def supersede(self,segment,phase):
        for row in self.ready():
            if row.get("segment",row["id"])==segment:
                await self.transition(row["id"],("queued",),"dropped",reason=phase)

    async def tombstone(self,phase,segment,revision,when,keys,threads):
        from sandbox.slack_changes import DELETE,UNAVAILABLE
        existing=self.j.get("stream",key("segment","paired.dm",segment))
        require(phase!="deleted" or existing,"unseen_tombstone")
        if not existing or existing.data["revision"]!=revision:
            refs=(existing.ref,) if existing else ()
            obs=Observation("paired.dm",segment,revision,when,
                DELETE if phase=="deleted" else UNAVAILABLE,"slack" if self.real else "synthetic",
                phase=phase,coverage="missing" if phase=="gap" else "sample",effects=keys,
                threads=tuple(dict.fromkeys([self.thread,*threads])),refs=refs)
            await self.g.inbox.receive(obs)
        await self.supersede(segment,phase)
        # A different queued question can still be considered at the *new* frontier.
        version=self.g.inbox.deps.version(CONVERSATION)
        other=self.ready()
        if other and other[-1]["version"]!=version:
            await self.transition(other[-1]["id"],("queued",),"queued",version=version)
        self.host.wake.set()

    async def transition(self, ident, expected, state, *, refs=(), guard=None, **details):
        async with self.change:
            if guard:
                guard()
            row = self.j.get("reply",ident,required=True)
            if state=="dropped" and details.get("reason") in ("edited","deleted","gap") and row.data["state"]!="queued":
                # A simultaneous grouping or claim already consumed this queued row.
                return
            require(row.data["state"] in expected and row.data["state"] not in DEAD, "reply_conflict")
            data = dict(row.data, state=state, updated=self.j.clock(), **details)
            event = {"simulated":"reconciled","skipped":"failed"}.get(state,state)
            return await asyncio.to_thread(self.j.emit, "reply."+event,
                     [change("reply",ident,row,data)], [row.ref,*refs],dict(id=ident, state=state))

    async def reauthorize(self):
        """One failed pre-dispatch composition. Never resume a draft or a delivery lease."""
        require(not self.g.grant.event_dm, "event_dm_scope")
        require(not self.g.cfg.unified_agency,"legacy_reply_catchup")
        from .policy import MIXED
        if self.error or self.pending_dm:
            return
        ident=uid(self.unanswered)
        self.unanswered=None
        row=self.j.get("reply",ident,required=True)
        x=row.data
        if self.crossed:
            # A failed service is not a retry permit. This signed replay
            # describes the *unclaimed* latest job, not the earlier paid reply.
            from sandbox.period_crossed import PROOF,missed
            from sandbox import period_revision
            check,self.crossed=self.crossed,None
            if check["schema"]==period_revision.PROOF:
                u=self.j.get("unit",uid(check["request"]),required=True)
                require(check["evidence"]==period_revision.EVIDENCE and period_revision.missed(x)
                        and check["receipt"]==hashed(u.data["receipt"]) and u.data["role"]=="monolith"
                        and u.data["accounting"]=="known" and u.data["state"]=="completed",
                        "revision_reply")
            else:
                from .cognition_compute import known_unsent
                require(check["schema"]==PROOF and missed(x),"crossed_ticket")
                u=self.j.get("unit",uid(check["withdrawn"]),required=True)
                require(u.data["role"]=="notes" and known_unsent(u.data),"crossed_notes")
            require(self.real and self.g.grant.managed_image
                    and self.g.grant.policy_version==MIXED and check["incoming"]==ident==x["id"]
                    and check["ticket"]==hashed(x) and x["thread"]==self.thread
                    and x["epoch"]==u.data["epoch"]==check["epoch"]==self.j.epoch-1
                    and x["grant"]==u.data["grant"]==check["grant"]!=self.j.grant,"crossed_reply")
            if not 0<=self.j.clock()-x["received"]<10_800_000:
                return
        else:
            # Original interrupted-reservation protocol.
            proofs=[self.j.detail(ref)["facts"] for ref in self.j.order
                    if self.j.events[ref]["epoch"]==self.j.epoch-1 and
                       self.j.events[ref]["kind"]=="compute.reconciled"]
            require(len(proofs)==1 and proofs[0].get("schema")=="pisces.unsubmitted/1"
                    and proofs[0]["incoming"]==ident,"unverified_catchup")
            u=self.j.get("unit",uid(proofs[0]["refused"]),required=True)
            require((x.get("unit")==u.data["request"] or
                     (not x.get("unit") and proofs[0].get("outer") and u.data["role"]=="monolith"))
                    and self.g.grant.policy_version in (MIXED,"compat.2") and x["state"]=="failed"
                    and x["reason"]=="no_completion" and x["id"]==ident and not x.get("out")
                    and x["grant"]==u.data["grant"]!=self.j.grant and u.data["state"]=="rejected"
                    and u.data["accounting"]=="not_submitted" and not u.data.get("presented")
                    and u.data["receipt"]["reason"]=="before_dispatch" and x["thread"]==self.thread,
                    "reply_reauthorization")
        if self.error or self.pending_dm or not self.g.inbox.deps.valid({CONVERSATION:x["version"]}):
            return
        if self.ready():
            return
        fresh=dict(x,grant=self.j.grant,epoch=self.j.epoch,state="queued",lease=None,
                   prior_job=row.ref,reauthorized=self.j.clock())
        for k in ("unit","claimed","updated","reason","ended"):
            fresh.pop(k,None)
        await asyncio.to_thread(self.j.emit,"reply.queued",[change("reply",ident,row,fresh)],
                                [row.ref,u.ref],dict(reason="verified_not_submitted"))
        self.private=True
        self.queued.set()

    async def recover(self):
        """A past claim is neither delivery nor a reason to swallow a message."""
        if self.unanswered:
            await self.reauthorize()
        require(not any(x.data["state"] in ("reserved","unknown") for x in
                        self.j.items("part").values()),"part_reconciliation")
        for tid,row in self.j.items("followup").items():
            if row.data["state"] in ("queued","running"):
                await self.outbound.move(tid,"interrupted","prior_owner")
        for ident,row in self.j.items("reply").items():
            x = row.data
            if x["state"] in DEAD:
                continue
            if x["state"]=="delivering":
                # Only an operator may reconcile an uncertain prior HTTP attempt.
                await self.transition(ident,("delivering",),"unknown",reason="receipt_missing")
            elif x["grant"]!=self.j.grant:
                await self.transition(ident,("queued","composing","composed"),"dropped",
                                      reason="prior_grant_reauthorization_required")
            elif x["state"] in ("composing","composed"):
                messages = await asyncio.to_thread(self.n.rows,"message")
                posted = [r for r in messages if r.get("reply_to")==x["incoming"]]
                retry="failed" if self.g.cfg.unified_agency else "queued"
                await self.transition(ident,(x["state"],),"unknown" if posted else retry,
                                      reason="prior_native_attempt" if posted else "claim_lost",
                                      lease=None)

    async def release_pending(self):
        """Retain the input but never transfer an unspent reply authorization."""
        for job in self.ready():
            await self.transition(job["id"],("queued",),"dropped",
                                  reason="grant_ended_before_composition",ended=self.j.clock())
        for follow in self.outbound.ready():
            await self.outbound.move(follow["thread"],"unavailable","grant_ended")

    def ready(self):
        return sorted((r.data for r in self.j.items("reply").values()
                       if r.data["state"]=="queued" and r.data["grant"]==self.j.grant),
                      key=lambda r:r["ordinal"])

    def mailbox_count(self):
        """Keep quiet drain blocked while an autonomous first answer owns a lease."""
        states=("queued",*IN_FLIGHT) if self.g.cfg.unified_agency else ("queued",)
        return sum(row.data["grant"]==self.j.grant and row.data["state"] in states
                   for row in self.j.items("reply").values())

    async def assign(self, tid, *, expected=None):
        """Assign one frontier. A finished proposal can only confirm its existing author."""
        require(self.g.cfg.unified_agency and tid!=self.thread and
                not self.j.get("followup",tid),"unified_author")
        async with self.change:
            jobs=self.ready()
            if (not jobs or self.pending_dm or self.error or not
                    self.g.inbox.deps.valid({CONVERSATION:jobs[-1]["version"]})):
                require(expected is None,"superseded")
                return None
            latest=jobs[-1]
            require(expected is None or (latest["id"]==expected and latest.get("author")==tid),
                    "superseded")
            changes=[]
            refs=[]
            now=self.j.clock()
            for job in jobs:
                row=self.j.get("reply",job["id"],required=True)
                if job["id"]!=latest["id"]:
                    data=dict(job,state="dropped",reason="grouped",grouped_into=latest["id"])
                elif job.get("author")!=tid:
                    data=dict(job,author=tid)
                else:
                    continue
                changes.append(change("reply",job["id"],row,dict(data,updated=now)))
                refs.append(row.ref)
            if changes:
                await asyncio.to_thread(self.j.emit,"reply.queued",changes,refs,
                        dict(id=latest["id"],author=tid,grouped=len(jobs)-1))
            return latest["version"]

    async def respond(self):
        require(not self.g.grant.event_dm, "event_dm_scope")
        require(not self.g.cfg.unified_agency,"unified_author")
        async with self.acting:
            self.allowed()
            require(not self.pending_dm and not self.error,"inbox_not_current")
            jobs = self.ready()
            if not jobs:
                return None
            for earlier in jobs[:-1]:
                await self.transition(earlier["id"],("queued",),"dropped", reason="grouped",
                                      grouped_into=jobs[-1]["id"])
            if not self.g.ledger.remaining() or not self.g.controls.room("responder"):
                return None
            if self.synthetic_unified:
                from .unified_reply import run
                return await run(self, jobs[-1])
            job = Reply(self,jobs[-1])
            incoming = [x for x in await asyncio.to_thread(self.n.rows,"message")
                        if x["step_id"]==job.incoming]
            require(len(incoming)==1, "inbound_missing")
            return await self.host.step(self.thread,reply=job, trigger=incoming[0],
                        dependencies=(CONVERSATION,),sources=(self.j.get("reply",job.id).ref,))

    async def research(self):
        # Follow-ups never monopolise the responder. A correction can be queued,
        # composed and delivered while the investigation waits on a tool.
        while not self.g.draining and not self.g.controls.status("responder") and self.g.ledger.remaining():
            if (self.outbound.ready() and not self.ready() and not self.pending_dm and
                    not self.error and
                    sum(x.role=="monolith" for x in self.host.launches.values())<self.g.cfg.admitted):
                await self.outbound.follow()
                continue
            self.outbound_event.clear()
            try:
                await asyncio.wait_for(self.outbound_event.wait(),timeout=1)
            except TimeoutError:
                pass

    async def serve(self):
        while not self.g.draining and not self.g.controls.status("responder") and self.g.ledger.remaining():
            self.queued.clear()
            if not self.g.controls.room("responder"):
                return
            if self.ready() and not self.pending_dm and not self.error:
                if self.g.grant.coalesce_ms:
                    # One bounded opportunity to group a burst. Never start a
                    # composition lease or postpone the first message indefinitely.
                    try:
                        await asyncio.wait_for(self.g.drain_requested.wait(),
                                               timeout=self.g.grant.coalesce_ms/1000)
                        return
                    except TimeoutError:
                        if self.pending_dm or self.error or not self.ready():
                            continue
                await self.respond()
                self.host.wake.set()
                self.outbound_event.set()
            else:
                await self.queued.wait()

class Reply:
    """Exactly one claim, one native responder result and at most one post reservation."""
    def __init__(self, messages, data):
        self.d, self.data = messages, data
        self.n, self.c, self.g, self.j = messages.n,messages.c,messages.g,messages.j
        self.id, self.incoming = data["id"],data["incoming"]
        self.ticket = data["ticket"]
        self.envelope = self.lease = self.exchange = self.text = None
        self.allow_notes = False
        self.compose = self.delivery = None
        self.parts, self.work = (), None
        self.tool_guard = None

    def authorize_catchup(self,trigger):
        from ..codec import native_time
        self.check()
        ticket=self.j.get("reply",self.id,required=True)
        data=ticket.data
        require(data==self.data and data["grant"]==self.j.grant and data.get("prior_job")
                and data["epoch"]==self.j.epoch and data["state"]=="queued" and
                data["ticket"]==self.ticket and self.ticket["instance"]==self.id
                and trigger["step_id"]==data["incoming"] and trigger.get("source")=="chat"
                and trigger["from"]==self.ticket["address"] and trigger["to"]==self.n.name
                and 0<=self.j.clock()-native_time(trigger["ts"])<10_800_000
                and data["prior_job"] in self.j.events[ticket.ref]["refs"]
                and self.j.detail(ticket.ref)["facts"].get("reason")=="verified_not_submitted",
                "catchup_scope")

    async def select(self, text, unit):
        self.check()
        require(unit["request"]==self.envelope["request"] and
                hashed([text,()])==unit["receipt"]["result_hash"], "unbound_product")
        self.parts, self.work = parse_product(text,self.g.grant.reply_parts,reply=True,
                                              defer=unit["manifest"].get("may_defer",False))
        if not self.parts:
            return "NO_REPLY"
        await asyncio.to_thread(protect,self.c,self.parts,conversation=True)
        return ("DEFER: "+self.work+"\n" if self.work else "")+self.parts[0]

    def check(self, role="responder"):
        if self.tool_guard is not None:
            self.tool_guard()
        self.d.allowed()
        if self.g.cfg.unified_agency:
            self.g.controls.check("monolith")
        self.g.controls.check(role)
        row = self.j.get("reply",self.id,required=True).data
        if self.g.cfg.unified_agency:
            require(row.get("author")==self.data.get("author") and row["version"]==self.data["version"]
                    and row["ticket"]==self.ticket and row["lease"]==self.lease,"superseded")
        if role=="notes":
            require(self.allow_notes and row["state"] in ("sent","simulated"),"notes_denied")
        else:
            require(row["state"] in ("queued",*IN_FLIGHT) and row["epoch"]==self.j.epoch and
                    self.data["grant"]==self.j.grant, "reply_lease")
        require(not self.d.pending_dm and not self.d.error and
                self.g.inbox.deps.valid({CONVERSATION:self.data["version"]}),"superseded")
        if self.envelope and role!="notes":
            require(self.g.valid(self.envelope,allow_pending=row["state"]=="composing"),
                    "stale_reply")

    def _begin(self):
        if self.d.link:
            self.exchange=self.d.link.compose(self.ticket,self.envelope["request"],self.check)
        else:
            with self.d.serial,self.d.store.locked():
                self.check()
                e = slack.Exchange(self.d.store,self.j.instance,self.check,real=self.d.real)
                e.compose(self.ticket,self.d.writer)
                self.exchange = e
        self.check()
        return self.n.append("reply_claim", source=self.envelope["role"],trigger_step=self.incoming,
                             content="Claimed current composition.")

    async def first(self, unit, parts, guard):
        """Only a sealed Monolith action may acquire a first-post lease here."""
        self.tool_guard = guard
        guard()
        self.check("monolith")
        require(self.g.cfg.unified_agency and unit["role"]=="monolith" and
                self.data["author"]==unit["thread"],"unified_author")
        # A burst can arrive mid-stretch, before the scheduler runs again.
        await self.d.assign(unit["thread"],expected=self.id)
        guard()
        self.check("monolith")
        if not parts:
            await self.d.transition(self.id,("queued",),"no_reply",reason="explicit",guard=self.check,
                unit=unit["request"],ended=self.j.clock(),refs=[self.j.get("unit",unit["request"]).ref])
            return
        await asyncio.to_thread(protect,self.c,parts,conversation=True)
        guard()
        self.parts=parts
        try:
            await self._claim(unit,unit["manifest"])
            await self.compose_text(parts[0])
            guard()
            self.check("monolith")
            await asyncio.to_thread(self.n.call,"chat","reply","--reply-to",self.incoming,
                                    self.ticket["address"],data=parts[0])
            return await self.complete()
        finally:
            if self.lease:
                await self.close(None,1)

    async def claim(self, packet):
        require(not self.g.cfg.unified_agency,"unified_author")
        await self._claim(packet.envelope,packet.manifest)

    async def _claim(self,e,manifest):
        self.check(e["role"])
        if e["role"]=="notes":
            return
        require(e["role"]==("monolith" if self.g.cfg.unified_agency else "responder") and not self.lease and
                e["readset"].get(CONVERSATION)==self.data["version"] and
                not manifest["unshown_relevant"] and
                self.data["source"] in manifest["shown"], "reply_input")
        lease=uuid4()
        self.compose=self.j.clock()
        await self.d.transition(self.id,("queued",),"composing", lease=lease,
                                guard=self.check if self.g.cfg.unified_agency else None,
                                unit=e["request"], claimed=self.compose)
        self.envelope,self.lease=e,lease
        await asyncio.to_thread(self._begin)

    def _submit(self, packet):
        """The transport, not the model, fills the target and exchange id."""
        require(self.exchange and self.text and hashed(packet["body"])==self.text and
                packet["instance"]==self.id and packet["incoming"]==self.incoming, "changed_reply")
        if self.d.link:
            return self.exchange.submit(packet)
        with self.d.serial, self.d.store.locked():
            self.check()
            return self.exchange.submit(packet)

    def _deliver(self, row, prior):
        self.check()
        try:
            return native.dispatch(self.n,self.c,self.ticket,prior,self.data["anchor"],
                                   self.incoming,row,early=True,submit=self._submit,conversation=True)
        finally:
            # Even if the transport fails after local chat publication.
            revoke(self.c,self.ticket)

    async def hook(self, launch, op, args, body):
        if op=="note":
            self.check("notes")
            unit = launch.latest.get("notes")
            require(not args and not body and unit and self.g.valid(unit), "stale_notes")
            if self.g.grant.native_history:
                from .scope import note_basis
                require(launch.note_input,"notes_input")
                await asyncio.to_thread(note_basis,self.j,self.incoming,*launch.note_input,unit)
                self.check("notes")
                require(self.g.valid(unit),"stale_notes")
            return {}
        self.check()
        require(args==[self.incoming] and self.envelope and
                self.g.valid(self.envelope) and
                launch.latest["responder"]["request"]==self.envelope["request"], "stale_draft")
        if op=="reply":
            return await self.compose_text(body)
        require(op=="complete" and not body and self.text, "wrong_hook")
        return await self.complete()

    async def compose_text(self,body):
        require(not self.text and self.parts and body==self.parts[0],"changed_primary")
        text = native.verified_body(body)
        await asyncio.to_thread(protect,self.c,(text,),conversation=True)
        self.text = hashed(text)
        await self.d.transition(self.id,("composing",),"composed", composed=self.j.clock(),
                                refs=[self.j.get("unit",self.envelope["request"]).ref],
                                body_hash=self.text)
        self.check()
        return {}

    async def complete(self):
        rows = await asyncio.to_thread(self.n.rows)
        matches = [(k,v) for k,v in enumerate(rows) if v.get("type")=="message" and
                   v.get("reply_to")==self.incoming]
        require(len(matches)==1, "delivery_binding")
        prior,row = matches[0]
        native.check_reply(row,self.ticket,self.incoming)
        require(hashed(row["content"])==self.text, "changed_reply")
        self.check()
        action=None
        if self.work:
            actions=[x for x in rows if x.get("type")=="action" and x.get("source")=="responder"
                     and x.get("trigger_step")==self.incoming]
            require(len(actions)==1 and actions[0].get("person")==self.ticket["address"]
                    and actions[0].get("request")==self.work,"handoff_binding")
            action=actions[0]
        await self.d.outbound.pace(self.check)
        self.delivery = self.j.clock()
        await self.d.transition(self.id,("composed",),"delivering", refs=[row["step_id"]],
                                out=row["step_id"],delivery=self.delivery)
        try:
            async with self.d.outbound.sending:
                result = await asyncio.to_thread(self._deliver,row,prior)
            status = {"simulated":"simulated", "delivered":"sent","skipped":"skipped",
                      "unconfirmed":"unknown","failed":"failed"}[result]
        except Exception:
            status = "unknown" if self.exchange.used else "skipped"
        notices = [s["step_id"] for s in await asyncio.to_thread(self.n.rows,"delivery")
                   if s.get("trigger_step")==row["step_id"]]
        if len(notices)!=1 and (status!="skipped" or self.exchange.used):
            status="unknown"
        await self.d.transition(self.id,("delivering",),status, refs=notices,
                                ended=self.j.clock(), outcome=status,
                                notice=notices[0] if len(notices)==1 else None)
        self.allow_notes = status in ACK
        if status=="unknown":
            self.d.outbound.blocked=True
            await self.g.control("force")
        if self.g.cfg.unified_agency and status=="skipped" and not self.exchange.used:
            # Settle the known non-delivery in the action ledger. No transport
            # submission used this exchange.
            return {}
        if not self.allow_notes:
            raise Rejected("send_incomplete")
        if action:
            await self.d.outbound.open(self,action,self.parts[0])
        elif len(self.parts)>1:
            # The first reply lease is closed. Each new part still needs
            # the original job's live execution budget.
            result=await self.d.outbound.group(self.envelope,"reply",self.parts[1:],self.data["version"],
                                               guard=self.tool_guard)
            if self.tool_guard and result.get("reason")=="tool_expired":
                require(result["parts"][-1:] == ["withheld"] and
                        all(s in ACK for s in result["parts"][:-1]),"partial_reply")
                return result
            require(len(result["parts"])==len(self.parts)-1 and
                    all(s in ACK for s in result["parts"]),"partial_reply")
        return {}

    async def close(self, launch, rc):
        record = self.j.get("reply",self.id).data
        s = record["state"]
        if self.g.cfg.unified_agency and (not self.lease or record["lease"]!=self.lease):
            return
        if s in DEAD:
            return
        state, reason = "failed","no_completion"
        if s=="delivering":
            state, reason = "unknown","delivery_interrupted"
        elif s in ("queued","composing","composed"):
            if not self.g.inbox.deps.valid({CONVERSATION:self.data["version"]}):
                state, reason = "dropped","superseded"
            elif s=="composing" and rc==0:
                decisions = [r for r in await asyncio.to_thread(self.n.rows,"observation")
                             if r.get("trigger_step")==self.incoming and r.get("source")=="responder"
                             and r.get("decision")=="no-reply"]
                unit = launch.latest.get("responder")
                if len(decisions)==1 and unit and self.g.valid(unit):
                    state, reason = "no_reply","explicit"
        await self.d.transition(self.id,(s,),state, reason=reason, ended=self.j.clock())
