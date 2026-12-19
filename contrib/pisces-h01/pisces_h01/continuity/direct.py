"""Independent receipt and single-use delivery of paired, operator-initiated DMs.

The operator object never crosses into the native or Bash processes. A grant
enables a particular recipient, no initiative, channel, webhook or arbitrary API.
"""
from __future__ import annotations

import asyncio
import os
import threading

from sandbox import slack_api as api, slack_gate as slack, slack_native as native
from .inbox import Observation
from .journal import change, uuid4
from .threads import Threads
from .. import experience
from ..codec import Fault, Rejected, hashed, key, require, uid
from ..runtime import session
from ..store import value

CONVERSATION = "paired.conversation"
IN_FLIGHT = ("composing","composed","delivering")
DEAD = ("failed","dropped","unknown","no_reply","simulated","sent","skipped")


def origin(n, c, g, body):
    """Recover each durable stage before moving the Slack transport cursor."""
    with session(c) as r:
        r.drain()
        require(r.control.identity.name=="pisces" and r.cfg["identity_scope"]=="single_user" and
                not experience.quarantined(r.db), "inbox_scope")
        anchor = r.signal(native.transport(g)+".reply",g["address"],"reserved",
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
    def __init__(self, host, store, period_start, *, real=False, route=None, after_durable=None):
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
        self.allowed()
        require(type(real) is bool and self.g.grant.paired_dm and type(period_start) is int and
                self.c.cfg["identity_scope"]=="single_user" and self.n.name=="pisces" and
                not self.c.cfg["external_delivery_enabled"] and
                ((not real and self.store.rpc is not api.https and self.g.grant.purpose=="synthetic")
                 or (real and self.g.grant.purpose=="private" and self.store.rpc is api.https and
                     os.geteuid()==0 and self.store.root==slack.slack_pair.ROOT)), "dm_grant")
        self.thread = key("operator.private",self.c.root,self.j.instance)
        self.private = bool(any(v.data.get("grant")==self.j.grant
                                for v in self.j.items("reply").values()))
        self.error = None
        self.polls = 0
        self.pending_dm = False

    def allowed(self):
        self.g.controls.check("responder")
        require(self.g.grant.paired_dm and not os.path.lexists(self.store.disabled),
                "slack_disabled")

    def recent_focus(self, _):
        """A DM can inform current work. It is not itself a command to change that work."""
        focus = self.j.get("runtime",self.j.grant)
        prior = focus.data.get("subject") if focus else None
        ids = [job.thread for job in self.host.launches.values() if job.role=="monolith"]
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
        def durable(grant, text, when):
            fut = asyncio.run_coroutine_threadsafe(self.ingest(grant,text,when), loop)
            fut.result(timeout=max(1,min(60,self.g.controls.left()/1000)))
            if self.after_durable:
                self.after_durable()
        with self.serial, self.store.locked():
            self.allowed()
            self.polls += 1
            reader = slack.Exchange(self.store,self.j.instance,self.allowed,real=self.real)
            item = reader.begin("reply",period_start=self.start,inbox=self.reader,
                                before_claim=self.before_claim,durable=durable)
            return item[0]["instance"] if item else None

    async def poll(self):
        async with self.polling:
            try:
                result = await asyncio.to_thread(self._poll,asyncio.get_running_loop())
                self.error = None
                self.pending_dm = False
                if result or self.ready():
                    self.queued.set()
                return result
            except (Fault,Rejected) as e:
                if str(e)!="cooldown":
                    self.error = str(e)
                raise

    async def collect(self):
        """An absolute lower bound on each poll. Never page past a history gap."""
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

    async def ingest(self, ticket, text, when):
        self.allowed()
        grant = slack.ticket(ticket,self.real)
        ident = uid(grant["instance"])
        self.private = True
        threads, effects = self.route(grant["instance"])
        keys = tuple(dict.fromkeys([CONVERSATION,*effects]))
        deps = self.g.inbox.deps
        deps.begin(keys)
        # Never await model work or hold the H01 writer while authenticating a sender.
        try:
            if not self.j.get("thread", self.thread):
                await asyncio.to_thread(Threads(self.j).open, tid=self.thread)
            anchor, row = await asyncio.to_thread(origin,self.n,self.c,grant,api.safe_text(text))
            if self.g.compiler.workspace:
                self.g.compiler.workspace.associations[self.thread] = native.account(grant)
            if self.j.get("reply",ident):
                existing = self.j.get("reply",ident).data
                require(existing["incoming"]==row["step_id"] and existing["ticket"]==grant,
                        "cursor_mismatch")
                return ident
            obs = Observation("paired.dm",ident,1,when,text,
                "slack" if self.real else "synthetic",effects=keys,
                threads=tuple(dict.fromkeys([self.thread,*threads])),refs=(anchor,row["step_id"]))
            eid = await self.g.inbox.receive(obs)
            item = self.j.get("inbox",eid,required=True)
            async with self.change:
                data = dict(id=ident, grant=self.j.grant, epoch=self.j.epoch, thread=self.thread,
                            ticket=grant, anchor=anchor, incoming=row["step_id"], source=eid,
                            created=self.j.clock(), received=item.data["received"], state="queued",
                            version=deps.version(CONVERSATION), lease=None, ordinal=item.data["ordinal"])
                await asyncio.to_thread(self.j.emit,"reply.queued", [change("reply",ident,None,data)],
                    [anchor,row["step_id"],item.ref], dict(id=ident))
            self.host.wake.set()
            return ident
        finally:
            deps.end(keys)

    async def transition(self, ident, expected, state, *, refs=(), **details):
        async with self.change:
            row = self.j.get("reply",ident,required=True)
            require(row.data["state"] in expected and row.data["state"] not in DEAD, "reply_conflict")
            data = dict(row.data, state=state, updated=self.j.clock(), **details)
            event = {"simulated":"reconciled","skipped":"failed"}.get(state,state)
            return await asyncio.to_thread(self.j.emit, "reply."+event,
                     [change("reply",ident,row,data)], [row.ref,*refs],dict(id=ident, state=state))

    async def recover(self):
        """A past claim is neither delivery nor a reason to swallow a message."""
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
                await self.transition(ident,(x["state"],),"unknown" if posted else "queued",
                                      reason="prior_native_attempt" if posted else "claim_lost",
                                      lease=None)

    def ready(self):
        return sorted((r.data for r in self.j.items("reply").values()
                       if r.data["state"]=="queued" and r.data["grant"]==self.j.grant),
                      key=lambda r:r["ordinal"])

    async def respond(self):
        async with self.acting:
            self.allowed()
            require(not self.pending_dm and not self.error,"inbox_not_current")
            jobs = self.ready()
            if not jobs:
                return None
            for earlier in jobs[:-1]:
                await self.transition(earlier["id"],("queued",),"dropped", reason="grouped",
                                      grouped_into=jobs[-1]["id"])
            if not self.g.ledger.remaining():
                return None
            job = Reply(self,jobs[-1])
            incoming = [x for x in await asyncio.to_thread(self.n.rows,"message")
                        if x["step_id"]==job.incoming]
            require(len(incoming)==1, "inbound_missing")
            return await self.host.step(self.thread,reply=job, trigger=incoming[0],
                        dependencies=(CONVERSATION,),sources=(self.j.get("reply",job.id).ref,))

    async def serve(self):
        while not self.g.draining and not self.g.controls.status("responder") and self.g.ledger.remaining():
            self.queued.clear()
            if self.ready() and not self.pending_dm and not self.error:
                await self.respond()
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

    def check(self, role="responder"):
        self.d.allowed()
        self.g.controls.check(role)
        row = self.j.get("reply",self.id,required=True).data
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
        with self.d.serial,self.d.store.locked():
            self.check()
            e = slack.Exchange(self.d.store,self.j.instance,self.check,real=self.d.real)
            e.compose(self.ticket,self.d.writer)
            self.exchange = e
            self.check()
            return self.n.append("reply_claim", source="responder",trigger_step=self.incoming,
                                 content="Claimed current composition.")

    async def claim(self, packet):
        e = packet.envelope
        self.check(e["role"])
        if e["role"]=="notes":
            return
        require(e["role"]=="responder" and not self.lease and
                e["readset"].get(CONVERSATION)==self.data["version"] and
                not packet.manifest["unshown_relevant"] and
                self.data["source"] in packet.manifest["shown"], "reply_input")
        self.envelope, self.lease, self.compose = e,uuid4(),self.j.clock()
        await self.d.transition(self.id,("queued",),"composing", lease=self.lease,
                                unit=e["request"], claimed=self.compose)
        await asyncio.to_thread(self._begin)

    def _submit(self, packet):
        """The transport, not the model, fills the target and exchange id."""
        require(self.exchange and self.text and hashed(packet["body"])==self.text and
                packet["instance"]==self.id and packet["incoming"]==self.incoming, "changed_reply")
        with self.d.serial, self.d.store.locked():
            self.check()
            return self.exchange.submit(packet)

    def _deliver(self, row, prior):
        self.check()
        try:
            return native.dispatch(self.n,self.c,self.ticket,prior,self.data["anchor"],
                                   self.incoming,row,early=True,submit=self._submit)
        finally:
            # Even if the transport fails after local chat publication.
            with session(self.c) as r:
                r.drain()
                account = native.account(self.ticket)
                if value(r.db,"SELECT contact FROM accounts WHERE id=?",(account,)):
                    r.authority(dict(account=account,visible=True,contact=False,
                                     reason="Composition lease closed"))

    async def hook(self, launch, op, args, body):
        if op=="note":
            self.check("notes")
            unit = launch.latest.get("notes")
            require(not args and not body and unit and self.g.valid(unit), "stale_notes")
            return {}
        self.check()
        require(args==[self.incoming] and self.envelope and
                self.g.valid(self.envelope) and
                launch.latest["responder"]["request"]==self.envelope["request"], "stale_draft")
        if op=="reply":
            require(not self.text,"duplicate_reply")
            text = native.verified_body(body)
            await asyncio.to_thread(native.protect,self.c,text)
            self.text = hashed(text)
            await self.d.transition(self.id,("composing",),"composed", composed=self.j.clock(),
                                    refs=[self.j.get("unit",self.envelope["request"]).ref],
                                    body_hash=self.text)
            self.check()
            return {}
        require(op=="complete" and not body and self.text, "wrong_hook")
        rows = await asyncio.to_thread(self.n.rows)
        matches = [(k,v) for k,v in enumerate(rows) if v.get("type")=="message" and
                   v.get("reply_to")==self.incoming]
        require(len(matches)==1, "delivery_binding")
        prior,row = matches[0]
        native.check_reply(row,self.ticket,self.incoming)
        require(hashed(row["content"])==self.text, "changed_reply")
        self.check()
        self.delivery = self.j.clock()
        await self.d.transition(self.id,("composed",),"delivering", refs=[row["step_id"]],
                                out=row["step_id"],delivery=self.delivery)
        try:
            result = await asyncio.to_thread(self._deliver,row,prior)
            status = {"simulated":"simulated", "delivered":"sent","skipped":"skipped",
                      "unconfirmed":"unknown","failed":"failed"}[result]
        except Exception:
            status = "unknown"
        notices = [s["step_id"] for s in await asyncio.to_thread(self.n.rows,"delivery")
                   if s.get("trigger_step")==row["step_id"]]
        if len(notices)!=1:
            status="unknown"
        await self.d.transition(self.id,("delivering",),status, refs=notices,
                                ended=self.j.clock(), outcome=status)
        self.allow_notes = status in ("sent","simulated")
        if not self.allow_notes:
            raise Rejected("send_incomplete")
        return {}

    async def close(self, launch, rc):
        record = self.j.get("reply",self.id).data
        s = record["state"]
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
