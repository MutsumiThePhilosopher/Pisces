"""Single paired delivery owner for explicit replies, follow-ups and new conversations."""
from __future__ import annotations

import asyncio

from sandbox import slack_gate as slack, slack_native as native
from ..codec import Fault, Rejected, hashed, key, require
from ..runtime import session
from ..store import value
from .communication import ACK, CONVERSATION, initiative_used, parse_product, protect
from .journal import change
from .threads import Threads

OUTCOME = {"simulated":"simulated","delivered":"sent","unconfirmed":"unknown",
           "failed":"failed","skipped":"skipped"}


def revoke(c, ticket):
    with session(c) as r:
        r.drain()
        account = native.account(ticket)
        if value(r.db,"SELECT contact FROM accounts WHERE id=?",(account,)):
            r.authority(dict(account=account,visible=True,contact=False,reason="Post lease closed"))


class Outbound:
    def __init__(self, dm):
        self.d, self.g, self.j = dm,dm.g,dm.j
        self.n, self.c = dm.n,dm.c
        self.sending = asyncio.Lock()
        self.working = None
        self.blocked = False

    def ready(self):
        return [r.data for r in self.j.items("followup").values()
                if r.data["grant"]==self.j.grant and r.data["state"]=="queued"
                and self.j.get("thread",r.data["thread"])]

    def current(self, version):
        return not (self.d.pending_dm or self.d.error or self.blocked) and (
            self.g.inbox.deps.valid({CONVERSATION:version}))

    def check(self, u, op, version):
        self.d.allowed()
        require(not self.g.grant.event_dm or op=="share", "event_dm_scope")
        require(not self.g.draining and self.current(version) and self.g.valid(u),"stale_message")
        manifest = self.j.get("unit",u["request"],required=True).data["manifest"]
        actual = manifest.get("communication")
        require(actual==dict(operation=op,version=version) and self.g.grant.paired_dm,
                "no_correspondence")
        if op=="reply":
            require(u["role"]==("monolith" if self.g.cfg.unified_agency else "responder") and u["readset"].get(CONVERSATION)==version and
                    any(x.data.get("unit")==u["request"] and x.data["state"] in ACK
                        for x in self.j.items("reply").values()),"no_first_receipt")
        elif op=="answer":
            row=self.j.get("followup",u["thread"],required=True).data
            require(u["role"]=="monolith" and u["thread"]==self.working and
                    self.g.grant.followups and row["state"]=="running" and row["version"]==version
                    and row["grant"]==self.j.grant and row["epoch"]==self.j.epoch and
                    self.j.get("reply",row["reply"],required=True).data["state"] in ACK and
                    u["readset"].get(CONVERSATION)==version,"no_handoff")
        else:
            require(op=="share" and u["role"]=="monolith" and self.g.grant.permits_initiative(0)
                    and self.d.polls and not self.d.ready() and not self.d.acting.locked()
                    and not self.working and not self.ready() and
                    not self.j.get("followup",u["thread"]), "initiative_suspended")

    def proposed_reply(self,u,version):
        from .communication import pending
        self.d.allowed()
        require(self.g.cfg.unified_agency and u["role"]=="monolith" and self.current(version)
                and not self.g.draining and self.g.valid(u) and u["readset"].get(CONVERSATION)==version,
                "stale_message")
        job=pending(self.j,u["thread"],version)
        unit=self.j.get("unit",u["request"],required=True).data
        require(unit["presented"] and unit["accounting"]=="known" and
                unit["receipt"]["remote_end"] and unit["receipt"]["harness_end"],"unbound_product")
        m=unit["manifest"]
        require(job and m.get("communication")==dict(operation="reply",version=version)
                and m.get("first_reply")==dict(ticket=job.data["id"],source=job.data["source"])
                and not m["unshown_relevant"] and job.data["source"] in m["shown"],"reply_input")
        return job.data

    async def first(self,u,parts,version,guard):
        from .direct import Reply
        async with self.d.acting:
            job=Reply(self.d,self.proposed_reply(u,version))
            outcome=await job.first(u,parts,guard)
            state=self.j.get("reply",job.id).data["state"]
            tail=sorted((p.data["index"],p.data["state"]) for p in self.j.items("part").values()
                        if p.data["request"]==u["request"] and p.data["purpose"]=="reply")
            delivered=[state]+[s for _,s in tail]
            if outcome and outcome.get("reason")=="tool_expired":
                require(state in ACK and len(delivered)<len(parts)
                        and tail==list(enumerate(outcome["parts"][:-1],2)),"partial_reply")
                return dict(purpose="reply",parts=delivered+["withheld"],simulation=not self.d.real,
                            requested=len(parts),reason="tool_expired")
            return dict(purpose="reply",parts=delivered,simulation=not self.d.real)

    def product(self, u, op, text):
        version = u["manifest"].get("communication",{}).get("version")
        if op=="reply":
            self.proposed_reply(u,version)
            return parse_product(text,self.g.grant.reply_parts,reply=True)[0],version
        self.check(u,op,version)
        parts,_ = parse_product(text,self.g.grant.reply_parts)
        return parts,version

    def delay(self):
        if self.d.link:
            return self.d.link.delay()
        path = self.d.store.root/"outbound"
        if not path.exists():
            return 0
        return max(0,3.05+self.d.store.read(path)["at"]-self.d.store.clock())

    async def pace(self, check):
        # Polling, projection and inference stay live while a post waits for its turn.
        for _ in range(45):
            check()
            delay = await asyncio.to_thread(self.delay)
            if delay<=0:
                return
            try:
                await asyncio.wait_for(self.g.drain_requested.wait(),min(.1,delay))
                break
            except TimeoutError:
                pass
        raise Rejected("outbound_cooldown")

    def _local(self, intent, check):
        with self.d.serial,self.d.store.locked():
            check()
            ex = slack.Exchange(self.d.store,self.j.instance,check,real=self.d.real)
            ex.extra(intent["id"],self.d.writer,initiative=intent["purpose"]=="share"
                     and intent["index"]==1)
        return ex

    def _post(self, intent, text, check, proof):
        check()
        if self.d.link:
            ex = self.d.link.extra(intent,check)
        else:
            ex = self._local(intent,check)
        ticket = slack.ticket(ex.grant,self.d.real)
        require(ticket["instance"]==intent["id"] and ticket["kind"]=="note","part_scope")
        def submit(packet):
            check()
            require(packet["instance"]==intent["id"] and hashed(packet["body"])==intent["digest"]
                    and not packet["incoming"] and packet["out"]==proof["out"],"changed_message")
            if self.d.link:
                return ex.submit(packet)
            with self.d.serial,self.d.store.locked():
                check()
                return ex.submit(packet)
        with session(self.c) as r:
            anchor = native.at_root(r,ticket)
        check()
        prior = len(self.n.rows())
        self.n.call("chat","send","--to",ticket["address"],data=text)
        row, = [x for x in self.n.rows()[prior:] if x["type"]=="message" and x.get("from")==self.n.name]
        require(row["content"]==text,"changed_message")
        proof["out"] = row["step_id"]
        try:
            status = native.dispatch(self.n,self.c,ticket,prior,anchor,None,row,
                                     early=True,submit=submit,extra=check,
                                     conversation=intent["purpose"] in ("reply","answer"))
            notice, = [x for x in self.n.rows("delivery") if x.get("trigger_step")==row["step_id"]]
            proof["notice"] = notice["step_id"]
            return OUTCOME[status]
        finally:
            revoke(self.c,ticket)

    async def part(self, intent, text, check, refs, post_check):
        ident = intent["id"]
        check()
        require(not self.j.get("part",ident),"part_spent")
        await asyncio.to_thread(self.j.emit,"part.reserved",[
            change("part",ident,None,dict(intent,state="reserved",at=self.j.clock()))],
            refs,dict(purpose=intent["purpose"],index=intent["index"]))
        proof = {}
        state,reason = "unknown","receipt_missing"
        def dispatch():
            # A slow reservation cannot admit an expired tool. After admission
            # only this exact part runs under the operator's bounded Slack lease.
            check()
            return self._post(intent,text,post_check,proof)
        try:
            state = await asyncio.to_thread(dispatch)
            reason = None
        except (Rejected,Fault) as e:
            if not proof:
                state,reason="skipped",str(e)
        except Exception:
            if not proof:
                state,reason="failed","before_submission"
        if state=="unknown":
            self.blocked=True
        row = self.j.get("part",ident,required=True)
        ref = await asyncio.to_thread(self.j.emit,"part.terminal",[
            change("part",ident,row,dict(row.data,**proof,state=state,reason=reason,ended=self.j.clock()))],
            [row.ref,*proof.values()],dict(index=intent["index"],state=state))
        if self.blocked:
            await self.g.control("force")
        return state,ref,reason

    async def group(self, u, op, parts, version, *, job=None, guard=None):
        require((op=="reply" and job is None and
                 ((guard is not None and self.g.cfg.unified_agency and u["role"]=="monolith")
                  or (guard is None and not self.g.cfg.unified_agency and u["role"]=="responder"))) or
                (op in ("share","answer") and guard is None and job is not None and job.u is u and
                 job.product==(op,parts,version)), "part_scope")
        def check():
            if guard is not None:
                guard()
            if job is not None:
                job.check()
            self.check(u,op,version)
        def post_check():
            if guard is not None:
                guard()
            if job is not None:
                job.check_admitted_post()
            self.check(u,op,version)
        if op=="answer":
            group=key("followup",u["thread"])
        else:
            group=key("outbound",self.j.grant,u["request"],op)
        start=2 if op=="reply" else 1
        require(parts and len(parts)+start-1<=self.g.grant.reply_parts,"message_parts")
        statuses=[]
        reason=None
        refs=[self.j.get("unit",u["request"],required=True).ref]
        async with self.sending:
            try:
                check()
                require(not self.j.get("part",key("slack.part",group,start)),"group_spent")
                if op=="share":
                    require(self.g.grant.permits_initiative(initiative_used(self.j)),"initiative_spent")
                if op=="answer":
                    refs.append(self.j.get("followup",u["thread"]).ref)
                try:
                    await asyncio.to_thread(protect,self.c,parts,conversation=op in ("reply","answer"))
                except FileNotFoundError:
                    # No part has been reserved or submitted. A missing
                    # source blocks this post without making delivery uncertain.
                    raise Rejected("outbound_source_unavailable") from None
                for index,text in enumerate(parts,start=start):
                    await self.pace(check)
                    ident=key("slack.part",group,index)
                    intent=dict(id=ident,group=group,index=index,request=u["request"],version=version,
                        thread=u["thread"],purpose=op,grant=self.j.grant,epoch=self.j.epoch,
                        total=len(parts)+start-1,digest=hashed(text))
                    state,ref,reason = await self.part(intent,text,check,refs,post_check)
                    statuses.append(state)
                    refs=[ref]
                    if state not in ACK:
                        break
            except (Rejected,Fault) as exc:
                reason=str(exc)
                statuses.append("withheld")
        result=dict(purpose=op,parts=statuses,requested=len(parts),
                    confirmed=sum(s=="sent" for s in statuses),simulation=not self.d.real)
        if reason in ("cooldown","outbound_cooldown","tool_expired","stale_message",
                      "initiative_suspended","job_cancelled","outbound_source_unavailable"):
            result["reason"]=reason
        return result

    async def open(self, reply, action, initial):
        data = reply.data
        tid = key("question",self.j.grant,reply.id)
        require(self.g.grant.followups and self.current(data["version"]),"stale_handoff")
        previous=self.j.get("reply",reply.id,required=True)
        require(previous.data["state"] in ACK and not self.j.get("followup",tid),"handoff_spent")
        source=self.j.get("inbox",data["source"],required=True)
        refs=[previous.ref,source.ref,action["step_id"],data["incoming"],previous.data["out"]]
        item=dict(thread=tid,grant=self.j.grant,epoch=self.j.epoch,reply=reply.id,
                  version=data["version"],trigger=action["step_id"],state="queued",at=self.j.clock())
        # Even a crash between these two writes must never turn a question into
        # an independent autonomous slot. Its permission expires with this owner.
        await asyncio.to_thread(self.j.emit,"followup.opened",[
            change("followup",tid,None,item)], refs,dict(state="queued"))
        delta=dict(goal=action["request"],note="Original message\n"+source.data["observation"]["content"]
                   +"\nInitial response\n"+initial)
        await asyncio.to_thread(Threads(self.j).open,"Paired follow-up",delta=delta,
                                tid=tid,parents=[self.d.thread],refs=refs)
        self.d.queued.set()
        self.d.outbound_event.set()
        self.d.host.wake.set()

    async def move(self, tid, state, reason=None):
        old=self.j.get("followup",tid,required=True)
        require(old.data["state"] in ("queued","running"),"handoff_terminal")
        data=dict(old.data,state=state,reason=reason,changed=self.j.clock())
        await asyncio.to_thread(self.j.emit,"followup."+("running" if state=="running" else "closed"),
                      [change("followup",tid,old,data)], [old.ref],dict(state=state))
        if state!="running":
            origin=self.j.get("reply",data["reply"],required=True).data["incoming"]
            await asyncio.to_thread(self.n.append,"observation",source="responder",resolves=origin,
                trigger_step=origin,content="Follow-up disposition: "+state+". No automatic resend.")

    async def follow(self):
        """One independent native research stretch, interruptible at normal model boundaries."""
        jobs=self.ready()
        if not jobs or self.d.ready() or self.working or self.d.pending_dm:
            return
        job=jobs[0]
        tid=job["thread"]
        if not self.current(job["version"]):
            await self.move(tid,"superseded")
            return
        self.d.allowed()
        if (self.g.controls.status("monolith") or not self.g.controls.room("monolith")
                or not self.g.ledger.remaining()):
            await self.move(tid,"unavailable")
            return
        self.working=tid
        try:
            await self.move(tid,"running")
            action, = [x for x in await asyncio.to_thread(self.n.rows,"action")
                        if x["step_id"]==job["trigger"]]
            result=await self.d.host.step(tid,trigger=action,dependencies=(CONVERSATION,),
                               sources=(self.j.get("followup",tid).ref,job["trigger"]))
            receipts=[r.data for r in self.j.items("part").values() if r.data["thread"]==tid]
            state="unanswered" if self.current(job["version"]) else "superseded"
            if receipts:
                state="partial"
                if any(x["state"]=="unknown" for x in receipts):
                    state="unknown"
                elif len(receipts)==receipts[0]["total"] and all(x["state"] in ACK for x in receipts):
                    state="sent" if self.d.real else "simulated"
            await self.move(tid,state,result.finish)
            return result
        finally:
            self.working=None
            self.d.queued.set()
            self.d.host.wake.set()
