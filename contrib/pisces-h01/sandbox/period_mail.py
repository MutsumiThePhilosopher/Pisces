"""Narrow bidirectional channel on an existing, inherited period socket.

The native controller is trusted to observe the log, validate the sandbox and
authorize a single finished message. The outer owner checks the actual provider
result, version and delivery key independently. No worker chooses an address.
"""
from __future__ import annotations

import asyncio
import os
import re
import threading

from pisces_h01.meter import OUTER_FRAME
from pisces_h01.codec import Fault, Rejected, fields, hashed, key, one, parse, require, uid
from pisces_h01.continuity.communication import CONVERSATION, literal, parse_product
from pisces_h01.continuity.journal import integer, uuid4
from . import slack_api as api, slack_gate as slack, slack_pair


def public_reason(error):
    reason=str(error)
    return reason if isinstance(error,(Fault,Rejected)) and re.fullmatch(
        "[a-z_]{1,48}",reason) else "mail_unavailable"


class Lease:
    def __init__(self, link, ticket, check):
        self.link,self.grant,self.check = link,ticket,check
        self.used=False

    def submit(self, packet):
        self.check()
        require(not self.used,"spent")
        self.used=True
        result=self.link.block("submit",packet=slack.envelope(packet,self.grant))
        return one(result,slack.OUTCOMES[:-1])


class Client:
    """Inside the controller. The only cross-thread entry is a fixed RPC on the owner loop."""
    def __init__(self, backend):
        self.b=backend
        self.loop=asyncio.get_running_loop()
        self.pending={}
        self.dm=None
        self.ingressing=None

    def check(self):
        require(self.b.gate.grant.paired_dm and self.b.mail is self and
                not self.b.closed and not self.b.gate.draining, "slack_disabled")

    async def rpc(self, method, **data):
        self.check()
        require(len(self.pending)<6,"mail_queue")
        ident=uuid4()
        future=self.loop.create_future()
        self.pending[ident]=future
        try:
            await self.b.io.send("mail",grant=self.b.gate.j.grant,epoch=self.b.gate.j.epoch,
                                 id=ident,method=method,fields=data)
            return await asyncio.wait_for(future,max(.001,min(85,self.b.gate.controls.left()/1000)))
        finally:
            self.pending.pop(ident,None)

    def block(self, method, **data):
        return asyncio.run_coroutine_threadsafe(self.rpc(method,**data),self.loop).result(87)

    async def accept(self, row):
        value=None
        try:
            await self.dm.ingest(row["ticket"],row["text"],row["occurred"],row["state"])
            value=self.dm.g.inbox.deps.version(CONVERSATION)
        finally:
            await self.b.io.send("mail.ack",id=row["id"],grant=row["grant"],epoch=row["epoch"],
                                 ticket=row["ticket"]["instance"],version=value)

    def receive(self, row):
        require(row["grant"]==self.b.gate.j.grant and row["epoch"]==self.b.gate.j.epoch,
                "mail_epoch")
        f=self.pending[uid(row["id"])]
        if row["op"]=="mail.input":
            require(self.ingressing is None or self.ingressing.done(),"inbound_sequence")
            self.dm.before_claim()
            self.ingressing=asyncio.create_task(self.accept(row))
        elif row.get("error"):
            f.set_exception(Rejected(row["error"]))
        else:
            require(row["op"]=="mail.result","mail_result")
            f.set_result(row["value"])

    async def poll(self):
        self.dm.polls+=1
        try:
            return await self.rpc("poll")
        finally:
            if self.ingressing:
                await self.ingressing
                self.ingressing=None

    def delay(self):
        # Skip the extra round trip if revoked. The operator enforces the actual spacing.
        return self.block("delay")

    def compose(self,ticket,request,check):
        require(self.block("claim",ticket=ticket,request=uid(request)) is True,"unclaimed")
        return Lease(self,ticket,check)

    def extra(self,intent,check):
        return Lease(self,self.block("extra",intent=intent),check)

    @property
    def limit(self):
        return self.b.gate.grant.web_reads

    def perform(self, job):
        return self.block("web",job=job)

    def lost(self):
        for f in self.pending.values():
            if not f.done():
                f.set_exception(Fault("mail_unavailable"))


def literal_parts(response, op, maximum):
    """Model output must be one complete literal proposal. No evaluated Bash output."""
    fence=chr(96)*3
    begin=fence+"bash\ncontinuity "+op+" <<'MESSAGE'\n"
    end="\nMESSAGE\n"+fence
    raw=response.strip()
    require(raw.startswith(begin) and raw.endswith(end),"message_format")
    text=raw[len(begin):-len(end)]
    require(raw==fence+"bash\n"+literal(op,text)+"\n"+fence,"message_format")
    return parse_product(text,maximum,reply=op=="reply")[0]


def proposal_parts(e, rec, op, maximum):
    """One explicit Bash proposal. Never accept a batch, stderr, stdout or evaluated text."""
    if not rec.tools:
        require(rec.response,"message_format")
        return literal_parts(rec.response,op,maximum)
    require(e["provider"]==rec.provider=="deepseek" and e["mode"]=="tools"
            and rec.response is None and len(rec.tools)==1,"literal_message")
    item=fields(rec.tools[0],("id","name","value"))
    require(item["name"]=="sandbox_job","literal_message")
    code=item["value"].removesuffix("\n")
    begin="continuity "+op+" <<'MESSAGE'\n"
    end="\nMESSAGE"
    require(code.startswith(begin) and code.endswith(end),"literal_message")
    body=code[len(begin):-len(end)]
    require(code==literal(op,body),"literal_message")
    return parse_product(body,maximum,reply=op=="reply")[0]


class Mailbox:
    """Operator only. Cost, inbox and delivery leases are independent of provider progress."""
    def __init__(self, authority, store):
        self.a,self.p,self.store=authority,authority.p,store
        self.g=authority.grant
        self.real=authority.p.real
        self.instance=self.p.info["instance"]
        require(self.g.paired_dm and self.g.purpose==("private" if self.real else "synthetic")
                and ((self.real and not os.geteuid() and store.root==slack_pair.ROOT and
                      store.rpc is api.https) or (not self.real and store.rpc is not api.https)),
                "dm_owner")
        self.loop=asyncio.get_running_loop()
        self.serial=threading.Lock()
        self.tasks={}
        self.epoch=authority.admission["epoch"]+1
        self.version=integer(authority.admission.get("conversation_version",0))
        self.reader,self.writer=slack.Inbox(),slack.Inbox()
        self.ack=self.latest=self.claimed=self.deferred=None
        self.event_receipt=None
        self.waiting={}
        self.inputs={}
        self.presented_first=None
        self.products={}
        self.leases={}
        self.following=set()
        self.initiatives=set()
        self.status={}
        self.confirmed={}
        self.previous={}
        self.polls=self.received=self.last_poll=0
        self.fault=self.unknown=False

    def permitted(self):
        self.a.controls.check("responder")
        require(not self.unknown and not self.a.draining and self.a.permitted() and
                not os.path.lexists(self.store.disabled),"slack_disabled")

    def current(self, version):
        self.permitted()
        if self.g.scheduling.unified_agency or self.g.event_dm:
            self.a.controls.check("monolith")
        require(version==self.version and not self.fault and self.ack is None and self.polls,
                "stale_message")

    async def arrived(self, ident, ticket, text, when, state):
        require(not self.ack,"inbound_sequence")
        self.ack=(ident,ticket["instance"],self.loop.create_future())
        try:
            await self.a.port.send("mail.input",id=ident,grant=self.g.id,epoch=self.epoch,
                                   ticket=ticket,text=text,occurred=when,state=state)
            version=await asyncio.wait_for(self.ack[2],45)
            # A durable receipt can precede the transport cursor. An ordinary
            # event owns no reply ticket, even on a repeated delivery. Match
            # all authenticated input fields, excluding the transient poll ID.
            receipt=hashed([ticket,text,when,state]) if self.g.event_dm else None
            require(integer(version,1)==self.version+1 or
                    (version==self.version and
                     (receipt==self.event_receipt if self.g.event_dm else ticket==self.latest)),
                    "inbound_version")
            segment=uid(state["segment"])
            self.event_receipt=receipt
            self.received+=int(version!=self.version)
            self.version=version
            self.waiting.pop(segment,None)
            self.inputs.pop(segment,None)
            if not self.g.event_dm and state["phase"] in ("final","edited"):
                self.waiting[segment]=ticket
                self.inputs[segment]=(state["revision"],hashed(text))
            self.latest=next(reversed(self.waiting.values()),None)
            self.claimed=self.deferred=None
        finally:
            self.ack=None

    def poll(self, ident):
        self.permitted()
        def durable(ticket,text,when,state):
            coro=self.arrived(ident,ticket,text,when,state)
            asyncio.run_coroutine_threadsafe(coro,self.loop).result(48)
            # Finish this before releasing mail_section. The last pulse may
            # still predate this input. No channel data or identifier here.
            slack_pair.atomic(self.p.path/"mail-edge",b"")
        ex=slack.Exchange(self.store,self.instance,self.permitted,real=self.real)
        self.polls+=1
        try:
            carry=getattr(self.p,"carry",{})
            active=None
            if "span" in carry:
                active=self.p.started
                start=carry["inbox_start"]
                require(carry["origin"]<=start<=active and self.p.clock()<carry["until"],
                        "period_stopped")
            else:
                start=carry.get("origin",self.p.started)
            item=ex.begin("reply",period_start=start,active_start=active,inbox=self.reader,
                          before_claim=self.permitted,durable=durable,revisions=True)
            self.last_poll=int(self.p.clock())
            self.fault=False
            return item[0]["instance"] if item else None
        except Exception as e:
            if str(e)!="cooldown":
                self.fault=True
            raise

    def verify_first(self,packet,rec,first):
        """Independently match the proposed turn to the paired ingress still pending."""
        e=packet.envelope
        require(self.presented_first==(e["request"],hashed(e)) and rec.remote_end and
                rec.harness_end and rec.usage and not rec.retries and rec.effort==e["effort"]
                and all(getattr(rec,k)==e[k] for k in
                        ("request","grant","epoch","generation","provider","model"))
                and e["grant"]==self.g.id and e["epoch"]==self.epoch,"unbound_product")
        raw=packet.validate(self.g.backends[e["provider"]])
        data=parse(raw["messages"][-1]["content"].split("\n",1)[1],OUTER_FRAME)
        matches=[x for x in data["deltas"] if x["id"]==first["source"]]
        offer=data["communication"]
        require(len(matches)==1 and offer.get("source")==first["source"]
                and offer.get("owner")=="monolith" and offer.get("operation")=="reply"
                and offer.get("version")==self.version,
                "reply_input")
        msg=matches[0]
        require(msg["source"]=="paired.dm" and msg["phase"] in ("final","edited")
                and self.waiting.get(msg["segment"])==self.latest
                and self.inputs.get(msg["segment"])==(msg["revision"],hashed(msg["content"])),
                "reply_input")

    def authorize(self, packet, rec):
        """Retain only the hashes of finished channel products, never text or reasoning."""
        e=packet.envelope
        permission=packet.manifest.get("communication")
        if not permission or rec.state!="completed" or not (rec.response or rec.tools):
            return
        op=permission["operation"]
        if self.g.event_dm and op!="share":
            return
        req=e["request"]
        version=permission["version"]
        if version!=self.version or packet.manifest["unshown_relevant"]:
            return
        try:
            self.current(version)
            if op=="reply" and self.g.scheduling.unified_agency:
                first=packet.manifest.get("first_reply")
                require(e["role"]=="monolith" and not self.claimed and self.latest and first
                        and first["ticket"]==self.latest["instance"]
                        and first["source"] in packet.manifest["shown"]
                        and e["readset"].get(CONVERSATION)==version,"unclaimed")
                self.verify_first(packet,rec,first)
                parts=proposal_parts(e,rec,op,self.g.reply_parts)
                if not parts:
                    # A verified NO_REPLY closes the group without a lease.
                    self.waiting.clear()
                    self.inputs.clear()
                    self.latest=self.presented_first=None
                    return
                group=key("outbound",self.g.id,req,op)
                ident=self.latest["instance"]
                work=False
            elif op=="reply":
                require(rec.response and not rec.tools and e["role"]=="responder"
                        and self.claimed==req and self.latest
                        and e["readset"].get(CONVERSATION)==version,"unclaimed")
                parts,work=parse_product(rec.response,self.g.reply_parts,reply=True,
                     defer=self.g.followups and packet.manifest.get("may_defer",False))
                if not parts:
                    return
                group=key("outbound",self.g.id,req,op)
                ident=self.latest["instance"]
            else:
                require(e["role"]=="monolith" and op in ("answer","share"),"wrong_role")
                self.a.controls.check("monolith")
                if op=="answer":
                    require(self.g.followups and self.deferred==e["thread"] and
                            e["readset"].get(CONVERSATION)==version,"unbound_followup")
                    group=key("followup",e["thread"])
                else:
                    require(self.g.permits_initiative(0) and not (
                        self.g.scheduling.unified_agency and self.waiting),"no_initiative")
                    group=key("outbound",self.g.id,req,op)
                parts=proposal_parts(e,rec,op,self.g.reply_parts)
                work=False
                ident=key("slack.part",group,1)
            self.products[req]=dict(digests=tuple(map(hashed,parts)),op=op,thread=e["thread"],
                          version=version,group=group,defer=bool(work),first=ident)
        except (Rejected,Fault):
            return

    def claim(self,ticket,request):
        require(not self.g.event_dm, "event_dm_scope")
        if (self.latest is None and not self.received and self.last_poll and
                ticket["instance"]==getattr(self.p,"carry",{}).get("unanswered")):
            # Only the verified unsent, unedited ticket may be re-authorized.
            # compose() below revalidates pairing and the actual outbound reservation.
            self.latest=slack.ticket(ticket,self.real)
        require(self.latest==ticket and not self.claimed,"unclaimed")
        if self.g.scheduling.unified_agency:
            product=self.products.get(request)
            require(self.presented_first and self.presented_first[0]==request and product and
                    product["op"]=="reply" and product["first"]==ticket["instance"]
                    and product["version"]==self.version,"no_product")
        version=self.version
        self.current(version)
        ex=slack.Exchange(self.store,self.instance,lambda:self.current(version),real=self.real)
        ex.compose(ticket,self.writer)
        self.claimed=uid(request)
        self.waiting.clear()
        self.inputs.clear()
        self.leases[ticket["instance"]]=(ex,request,1)
        return True

    def extra(self,intent):
        x=fields(intent,("id","group","index","request","version","thread","purpose","grant",
                         "epoch","total","digest"))
        req=uid(x["request"])
        require(req in self.products,"no_product")
        product=self.products[req]
        group=product["group"]
        op=product["op"]
        i=integer(x["index"],2 if op=="reply" else 1,len(product["digests"]))
        ident=key("slack.part",group,i)
        version=product["version"]
        self.current(version)
        require(x["id"]==ident and ident not in self.leases and
                x["total"]==len(product["digests"]) and x["epoch"]==self.epoch
                and x["digest"]==product["digests"][i-1] and x["grant"]==self.g.id and
                x["thread"]==product["thread"] and x["purpose"]==op and
                x["group"]==group and x["version"]==version,"changed_part")
        if i>1:
            prior=product["first"] if i==2 else key("slack.part",group,i-1)
            require(self.status.get(prior) in ("simulated","delivered") and
                    (op!="reply" or self.claimed==req),"unconfirmed_prior")
        elif op=="answer":
            require(self.g.followups and self.deferred==x["thread"] and group not in self.following,
                    "followup_spent")
            self.following.add(group)
        else:
            require(op=="share" and group not in self.initiatives
                    and self.g.permits_initiative(len(self.initiatives)),"initiative_spent")
            self.initiatives.add(group)
        ex=slack.Exchange(self.store,self.instance,lambda:self.current(version),real=self.real)
        ticket=ex.extra(ident,self.writer,initiative=i==1 and op=="share")
        self.leases[ident]=(ex,req,i)
        return ticket

    def submit(self,packet):
        ident=uid(packet["instance"])
        require(ident in self.leases and ident not in self.status,"not_reserved")
        ex,req,i=self.leases[ident]
        require(req in self.products,"no_product")
        product=self.products[req]
        self.current(product["version"])
        slack.envelope(packet,ex.grant)
        require(hashed(packet["body"])==product["digests"][i-1],"changed_message")
        self.p.record("mail-attempt-"+ident,dict(key=ident,request=req,purpose=product["op"],
                      index=i,out=uid(packet["out"]),grant=self.g.id,version=self.version))
        self.status[ident]="unconfirmed"
        try:
            status=ex.submit(packet)
            self.p.record("mail-receipt-"+ident,dict(key=ident,status=status,grant=self.g.id))
            self.status[ident]=status
            if status in ("delivered","simulated"):
                self.confirmed[packet["out"]]=(ident,product["digests"][i-1],product["op"],i)
            if product["defer"] and status in ("simulated","delivered"):
                self.deferred=key("question",self.g.id,ident)
            return status
        finally:
            self.unknown=self.status[ident]=="unconfirmed"

    def confirm_input(self,packet,wire):
        """Match the provider input to actual acknowledged Slack posts. Store no text."""
        from pisces_h01.continuity.providers.compat import render
        e=packet.envelope
        items={x["id"]:x for x in packet.manifest["included"] if x["kind"]=="paired_feedback"}
        self.presented_first=None
        first=self.g.scheduling.unified_agency and packet.manifest.get("first_reply")
        if not items and not first:
            return ()
        from pisces_h01.continuity.policy import MIXED
        require(e["role"]=="monolith" and self.g.policy_version in ("compat.2",MIXED),"input_scope")
        if e["provider"]=="deepseek":
            service=self.a.providers["deepseek"].service
            content=service.verified_input(e["request"],wire).split("\n",1)[1]
        else:
            instructions,data=render(packet,self.g,self.real)
            require(wire==hashed([instructions,data,e["model"],e["effort"]]),"wire_mismatch")
            content=parse(data,OUTER_FRAME)[-1]["content"].split("\n",1)[1]
        if first:
            last=packet.validate(self.g.backends[e["provider"]])["messages"][-1]
            require(last["role"]=="user" and last["content"]=="[Pisces continuity data]\n"+content,
                    "wire_mismatch")
        entries=parse(content,OUTER_FRAME)["paired_feedback"]["recent"] if items else ()
        matches=[]
        for x in entries:
            require(items[x["id"]]["hash"]==hashed(x),"paired_bytes")
            for part in x["parts"]:
                if "text" not in part:
                    continue
                post=self.confirmed.get(part["step"]) or self.previous.get(part["step"])
                require(post and post[1:]==(hashed(part["text"]),part["purpose"],part["index"])
                        and part["state"]==("sent" if self.real else "simulated"),"mail_echo_mismatch")
                matches.append(post[0])
        if first:
            self.presented_first=(e["request"],hashed(e))
        return tuple(dict.fromkeys(matches))

    def execute(self,ident,method,data):
        self.permitted()
        if method=="web":
            # Public lookups may take seconds. Never block the Slack reader on the network.
            fields(data,("job",))
            self.current(self.version)
            require(self.a.web and self.g.web_reads and not self.received,"private_period")
            from pisces_h01.continuity.policy import PublicGrant
            if type(self.g) is PublicGrant:
                from .web_gate import PairedReads
                require(type(self.a.web) is PairedReads and self.a.web.authority is self.a,
                        "public_handoff")
            return self.a.web.perform(data["job"])
        from .period_status import mail_section
        with self.serial,mail_section(self.p.path),self.store.locked():
            # The maintenance interlock may have closed while this call queued.
            require(not (self.p.path/"drain").exists(),"period_stopped")
            self.permitted()
            if method=="poll":
                fields(data,())
                return self.poll(ident)
            if method=="delay":
                fields(data,())
                path=self.store.root/"outbound"
                if not os.path.lexists(path):
                    return 0
                return max(0,3.05+self.store.read(path)["at"]-self.store.clock())
            if method=="claim":
                return self.claim(**fields(data,("ticket","request")))
            if method=="extra":
                return self.extra(**fields(data,("intent",)))
            require(method=="submit","mail_method")
            return self.submit(**fields(data,("packet",)))

    async def process(self,row):
        ident=row["id"]
        error=value=None
        try:
            value=await asyncio.to_thread(self.execute,ident,row["method"],row["fields"])
        except Exception as exc:
            error=public_reason(exc)
        await self.a.port.send("mail.result",grant=self.g.id,epoch=self.epoch,id=ident,
                               error=error,value=value)

    def receive(self,row):
        ident=uid(row["id"])
        require(row["grant"]==self.g.id and row["epoch"]==self.epoch,"mail_binding")
        if row["op"]=="mail.ack":
            fields(row,("id","grant","epoch","op","version","ticket"))
            require(self.ack and self.ack[:2]==(ident,row["ticket"]),"inbox_conflict")
            self.ack[2].set_result(row["version"])
            return
        fields(row,("id","grant","epoch","op","method","fields"))
        require(row["op"]=="mail" and ident not in self.tasks and len(self.tasks)<6,"mail_queue")
        self.tasks[ident]=asyncio.create_task(self.process(row))

    def clean(self):
        for ident,task in list(self.tasks.items()):
            if task.done():
                task.result()
                del self.tasks[ident]

    def audit(self):
        self.clean()
        require(not self.tasks and not self.ack,"mail_busy")
        return dict(version=self.version,polls=self.polls,received=self.received,
                    attempts=len(self.status),sent=list(self.status.values()).count("delivered"),
                    simulated=list(self.status.values()).count("simulated"),
                    unknown=self.unknown,fault=self.fault,proof=hashed(self.status))

    async def close(self):
        if self.ack and not self.ack[2].done():
            self.ack[2].set_exception(Fault("disconnect"))
        if self.tasks:
            await asyncio.gather(*self.tasks.values(),return_exceptions=True)
