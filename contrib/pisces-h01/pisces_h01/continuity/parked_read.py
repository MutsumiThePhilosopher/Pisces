"""Synthetic-only, one read-bound ordinary draft; not a second native dispatcher.

A physically executing typed local memory_read is the borrowed opportunity.
The draft has a normal Gateway permit/receipt but no effect authority and no
semantic presentation credit. The existing owner and provider remain unique.
"""
from dataclasses import dataclass
from threading import Event
from ..codec import require, Rejected
from .context import Invocation
from .journal import uuid4
from .sessions import session_key
from .threads import Threads

@dataclass
class Park:
    launch: object
    action: str
    action_ref: str
    unit: dict
    physical: Event
    used: bool = False

    def live(self, owner):
        h,g,j=owner.h,owner.g,owner.j
        try:
            action=j.get("action",self.action)
            runtime=j.get("runtime",j.grant)
            service=j.get("service",self.launch.segment)
            return bool(self.physical.is_set() and self.launch.host is h and
                        h.read_parks.get(self.action) is self and
                        owner.foreground and not owner.foreground.done() and owner.current and
                        owner.current[0]==self.launch.thread and
                        runtime and runtime.data["state"]=="admitted" and
                        runtime.data["subject"]==self.launch.thread and runtime.data["epoch"]==j.epoch and
                        service and service.data["state"]=="active" and service.data["thread"]==self.launch.thread and
                        service.data["owner"]==j.epoch and action and action.ref==self.action_ref and
                        action.data["state"]=="running" and action.data["attempts"]==1 and
                        action.data["capability"]=="memory_read" and action.data["request"]==self.unit["request"] and
                        action.data["epoch"]==j.epoch and action.data["grant"]==j.grant and
                        not action.data.get("effects") and g.valid(self.unit) and
                        not h.closed and not g.draining and not g.controls.status("monolith"))
        except (KeyError,AttributeError):
            return False

class ReadLoanAdmissionDeclined(Rejected):
    """Trusted pre-reservation decline: exact loan has no signed compute unit."""


# Closed local admission conditions only. Integrity errors and unknown results
# must reach the existing controller reconciliation path.
PRE_ADMISSION_DECLINES=frozenset(("park_ended","side_source_changed","side_common_changed","side_session_changed","drain_before_admission",
    "not_permitted","closed","stopped","queue_full","budget_exhausted","permit_unavailable",
    "stale_revision","time_margin","provider_exhausted","rate_limit","cost_reservation"))


def admitted_unit(gate,loan):
    # Segment is unique to this loan. Check signed coordinate independently
    # of the side_draft manifest so a mismatched proof cannot hide admission.
    return any(r.data["thread"]==loan.thread and r.data["segment"]==loan.segment
               and r.data["grant"]==gate.grant.id for r in gate.j.items("unit").values())


class ReadLoanRevoked(Rejected):
    """Only raised by the bound pre-writer side lease guard."""

def revocation_witness(activity):
    from .ledger import generation_binding
    return (activity.gate.active is activity and not activity.presented and
            getattr(activity,"read_loan",None) is not None and
            getattr(activity,"read_loan_revoked",None)==generation_binding(activity))

@dataclass(frozen=True)
class Loan:
    owner: object
    park: Park
    thread: str
    segment: str
    thread_ref: str
    work_ref: str
    runtime_ref: str
    contenders: tuple
    reason: str
    position: int
    common_board: str | None = None
    persist_draft: bool = False

    def proof(self):
        return dict(schema="pisces.parked_read_draft/1",parent=self.park.launch.segment,
                    parent_action=self.park.action_ref,runtime=self.runtime_ref,
                    borrower_thread=self.thread,borrower_segment=self.segment,
                    thread_ref=self.thread_ref,work_ref=self.work_ref,
                    decision=dict(contenders=list(self.contenders),reason=self.reason,position=self.position),
                    **({"common_board":self.common_board} if self.common_board else {}),
                    **({"persist_draft":True} if self.persist_draft else {}))

    def check(self,gate,*,invocation=None,envelope=None,manifest=None):
        owner=self.owner
        require(owner.g is gate and owner.side_loan is self and owner.parked_side and
                eligible(owner) and self.park.live(owner) and
                self.persist_draft is owner.persist_parked_draft,"park_ended")
        j=gate.j;t,w=Threads(j).get(self.thread);runtime=j.get("runtime",j.grant)
        require(runtime and runtime.ref==self.runtime_ref and t.ref==self.thread_ref and
                w.ref==self.work_ref and t.data["state"]=="runnable" and
                self.thread!=self.park.launch.thread,"side_source_changed")
        if self.common_board:
            from .common_workspace import live,in_scope
            from .peer_relay import ticket
            board=j.get("cursor","board")
            offer=ticket(j,self.thread)
            plan=gate.image_cognition._idle_state()[1].get("active") or {}
            require(in_scope(gate,t) and in_scope(gate,w) and board and board.ref==self.common_board and not (offer and offer.data["state"]=="offered")
                    and plan.get("thread")!=self.thread,"side_common_changed")
            if manifest is not None:
                parts=[p for p in manifest["included"] if p["kind"]=="image_workspace"]
                require(len(parts)==1 and parts[0].get("common_board")==self.common_board and
                        live(gate.compiler.workspace,envelope,parts[0]) and
                        not manifest.get("background_plan") and not manifest.get("peer_relay"),
                        "side_common_changed")
        if invocation is not None:
            require(not j.get("session",session_key(self.thread,"monolith")),"side_session_changed")
            require(invocation.thread==self.thread and invocation.segment==self.segment and
                    invocation.role=="monolith" and not invocation.prior_jobs and
                    not invocation.invalid_proposal and not invocation.retry_of,"side_binding")
        if envelope is not None:
            require(envelope["thread"]==self.thread and envelope["segment"]==self.segment and
                    envelope["role"]=="monolith" and envelope["provider"]=="deepseek" and
                    envelope["epoch"]==j.epoch and envelope["grant"]==j.grant and
                    envelope["revision"]==t.version and gate.inbox.deps.valid(envelope["readset"]),
                    "side_binding")

def eligible(owner):
    g,h=owner.g,owner.h
    # Deliberately limited to local simulated wire and fresh ordinary thread,
    # with no live service, paired DM or shared-controller routing. Image mode
    # has exactly one allowed case: the same-domain synthetic common board.
    from .native import Host
    native_local_mirror = (type(h) is Host and h.watcher is not None and not h.closed
                           and getattr(g.mirror,"__self__",None) is h
                           and getattr(g.mirror,"__func__",None) is Host.before)
    return (g.grant.purpose=="synthetic" and g.grant.primary=="deepseek" and
            not g.grant.paired_dm and not g.grant.auxiliary and not g.grant.web_reads and
            (not g.cfg.image_cognition or g.common_attention and not g.cfg.common_projection) and not g.cfg.shared_mind and not g.cfg.unified_agency and
            h.outer is None and (g.mirror is None or native_local_mirror) and
            g.grant.backends["deepseek"].mode=="tools" and
            all(getattr(p,"external",True) is False for p in g.providers.values()))

def select(owner):
    if not eligible(owner) or owner.side_task or owner.started>=owner.grant.rounds or not owner.g.controls.room("monolith") or owner.g.ledger.pending() or not owner.g.ledger.remaining():
        return None
    g,j=owner.g,owner.j
    if g.active or g.admitting or g.queue:
        return None
    park=next((p for p in owner.h.read_parks.values() if not p.used and p.live(owner)),None)
    if not park:return None
    tickets,_=owner.candidates()
    # A genuinely independent ordinary runnable thread, not responder or migration.
    ready=[r for r in tickets if r.thread!=park.launch.thread and
           not j.get("session",session_key(r.thread,"monolith"))]
    common=None
    if g.common_attention:
        from .common_workspace import eligible as card_eligible,in_scope
        from .peer_relay import ticket
        board=j.get("cursor","board")
        source=j.get("unit",park.unit["request"],required=True)
        a=[p for p in source.data["manifest"]["included"] if p["kind"]=="image_workspace"]
        # No new common election during A's read. Both consumers must be able
        # to use the existing exact signed selection under their own source scope.
        if not board or len(a)!=1 or a[0].get("common_board")!=board.ref:
            return None
        common=board.ref
        active=g.image_cognition._idle_state()[1].get("active") or {}
        def can_project(t):
            relay=ticket(j,t)
            thread,work=Threads(j).get(t)
            return (in_scope(g,thread) and in_scope(g,work) and active.get("thread")!=t and not (relay and relay.data["state"]=="offered")
                    and any(card_eligible(g.compiler.workspace,i,j.get("workspace",i),t,"monolith",{j._domain})
                            for i in board.data["selected"]))
        ready=[r for r in ready if can_project(r.thread)]
    if not ready:return None
    # Arbiter.decide refreshes candidate weights in-place. Preserve the
    # active A arbiter and signed foreground focus while selecting B.
    from .scheduler import Arbiter
    decision=Arbiter(owner.cfg,owner.arbiter.snapshot()).decide(ready)
    tid=decision["winner"]
    t,w=Threads(j).get(tid);rt=j.get("runtime",j.grant,required=True)
    loan=Loan(owner,park,tid,uuid4(),t.ref,w.ref,rt.ref,tuple(r.thread for r in ready),decision["reason"],decision["position"],common,owner.persist_parked_draft)
    park.used=True
    return loan

def invocation(loan):
    return Invocation("monolith",loan.thread,loan.segment,
        dict(system="Synthetic ordinary reflection. Return an inert local draft. No tools, communication or effects.",
             messages=[dict(role="user",content="Consider the current thread's available evidence and produce a draft for later review.")],
             max_output=min(1000,loan.owner.grant.receive)),sources=(loan.thread_ref,loan.work_ref))

def _draft_sources(j,deps,u,proof):
    from .scope import retired_steps
    m=u["manifest"];t=j.get("thread",u["thread"]);w=j.get("workset",u["thread"])
    if not (t and w and t.ref==proof["thread_ref"] and w.ref==proof["work_ref"]
            and t.data["state"]=="runnable" and not t.data["waiting"] and not j.get("migration",u["thread"])
            and set(m["domains"])=={"synthetic"} and not m["unshown_relevant"]
            and deps.valid(u["readset"]) and not set(m["refs"]).intersection(retired_steps(j))):
        return False
    for item in m["included"]:
        kind=item["kind"]
        if kind in ("native","horizon","workset","versions"):
            continue
        if kind=="delta":
            row=j.get("inbox",item["id"])
            if not row or row.ref not in item["refs"]:
                return False
            from ..codec import key
            o=row.data["observation"]
            head=j.get("stream",key("segment",o["source"],o["segment"]))
            if (not head or head.data["id"]!=item["id"] or head.data["revision"]!=o["revision"]
                    or head.data["phase"] in ("deleted","gap")):
                return False
        else:
            return False
    return True


def record_provisional(loan,row,receipt):
    from ..codec import hashed,key
    from .journal import change
    from .threads import prose,MATERIAL_LIMIT
    owner=loan.owner;g=owner.g;j=g.j
    with j._mutex:
        if owner.side_loan is not loan or owner.side_task is None or owner.side_task.cancelled():
            return False
        require(loan.persist_draft and owner.persist_parked_draft,"side_binding")
        urow=j.get("unit",receipt.request,required=True);u=urow.data;r=u["receipt"];proof=loan.proof()
        require(urow.ref==row.ref and u["manifest"].get("side_draft")==proof
                and u["thread"]==loan.thread and u["segment"]==loan.segment
                and u["grant"]==j.grant and u["epoch"]==j.epoch and receipt.wire()==r,"side_binding")
        if not (u["state"]=="completed" and u["accounting"]=="known" and u.get("presented") is not None
                and not u.get("cancel_at") and r["remote_end"] and r["harness_end"] and not receipt.tools
                and loan.park.live(owner) and g.valid(u,effect=False) and _draft_sources(j,g.inbox.deps,u,proof)):
            return False
        text=receipt.response
        require(r["result_hash"]==hashed([text,()]),"side_result_receipt")
        try:
            text=prose(text,MATERIAL_LIMIT)
        except Rejected:
            return False
        ident=key("parked-read-draft",loan.thread)
        data=dict(schema="pisces.parked-read-result/1",state="pending_unverified",thread=loan.thread,
                  grant=j.grant,epoch=j.epoch,unit=u["request"],unit_ref=urow.ref,
                  result_hash=r["result_hash"],draft=text)
        old=j.get("cursor",ident)
        if old and old.data.get("unit")==u["request"]:
            require(old.data==data,"side_binding")
            return True
        refs=[urow.ref,proof["thread_ref"],proof["work_ref"]]+([old.ref] if old else [])
        j.emit("runtime.checkpoint",[change("cursor",ident,old,data)],list(dict.fromkeys(refs)),
               dict(thread=loan.thread,side_result="pending_unverified"))
        return True


def project_draft(j,deps,tid,domains,cursor_id=None):
    from ..codec import hashed,key
    if j._domain!="synthetic" or set(domains)!={"synthetic"}:
        return None
    ident=key("parked-read-draft",tid)
    if cursor_id is not None and cursor_id!=ident:
        return None
    s=j.get("cursor",ident)
    if not s:
        return None
    d=s.data
    if not (d["schema"]=="pisces.parked-read-result/1" and d["thread"]==tid and
            d["state"]=="pending_unverified" and d["grant"]==j.grant and d["epoch"]==j.epoch
            and set(s.domains)=={"synthetic"}):
        return None
    row=j.get("unit",d["unit"]);u=row.data if row else {};proof=u.get("manifest",{}).get("side_draft",{})
    if not (row and row.ref==d["unit_ref"] and u["thread"]==tid and u["grant"]==j.grant
            and u["epoch"]==j.epoch and u["state"]=="completed" and u["accounting"]=="known"
            and u.get("presented") is not None and not u.get("cancel_at")
            and proof.get("persist_draft") is True
            and u["receipt"]["result_hash"]==d["result_hash"]==hashed([d["draft"],()])
            and _draft_sources(j,deps,u,proof)):
        return None
    return dict(status="pending_unverified",draft=d["draft"],source=dict(record=s.ref,unit=row.ref)),ident,[s.ref,row.ref],u["readset"]
