"""The foreground owner inside the existing grant. No resident daemon, no auto-renewal.

This is the policy layer of Connected's v2 execution, not a second agent.
Only Headlong steps can run, via Host and the existing dispatcher. Between
opportunities the controller waits on real input, job termination, operator
state and the next resource/forecast deadline. No mock-time flag in the CLI.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from functools import cache

from .. import boundary, experience, soma
from ..codec import Fault, Rejected, hashed, key, require
from ..runtime import session
from ..store import value
from .journal import INLINE_REFS, change, replay
from .ledger import quarantined
from .communication import CONVERSATION
from .scheduler import Arbiter, Ready, Scheduling
from .policy import MIXED, NativeSelectionDeclined, ScopedNativeEntryDeclined, ScopedProjectionDeclined
from .sessions import session_key
from .threads import Threads


def correspondence(j):
    return key("operator.private",j.control.root,j.instance)


def _unsettled(kind, data):
    if kind == "unit":
        if data["state"] == "quarantined":
            return not quarantined(data)
        return data["accounting"] not in ("known", "withdrawn", "not_submitted") or data["state"] == "unknown"
    if kind == "action":
        return bool(data.get("partial") or data.get("pending") or
                    data["state"] in ("running", "dispatching", "cancelling", "unknown"))
    return kind in ("reply", "part") and data["state"] == "unknown"


def needs_reconciliation(j):
    """Between launches, only unsettled authority can turn a local error into a stop."""
    with j._mutex:
        return any(_unsettled(kind, row.data) for (kind, _), row in j.records.items())


def _review_at_close(j, held):
    """Summarize the interlock and retain only current, same-domain references."""
    counts, refs = Counter(), {}
    for (kind, ident), row in j.records.items():
        if not (_unsettled(kind, row.data) or kind == "unit" and ident in held):
            continue
        counts[kind] += 1
        if len(refs) >= INLINE_REFS - 1:
            continue
        event = j.events[row.ref]
        if ((event["boot"], event["epoch"], event["grant"]) == (j.boot, j.epoch, j.grant)
                and set(row.domains) == {j._domain}):
            refs[row.ref] = None
    if not counts:
        return {}, []
    return dict(operator_review=dict(kind="reconcile_unsettled_receipts", counts=dict(counts),
                                     linked=len(refs))), list(refs)


def ordinary(j, now):
    """Ignore the dedicated conversation thread, open effects and frozen transfers."""
    direct = correspondence(j)
    effects = {r.data["thread"] for r in j.items("action").values()
               if r.data["state"] not in ("finished","rejected","cancelled","failed")}
    for tid,t in j.items("thread").items():
        frozen = j.get("migration",tid)
        if (t.data["state"]!="runnable" or t.data["waiting"] or tid==direct or tid in effects
                or j.get("followup",tid)
                or frozen and frozen.data["state"]=="prepared"
                or t.data.get("eligible_at") and now<t.data["eligible_at"]):
            continue
        yield tid


def deferred_threads(j, cfg):
    if not cfg.image_cognition:
        return set()
    row = j.get("cursor", key("image-dmn", j.control.root))
    return {item["thread"] for item in row.data.get("deferred", ())} if row else set()


def shadow(control, *, now, cfg=Scheduling()):
    """Pure read of a stopped snapshot. No writer, opener, credential, socket or step."""
    j = replay(control)
    from sandbox.continuity_vault import unsettled
    pending = unsettled(j)
    offered = list(ordinary(j,now))
    deferred = deferred_threads(j, cfg)
    ready = [Ready(tid, deferred=tid in deferred) for tid in offered[:cfg.queue]]
    prior = j.get("focus","period")
    policy=Arbiter(cfg).snapshot()["policy"]
    arbiter = Arbiter(cfg, prior.data if prior and prior.data.get("policy")==policy else None)
    selection = arbiter.decide(ready)
    eligible = not any(pending.values())
    return dict(mode="shadow", at=now, steps=j.cursor, epoch=j.epoch, state=j.checksum(),
                tasks=len(ready), overflow=max(0,len(offered)-len(ready)),
                threads=dict(Counter(x.data["state"] for x in j.items("thread").values())),
                queued=sum(x.data["state"]=="queued" for x in j.items("reply").values()),
                pending={k:len(v) for k,v in pending.items()}, may_start=False,
                proposed=selection["winner"] if eligible else None,
                reason=selection["reason"] if eligible else "reconcile",
                would_explore=eligible and not ready and cfg.exploration,
                compute=0, actions=0, deliveries=0, mutations=0)


def measure(j, tid):
    """Fingerprints bound repetition. Change alone is never evidence of semantic novelty."""
    t,w=Threads(j).get(tid)
    return hashed([t.data["topic"],t.data["entities"],t.data["goal"],
                   t.data["next_action"],w.data["material"]])


def maintenance(j, cfg, controls, cwm_mapping=None, *, owner=None, basis=None):
    """Trusted real observations. Neither an elapsed timer nor silence creates coverage."""
    controls.check_projection()
    with session(j.control,now=j.clock) as r:
        r.allowance = r.cfg["work_items_per_cycle"]
        advanced=r.sync(cfg.batch)
        if not advanced:
            return dict(backlog=True,deadline=None,watermark=value(r.db,"SELECT n FROM cursor"))
        require(not experience.quarantined(r.db),"identity_quarantined")
        controls.check_projection()
        soma.sample(r, owner=(j.boot, j.epoch, j.grant) if cfg.self_model else None)
        captured=boundary.probe_pending(r, capture_object=cwm_mapping.object) if cwm_mapping is not None else boundary.probe_pending(r)
        r.tick()
        deadline=value(r.db,"SELECT min(p.deadline) FROM predictions p JOIN decisions d "
                       "ON d.prediction=p.id WHERE d.status='pending' AND p.deadline>?",(r.now(),))
        result=dict(backlog=False,deadline=deadline,watermark=value(r.db,"SELECT n FROM cursor"))
        if cwm_mapping is not None:
            from .cwm_observer_producer import select_maintenance_refs
            result["cwm_actual_refs"]=select_maintenance_refs(r,cwm_mapping,captured)
        elif owner is not None and basis is not None:
            from .cwm_sources import prepare
            result["cwm_plan"] = prepare(r, owner, basis)
            result["watermark"] = value(r.db, "SELECT n FROM cursor")
        return result


def _settled_local_command_failure(gate, stretch, service, units):
    """Only this proven effect-free failure may release the slice and continue."""
    j, seal = gate.j, service.data
    if (stretch.finish!="failed" or stretch.role!="monolith" or not stretch.run
            or gate.controls.status("monolith") or gate.ledger.pending()
            or seal["state"]!="closed" or seal["owner"]!=j.epoch or seal["reason"]!="failed"
            or seal["segment"]!=stretch.id or seal["thread"]!=stretch.thread
            or seal["role"]!=stretch.role or seal["run"]!=stretch.run
            or seal["errors"] or stretch.errors or seal["units"]!=stretch.units or seal["jobs"]!=stretch.jobs
            or type(seal.get("code")) is not int or not 0 < seal["code"] < 124
            or not units or not stretch.jobs):
        return False
    admissible=set()
    for unit in units:
        receipt=unit.get("receipt") or {}
        if (unit["role"]!="monolith" or unit["thread"]!=stretch.thread
                or unit["epoch"]!=j.epoch or unit["grant"]!=j.grant
                or unit["segment"]!=stretch.id or unit["state"]!="completed"
                or unit["accounting"]!="known" or unit.get("presented") is None
                or receipt.get("harness_end") is not True or receipt.get("remote_end") is not True
                or unit["manifest"].get("first_reply") or unit["manifest"].get("side_draft")
                or unit["manifest"].get("read_test")):
            return False
        admissible.add(unit["request"])
    for job in stretch.jobs:
        row=j.get("action",job)
        if not row:
            return False
        d=row.data
        if (d["request"] not in admissible or d["thread"]!=stretch.thread
                or d["role"]!="monolith" or d["run"]!=stretch.run
                or d["epoch"]!=j.epoch or d["grant"]!=j.grant
                or d["state"]!="failed" or d["reason"]!="command_error"
                or type(d.get("rc")) is not int or not 0 < d["rc"] < 124
                or d.get("attempts")!=1 or d.get("started") is None
                or not d.get("result") or d.get("pending") or d.get("partial") or d["effects"]):
            return False
    return True


def _completion_reason(initial,explicit):
    """Keep the initiating integrity/guard diagnosis alongside enforcement."""
    if initial in ("controller_error","operator_stop","control_unavailable"):
        return initial
    return explicit or initial


def _mailbox_reader(owner):
    """Observe ready mail once per synchronous decision; not held-effect authority."""
    return cache(lambda:owner.dm.ready() if owner.dm else ())


class Cognition:
    """One lifetime per new operator grant. No implicit recovery of effects or payment."""
    def __init__(self, host, *, direct=None, notify=None, wait=None, displayed=None, parked_side=False,
                 persist_parked_draft=False, ni5_trial=None, budget_stop=None):
        self.h, self.g = host, host.g
        self.j, self.cfg = self.g.j, self.g.cfg
        self.dm, self.notify, self.displayed = direct, notify, displayed
        self.controls, self.grant = self.g.controls,self.g.grant
        self.budget_stop = budget_stop
        self.board = self.g.compiler.workspace
        self.cwm_observer_mapping=None  # trusted owner opt-in only; not actor/config JSON
        self.ni5_audit = None
        self.last_regulation = None
        self.pauses = self.wait_for_event if wait is None else wait
        require(self.board and self.grant.mode=="active" and
                self.grant.paired_dm==(direct is not None) and
                (not direct or direct.host is host) and
                (wait is None or self.grant.purpose=="synthetic"),"period_configuration")
        if ni5_trial is not None:
            from .ni5_shadow import Audit
            self.ni5_audit = Audit(self.g, ni5_trial)
        self.until_rest = self.next_tick = self.controls.monotonic()
        self.next_open = self.until_rest
        self.current = None
        self.started = self.ended = self.opened = 0
        self.foreground = self.projection = None
        self.inputs = self.collecting = self.delivering = self.research = None
        prior = self.j.get("focus","period")
        previous = prior.data if prior and prior.data.get("policy")==Arbiter(self.cfg).snapshot()["policy"] else None
        self.arbiter = Arbiter(self.cfg, previous)
        self.failures = []
        self.mail_version=None
        self.last_exploration=self.revisits=self.comparisons=0
        # Joined mode uses the common election for background opportunities.
        # Do not enable the separate reflection board or count it twice.
        self.can_revisit=self.g.reflections or self.grant.research_inbox
        self.previous = host.authorize
        self.done = None
        self.last_view = None
        self.frontier = 0
        self.parked_side=parked_side
        self.persist_parked_draft=persist_parked_draft
        require(type(persist_parked_draft) is bool and
                (not persist_parked_draft or parked_side and not self.g.common_attention and
                 not self.cfg.image_cognition and self.j._domain=="synthetic"),"side_scope")
        self.side_task=self.side_loan=None
        if parked_side:
            from .parked_read import eligible
            require(eligible(self),"side_scope")
            host.parked_read_enabled=True

    def authorize(self, thread, role):
        if self.previous:
            self.previous(thread,role)
        if role in ("responder","notes"):
            require(self.dm and not self.grant.event_dm and thread==self.dm.thread,"unpaired")
        else:
            require(self.foreground is not None and self.current and thread==self.current[0]
                    or self.dm and thread==self.dm.outbound.working
                    and self.grant.followups and role in ("monolith","recap"),
                    "no_autonomous_lease")

    @property
    def flash_exploration(self):
        # Once actually launched, the original signed routing marker is the
        # source of truth. A merely admitted or abandoned lease is not a launch.
        runtime=self.j.get("runtime",self.grant.id) if self.started else None
        return runtime.data.get("flash_exploration") if runtime else None

    def status(self):
        active = self.g.active
        now = self.controls.monotonic()
        code = self.controls.status()
        if self.done or code:
            # An explicit owner revocation outranks a previously selected
            # graceful end. Natural clock expiration preserves its earlier
            # completed local disposition once shutdown has finished.
            phase = _completion_reason(self.done,self.controls.reason) or code
        elif self.g.draining:
            phase = "draining"
        elif active:
            phase = "cancelling" if active.stopped else ("provider" if active.presented else "submitting")
        elif self.h.broker.running:
            phase = "tool"
        elif self.foreground or self.h.launches:
            phase = "native"
        elif self.until_rest>now:
            phase = "rest"
        else:
            phase = "waiting"
        unheard=sum(r.data["grant"]==self.grant.id and r.data.get("reason")=="grant_ended_before_composition"
                    for r in self.j.items("reply").values()) if self.dm else 0
        return dict(phase=phase, control_reason=self.controls.reason or code,
                    grant=self.grant.id, epoch=self.j.epoch,unanswered=unheard,
                    **(dict(nominations=self.board.nominees,reflections=self.revisits,
                            comparisons=self.comparisons) if self.can_revisit else {}),
                    controller_ms=self.controls.left(), rest_ms=max(0,int((self.until_rest-now)*1000)),
                    started=self.started, ended=self.ended, exploratory=self.opened,
                    role=active.e["role"] if active else None, mailbox=self.dm.mailbox_count() if self.dm else 0,
                    inflight=int(active is not None), tools=len(self.h.broker.running),
                    queued=len(self.g.queue), projection=self.frontier, computing=bool(active and
                        active.presented and not active.terminal and not active.stopped),
                    remaining=self.g.ledger.remaining(), failures=list(self.failures))

    async def wait_for_event(self, seconds):
        signal=self.h.wake
        if not signal.is_set():
            try:
                await asyncio.wait_for(signal.wait(),timeout=max(.001,seconds))
            except TimeoutError:
                pass
        signal.clear()

    async def route(self, ident, record):
        obs = record.data["observation"]
        from .cwm_scope import OBSERVER, REPORT
        if obs["source"] in (OBSERVER, REPORT) or not self.g.inbox.visible(record):
            # Internal receipts refresh the existing board. They are not
            # new linked input for the author.
            self.h.wake.set()
            return
        if obs["phase"] not in ("final", "edited") or not self.g.inbox.is_current(ident, record):
            self.h.wake.set()
            return
        if obs["threads"] and self.g.inbox.pending_revision(record):
            return False
        if obs["source"]!="paired.dm" and self.g.image_cognition and self.g.active:
            a=self.g.active
            _,idle,_=self.g.image_cognition._idle_state()
            marker=idle.get("activation",{})
            proposal=idle.get("active") or {}
            if (marker.get("grant")==self.j.grant and marker.get("epoch")==self.j.epoch and
                    a.e["role"]=="monolith" and a.e["thread"]==proposal.get("thread")
                    and a.e["thread"] in obs["threads"] and not a.stopped and
                    ident not in a.packet.manifest["shown"]):
                # Another envelope is not a new measurement when the exact
                # signed file receipt was already shown for this question.
                repeated = bool(self.g.inbox.sample_fingerprint(record)) and await asyncio.to_thread(
                    self.g.inbox.shown_sample,a.e["thread"],record)
                if self.g.inbox.pending_revision(record):
                    return False
                if (not repeated and self.g.active is a and not a.stopped
                        and self.g.inbox.is_current(ident,record)):
                    await self.g._interrupt(a,"background_observation")
        if obs["source"]!="paired.dm" and self.grant.steering:
            a = self.g.active
            if a and a.e["thread"] in obs["threads"] and a.presented and not a.stopped:
                if ident not in a.packet.manifest["shown"] and ident not in a.steered:
                    try:
                        await self.g.steer(ident)
                    except Rejected:
                        # Not accepted. The input remains eligible at the next safe boundary.
                        pass
        if obs["threads"]:
            if await asyncio.to_thread(self.resume_linked_input, ident, record) is False:
                return False
        self.h.wake.set()

    def resume_linked_input(self, ident, record):
        with self.j._mutex:
            # The routing cursor still consumes every version. A correction
            # can arrive while this thread is waiting to commit the wake.
            if not self.g.inbox.is_current(ident, record):
                return
            if self.g.inbox.pending_revision(record):
                return False
            for tid in record.data["observation"]["threads"]:
                t=self.j.get("thread",tid)
                if (t and t.data["state"]=="dormant" and not t.data.get("eligible_at")
                        and tid!=correspondence(self.j)):
                    if t.data["reason"]=="repeated_material" and self.g.inbox.shown_sample(tid, record):
                        continue
                    try:
                        Threads(self.j).transition(tid,t.version,"runnable","linked_input",refs=[record.ref])
                    except Rejected as e:
                        if str(e) not in ("stale_revision","migration_frozen"):
                            raise

    async def project_inputs(self):
        while not self.g.draining and not self.controls.status():
            self.g.inbox.changed.clear()
            count=await self.g.inbox.project(self.route)
            if count:
                await asyncio.sleep(0)
            else:
                await self.g.inbox.changed.wait()

    async def project(self):
        try:
            mapping=self.cwm_observer_mapping
            if mapping is not None:
                from .cwm_observer_producer import check_mapping
                try:check_mapping(self.g,mapping)  # configured synthetic owner before actual maintenance
                except Rejected:
                    self.controls.check_projection()  # propagate real lifecycle stop
                    mapping=None  # optional invalid config declines locally
            owner = getattr(self.g, "cwm", None)
            basis = owner.active() if owner is not None else None
            if basis:
                result = await asyncio.to_thread(maintenance, self.j, self.cfg, self.controls,
                                                 owner=owner, basis=basis)
            elif mapping is not None:
                result = await asyncio.to_thread(maintenance, self.j, self.cfg, self.controls, mapping)
            else:
                result = await asyncio.to_thread(maintenance, self.j, self.cfg, self.controls)
            self.frontier = result["watermark"]
            if not result["backlog"]:
                cwm_ref = None
                if basis:
                    from .cwm_sources import publish
                    await publish(owner, result.get("cwm_plan"))
                elif mapping is not None:
                    from .cwm_observer_producer import publish_maintenance
                    notice = await publish_maintenance(self.g,mapping,result)
                    cwm_ref = notice.get("ref")
                if self.g.dynamics:
                    await asyncio.to_thread(self.g.dynamics.tick,"occupied" if self.h.broker.running
                            else "unknown" if self.foreground or self.h.launches else "idle")
                await self.board.update()
                if self.ni5_audit and (self.cwm_observer_mapping is None or cwm_ref):
                    dynamics = self.j.get("cursor", self.g.dynamics.id)
                    board = self.j.get("cursor", "board")
                    if dynamics and board:
                        refs = [dynamics.ref, board.ref]
                        if cwm_ref:
                            refs.append(cwm_ref)
                        if all(self.j.events[ref]["epoch"] == self.j.epoch for ref in refs):
                            self.ni5_audit.start(refs, self.h.wake)
        except ScopedProjectionDeclined as exc:
            # Only the exact local admission refusal may decline this tick.
            # An independently failed global guard is handled by stop_reason;
            # a generic error or forged role status remains fail-closed.
            if self.controls.scoped_stopped("monolith",exc.fence):
                self.h.wake.set()
                return
            raise
        deadlines = self.board.deadlines()
        if result["deadline"]:
            deadlines.append(result["deadline"])
        delay = min([self.cfg.projection_ms]+[max(1,t-self.j.clock()+1) for t in deadlines])
        self.next_tick = self.controls.monotonic() + (.01 if result["backlog"] else delay/1000)
        self.h.wake.set()

    def eligible_threads(self):
        ready=list(ordinary(self.j,self.j.clock()))
        permitted=self.g.ledger.report()["providers"]
        def admitted(tid):
            s=self.j.get("session",session_key(tid,"monolith"))
            return not s or permitted.get(s.data["provider"],{}).get("left",0)>0
        return [t for t in ready if admitted(t)]

    def candidates(self,preferred=None):
        from .cognition_compute import prelaunch_possible
        # A temporary known lane restriction is not quiet/archive evidence.
        # stop_reason still sees ordinary eligible work; only this launch
        # decision omits currently provably infeasible fresh candidates.
        ready=[t for t in self.eligible_threads() if prelaunch_possible(self.g,t)]
        if preferred in ready:
            ready.remove(preferred)
            ready.insert(0,preferred)
        # A local lease is a grant for one native stretch. Within that
        # stretch, permits continue to compete with other requests.
        deferred = deferred_threads(self.j, self.cfg)
        return [Ready(t,weight=self.board.weight(t),deferred=t in deferred)
                for t in ready[:self.cfg.queue]], len(ready)

    def paired_observation_waiting(self):
        return (self.grant.event_dm and self.g.inbox.paired_observation_waiting(
                self.g.compiler.pair_digest, self.grant.purpose=="private"))

    def open_paired_subject(self):
        with self.j._mutex:
            if not self.g.draining and self._foreground_authorized() and self.paired_observation_waiting():
                return Threads(self.j).open()
        return None

    def room_for_background(self, tickets):
        """Offer a board selection during backlog, preserving input and due turns."""
        a=self.arbiter
        if (not self.can_revisit or not self.cfg.exploration or not tickets or
                self.started-self.last_exploration<2 or self.g.ledger.remaining()<=1 or
                self.g.active or self.g.admitting or self.g.queue or a.burst>=self.cfg.urgent):
            return False
        if len(tickets)>=self.cfg.queue and all(t.thread in a.active for t in tickets):
            return False
        for ticket in tickets:
            if (ticket.priority or a.gap.get(ticket.thread,0)>=self.cfg.ready_gap
                    or any(self.g.inbox.relevant(ticket.thread))):
                return False
        last=self.j.get("queue",a.last) if a.last else None
        return self.started-self.last_exploration>=3 or bool(last and last.data.get("observation")=="unchanged")

    def _outbound_busy(self):
        return self.dm.outbound.ready() or self.dm.outbound.working or self.dm.acting.locked()

    def _foreground_authorized(self):
        status=self.controls.status("monolith")
        # An actual scoped revocation declines just this opportunity.
        # An independently failed global guard still fails closed.
        if status=="role_stopped" and self.controls.scoped_stopped("monolith"):
            return False
        require(not status,"not_permitted")
        return True

    def _optional_regulation(self):
        if self.cfg.self_model:
            from .self_model import elected_regulation
            chosen = elected_regulation(self.board)
            if chosen and chosen.data["content"]["data"]["proposal"] == "defer_optional_exploration":
                return chosen
        return None

    async def _defer_optional(self, regulation):
        need = regulation.data["content"]["data"]["need"]
        if self.last_regulation != need and self._foreground_authorized():
            await asyncio.to_thread(self.j.emit, "runtime.clock", refs=[regulation.ref],
                                    facts=dict(self_regulation="defer_optional", need=need))
            self.last_regulation = need

    def _released_focus(self, runtime, phase, **updates):
        """One signed release shape; callers choose the authorized boundary."""
        return change("runtime",self.grant.id,runtime,
                      dict(runtime.data,state="released",phase=phase,
                           started=self.started,ended=self.ended,**updates))

    async def side_opportunity(self):
        from .parked_read import select,invocation
        loan=select(self)
        if loan is None:return
        self.side_loan=loan
        self.side_task=asyncio.create_task(self.g.submit_read_loan(invocation(loan),loan))
        self.side_task.add_done_callback(lambda _:self.h.wake.set())

    async def finish_side(self):
        if not self.side_task or not self.side_task.done():return
        from .parked_read import ReadLoanAdmissionDeclined,admitted_unit
        try:
            if self.side_task.cancelled():
                # Never synthesize a receipt or release an admitted permit.
                return
            try:
                outcome=self.side_task.result()
            except ReadLoanAdmissionDeclined:
                with self.j._mutex:
                    require(not admitted_unit(self.g,self.side_loan),"side_binding")
                return
            unit=self.j.get("unit",outcome.id,required=True).data
            require(unit["manifest"].get("side_draft")==self.side_loan.proof(),"side_binding")
            # Only an acknowledged actual B presentation is an extra round.
            # A reserved but withdrawn unit still consumes its original permit.
            if unit.get("presented"):
                self.started+=1;self.ended+=1
        finally:
            self.side_task=self.side_loan=None

    async def opportunity(self, mailbox=None):
        if self.cfg.h02_local_only: return
        if mailbox is None:
            # Direct fixture/owner entry has not yet collected its side task.
            await self.finish_side()
            mailbox=_mailbox_reader(self)
        if self.foreground and self.parked_side:
            await self.side_opportunity()
            return
        now = self.controls.monotonic()
        available = self.grant
        egress_stopped=bool(self.dm and self.controls.scoped_stopped("responder"))
        mail=mailbox() if (self.dm and self.cfg.unified_agency and not self.dm.error
                                 and not self.controls.status("responder")) else None
        # A still-open question may get another ordinary turn, but only a new
        # inbound frontier can interrupt an existing rest.
        wake_for_mail=bool(mail and mail[-1]["version"]!=self.mail_version)
        if (self.foreground or self.g.draining or self.controls.status("monolith") or
                (now<self.until_rest and not wake_for_mail) or self.started>=available.rounds or not self.controls.room("monolith") or
                not self.g.ledger.remaining() or self.g.ledger.pending() or
                self.dm and (self.dm.pending_dm or
                             (not egress_stopped and not mail and mailbox())
                             or self._outbound_busy())
                or self.projection and not self.projection.done()):
            return
        if self.g.image_cognition:
            recovery=await asyncio.to_thread(self.g.image_cognition.recover_idle)
            if recovery=="unreconciled":
                self.done="reconciliation_required"
                return
        if self.g.peer_relay:
            await asyncio.to_thread(self.g.peer_relay.advance)
        preferred=mail[-1].get("author") if mail else None
        tickets, total = self.candidates(preferred)
        mail_author_available=bool(preferred and any(t.thread==preferred for t in tickets))
        paired_input = self.paired_observation_waiting()
        if mail:
            # A runnable reader can have exhausted its bound provider. Only
            # the unclaimed message may move to another admitted thread.
            if wake_for_mail and mail_author_available:
                tickets=[Ready(preferred)]
            elif not tickets:
                from .cognition_compute import prelaunch_possible
                if not prelaunch_possible(self.g):
                    return
                tid=await asyncio.to_thread(Threads(self.j).open)
                self.opened+=1
                tickets,total=[Ready(tid)],1
        elif paired_input and not tickets:
            from .cognition_compute import prelaunch_possible
            if not prelaunch_possible(self.g):
                return
            tid = await asyncio.to_thread(self.open_paired_subject)
            if tid is None:
                return
            tickets,total=[Ready(tid)],1
        exploration=None
        fresh=(not mail and not paired_input and available.policy_version==MIXED and not self.started and self.cfg.exploration)
        managed=available.managed_image
        origin="ordinary"
        regulation = self._optional_regulation()
        if regulation is None:
            self.last_regulation = None
        if not fresh and not mail and not paired_input and regulation is None and self.room_for_background(tickets):
            # The existing election owns the choice. An empty election can
            # leave room for one more open question on the paired owner.
            tid=await asyncio.to_thread(self.g.image_cognition.idle)
            if tid:
                origin="reflection"
            elif (managed and self.opened<2 and now>=self.next_open
                    and self.g.ledger.remaining()>1 and not self.g.draining
                    and not self.g.image_cognition._idle_state()[1].get("active")
                    and not (self.dm and (self.dm.pending_dm or self.dm.ready() or
                             self.dm.outbound.ready() or self.dm.outbound.working or self.dm.acting.locked()))):
                self.controls.check("monolith")
                tid=await asyncio.to_thread(Threads(self.j).open)
                self.opened+=1
                origin="exploration"
            if tid:
                if len(tickets)>=self.cfg.queue:
                    i=next((i for i in reversed(range(len(tickets)))
                            if tickets[i].thread not in self.arbiter.active),len(tickets)-1)
                    tickets.pop(i)
                tickets.append(Ready(tid,priority=True))
                total+=1
                self.next_open=now+self.cfg.idle_ms/1000
        if not mail and not tickets and regulation is not None:
            await self._defer_optional(regulation)
            return
        if not tickets and self.g.image_cognition and not (managed and fresh):
            from .cognition_compute import prelaunch_possible
            if not self.cfg.exploration or now<self.next_open or not prelaunch_possible(self.g):
                return
            if self.g.common_attention:
                if self.g.dynamics:
                    await asyncio.to_thread(self.g.dynamics.tick,"occupied" if self.h.broker.running
                            else "unknown" if self.foreground or self.h.launches else "idle")
                await self.board.update()
                # The refresh can replace a stale advisory before any idle activation.
                if regulation := self._optional_regulation():
                    await self._defer_optional(regulation)
                    return
            tid=await asyncio.to_thread(self.g.image_cognition.idle,include_care=True)
            if tid:
                origin="reflection"
                self.next_open=now+self.cfg.idle_ms/1000
                tickets, total=[Ready(tid)], 1
            elif not managed or self.g.image_cognition._idle_state()[1].get("active"):
                self.next_open=now+self.cfg.idle_ms/1000
                return
            # A private identity need not already have a sourced impression
            # to retain its native opportunity for unprompted exploration.
        if not tickets or fresh and regulation is None and (managed or not self.g.image_cognition):
            from .cognition_compute import prelaunch_possible
            if not self.cfg.exploration or now<self.next_open or not prelaunch_possible(self.g):
                return
            # This is open, with no synthetic obligation or attributed memory.
            tid = await asyncio.to_thread(Threads(self.j).open)
            self.opened += 1
            origin="exploration"
            self.next_open = now+self.cfg.idle_ms/1000
            if fresh:
                # One new exploratory focus for an explicitly paired trial. Existing
                # sessions remain contenders after this grant's initial allocation.
                exploration=tid
            tickets, total = [Ready(tid)], total+1
        decision = self.arbiter.decide(tickets)
        tid = decision["winner"]
        if not self._foreground_authorized():
            return "role_stopped"
        # The original signed author retains an unchanged unclaimed frontier
        # during another thread's ordinary turn. Reassign only a genuinely
        # new frontier or one whose former author is no longer admitted.
        assign_mail=bool(mail and (wake_for_mail or not mail_author_available or tid==preferred))
        if assign_mail:
            assigned=await self.dm.assign(tid)
            if assigned is None:
                return
        if self.can_revisit and origin!="ordinary" and decision["reason"]=="interaction":
            decision["reason"]="workspace"
        wake = self.started+1
        previous = self.j.get("runtime",self.grant.id)
        # The lease authorizes a possible launch. The actual started count
        # must not be advanced until the final owner gate accepts it.
        row = dict(schema="pisces.period/2", epoch=self.j.epoch, started=self.started,
                   ended=self.ended, subject=tid, at=self.j.clock(), state="admitted", lease=wake,
                   phase="native", prior_ms=max(0,int((now-self.until_rest)*1000)))
        exploration=exploration or (previous.data.get("flash_exploration")
                                    if self.started and previous else None)
        if exploration:
            row["flash_exploration"]=exploration
        if self.can_revisit:
            row["opportunity"]=origin
        sources = [self.j.get("thread", tid).ref]
        facts = dict(lease=wake, decision=decision, overflow=max(0, total-len(tickets)))
        if regulation is not None and not mail:
            sources.append(regulation.ref)
            facts["self_regulation"] = "preserve_ordinary"
        await asyncio.to_thread(self.j.emit, "focus.arbitration",
              [change("runtime", self.grant.id, previous, row)], sources, facts)
        if not self._foreground_authorized():
            # Never launched; release only the foreground lease. Independent
            # responder and provider receipt obligations remain authoritative.
            runtime=self.j.get("runtime",self.grant.id,required=True)
            await asyncio.to_thread(self.j.emit,"runtime.clock",
                [self._released_focus(runtime,"role_stopped")],
                [runtime.ref],dict(reason="role_stopped"))
            return "role_stopped"
        if self.g.draining:
            # Ordinary drain is a control decision, not a failed cognition.
            self.done="drain"
            return
        self.arbiter.commit(decision)
        if self.can_revisit and origin!="ordinary":
            self.last_exploration=wake
            self.revisits+=int(origin=="reflection")
        if assign_mail:
            self.mail_version=assigned
        self.started = wake
        self.current = (tid,measure(self.j,tid))
        self.foreground = asyncio.create_task(self.h.step(tid))
        self.foreground.add_done_callback(lambda _:self.h.wake.set())

    def _signed_selection_decline(self, tid, runtime, exc):
        # The native guard is trusted; independently verify the exact signed
        # local transition AFTER this admitted lease. Never classify a generic
        # exception or a changed authority/owner as a harmless race.
        j=self.j
        with j._mutex:
            row=j.events.get(exc.ref)
            selected=j.events.get(runtime.ref)
            if (exc.thread!=tid or not row or not selected or
                    row["grant"]!=j.grant or row["epoch"]!=j.epoch or
                    row["seq"]<=selected["seq"] or
                    row["kind"] not in ("thread.dormant","thread.archived")):
                return False
            return any(c["collection"]=="thread" and c["id"]==tid and
                        c["data"]["state"] in ("dormant","archived")
                        for c in j.detail(exc.ref)["changes"])

    async def finish(self):
        tid, prior = self.current
        task, self.foreground = self.foreground,None
        end = self.controls.monotonic()
        try:
            stretch=task.result()
        except (ScopedNativeEntryDeclined,NativeSelectionDeclined) as exc:
            # Both trusted native entry refusals occurred before construction
            # of any Launch. Verify the specific signed reason independently.
            runtime=self.j.get("runtime",self.grant.id,required=True)
            scoped=(isinstance(exc,ScopedNativeEntryDeclined) and
                    self.controls.scoped_stopped("monolith",exc.fence))
            local=(isinstance(exc,NativeSelectionDeclined) and
                    not self.controls.status("monolith") and
                    self._signed_selection_decline(tid,runtime,exc))
            if ((scoped or local) and not self.g.draining and not any(
                    launch.role=="monolith" and launch.thread==tid
                    for launch in self.h.launches.values())):
                require(runtime.data["state"]=="admitted" and
                        runtime.data["lease"]==self.started and
                        runtime.data["subject"]==tid,"native_entry_lease")
                self.started-=1
                self.arbiter.yield_focus(tid)
                self.current=None
                reason="role_stopped" if scoped else "stale_selection"
                refs=[runtime.ref] if scoped else [runtime.ref,exc.ref]
                await asyncio.to_thread(self.j.emit,"runtime.clock",[
                    change("focus","period",self.j.get("focus","period"),self.arbiter.snapshot()),
                    self._released_focus(runtime,reason)],
                    refs,dict(reason=str(exc)))
                return
            self.failures.append(str(exc))
            self.done="not_admitted"
            return
        except Rejected as exc:
            self.failures.append(str(exc))
            self.done="not_admitted"
            return
        self.until_rest = end+self.grant.rest_ms/1000
        self.next_open = max(self.next_open,self.until_rest)
        self.ended += 1
        j = self.j
        rows=[j.get("unit",u,required=True).data for u in stretch.units]
        # A message may instead have arrived during this stretch and already
        # reached its author on a later request, without a scheduler wake.
        for row in rows:
            if row.get("presented") and row["manifest"].get("first_reply"):
                self.mail_version=row["readset"][CONVERSATION]
        service=sum(v.get("elapsed_ms",0) for v in rows)
        self.arbiter.settle(tid,service)
        prior_run=j.get("queue",tid)
        t,w=Threads(j).get(tid)
        digest=measure(j,tid)
        previous=prior_run.data if prior_run else {}
        # The presentation transaction identifies verified relays in the same workset context.
        has_input = any(set(row["manifest"]["shown"]).difference(row.get("replayed_samples", ()))
                        for row in rows if row["role"] == "monolith")
        repeat=(digest==prior and digest==previous.get("material") and
                not has_input and stretch.finish=="local_final")
        streak=previous.get("repeat",0)+1 if repeat else 0
        service_ref=j.get("service",stretch.id,required=True)
        local_failure=_settled_local_command_failure(self.g,stretch,service_ref,rows)
        dormant=t.data["state"]=="runnable" and (
            streak>=self.cfg.repeat_limit or local_failure and digest==prior
            and not t.data["waiting"] and not list(self.g.inbox.relevant(tid)))
        finish="local_command_failed" if local_failure else stretch.finish
        # The signed service row owns the exit status. A scheduler host may
        # return just the slice id, unit ids and finish reason.
        if dormant or local_failure or service_ref.data.get("errors") or service_ref.data.get("code"):
            self.arbiter.yield_focus(tid)
        state=dict(at=j.clock(),through=stretch.id,material=digest,repeat=streak,
                   changed=digest!=prior,attempted=len(rows),finish=finish,
                   provider_ms=service, rest_until=j.clock()+self.grant.rest_ms)
        if self.g.native_reflections:
            from .native_reading import compare,previous as prior_service
            allowed=self.grant.backends[self.grant.primary].domains
            outcome,pair=compare(j,prior_service(j,tid),service_ref,allowed)
            state["observation"]=outcome
            if pair:
                state["observed_services"]=list(pair)
                self.comparisons+=1
            if outcome=="unchanged" and not has_input:
                self.arbiter.yield_focus(tid)
        runtime=j.get("runtime",self.grant.id,required=True)
        await asyncio.to_thread(j.emit,"runtime.clock",[
            change("queue",tid,prior_run,state),
            change("focus","period",j.get("focus","period"),self.arbiter.snapshot()),
            self._released_focus(runtime,"rest" if self.grant.rest_ms else "waiting",
                                 rest_until=state["rest_until"])],
            [t.ref,w.ref,service_ref.ref],dict(unsealed_progress=stretch.finish!="local_final",
                   semantic_change="unassessed",workset_changed=state["changed"]))
        if dormant:
            try:
                await asyncio.to_thread(Threads(j).transition,tid,t.version,"dormant",
                                        "local_command_failed" if local_failure else "repeated_material",
                                        refs=[service_ref.ref])
            except Rejected as exc:
                # Dormancy is only a local proposal. A concurrent signed
                # revision or prepared transfer may supersede it, whether
                # caused by repetition or an effect-free command failure.
                # Require the authoritative evidence; exception text alone
                # cannot grant permission to continue.
                with j._mutex:
                    current=j.get("thread",tid,required=True)
                    migration=j.get("migration",tid)
                    superseded=(str(exc)=="stale_revision" and
                                (current.version!=t.version or current.data["state"]=="archived")
                                or str(exc)=="migration_frozen" and migration and
                                migration.data["state"]=="prepared")
                if not superseded:
                    raise
        if self.g.peer_relay:
            await asyncio.to_thread(self.g.peer_relay.settle,tid,service_ref.ref)
        if self.g.image_cognition:
            await asyncio.to_thread(self.g.image_cognition.settle_idle,tid,service_ref.ref,
                                    interrupted=stretch.finish in ("yield","drain","stale"),
                                    modified=state["changed"],completed=stretch.finish=="local_final")
        # The immutable service and queue retain the exact outcome. Neither
        # an exit code nor a diagnostic string is a period control message.
        # Loss of the owner channel is already a control-plane stop. Keep
        # its signed revocation for the interrupted-feedback reconciliation.
        if self.controls.reason == "ownership_loss" and service_ref.data.get("reason") == "revoked":
            self.failures.append("revoked")
        self.current=None
        if self.displayed:
            await self.displayed(stretch,self.ended)

    def stop_reason(self, mailbox=None):
        mailbox=mailbox if mailbox is not None else _mailbox_reader(self)
        control = self.controls.status()
        if control or self.done or self.g.draining:
            return control or self.done or "drain"
        if self.foreground or getattr(self,"side_task",None) or self.h.launches or self.g.active or self.g.admitting:
            return None
        if needs_reconciliation(self.j):
            return "reconciliation_required"
        # A signed local-only lease is explicitly time-bounded and has no
        # semantic permit admission at all. Remote quota/round/quiet rules
        # must not end its local clock; real authority still takes precedence.
        if getattr(self.cfg,"h02_local_only",False):
            status=self.controls.status("monolith")
            return "monolith_stopped" if status=="role_stopped" else status
        budget_stop = getattr(self, "budget_stop", None)
        if budget_stop and (reason := budget_stop()):
            return reason
        if (not self.g.ledger.remaining() or self.grant.terra_spent is not None
                and not self.g.ledger.report()["providers"]["codex"]["left"]):
            return "budget"
        # Both role-scoped revocations are immutable within this grant.
        # Queued but unclaimed mail is not a held delivery. A pending
        # delivery, active follow-up or unsettled receipt must still drain.
        if (self.dm and not self.cfg.unified_agency
                and self.controls.scoped_stopped("monolith")
                and self.controls.scoped_stopped("responder")
                and not self.dm.pending_dm and not self.dm.outbound.working
                and not self.dm.acting.locked()):
            return "monolith_stopped"
        monolith_room=self.controls.room("monolith")
        responder_open=bool(self.dm and not self.grant.event_dm and (not self.cfg.unified_agency or not monolith_room)
                            and not self.controls.status("responder"))
        if not monolith_room and (not responder_open or not self.controls.room("responder")):
            return "time_margin"
        if self.cfg.unified_agency or self.grant.event_dm:
            if self.controls.status("monolith"):
                return "monolith_stopped"
            if not monolith_room:
                return "time_margin"
        elif (responder_open and not self.dm.error and
                (mailbox() or self._outbound_busy() or self.dm.pending_dm)):
            # Only an independent responder can extend the lifetime beyond
            # the monolith's round ceiling. Unified mail shares that ceiling.
            return None
        if self.started>=self.grant.rounds:
            return "rounds"
        if not self.cfg.unified_agency and not self.dm and self.controls.status("monolith"):
            return "monolith_stopped"
        if not self.dm:
            if self.until_rest-self.controls.monotonic()>=self.controls.left()/1000:
                return "time_margin"
            if not (self.cfg.exploration or self.cfg.listen_when_idle) and not self.eligible_threads():
                return "quiet"
        return None

    async def publish(self):
        if self.notify:
            status=self.status()
            head=tuple(status[k] for k in ("phase","role","remaining","started","ended","tools","mailbox"))
            if head!=self.last_view:
                self.last_view=head
                await self.notify(status)

    async def run(self):
        """Never entered from a tool, replay or shadow. All timing ends at the outer ceiling."""
        require(self.h.watcher and not self.h.closed and not self.done and not self.started
                and not self.j.get("runtime",self.grant.id) and
                not self.j.get("grant",self.grant.id),"period_used")
        self.h.authorize = self.authorize
        try:
            if self.dm:
                await self.dm.recover()
                require(not any(r.data["state"]=="unknown" for r in self.j.items("reply").values()),
                        "reply_reconciliation")
                self.collecting = asyncio.create_task(self.dm.collect())
                if not self.cfg.unified_agency and not self.grant.event_dm:
                    self.delivering = asyncio.create_task(self.dm.serve())
                if self.grant.followups:
                    self.research = asyncio.create_task(self.dm.research())
            self.inputs = asyncio.create_task(self.project_inputs())
            while True:
                if self.ni5_audit:
                    await self.ni5_audit.collect()
                await self.finish_side()
                if self.foreground and self.foreground.done() and not self.side_task:
                    await self.finish()
                for task in (self.inputs,self.collecting,self.delivering,self.research,self.projection):
                    if task and task.done():
                        task.result()
                # No await from this observation to opportunity's own fresh
                # admission guards. Share only observational mailbox reads.
                mailbox=_mailbox_reader(self)
                reason=self.stop_reason(mailbox)
                if reason:
                    self.done=reason
                    break
                now = self.controls.monotonic()
                if now>=self.next_tick and not self.controls.status("monolith"):
                    if not self.projection or self.projection.done():
                        self.projection=asyncio.create_task(self.project())
                        self.projection.add_done_callback(lambda _:self.h.wake.set())
                disposition=await self.opportunity(mailbox)
                if self.done or disposition=="role_stopped":
                    # Reuse stop_reason in the next iteration so control
                    # precedence still holds; do not wait on a closed lease.
                    continue
                await self.publish()
                if self.foreground or self.h.launches or (self.projection and not self.projection.done()):
                    await self.wait_for_event(.1)
                else:
                    final_role="responder" if (self.dm and not self.cfg.unified_agency and not self.grant.event_dm and
                                                not self.controls.status("responder")) else "monolith"
                    pauses = [self.cfg.projection_ms/1000,
                              max(.02,(self.controls.left()-self.controls.margin(final_role))/1000)]
                    pauses += [t-now for t in (self.until_rest,self.next_open,self.next_tick) if t>now]
                    await self.pauses(min(pauses))
        except (Fault,Rejected) as e:
            self.failures.append(str(e))
            self.done = self.controls.status() or ("drain" if self.g.draining else "controller_error")
            if not self.controls.status() and not self.g.draining:
                await self.g.control("force")
        finally:
            await self.shutdown()
        await self.publish()
        return self.status()

    async def shutdown(self):
        """No new work. Resolve acknowledged operations. Never infer success from cancellation."""
        g = self.g
        await g.drain()
        if self.ni5_audit:
            await self.ni5_audit.close()
        self.g.inbox.changed.set()
        if self.dm and not self.grant.event_dm:
            self.dm.queued.set()
            self.dm.outbound_event.set()
        # Finish a receipt already under way. Operator revocation bypasses this grace.
        jobs = [t for t in (self.foreground,self.side_task,self.delivering,self.research,self.inputs,self.projection,
                             self.collecting) if t]
        if jobs:
            grace = max(0,min(g.controls.left()/1000, 2 if self.controls.status() else
                              self.grant.inactivity_ms/1000+self.grant.tool_seconds+4))
            _,pending = await asyncio.wait(jobs,timeout=grace)
            if pending:
                if not self.controls.reason:
                    await g.control("force")
                await self.h.broker.stop()
                for task in pending:
                    task.cancel()
                self.failures.append("incomplete_drain")
            await asyncio.gather(*jobs,return_exceptions=True)
        if self.side_task:await self.finish_side()
        if self.foreground and not self.foreground.cancelled() and not self.foreground.exception():
            await self.finish()
        if self.dm:
            await self.dm.release_pending()
        self.h.authorize = self.previous
        if self.parked_side:self.h.parked_read_enabled=False
        self.current=None
        await self.board.drain()
        await asyncio.to_thread(self._record_closure)

    def _record_closure(self):
        with self.j._mutex:
            initial_reason = self.done or "interrupted"
            control_reason = self.controls.reason or self.controls.status()
            self.done = _completion_reason(initial_reason, self.controls.reason)
            review, refs = _review_at_close(self.j, self.g.ledger.pending())
            runtime = self.j.get("runtime", self.grant.id)
            release = []
            if runtime and runtime.data.get("state") == "admitted":
                # Closing focus does not certify any provider effect.
                release.append(self._released_focus(runtime, self.done))
                refs.insert(0, runtime.ref)
            self.j.emit("runtime.closed", release, refs, facts=dict(
                reason=self.done, initial_reason=initial_reason, control_reason=control_reason,
                attempted=self.started, returned=self.ended, reserved=self.g.ledger.report()["used"],
                blocked=bool(review), blockers=self.failures, automatic_resume=False, **review))
