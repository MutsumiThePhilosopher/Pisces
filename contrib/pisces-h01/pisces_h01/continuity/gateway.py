"""One event-loop owner, bounded admission and exactly one managed backend unit.

Bash, waiting tools, Slack collection and archival never hold a compute permit.
All blocking native writes are serialized in the journal, off the asyncio loop.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace

from ..codec import Fault, Rejected, one, require, hashed
from ..codex_rpc import native_reply
from .context import Compiler, Invocation
from .inbox import Dependencies, Inbox
from .journal import digest, integer, uuid4
from .ledger import Ledger, Receipt, bound_receipt, unknown
from .scheduler import Arbiter, Ready
from .sessions import Sessions


def check_native(rec,e):
    """Use the same acceptance decision on both sides of the period socket."""
    if rec.state == "completed" and not rec.tools:
        try:
            native_reply({"response":rec.response},e["receive"],shared=e["role"]=="monolith",
                         measured=(rec.usage or {}).get("out_tok"))
        except Rejected:
            from dataclasses import replace
            return replace(rec,state="rejected",reason="response_format",response=None)
    return rec


@dataclass
class Pending:
    id: str
    invocation: Invocation
    future: asyncio.Future
    queued: int
    read_loan: object = None


@dataclass(frozen=True)
class Outcome:
    id: str
    state: str
    receipt: Receipt
    usable: bool
    interruption: str | None = None


class Activity:
    """Scoped notifications. No text from a stream is executable."""
    def __init__(self, gate, packet, candidates, ticket=None, *, read_loan=None):
        self.gate, self.packet, self.candidates, self.ticket = gate, packet, candidates, ticket
        self.read_loan=read_loan
        self.e = packet.envelope
        self.profile = gate.grant.backends[self.e["provider"]]
        self.backend = gate.providers[self.e["provider"]]
        self.start = self.stamp = gate.controls.monotonic()
        self.increases = {}
        self.presented = False
        self.stopped = False
        self.interruption = None
        self.terminal = False
        self.signal = asyncio.Event()
        self.progress_count = 0
        self.steered = {}

    def sending(self):
        """Last check immediately before the adapter dispatches the serialized request."""
        try:
            self.gate.controls.check(self.e["role"], self.e["fence"])
            require(not self.stopped and not self.terminal and self.gate.active is self
                    and self.gate.valid(self.e, allow_pending=True, report_snapshot_change=True), "stale_before_dispatch")
            if self.read_loan:self.read_loan.check(self.gate,envelope=self.e,manifest=self.packet.manifest)
        except Rejected as exc:
            # This exact trusted adapter-side check can attest no egress
            # only before the provider records its submission.
            if self.read_loan and self.gate.active is self and not self.presented and not self.terminal:
                from .parked_read import ReadLoanRevoked
                from .ledger import generation_binding
                self.read_loan_revoked=generation_binding(self)
                raise ReadLoanRevoked(str(exc)) from exc
            raise
        return self.packet.validate(self.profile)

    async def present(self, wire_hash):
        require(not self.presented and self.gate.active is self and not self.terminal, "late_input")
        async with self.gate.mutations:
            await asyncio.to_thread(self.gate.ledger.start, self.packet, self.candidates,
                                    self.gate.inbox, digest(wire_hash), ticket=self.ticket)
            self.presented = True

    def progress(self, request, kind, position):
        # The adapter authenticates provider activity IDs and maps semantic
        # deltas to growing offsets. Heartbeats and repeated offsets do nothing.
        now = self.gate.controls.monotonic()
        if now >= min(self.gate.controls.deadline, self.stamp+self.e["inactivity_ms"]/1000):
            return False
        if self.stopped or self.terminal or request != self.e["request"] or kind not in (
                "content", "reasoning", "tool", "output_tokens"):
            return False
        if integer(position) <= self.increases.get(kind, 0):
            return False
        self.increases[kind] = position
        self.stamp = now
        self.progress_count += 1
        self.signal.set()
        return True

    async def wait(self, task):
        while not task.done():
            self.signal.clear()
            now = self.gate.controls.monotonic()
            left = min(self.gate.controls.deadline-now,
                       self.stamp+self.e["inactivity_ms"]/1000-now, self.gate.controls.left()/1000)
            if left <= 0 or self.stopped or self.gate.controls.status(self.e["role"]):
                return None
            wake = asyncio.create_task(self.signal.wait())
            try:
                await asyncio.wait((task, wake), timeout=left, return_when=asyncio.FIRST_COMPLETED)
            finally:
                wake.cancel()
        return await task


class Gateway:
    def __init__(self, journal, controls, providers, *, inbox=None, mirror=None,
                 workspace=None, horizon=None, multi_reflections=False, local_read_trials=False,
                 common_attention=False, memory_encoder=None, care_reviews=None, care_review_epoch=False):
        self.j, self.controls, self.grant = journal, controls, controls.grant
        self.providers, self.mirror = providers, mirror
        self.cfg = self.grant.scheduling
        from .policy import PublicGrant
        # Research feedback has its own synthetic source. A paired owner can
        # only use the receipt adapter, never a fabricated observer.
        require(type(multi_reflections) is bool and type(local_read_trials) is bool
                and not ((multi_reflections or common_attention) and local_read_trials),"reflection_scope")
        if multi_reflections or local_read_trials:
            require(self.grant.purpose=="synthetic" and (local_read_trials or not self.grant.paired_dm)
                    and all(p.domains==("synthetic",) for p in self.grant.profiles)
                    and all(p.external is False for p in providers.values()),"reflection_scope")
        joined=self.grant.research_inbox
        if joined:
            require(common_attention and workspace is True and not local_read_trials
                    and not multi_reflections and memory_encoder is None
                    and self._paired_image_transport(opening=True), "research_scope")
            from .local_concepts import encode
            memory_encoder=encode
        self.native_reflections=type(self.grant) is PublicGrant or local_read_trials or joined
        self.reflections=(self.native_reflections or multi_reflections) and not common_attention
        require(not self.reflections or workspace is True and self.cfg.image_cognition
                and self.cfg.broadcast and self.cfg.exploration,"reflection_scope")
        require(type(common_attention) is bool and (not self.cfg.common_projection or common_attention),"common_scope")
        if common_attention:
            from .. import native_model
            managed_common = (mirror is not None and self.cfg.common_projection
                              and self.grant.managed_image and self.grant.purpose=="synthetic"
                              and all(p.domains==("synthetic",) for p in self.grant.profiles)
                              and self.grant.backends["codex"].model==native_model.SIMULATED
                              and self._paired_image_transport(opening=True))
            require(joined or self.grant.purpose=="synthetic" and self.j._domain==self.grant.purpose
                    and self.cfg.image_cognition and self.cfg.broadcast
                    and (not self.grant.paired_dm or self.cfg.common_projection and self.cfg.shared_mind)
                    and (mirror is None or managed_common) and workspace is True
                    and len(providers)==2 and all(p.external is False and
                        (self.j._domain in p.profile.domains if self.cfg.common_projection else
                         set(p.profile.domains)=={self.j._domain}) for p in providers.values()),
                    "common_scope")
        require(type(multi_reflections) is bool and (not multi_reflections or self.reflections or common_attention
                and not self.grant.paired_dm and all(set(p.profile.domains)=={"synthetic"} for p in providers.values())),
                "multi_reflection_scope")
        require(not self.cfg.h02_dynamics or common_attention and (multi_reflections or joined),"h02_scope")
        # Both boards can rank multiple candidates. Only the original
        # receipt board can use real paired public-read feedback, and
        # common attention performs its own single capacity election.
        self.multi_reflections=multi_reflections or self.native_reflections
        self.common_attention=common_attention
        self.subject_views=None  # trusted synthetic binding, shared with the existing board
        self.care_reviews=care_reviews
        self.care_review_epoch=care_review_epoch
        require(type(care_review_epoch) is bool and (not care_review_epoch or care_reviews is not None
                and not self.cfg.image_recall),
                "care_generation_scope")
        if care_reviews is not None:
            from .care_candidate import active as care_active
            # The synthetic H02 configuration uses the same common board for Care and reflection.
            shared_election = self.cfg.h02_dynamics and common_attention and not self.reflections
            require(callable(care_reviews) and care_active(self) and workspace is True
                    and not local_read_trials and (not multi_reflections or shared_election) and mirror is None,
                    "care_candidate_scope")
        self.image_cognition = self.peer_relay = None
        require(memory_encoder is None or self.cfg.image_cognition and callable(memory_encoder),"local_memory_encoder")
        if self.cfg.image_cognition:
            if self.grant.managed_image:
                require(workspace is True and self._paired_image_transport(opening=True),
                        "image_cognition_transport")
            else:
                require(self.grant.purpose=="synthetic" and not mirror and
                        all(p.external is False for p in providers.values()),"image_cognition_offline")
            from .cognition_loop import CognitiveLoop
            self.image_cognition = CognitiveLoop(self)
            self.image_cognition.memory_encoder = memory_encoder
            if not self.grant.managed_image:
                from .peer_relay import Relay
                self.peer_relay = Relay(self)
        self.ledger = Ledger(journal, controls, admit=lambda: not self.draining)
        self.previous_feedback = None
        self.inbox = inbox or Inbox(journal, Dependencies(journal), self.cfg)
        self.inbox.care_review_epoch=care_review_epoch
        self.inbox.scoped_care = None
        if care_review_epoch:
            from .impression_care import scoped_evidence
            self.inbox.scoped_care = lambda observation: scoped_evidence(self, observation)
        if workspace is True:
            from .workspace import Workspace
            workspace = Workspace(self)
            horizon = workspace.horizon
        self.compiler = Compiler(journal, controls, self.inbox, workspace=workspace, horizon=horizon)
        self.sessions = Sessions(journal, controls, providers)
        prior = journal.get("focus", self.grant.id)
        self.arbiter = Arbiter(self.cfg, prior.data if prior else None)
        self.queue, self.active, self.runner = [], None, None
        self.wake, self.mutations = asyncio.Event(), asyncio.Lock()
        self.closing = self.draining = False
        self._dispatching: Pending | None = None
        self.drain_requested = asyncio.Event()
        self.detached = set()
        self.control_log = []
        self.cwm = None
        self.dynamics=None
        if self.cfg.h02_dynamics:
            from .dynamics_owner import DynamicsOwner
            self.dynamics=DynamicsOwner(self)

    async def __aenter__(self):
        require(self.j.grant == self.grant.id and not self.runner and self.grant.mode == "active",
                "inactive")
        await asyncio.to_thread(self.ledger.recover)
        from .migration import recover
        await asyncio.to_thread(recover,self.j)
        require(not self.ledger.pending(), "reconciliation_required")
        self.runner = asyncio.create_task(self._serve(), name="continuity-admission")
        return self

    async def __aexit__(self, typ, value, traceback):
        await self.close(force=typ is not None)

    def _paired_image_transport(self,*,opening=False):
        """Only the existing sealed controller and its single inherited channel.

        No external adapter or arbitrary callback may opt into the experiment.
        Host wraps the exact reservation method while the dispatcher is open.
        """
        from sandbox.period_channel import Port,Remote
        from sandbox.period_flash import Link
        from .native import Host
        codex=self.providers.get("codex")
        flash=self.providers.get("deepseek")
        if (type(codex) is not Remote or type(flash) is not Link or type(codex.io) is not Port
                or set(self.providers)!={"codex","deepseek"} or flash.remote is not codex
                or codex.profile!=self.grant.backends["codex"] or codex.closed
                or flash.profile!=self.grant.backends["deepseek"]
                or codex.external is not False or flash.external is not False
                or self.j.grant!=self.grant.id or self.j._domain!=self.grant.purpose):
            return False
        callback=self.mirror
        if not opening:
            h=getattr(callback,"__self__",None)
            if (type(h) is not Host or h.g is not self or h.closed or codex.gate is not self
                    or getattr(callback,"__func__",None) is not Host.before):
                return False
            callback=h.outer
        return (getattr(callback,"__self__",None) is codex and
                getattr(callback,"__func__",None) is Remote.reserve)

    def _local_image_transport(self):
        if not all(p.external is False for p in self.providers.values()):
            return False
        if self.mirror is None:
            return True
        # The native owner mirrors local reservations even without a network
        # relay. Only that exact bound callback can be considered local.
        from .native import Host
        owner = getattr(self.mirror, "__self__", None)
        return (type(owner) is Host and owner.g is self and owner.outer is None and not owner.closed
                and getattr(self.mirror, "__func__", None) is Host.before)

    def valid(self, e, *, allow_pending=False, effect=True, report_snapshot_change=False):
        role = e["role"]
        migrating=self.j.get("migration",e["thread"])
        testing=bool(migrating and migrating.data["state"]=="prepared")
        if (e["epoch"] != self.j.epoch or e["grant"] != self.j.grant or
                self.controls.status(role) or self.controls.fence(role) != e["fence"] or
                not (self.sessions.staged(e) if testing else self.sessions.current(e))):
            return False
        unit = self.j.get("unit", e["request"])
        thread = self.j.get("thread", e["thread"])
        if not unit or not thread or thread.version != e["revision"]:
            return False
        if unit.data["manifest"].get("read_test") and not (testing and allow_pending):
            return False
        if effect and not allow_pending and unit.data["manifest"].get("side_draft"):
            return False
        if not allow_pending and unit.data["state"] != "completed":
            return False
        if not allow_pending and effect and unit.data["manifest"]["unshown_relevant"]:
            return False
        pins = unit.data["manifest"].get("cwm_witnesses")
        if pins:
            from .cwm_context import live as cwm_live
            if not cwm_live(self.cwm, e["thread"], pins):
                return False
        for part in unit.data["manifest"]["included"]:
            if part["kind"] == "native" and part.get("note_actions"):
                from .threads import note_actions_live
                if not note_actions_live(self.j, part["note_actions"], self.inbox.deps.pending):
                    return False
            if part["kind"] == "workset":
                from .threads import workset_impression_stale, note_live
                work = self.j.get("workset", e["thread"])
                pending = self.inbox.deps.pending
                if part.get("bound_note"):
                    if not work or work.ref != part["refs"][0] or not note_live(self.j, work.data, pending):
                        return False
                if effect and part.get("current_impression"):
                    claim = work.data["material"].get("impression") if work else None
                    if not claim or work.ref not in part["refs"] or workset_impression_stale(self.j, work.data, pending):
                        return False
            if part["kind"] == "cwm_review":
                try:
                    if not self.cwm or self.cwm.basis(e["thread"]).work != part["workset"]:
                        return False
                except Rejected:
                    return False
            if part["kind"]=="prior_side_draft":
                if not self._local_image_transport():
                    return False
                from .parked_read import project_draft
                found=project_draft(self.j,self.inbox.deps,e["thread"],self.grant.backends[e["provider"]].domains,part["id"])
                if not found or found[2]!=part["refs"] or hashed(found[0])!=part["hash"]:
                    return False
        if self.cfg.h02_dynamics:
            from .dynamics_view import SelfSnapshotChanged, live as h02_live
            for part in unit.data["manifest"]["included"]:
                if part["kind"] != "h02_state":
                    continue
                try:
                    if not h02_live(self,part,e["thread"],unit.data["manifest"]["domains"],
                                    before_dispatch=unit.data.get("presented") is None,
                                    reservation=e["request"]):
                        return False
                except SelfSnapshotChanged:
                    if report_snapshot_change:
                        raise
                    return False
        if effect and self.cfg.shared_mind:
            from .cognitive_view import live as shared_live
            manifest=unit.data["manifest"]
            for part in (*manifest["included"],*manifest.get("shared_workspace_proofs",())):
                if part["kind"] in ("shared_working_memory","shared_focus","shared_workspace") and not shared_live(
                        self.j,e,part,self.compiler.workspace,pending=self.inbox.deps.pending):
                    return False
        if effect and self.image_cognition:
            from .peer_relay import live, ticket
            offer=ticket(self.j,e["thread"])
            if unit.data["manifest"].get("peer_relay") and (
                    not offer or offer.data["state"]!="offered" or not live(self.j,offer)
                    or unit.data["manifest"]["peer_relay"]!=offer.data["source"]):
                return False
            plan=unit.data["manifest"].get("background_plan")
            if plan:
                row,current,_=self.image_cognition._idle_state()
                if (not row or row.ref!=plan["ref"] or
                        not self.image_cognition.fresh_activation(current.get("activation",{})) or
                        not self.image_cognition.fresh_refs(plan["sources"],unit.data["manifest"]["domains"])
                        or (self.reflections or current.get("activation", {}).get("care_wake"))
                        and (not current.get("active") or not self.image_cognition.fresh_plan(row,current["active"],current["activation"],
                                                             unit.data["manifest"]["domains"]))):
                    return False
            from .threads import image_recall_live
            for part in unit.data["manifest"]["included"]:
                if part["kind"]!="image_workspace":
                    continue
                if "common_board" in part or part.get("common_projection"):
                    from .common_workspace import live
                    if not live(self.compiler.workspace,e,part,presented=unit.data.get("presented") is not None,
                                report_snapshot_change=report_snapshot_change):
                        return False
                if not image_recall_live(self.j,part["domains"],
                        part.get("recall_sources",part.get("recalls",{})),part.get("recall_claims",{}),
                        part.get("recall_intentions",{}),pending=self.inbox.deps.pending):
                    return False
        return not effect or self.inbox.deps.valid(e["readset"])

    def enqueue(self, invocation, *, read_loan=None):
        require(not self.cfg.h02_local_only,"h02_local_only")
        if self.draining and type(invocation) is Invocation:
            self.controls.check(invocation.role)
            raise Rejected("drain_before_admission")
        require(type(invocation) is Invocation and self.runner and not self.runner.done()
                and not self.closing and not self.draining, "closed")
        require(not self.cfg.unified_agency or invocation.role!="responder","unified_author")
        require(not self.grant.event_dm or invocation.role not in ("responder","notes"),"event_dm_scope")
        self.controls.check(invocation.role)
        require(len(self.queue) < self.cfg.queue, "queue_full")
        require(self.ledger.remaining() > 0, "budget_exhausted")
        future = asyncio.get_running_loop().create_future()
        if read_loan:
            from .parked_read import Loan
            require(type(read_loan) is Loan,"side_scope")
            read_loan.check(self,invocation=invocation)
        self.queue.append(Pending(uuid4(), invocation, future, self.j.clock(),read_loan))
        self.wake.set()
        return future

    async def submit(self, invocation):
        return await self.enqueue(invocation)

    @property
    def admitting(self):
        return self._dispatching is not None

    async def provider_at_gap(self, provider, role):
        """A live reservation can temporarily close a metered provider.

        Wait only for the dispatch that owns that exact reservation, including
        the interval between a transport result and durable settlement. This
        neither queues a request nor grants a permit. Admission still rechecks.
        """
        while True:
            item = self._dispatching
            with self.j._mutex:
                report = self.ledger.report()
                lane = report["providers"][provider]
                if (lane["left"] or not item or lane["unsettled"] != 1 or report["pending"] != [item.id]
                        or not report["remaining"] or lane["units"] >= lane["limit"]):
                    return lane
                u = self.j.get("unit", item.id, required=True).data
                if not (u["provider"] == provider and u["grant"] == self.grant.id
                        and u["epoch"] == self.j.epoch and u["accounting"] == "reserved"
                        and u["state"] in ("reserved", "running")):
                    return lane
            while self._dispatching is item:
                if (item.future.done() or self.draining or self.controls.status(role)
                        or not self.controls.room(role)):
                    return lane
                # Never propagate a cancelled gap check to someone else's request.
                await asyncio.wait((item.future,), timeout=.1)

    async def submit_read_loan(self,invocation,loan):
        from .parked_read import Loan,ReadLoanAdmissionDeclined,PRE_ADMISSION_DECLINES,admitted_unit
        require(type(loan) is Loan and loan.owner.g is self and
                loan.owner.side_loan is loan,"side_binding")
        try:
            return await self.enqueue(invocation,read_loan=loan)
        except Rejected as exc:
            with self.j._mutex:
                if str(exc) in PRE_ADMISSION_DECLINES and not admitted_unit(self,loan):
                    raise ReadLoanAdmissionDeclined(str(exc)) from exc
            raise

    def _pick(self):
        first = {}
        for x in self.queue[:]:
            if self.draining or x.future.cancelled() or self.controls.status(x.invocation.role):
                self.queue.remove(x)
                if not x.future.done():
                    stopping=self.draining and not self.controls.status(x.invocation.role)
                    x.future.set_exception(Rejected("drain_before_admission" if stopping else "not_permitted"))
                continue
            first.setdefault(x.invocation.thread, x)
        board = self.compiler.workspace
        plan = self.arbiter.decide([Ready(k, priority=v.invocation.role=="responder",
                                          weight=board.weight(k) if board else 1)
                                    for k, v in first.items()])
        return plan, first.get(plan["winner"])

    async def _serve(self):
        try:
            while True:
                if not self.queue:
                    if self.closing:
                        break
                    self.wake.clear()
                    await self.wake.wait()
                plan, item = self._pick()
                if not item:
                    continue
                self.queue.remove(item)
                try:
                    self._dispatching = item
                    try:
                        result = await self._dispatch(item, plan)
                    finally:
                        self._dispatching = None
                    if not item.future.done():
                        item.future.set_result(result)
                except (Fault, Rejected) as exc:
                    if not item.future.done():
                        # Do not hand a consumer a traceback referencing this
                        # suspended service. A reader is allowed to clear it.
                        item.future.set_exception(type(exc)(str(exc)))
                    if isinstance(exc, Fault):
                        self.controls.stop("force")
                except Exception:
                    if not item.future.done():
                        item.future.set_exception(Fault("admission_failure"))
                    self.controls.stop("force")
        finally:
            for x in self.queue:
                if not x.future.done():
                    x.future.set_exception(Rejected("stopped"))
            self.queue.clear()

    async def _dispatch(self, item, plan):
        j, inv = self.j, item.invocation
        loan=item.read_loan
        if loan:loan.check(self,invocation=inv)
        if self.image_cognition:
            if self.grant.managed_image:
                require(self._paired_image_transport() and inv.preferred_backend is None,
                        "image_cognition_transport")
            else:
                require(self._local_image_transport(), "image_cognition_offline")
        require(not self.ledger.pending(), "reconciliation_required")
        require(self.ledger.remaining() > 0, "budget_exhausted")
        offer=None
        routing=None
        if self.peer_relay and inv.role=="monolith" and not loan:
            from .peer_relay import live, ticket
            relay=ticket(j,inv.thread)
            if (relay and relay.data["state"]=="offered" and relay.data["grant"]==j.grant
                    and relay.data["epoch"]==j.epoch):
                require(live(j,relay),"peer_relay_stale")
                require(inv.preferred_backend in (None,relay.data["backend"]),"peer_relay_binding")
                offer=relay
                inv=replace(inv,preferred_backend=relay.data["backend"])
        if loan:
            # Fresh B ownership is checked and opened atomically; never borrow
            # or later retire a pre-existing ordinary B session.
            def bind_fresh_side():
                with j._mutex:
                    loan.check(self,invocation=inv)
                    return self.sessions.bind(inv)
            binding=await asyncio.to_thread(bind_fresh_side)
        else:
            def bind_owner():
                nonlocal routing
                with j._mutex:
                    chosen=inv
                    if self.cfg.measured_routing and not offer:
                        from .cognition_compute import route_profile
                        routing=route_profile(self,inv)
                    if (self.image_cognition and (not self.grant.managed_image or self.grant.research_inbox)
                            and inv.preferred_backend is None):
                        from .cognition_compute import choose_owner_backend
                        preferred=choose_owner_backend(self,inv,profile=routing["footprint"] if routing else None,audit=routing)
                        if preferred is not None:
                            if self.grant.research_inbox:
                                return inv,self.sessions.bind(inv,owner_choice=preferred)
                            chosen=replace(inv,preferred_backend=preferred)
                    return chosen,self.sessions.bind(chosen)
            inv,binding=await asyncio.to_thread(bind_owner)
        if "replaces" in binding:
            service=self.providers[binding["provider"]]
            if hasattr(service,"replace_scope"):
                service.replace_scope(binding["replaces"],binding["id"])
        if self.compiler.workspace and inv.role=="monolith" and not binding.get("read_test") and not loan:
            if self.grant.research_inbox:
                await asyncio.to_thread(self.dynamics.tick,"unknown")
            if self.common_attention and self.cfg.image_recall:
                await self.compiler.workspace.update(reader=inv.thread)
            else:
                await self.compiler.workspace.update()
        exchanges=()
        if self.grant.paired_dm and inv.role=="monolith" and not binding.get("read_test"):
            from . import feedback
            version=self.inbox.deps.version("paired.conversation")
            fetched=await asyncio.to_thread(feedback.read,j,self.grant,inv,self.previous_feedback)
            if self.inbox.deps.valid({"paired.conversation":version}):
                exchanges=fetched
        render = dict(exchanges=exchanges)
        if (self.image_cognition and not binding.get("read_test")
                and (not self.grant.managed_image or inv.role=="monolith")
                and (not self.cfg.common_projection or inv.role=="monolith")):
            profile=self.grant.backends[binding["provider"]]
            render["image_frame"]=await asyncio.to_thread(self.image_cognition.frame,inv,profile)
        if (self.cfg.shared_mind and (inv.role=="responder" or
                (self.cfg.unified_agency or self.grant.research_inbox) and inv.role=="monolith")
                and not binding.get("read_test")):
            from .cognitive_view import project
            profile=self.grant.backends[binding["provider"]]
            render["shared_view"]=await asyncio.to_thread(project,j,self.grant,inv,profile,
                                                          self.compiler.workspace,frame=render.get("image_frame"))
        if loan:render["side_draft"]=loan.proof()
        render["allow_provisional"]=bool(not loan and self.grant.purpose=="synthetic" and self._local_image_transport())
        p, candidates = self.compiler.compile(inv, binding, item.id, self.ledger.remaining(), **render)
        if self.common_attention and inv.role=="monolith":
            row,info,_=self.image_cognition._idle_state()
            active_plan=info.get("active")
            if active_plan and active_plan["thread"]==inv.thread:
                if p.manifest.get("background_plan")!=dict(ref=row.ref,sources=active_plan["refs"]):
                    from .common_workspace import BackgroundNotSelected
                    raise BackgroundNotSelected("background_not_selected")
        if offer:
            require(p.manifest.get("peer_relay")==offer.data["source"],"peer_relay_not_presented")
        if self.image_cognition:
            from .cognition_compute import admit, ComputeNeed
            presented=any(row["kind"]=="image_workspace" for row in p.manifest["included"])
            frame=render.get("image_frame") or {}
            evidence = tuple(frame.get("refs", ())) if presented else ()
            dropped = {m["id"] for m in p.manifest["omitted"] if m["kind"] == "cwm_card"}
            if presented and dropped and frame.get("common_projection"):
                # Only actually packed publications constitute required evidence.
                # Preserve the full pre-filter revision fence, including omissions.
                evidence = tuple(sorted({ref for card, origin in zip(frame["cards"], frame["native_cards"], strict=True)
                                         if origin["id"] not in dropped for ref in card["refs"]}))
            admit(self,inv,p,ComputeNeed(evidence=evidence,
                       versions=tuple(frame.get("dependencies",{}).items()) if presented else ()))
        e = p.envelope
        self.controls.check(inv.role,e["fence"])
        if loan:
            loan.check(self,envelope=e,manifest=p.manifest)
            require(p.manifest.get("side_draft")==loan.proof() and not p.manifest.get("first_reply"),"side_binding")
        require(not self.draining,"drain_before_admission")
        require(self.controls.room(inv.role),"time_margin")
        if routing is not None and any(self.inbox.relevant(inv.thread)):
            routing=None
        prior = self.arbiter.snapshot()
        snapshot = self.arbiter.commit(plan)
        try:
            if loan:
                await asyncio.to_thread(self.ledger.reserve,p,dict(plan,queued=item.queued),snapshot,read_loan=loan)
            else:
                await asyncio.to_thread(self.ledger.reserve, p, dict(plan, queued=item.queued), snapshot,routing=routing)
        except BaseException:
            self.arbiter = Arbiter(self.cfg, prior)
            raise
        active = self.active = Activity(self, p, candidates,read_loan=loan)
        task = None
        rec = None
        mirror = self.mirror
        local_mirror = mirror is not None and self._local_image_transport()
        local_stop = False
        try:
            if mirror:
                # No new outer reservation after a local drain. Without an
                # acknowledged outer ticket retain conservative accounting.
                require(not self.draining,"drain_before_dispatch")
                active.ticket = await mirror(p)
            try:
                active.sending()
                if self.draining:
                    if self.mirror is not None:
                        raise Rejected("drain_before_dispatch")
                    # No mirror and no adapter task has ever existed. This
                    # owner can positively attest zero egress, not refund
                    # the already booked local permit.
                    rec=bound_receipt(p,"rejected",reason="changed_before_send",
                                      activity=None,usage=None,calls=0)
                else:
                    task = asyncio.create_task(active.backend.run(p, active))
            except Rejected as exc:
                from .dynamics_view import SelfSnapshotChanged
                local_snapshot_change = (isinstance(exc, SelfSnapshotChanged) and task is None
                                         and "outer" not in (active.ticket or {}))
                ticket = active.ticket
                local_stop = (task is None and not active.presented and active.stopped
                              and self.controls.status(e["role"]) in ("stop", "pause", "role_stopped")
                              and local_mirror and self.mirror == mirror and ticket is not None
                              and "outer" not in ticket and ticket.get("id") == e["request"]
                              and ticket.get("sha") == e["payload_hash"])
                if local_stop:
                    rec=bound_receipt(p,"rejected",reason="stopped_before_send",activity=None,usage=None,calls=0)
                elif local_snapshot_change or loan and task is None and active.ticket is None:
                    # This branch has no adapter task or outer withdrawal obligation.
                    rec=bound_receipt(p,"rejected",reason="changed_before_send",activity=None,usage=None,calls=0)
                elif not (active.ticket and "outer" in active.ticket and hasattr(active.backend,"withdraw")):
                    raise
                # A mirrored reservation requires the existing positive
                # outer withdrawal proof. Never synthesize it locally.
                else:
                    task=asyncio.create_task(active.backend.withdraw(p))
            if task is not None:
                rec = await active.wait(task)
                if rec is None:
                    # Timeouts cannot be renewed by keep-alives. Revoke before signalling.
                    if not active.stopped:
                        cause=self.controls.status(e["role"])
                        await self._interrupt(active, cause or "inactivity")
                    grace = max(0, min(2, self.controls.left()/1000))
                    done, _ = await asyncio.wait([task], timeout=grace)
                    rec = task.result() if done and not task.cancelled() else unknown(p, "interrupt_unconfirmed")
            require(type(rec) is Receipt and rec.request == item.id, "wrong_activity")
            require(all(getattr(rec, k) == e[k] for k in
                        ("epoch", "provider", "model", "generation", "grant")), "receipt_binding")
            rec.wire()
            rec = check_native(rec,e)
        except (Exception, asyncio.CancelledError):
            # A reservation before any adapter dispatch is still counted against the local ceiling.
            local_stop = False
            rec = (unknown(p, "transport_or_schema") if task is not None else
                   bound_receipt(p, "rejected", reason="before_dispatch", activity=None, usage=None))
        finally:
            active.terminal = True
            self.active = None
            elapsed = max(0, int((self.controls.monotonic()-active.start)*1000))
            if task and not task.done():
                self.detached.add(task)
                task.add_done_callback(lambda t: self._detach(t, elapsed))
                task.cancel()
        self.arbiter.settle(inv.thread, elapsed)
        async with self.mutations:
            settlement = {"local_stop": True} if local_stop else {}
            row = await asyncio.to_thread(self.ledger.settle, rec, elapsed, self.arbiter.snapshot(), **settlement)
        usable = self.valid(e) and not active.stopped
        if active.steered:
            await asyncio.to_thread(self.inbox.steer_boundary, e["thread"], e["request"],
                                    tuple(active.steered), usable and self.valid(e))
        if loan and loan.persist_draft and not active.stopped:
            from .parked_read import record_provisional
            await asyncio.to_thread(record_provisional,loan,row,rec)
        if loan and (loan.common_board or loan.persist_draft):
            # The ordinary signed compute receipt is retained; the tool-free
            # draft's volatile transcript and cognitive credit are not.
            retire=getattr(active.backend,"retire",None)
            if retire:await retire(e["session"])
        elif row.data["state"] == "completed":
            checkpoint = getattr(active.backend, "checkpoint", lambda _: None)(e["session"])
            await asyncio.to_thread(self.sessions.sync, row, checkpoint)
        outcome = Outcome(item.id,row.data["state"],rec,usable and self.valid(e),active.interruption)
        if self.image_cognition and not loan:
            await asyncio.to_thread(self.image_cognition.receipt,p,outcome)
        return outcome

    def _detach(self, task, elapsed):
        self.detached.discard(task)
        if not task.cancelled():
            # No automatic late action. Only an authenticated terminal can close the reservation.
            try:
                result = task.result()
                if type(result) is Receipt and result.remote_end and result.harness_end:
                    self.control_log.append(("late_receipt", result.request, result))
            except Exception:
                pass

    async def reconcile(self, receipt, elapsed_ms=0):
        async with self.mutations:
            return await asyncio.to_thread(self.ledger.settle, receipt, elapsed_ms)

    async def _interrupt(self, a, reason):
        if not a.stopped:
            a.interruption = reason
        a.stopped = True
        a.signal.set()
        async with self.mutations:
            changed = await asyncio.to_thread(self.ledger.cancel, a.e["request"])
        if not changed or a.terminal:
            return "raced"
        callback = getattr(a.backend, "interrupt", None)
        try:
            answer = await asyncio.wait_for(callback(a.e["request"]), 1) if callback else "unsupported"
        except Exception:
            answer = "unknown"
        result = one(answer, ("accepted", "unsupported", "unknown", "raced"))
        self.control_log.append(("interrupt", a.e["request"], result))
        await asyncio.to_thread(self.j.emit, "compute.cancel", facts=dict(request=a.e["request"],
                                reason=reason, acknowledgement=result))
        return result

    async def steer(self, ident):
        """An ACK is transport evidence only. No acknowledgement advances input cursors."""
        a = self.active
        if not self.grant.steering or not a or not a.presented or a.terminal or a.stopped:
            return "next_boundary"
        e = a.e
        if a.packet.manifest.get("read_test") or e["role"]!="monolith" or e["mode"]!="codex_session":
            return "unsupported"
        self.controls.check(e["role"],e["fence"])
        record = self.j.get("inbox",ident,required=True)
        obs = record.data["observation"]
        require(obs["source"]!="paired.dm" and obs["phase"] in ("final","edited") and
                e["thread"] in obs["threads"] and ident not in a.packet.manifest["shown"] and
                record.data["ordinal"]>0 and not a.steered.get(ident) and ident in
                dict(self.inbox.relevant(e["thread"])),"ineligible_steer")
        a.profile.allows(record.domains,e["role"])
        a.steered[ident] = "requested"
        # A crash between write and reply must leave an explicit reconcile
        # marker. There is no blind retry on the next model admission.
        intent = await asyncio.to_thread(self.inbox.intervention,e["thread"],ident,e["request"],
                                         "requested")
        try:
            if self.active is not a or a.terminal:
                status = "raced"
            else:
                status = one(await a.backend.steer(e["request"],ident,record),
                             ("accepted","raced","unknown","unsupported"))
        except Exception:
            status = "unknown"
        if status=="accepted" and (self.active is not a or a.terminal):
            status = "unknown"
        a.steered[ident] = status
        await asyncio.to_thread(self.inbox.intervention,e["thread"],ident,e["request"],
                                status,intent)
        return status

    async def drain(self):
        """Stop admitting and keep the current compute/commit under its original deadline."""
        if self.draining:
            return
        self.draining = True
        self.drain_requested.set()
        self.wake.set()
        await asyncio.to_thread(self.j.emit,"runtime.drain",facts=dict(
            queued=len(self.queue), active=self.active.e["request"] if self.active else None))

    async def control(self, reason, role=None):
        """No queue, file or wire operation precedes revocation."""
        self.controls.stop(reason, role)
        if not role:
            self.drain_requested.set()
        a = self.active
        self.wake.set()
        if a and (not role or self.controls.status(a.e["role"])) and reason != "drain":
            a.stopped = True
            await self._interrupt(a, reason)
        await asyncio.to_thread(self.j.emit, "runtime.control", facts=dict(
            reason=reason, role=role, epoch=self.controls.epoch, scopes=self.controls.scopes.copy()))

    async def close(self, *, force=False, seconds=4):
        if self.closing:
            return
        self.closing = True
        if not self.controls.reason:
            await self.control("force" if force else "drain")
        self.wake.set()
        if self.runner:
            done, _ = await asyncio.wait([self.runner], timeout=seconds)
            if not done:
                if self.active:
                    await self._interrupt(self.active, "drain_deadline")
                self.runner.cancel()
            await asyncio.gather(self.runner, return_exceptions=True)
        if self.compiler.workspace:
            await self.compiler.workspace.drain()
        for backend in self.providers.values():
            close = getattr(backend, "close", None)
            if close:
                await asyncio.wait_for(close(), timeout=max(1, seconds))
        await asyncio.to_thread(self.j.emit, "runtime.stopped", facts=self.ledger.report())
