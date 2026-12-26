"""Opt-in admission for real thinkers/step, bin/llm, bin/context and bin/shellm.

The existing dispatcher is the lifetime authority. In v2 its native subscription
matches write wake *hints* to a nonblocking descriptor. Only the single owner
can admit a step. The same root log supplies the durable cursor after lost hints.
"""
from __future__ import annotations

import asyncio
from .. import meter
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import signal
import tempfile

from sandbox import profile
from .. import attention, budget
from ..codec import Rejected, canonical, fields, one, parse, public_data, require, uid
from ..runtime import session
from .actions import Broker
from .context import Invocation
from .common_workspace import BackgroundNotSelected
from .inbox import PendingRevision
from .journal import change, integer, uuid4
from .policy import ScopedNativeEntryDeclined, NativeSelectionDeclined
from .threads import Threads, note_actions_live
from .transport import RELAY_FD, Relay

HINT = "HEADLONG_H01_HINT_FD"
ALIAS = "h01-managed"
PRIMARY = ("monolith", "responder")


CLASSES = {"monolith": ("monolith", "recap"), "responder": ("responder", "notes")}


def prepare(n, c, controls):
    """Refuse extra entry points including start/stop scripts in an old identity."""
    require(not n.running and not n.lab_fds and not (n.run/"dispatcher.token").exists()
            and not (n.run/"step_pids").exists() and not (n.id/".env").exists()
            and not (n.id/".shellm/.env").exists(), "running_or_unreviewed")
    require(os.geteuid()!=0 and n.home.resolve(strict=True)==n.home, "lab_required")
    require(controls.grant.purpose=="synthetic" or
            (n.name=="pisces" and c.cfg["identity_scope"]=="single_user"
             and Path("/proc/thread-self/children").is_file()), "private_worker")
    profile.install(n, c)
    overlay, stock = Path(n.env["THINKERS_DIR"]), n.repo/"thinkers"
    require(overlay!=n.id/"thinkers", "profile_required")
    def paths(folder):
        return {p.relative_to(folder) for p in folder.rglob("*")}
    require(profile.digest(overlay/"_lib/h01.sh")==profile.OVERLAY, "unreviewed_overlay")
    custom = {Path("_lib/h01.sh"), Path("monolith/shellm.md"), Path("monolith/prompt.md")}
    ledger = Path(".retired_done")
    require((overlay/ledger).is_file() and (overlay/ledger).stat().st_size < 512, "retired_marker")
    require(paths(overlay)==(paths(stock)-{Path("README.md")})|custom|{ledger}, "unreviewed_tree")
    for rel in paths(overlay)-custom-{ledger}:
        if rel.name=="subscriptions.jsonl":
            expected = [dict(parse(x),traj_id=c.root) for x in
                        (stock/rel).read_text().splitlines() if x]
            actual = [parse(x) for x in (overlay/rel).read_text().splitlines() if x]
            require(expected==actual, "subscription_changed")
        elif (overlay/rel).is_file():
            require(profile.digest(overlay/rel)==profile.digest(stock/rel), "unreviewed_thinker")
    # The native overlay is temporary. Existing personas, templates and knowledge stay untouched.
    with (overlay/"monolith/shellm.md").open("w") as output:
        output.write((budget.BASE/"thinkers/continuous/shellm.md").read_text())
        if controls.grant.auxiliary:
            output.write("\nThe operator permits a bounded local analysis using stdin into llm. "
                         "It cannot run commands. It shares this grant and may be refused.\n")
    (overlay/"monolith/prompt.md").write_text(
        (budget.BASE/"thinkers/continuous/prompt.md").read_text())
    time = str(max(1,(controls.left()+999)//1000))
    n.env["HEADLONG_H01_RECAP_CLAIMS"] = tempfile.mkdtemp(dir=n.home/"tmp",prefix="recap-")
    if controls.grant.native_history:
        n.env["HEADLONG_H01_CONTEXT_TARGET"]=str(min(p.target for p in controls.grant.profiles))
        n.env["RECAP_MAX_WINDOW_BYTES"]=str(meter.INPUT_FRAME)
        n.env["THINK_CONTEXT_TAIL"]=str(meter.PROTOCOL_ROWS)
        n.env["MONOLITH_RELATED_MEMORIES"]=str(meter.PROTOCOL_ROWS)
        n.env["GOALS_MAX"]=str(meter.PROTOCOL_ROWS)
    n.env["HEADLONG_H01_NATIVE_HISTORY"]="1" if controls.grant.native_history else "0"
    n.env.update(HEADLONG_H01_MANAGED="2", HEADLONG_H01_WINDOW="1", THINK_MODEL=ALIAS,
                 LLM_MODEL=ALIAS, SHELLM_MODEL=ALIAS, SHELLM_FAST_MODEL=ALIAS,
                 MONOLITH_REPLY_MODEL=ALIAS, RESPONDER_NOTES_MODEL=ALIAS,
                 SHELLM_MAX_ITERATIONS="", LLM_RETRIES="0", SHELLM_EMPTY_RESPONSE_RETRIES="0",
                 LLM_MAX_TIME=time, RESPONDER_MAX_TIME=time, RESPONDER_STRUCTURED="0",
                 RESPONDER_PERSON_NOTES_SYNC="1", MONOLITH_SHARE_HINT_EVERY="0",
                 SHELLM_MAX_TOKENS=str(controls.grant.receive), ROLLUP_MAX_SEALS="1",
                 RESPONDER_MAX_TOKENS=str(controls.grant.ordinary_receive),
                 SHELLM_MAX_EXEC_TIME=str(controls.grant.tool_seconds+8),
                 SHELLM_INACTIVITY_TIMEOUT=str(controls.grant.tool_seconds+5))


def presented(control, run):
    with session(control) as r:
        r.drain()
        return attention.presented(r, run)


@dataclass(frozen=True)
class Slice:
    id: str
    role: str
    thread: str
    run: str | None
    code: int
    units: list
    errors: list
    jobs: list
    finish: str


def terminal_refusal(u):
    from .ledger import metered_refusal
    receipt = u.get("receipt") or {}
    if receipt.get("reason")=="idle_timeout":
        # The two monotonic timestamps are rounded down to milliseconds.
        elapsed,limit=u.get("elapsed_ms"),u.get("inactivity_ms")
        if not (u.get("provider")=="codex" and u.get("mode")=="codex_ephemeral"
                and receipt.get("provider")=="codex"
                and type(elapsed) is int and type(limit) is int and 0<limit<=elapsed+1):
            return False
    elif u.get("cancel_at"):
        return False
    return (u["role"] == "monolith" and u["state"] == "rejected"
            and u.get("accounting") == "known" and u.get("presented") is not None
            and receipt.get("effort") == u["effort"]
            and metered_refusal(receipt, u["receive"])
            and (u.get("held") is None or u.get("amount") is not None
                 and 0 <= u["amount"] <= u["held"]))


def terminal_limit(u):
    """A fully metered completed model turn may yield without dispatching its output."""
    r=u.get("receipt") or {}
    usage=r.get("usage") or {}
    if not (u["role"]=="monolith" and u["state"]==r.get("state")=="rejected"
            and r.get("harness_end") and r.get("remote_end") and u.get("presented") is not None
            and u.get("accounting")=="known" and usage.get("in_tok",0)>0
            and usage.get("out_tok",0)>0 and r.get("retries")==0):
        return False
    if u["provider"]=="codex":
        return r.get("reason")=="output_limit"
    from .providers.deep_wire import metered_limit
    return (u["provider"]=="deepseek" and metered_limit(r,u["receive"])
            and (r["reason"]=="incomplete_length" or
                 u.get("amount") is not None and u.get("held") is not None and
                 0<=u["amount"]<=u["held"]))


class Host:
    def __init__(self, gateway, native, *, public=None, guard=None, desktop_bridge=None):
        self.g, self.n, self.c = gateway, native, gateway.j.control
        self.broker = Broker(gateway, native, public=public)
        self.desktop_bridge=desktop_bridge
        if gateway.grant.research_inbox and gateway.grant.purpose == "private":
            from .cwm_scope import Owner
            gateway.cwm = gateway.compiler.cwm_filter = gateway.inbox.cwm = Owner(gateway)
            self.broker.h04_history_observer = gateway.cwm.history
        self.outer = self.g.mirror
        self.old_guard = self.g.controls.guard
        self.lifecycle = self.g.controls.lifecycle
        self.authorize = guard
        self.launches = {}
        self.read_parks = {}
        self.parked_read_enabled=False
        self.wake = asyncio.Event()
        self.hints = {}
        self.pin = self.file = self.watcher = None
        self.closed = False

    async def __aenter__(self):
        require(self.g.runner and self.g.grant.mode=="active", "gateway_required")
        await asyncio.to_thread(prepare, self.n, self.c, self.g.controls)
        self.n.env["HEADLONG_H01_WORKSPACE"] = "1" if self.g.compiler.workspace else "0"
        await self.broker.recover()
        require(not any(x.data["state"]=="unknown" for x in self.g.j.items("action").values()),
                "unknown_actions")
        # A blocked owner may record recovery evidence but cannot arm a budget.
        await asyncio.to_thread(budget.provision, self.c.directory, self.g.controls)
        read, write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        listener = fcntl.fcntl(write,fcntl.F_DUPFD_CLOEXEC,96)
        os.close(write)
        loop = asyncio.get_running_loop()
        self.file = read
        loop.add_reader(read, self._hint)
        self.n.env[HINT] = str(listener)
        self.n.lab_fds = (listener,)

        def start():
            self.g.controls.check(None)
            self.n.start()

        starting = asyncio.create_task(asyncio.to_thread(start))
        try:
            await asyncio.shield(starting)
            self.pin = (self.n.run/"dispatcher.token").read_bytes()
            await asyncio.to_thread(budget.activate, self.c.directory, self.g.controls)
            self.g.controls.check(None)
        except BaseException:
            # A cancelled await does not cancel the native startup thread.
            await asyncio.gather(starting, return_exceptions=True)
            try:
                await asyncio.to_thread(budget.pause, self.c.directory)
            finally:
                loop.remove_reader(read)
                os.close(read)
                if self.n.running:
                    await asyncio.to_thread(self.n.stop)
            raise
        finally:
            self.n.lab_fds = ()
            del self.n.env[HINT]
            os.close(listener)
        self.g.mirror = self.before
        self.g.controls.lifecycle = self.permitted
        if self.g.cfg.self_model:
            self.g.self_model_host = self
        self.watcher = asyncio.create_task(self.watch())
        if self.desktop_bridge is not None:
            self.desktop_bridge.start()
        return self

    def _hint(self):
        try:
            chunk = os.read(self.file, 4096)
        except BlockingIOError:
            return
        if not chunk:
            asyncio.get_running_loop().remove_reader(self.file)
        else:
            for name_ in chunk.decode("ascii","ignore").splitlines():
                if name_ in PRIMARY:
                    self.hints[name_] = self.hints.get(name_,0)+1
        self.wake.set()

    def permitted(self, role):
        """A named stop and dispatcher death are fences even ahead of the watcher."""
        try:
            lane = ("monolith" if role in ("recap", "auxiliary") else
                    "responder" if role=="notes" else role)
            if self.closed or (self.n.run/"dispatcher.token").read_bytes()!=self.pin:
                return False
            if lane and lane not in (self.n.run/"active_thinkers").read_text().splitlines():
                return False
            return self.lifecycle(role)
        except OSError:
            return False

    async def before(self, p):
        self.g.controls.check(p.envelope["role"], p.envelope["fence"])
        binding = self.launches.get(p.envelope["segment"])
        if p.manifest.get("side_draft") is not None:
            # Only the existing local synthetic loan may reserve through
            # this native budget mirror. It does not get a Launch or reply.
            with self.g.j._mutex:
                active = self.g.active
                loan = getattr(active,"read_loan",None)
                require(active and loan and active.packet is p and
                        self.outer is None and not binding and self.g.mirror==self.before
                        and loan.owner.h is self,"side_binding")
                u = self.g.j.get("unit",p.envelope["request"],required=True).data
                require(u["state"]=="reserved" and u["accounting"]=="reserved" and
                        u["manifest"]==p.manifest and all(u[k]==p.envelope[k] for k in
                        ("request","thread","segment","epoch","provider","grant","payload_hash"))
                        and p.manifest["side_draft"]==loan.proof(),"side_binding")
                loan.check(self.g,envelope=p.envelope,manifest=p.manifest)
        elif p.manifest.get("read_test"):
            require(not binding and self.g.sessions.staged(p.envelope) and
                    all(s.thread!=p.envelope["thread"] for s in self.launches.values()),
                    "unsafe_read_test")
        else:
            require(binding and p.envelope["role"] in (*CLASSES[binding.role],"auxiliary")
                    and p.envelope["thread"]==binding.thread, "unbound_origin")
        if binding and binding.reply:
            await binding.reply.claim(p)
        ticket = await asyncio.to_thread(budget.reserve_packet, self.c.directory, self.g.controls,p)
        if self.outer:
            ticket["outer"] = await self.outer(p)
        return ticket

    async def watch(self):
        controls = self.g.controls
        observed = (self.g.draining, frozenset(controls.disabled))
        try:
            while not self.closed and not controls.reason:
                cap = await asyncio.to_thread(budget.snapshot,self.c.directory)
                if controls.reason:
                    break
                if not controls.left() or cap["expired"]:
                    await self.g.control("expired")
                elif not self.permitted(None):
                    await self.g.control("ownership_loss")
                elif cap["paused"] or not self.old_guard():
                    await self.g.control("pause")
                else:
                    for lane in PRIMARY:
                        if controls.reason:
                            break
                        if lane not in controls.disabled and not self.permitted(lane):
                            await self.g.control("stop", lane)
                if controls.reason:
                    break
                scope = (self.g.draining, frozenset(controls.disabled))
                if scope != observed:
                    self.wake.set()
                    observed = scope
                await asyncio.sleep(.06)
            if controls.reason and not self.closed:
                await self.broker.stop()
                self.wake.set()
        except Exception:
            if not controls.reason:
                await self.g.control("force")
            self.wake.set()

    async def step(self, thread, *, trigger=None, reply=None, dependencies=(), sources=()):
        """Issue one local native stretch. Never directly process a model-provided role."""
        require(not reply or not self.g.cfg.unified_agency,"unified_author")
        require(not reply or not self.g.grant.event_dm,"event_dm_scope")
        role = "responder" if reply else "monolith"
        try:
            self.g.controls.check(role)
        except Rejected:
            controls=self.g.controls
            # This exact exception has no Launch, permit, or provider effect.
            # Do not reclassify any other native/authority rejection.
            if (role=="monolith" and controls.scoped_stopped(role) and
                    not self.g.draining):
                raise ScopedNativeEntryDeclined(controls.fence(role)) from None
            raise
        t, w = Threads(self.g.j).get(thread)
        if (role=="monolith" and not self.g.draining
                and t.data["state"] in ("dormant","archived")
                and not any(x.thread==thread for x in self.launches.values())):
            raise NativeSelectionDeclined(thread,t.ref)
        require(not self.g.draining and t.data["state"]=="runnable" and
                sum(s.role==role for s in self.launches.values())<
                (1 if reply else self.g.cfg.admitted) and
                all(x.thread != thread for x in self.launches.values()), "not_admitted")
        if reply:
            require(trigger and trigger.get("type")=="message" and
                    trigger["step_id"]==reply.incoming and self.g.grant.paired_dm, "unpaired")
        else:
            require(not trigger or trigger.get("type") in
                    ("manual-trigger","observation","action","merge","monolith-wake"), "trigger")
        runner = Launch(self, thread, role, reply, tuple(dependencies), tuple(sources))
        self.launches[runner.segment] = runner
        try:
            return await runner.step(trigger or {"type":"manual-trigger","source":"continuity"})
        finally:
            self.launches.pop(runner.segment,None)
            self.wake.set()

    async def __aexit__(self, typ, value, tb):
        self.closed = True
        if self.desktop_bridge is not None:
            await self.desktop_bridge.stop()
        if self.watcher:
            self.watcher.cancel()
            await asyncio.gather(self.watcher, return_exceptions=True)
        if self.launches:
            await self.g.control("force" if typ else "drain")
            await self.broker.stop()
            for lane in list(self.launches.values()):
                await lane.kill()
        asyncio.get_running_loop().remove_reader(self.file)
        os.close(self.file)
        try:
            await asyncio.to_thread(self.n.stop)
        finally:
            self.g.mirror = self.outer
            self.g.controls.lifecycle = self.lifecycle
            await asyncio.to_thread(budget.pause,self.c.directory)


class Launch:
    def __init__(self, host, thread, role, reply, dependencies, sources):
        self.host, self.thread, self.role, self.reply = host, thread, role, reply
        self.dependencies, self.sources = dependencies, sources
        self.g, self.j = host.g, host.g.j
        self.segment, self.run, self.proc = uuid4(), None, None
        self.latest, self.units, self.jobs = {}, [], []
        self.proposals = []
        self.tool_refs = ()
        self.verified_rows={}
        self.note_input=None
        self.authorized = self.code = None
        self.finish = None

    def check(self, role):
        self.g.controls.check(role)
        if self.host.authorize:
            self.host.authorize(self.thread, role)

    def truncate(self, unit):
        """Tell the adapter to close this run without producing an assistant message."""
        require(terminal_limit(unit) and self.role=="monolith" and not self.authorized,
                "limit_not_terminal")
        self.finish="output_limit"
        return dict(request=unit["request"],role=self.role,boundary=self.finish,
                    effective=unit["receipt"]["effort"],elapsed_ms=unit["elapsed_ms"],
                    usage=unit["receipt"]["usage"])

    def yield_proposal(self,unit):
        from .providers.deep_wire import correctable
        require((correctable(unit["receipt"]) or terminal_refusal(unit))
                and self.role=="monolith" and not self.authorized,
                "invalid_yield")
        self.finish="proposal_rejected"
        return dict(request=unit["request"],role=self.role,boundary=self.finish,
                    effective=unit["receipt"]["effort"],elapsed_ms=unit["elapsed_ms"],
                    usage=unit["receipt"]["usage"])

    async def call(self, req):
        fields(req, ("role","model","prompt"))
        require(req["model"]==ALIAS, "native_model_pin")
        role = one(req["role"], CLASSES[self.role])
        self.check(role)
        require(role!="monolith" or self.run, "run_required")
        if role=="responder":
            require(role not in self.latest, "already_composed")
        if role=="notes":
            require(self.reply and self.reply.allow_notes, "notes_order")
        if self.reply:
            self.reply.check(role)
        if role=="notes" and "notes" not in self.g.grant.backends[self.g.grant.primary].roles:
            # A read-only notes policy still lets the responder consult old
            # notes. Skip the optional rewrite before creating a model unit.
            return dict(role="notes",boundary="notes_read_only")
        prompt = fields(req["prompt"], ("system","max_output","messages"))
        prompt["max_output"] = min(integer(prompt["max_output"],1),
                                   self.g.grant.receive if role=="monolith" else self.g.grant.ordinary_receive)
        if role == "recap":
            # A rollup that never supplied a terminal receipt must not be
            # submitted again by the next ordinary wake. The native recap
            # builder can still render its existing sealed summaries.
            from ..codec import hashed
            from .ledger import RECAP_UNTIL_MS, interrupted_recap, quarantined, recap_input
            fingerprint = hashed(prompt)
            from .restart_review import for_proof
            reviewed = [row.data for row in self.j.items("unit").values()
                        if row.data.get("state") == "quarantined" and quarantined(row.data)]
            holds = [u for u in reviewed if u.get("role") == "recap"]
            pause_until = max([RECAP_UNTIL_MS] + [
                a.until * 1000 for u in reviewed if (a := for_proof(u["quarantine"]))])
            # Two consecutive failed optional rollups on this paired window.
            # Keep the existing summaries and leave all foreground roles alone.
            paused = (self.g.grant.paired_dm and self.g.grant.until_ms <= pause_until
                      and len(holds) >= 2 and any(interrupted_recap(u) for u in holds))
            if paused or any(recap_input(u) == fingerprint for u in holds):
                return dict(role="recap", boundary="unconfirmed_recap")
        if role=="monolith" and (self.g.cfg.unified_agency or self.g.grant.event_dm):
            # Update only the native system instruction, never past messages.
            prompt["system"]=prompt["system"].replace(
                "Only the responder handles immediate replies.",
                "Only the current communication offer permits a paired message proposal.")
        material=steps=excluded=()
        if self.g.grant.native_history and self.reply and role in ("responder","notes"):
            from .scope import dialogue
            origin=prompt["messages"][-1].get("note_from") if role=="notes" else None
            prompt,steps,excluded=dialogue(self.j,role,prompt,self.reply.incoming)
            if role=="notes":
                self.note_input=(prompt["messages"][-1]["content"],origin)
            self.check(role)
        if self.g.grant.native_history and role=="monolith":
            from .parts import unframe
            prompt,material=unframe(prompt,self.verified_rows)
        inv = Invocation(role,self.thread,self.segment,prompt,self.dependencies,
                         tuple(dict.fromkeys([*self.sources,*self.tool_refs,*([self.run] if self.run else [])])),
                         prior_jobs=tuple(self.jobs) if role=="monolith" else (),native_parts=material,
                         dialogue_steps=steps,withdrawn=excluded,
                         dialogue_trigger=self.reply.incoming if steps else None)
        self.tool_refs=()
        try:
            outcome = await self.g.submit(inv)
        except Rejected as exc:
            # An elective drain can arrive between shellm's gap check and
            # admission. No request, receipt, usage, model output or action
            # exists for the queued invocation. A revocation remains an error.
            if (str(exc)=="drain_before_admission" and self.g.draining
                    and self.role==role=="monolith" and not self.authorized):
                self.check(role)
                self.finish="drain"
                return dict(role=role,boundary="drain_before_admission")
            if str(exc)=="time_margin":
                self.finish="time_margin"
            elif str(exc)=="peer_relay_stale":
                self.finish="stale"
            elif isinstance(exc, (PendingRevision, BackgroundNotSelected)) and self.role==role=="monolith" and not self.authorized:
                # Current evidence/selection changed before reservation. End
                # only this slice; the next normal wake must re-evaluate.
                self.finish="stale"
            elif str(exc)=="peer_relay_not_presented":
                self.finish="yield"
            raise
        self.units.append(outcome.id)
        u = self.j.get("unit", outcome.id, required=True).data
        self.latest[role] = u
        from .providers.deep_wire import correctable
        if not outcome.usable and role=="monolith" and correctable(u["receipt"]):
            return await self.tools(outcome,inv)
        if (not outcome.usable and outcome.interruption=="background_observation"
                and outcome.state!="unknown"):
            self.finish="yield"
            raise Rejected("background_observation")
        if not outcome.usable:
            self.finish = ("stale" if outcome.state=="completed" or
                           u.get("accounting")=="withdrawn" else outcome.state)
            if terminal_limit(u):
                return self.truncate(u)
            if terminal_refusal(u):
                return self.yield_proposal(u)
            raise Rejected("unusable_result")
        if outcome.receipt.tools:
            return await self.tools(outcome,inv)
        response = outcome.receipt.response
        if role=="responder":
            response = await self.reply.select(response,u)
        return dict(request=outcome.id, response=response, role=role,
                    effective=outcome.receipt.effort, elapsed_ms=u["elapsed_ms"],
                    usage=outcome.receipt.usage)

    async def tools(self, outcome, invocation):
        from .tools import native_tools
        return await native_tools(self, outcome, invocation)

    async def handle(self, op, data):
        self.check(self.role)
        if op=="model":
            return await self.call(data)
        if op=="execute":
            fields(data, ("run","script","rundir"))
            require(data["run"] == self.run and self.authorized and self.code, "proposal_required")
            current, self.authorized = self.authorized, None
            return await self.host.broker.execute(current,self.run,self.code,data["rundir"],data["script"])
        fields(data, ("args","body"))
        args, body = data["args"], data["body"]
        if self.reply:
            return await self.reply.hook(self, op, args, body)
        require(self.role=="monolith" and len(args)==1, "role_binding")
        if op=="recap":
            import re
            unit = self.latest.get("recap")
            require(not self.run and not body and unit and self.g.valid(unit)
                    and re.fullmatch(r"[0-9]{1,12}-[0-9]{1,12}-[0-9]{1,12}",args[0]),
                    "stale_summary")
            return {}
        if op=="background":
            require(self.g.compiler.workspace and not self.run,"workspace_scope")
            await self.g.compiler.workspace.update(body)
            return {}
        if op=="gap":
            require(self.run in (None, uid(args[0])) and not body, "run_changed")
            self.run = args[0]
            previous=self.latest.get("monolith")
            account=None
            if previous:
                account=await self.g.provider_at_gap(previous["provider"], self.role)
                self.check(self.role)
            t, _ = Threads(self.j).get(self.thread)
            if self.g.draining:
                self.finish = "drain"
            elif not note_actions_live(self.j, self.jobs, self.g.inbox.deps.pending):
                self.finish = "stale"
            elif not self.g.controls.room("monolith"):
                self.finish = "time_margin"
            elif not self.g.ledger.remaining() or (account and account["units"]>=account["limit"]):
                self.finish="budget"
            elif account and not account["left"]:
                self.finish="yield" if account["unsettled"] else "budget"
            elif t.data["state"] != "runnable":
                self.finish="yield"
            else:
                if previous:
                    with self.j._mutex:
                        rate_ready=self.g.ledger.rate_ready(previous["provider"])
                    if not rate_ready:
                        self.check(self.role)
                        self.finish="yield"
                        return dict(stop=True)
                return dict(stop=False)
            return dict(stop=True)
        if op=="unparsed":
            # Only shellm's own parser can mark an unaccepted response. Neither
            # the returned text nor an arbitrary exit 78 authorizes this yield.
            unit=self.latest.get("monolith")
            require(uid(args[0])==self.run and not body and not self.authorized and
                    unit and self.units[-1]==unit["request"] and unit["state"]=="completed"
                    and unit["accounting"]=="known" and unit.get("presented") and
                    unit["receipt"]["remote_end"] and unit["receipt"]["harness_end"]
                    and not any(a.data.get("request")==unit["request"]
                                for a in self.j.items("action").values()),"parser_boundary")
            self.finish="proposal_rejected" if self.g.valid(unit) else "stale"
            return {}
        if op=="complete":
            require(not self.run or body==self.run, "run_changed")
            if self.run:
                await asyncio.to_thread(presented, self.host.c, self.run)
            return {}
        require(op=="proposal" and uid(args[0])==self.run and not self.authorized
                and self.latest.get("monolith"), "wrong_hook")
        if body=="":
            # shellm checks the hook before its native no-code FINAL path.
            # No script or execution ticket is created for an ordinary text return.
            require(self.g.valid(self.latest["monolith"]),"stale_at_proposal")
            return {}
        self.code = body
        proposal = asyncio.create_task(self.host.broker.propose(
            self.latest["monolith"]["request"], self.run, body))
        self.proposals.append(proposal)
        try:
            # Keep the receipt queryable if the process loses the relay
            # after proposal acceptance and before receiving its reply.
            self.authorized = await asyncio.shield(proposal)
        except Rejected as exc:
            if str(exc) in ("prose","stale_at_proposal"):
                # Reject this local product. Do not drain the independent responder.
                self.finish="proposal_rejected"
            raise
        self.jobs.append(self.authorized)
        return {}

    async def kill(self):
        proc = self.proc
        if proc and proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(),3)
            except TimeoutError:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()

    async def step(self, trigger):
        env, n = dict(self.host.n.env), self.host.n
        async def seal(state, **updates):
            old = self.j.get("service", self.segment)
            row = dict(old.data if old else {}, owner=self.j.epoch, state=state,
                       segment=self.segment, thread=self.thread, role=self.role,
                       at=self.j.clock(), **updates)
            refs=[old.ref] if old else list(self.sources)
            if not old and self.g.native_reflections and self.role=="monolith":
                activation,info,_=self.g.image_cognition._idle_state()
                if activation and (info.get("active") or {}).get("thread")==self.thread:
                    refs.append(activation.ref)
            return await asyncio.to_thread(self.j.emit, "focus."+("acquired" if not old else "yielded"),
                [change("service",self.segment,old,row)], refs,
                dict(thread=self.thread, role=self.role))
        await seal("active")
        relay = Relay(self.handle)
        code = 125
        try:
            with relay:
                env.update({RELAY_FD:str(relay.fd), "HEADLONG_H01_ROLE":self.role})
                self.check(self.role)
                if self.reply and self.reply.data.get("prior_job"):
                    # Only the signed, unsent ticket of this finite handoff may
                    # outlive the native 15 minute guard. The envelope is unchanged.
                    self.reply.authorize_catchup(trigger)
                    env["RESPONDER_MAX_TRIGGER_AGE"]="10800"
                self.proc = await asyncio.create_subprocess_exec(
                    "thinkers","step",self.role,env=env,cwd=n.home,pass_fds=(relay.fd,),
                    stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,start_new_session=True)
                run = asyncio.create_task(self.proc.communicate(
                    canonical(public_data(trigger)).encode()))
                try:
                    while not run.done():
                        if self.g.controls.status(self.role):
                            self.finish = "revoked"
                            await self.kill()
                        await asyncio.wait([run],timeout=.08)
                    await run
                    code = self.proc.returncode
                finally:
                    await self.kill()
                    if not run.done():
                        await asyncio.gather(run,return_exceptions=True)
        finally:
            await relay.joined()
            # A revoked shell can exit between accepting a block and its
            # execute hook. With the relay joined and no dispatch recorded,
            # the original receipt can be closed without recovery or retry.
            proposed = await asyncio.gather(*self.proposals, return_exceptions=True)
            self.jobs.extend(job for job in proposed if isinstance(job, str) and job not in self.jobs)
            for ident in self.jobs:
                action = self.j.get("action", ident, required=True).data
                if (action["state"] == "accepted" and action["attempts"] == 0
                        and not action.get("pending") and not action.get("partial")
                        and not action.get("effects") and ident not in self.host.broker.running):
                    await self.host.broker.record(ident, "cancelled", reason="unstarted_slice_closed")
            if self.reply:
                await self.reply.close(self,code)
            if not self.finish:
                self.finish = "failed" if code or relay.errors else "local_final"
            await seal("closed", run=self.run, code=code, units=self.units,jobs=self.jobs,
                       reason=self.finish, errors=relay.errors[:16])
        return Slice(self.segment,self.role,self.thread,self.run,code,self.units,
                     relay.errors,self.jobs,self.finish)
