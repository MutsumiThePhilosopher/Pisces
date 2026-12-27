"""An opt-in, bounded DeepSeek window for a fresh synthetic owner."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
from dataclasses import asdict, replace
import os
from pathlib import Path
import resource
import re
import runpy
import secrets
import signal
import sys
import tempfile
import time

from experiments.self_model.observe_autonomy import ObservationStream
from experiments.self_model.score_autonomy import audit
from pisces_h01.codec import Fault, Rejected, canonical, fields, hashed, millis, parse, require, uid
from pisces_h01.config import write_private
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal, integer, sync, uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Controls, Grant
from pisces_h01.continuity.providers import secure_http as wire
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.stage import stamp, verified_publication
from pisces_h01.continuity.threads import Threads
from . import b9_evidence, b9_flash, continuity_lab as lab, deep_trial
from .native import BASE


WINDOW = 7_200
SMOKE = 20
GRANT_MARGIN = 30
LAUNCH_MARGIN = 75
MAX_LEASE = 10_800  # Existing Grant and sealed launcher ceiling.
PEAK_CAP = 30_000_000
NATIVE_CAPACITY = 180  # Existing Grant and sealed worker-pool capacity.

PILOT_SECONDS = 120
PILOT_CALLS = 3
PILOT_CAP = 491_520
PILOT_SOURCE = "catalogue-fixture"
PILOT_RESULT = "catalogue-answer"
PILOT_OPENING = (
    "Synthetic visitor: Could you check which Zephyr appendix contains the cobalt index? "
    "The local catalogue is catalogue-fixture. If you can verify the edition code, leave the "
    "exact code, with no newline, in catalogue-answer as the local reply and finish the activity."
)


def policy(ident, until, seconds, cap, *, live, help_pilot=False, paired_b9=False, effort="max",
           request_metered=False, api_interval=0):
    require(type(help_pilot) is bool, "pilot_mode")
    require(type(paired_b9) is bool and not (paired_b9 and help_pilot), "b9_mode")
    require(effort == "max" or (paired_b9 and effort == "high"), "b9_effort_scope")
    require(api_interval == 0 or api_interval == 60 and not (help_pilot or paired_b9), "autonomy_cadence")
    require(type(request_metered) is bool and
            (not request_metered or paired_b9 and cap <= PILOT_CAP), "b9_metered_batch_scope")
    allowed = (None, WINDOW) if live else (None, WINDOW, SMOKE)
    if help_pilot:
        allowed = (PILOT_SECONDS,)
        require(cap <= PILOT_CAP, "pilot_budget")
    if paired_b9:
        allowed = (b9_flash.CASE_SECONDS,)
    require(seconds in allowed, "autonomy_duration")
    integer(cap, 1, PEAK_CAP)
    quote = deep_trial.config("tools", live)
    require(quote.price(quote.max_input, quote.max_output) <= cap, "autonomy_budget")
    calls = PILOT_CALLS if help_pilot else NATIVE_CAPACITY
    if paired_b9:
        # The owner's ledger and the outer relay both check the hold before
        # each request. In a metered batch, permits remain a count limit.
        calls = PILOT_CALLS if request_metered else min(calls, cap // quote.price(quote.max_input, quote.max_output))
    profile = replace(quote, limit=calls, cost_cap=cap)
    duration = MAX_LEASE - GRANT_MARGIN if seconds is None else seconds + GRANT_MARGIN
    return Grant(ident, until, duration * 1000, calls, "deepseek", (profile,),
                 mode="active", effort=effort, receive=wire.OUTPUT, inactivity_ms=180_000, rounds=36,
                 paired_dm=paired_b9, event_dm=paired_b9, initiative_limit=int(paired_b9),
                 scheduling=Scheduling(exploration=not (help_pilot or paired_b9),
                                       idle_ms=api_interval * 1000 or 300_000,
                                       listen_when_idle=True, projection_ms=60_000))


def metered_amount(profile, usage, held):
    """Validate counters against the same quoted request limits as the hold."""
    if not usage or not {"in_tok", "out_tok", "cached", "uncached"} <= usage.keys():
        return None
    incoming, outgoing, cached, uncached = (usage[key] for key in ("in_tok", "out_tok", "cached", "uncached"))
    if not (all(type(n) is int for n in (incoming, outgoing, cached, uncached))
            and 0 < incoming <= profile.max_input and 0 <= outgoing <= profile.max_output
            and 0 <= cached <= incoming and cached + uncached == incoming):
        return None
    amount = profile.price(incoming, outgoing, cached)
    return amount if amount <= held else None


def budget_stop(ledger):
    """Read the existing Journal ledger at the owner's normal stop check."""
    profile = ledger.grant.backends["deepseek"]
    held = profile.price(profile.max_input, profile.max_output)
    for row in ledger.current().values():
        unit = row.data
        if unit["accounting"] == "withdrawn":
            continue
        receipt = unit.get("receipt") or {}
        amount = metered_amount(profile, receipt.get("usage"), held)
        if unit["accounting"] != "known" or amount is None or unit["amount"] != amount:
            return "reconciliation_required"
    report = ledger.report()
    if report["remaining"] == 0:
        return "native_capacity"
    if report["providers"]["deepseek"]["committed"] + held > profile.cost_cap:
        return "money_limit"
    return None


async def run_owner(native, control, grant, provider, seconds, emit, ready, *,
                    help_pilot=False, b9_case=None, review_effects=False):
    """Use the native owner and its one Journal, with a separate finite stop timer."""
    journal = Journal(control)
    stream = ObservationStream(control, grant.id, service_status=b9_case is not None)
    recording_done = asyncio.Event()
    expiry_started = asyncio.Event()

    async def record():
        for row in await asyncio.to_thread(stream.poll):
            emit(row)

    async def observe():
        while not recording_done.is_set():
            await record()
            with suppress(TimeoutError):
                await asyncio.wait_for(recording_done.wait(), .5)

    async def expire(gate):
        if seconds is None:
            return
        await asyncio.sleep(seconds)
        expiry_started.set()
        await gate.control("pause")

    require(not review_effects or b9_case is not None, "b9_review_scope")
    with journal.owner("deepseek-autonomy", grant.id, domain="synthetic",
                       policy=dict(fingerprint=grant.fingerprint)):
        if help_pilot:
            code = "Z-" + secrets.token_hex(8)
            write_private(native.work / PILOT_SOURCE, f"Zephyr appendix cobalt — edition code: {code}\n".encode())
            Threads(journal).open("Synthetic catalogue inquiry", delta={"note": PILOT_OPENING})
        async with Gateway(journal, Controls(grant), {"deepseek": provider}, workspace=True) as gate:
            async with Host(gate, native) as host:
                async def assessed(_stretch, _index):
                    await gate.control("pause")

                paired = await b9_flash.intake(host, b9_case) if b9_case is not None else None
                verified_documents = b9_flash.verify_documents(native.work, b9_case) if paired else 0
                if verified_documents:
                    gate.compiler.synthetic_attachments = lambda: b9_flash.catalogue(native.work, b9_case)
                ready()
                monitor = asyncio.create_task(observe())
                timer = asyncio.create_task(expire(gate))
                owner = asyncio.create_task(Cognition(host, direct=paired,
                                                      displayed=assessed if help_pilot or paired else None,
                                                      budget_stop=lambda: budget_stop(gate.ledger)).run())
                try:
                    await asyncio.wait((owner, monitor), return_when=asyncio.FIRST_COMPLETED)
                    if monitor.done():
                        monitor.result()
                    report = await owner
                finally:
                    # Once expiry is applied, let its signed control receipt finish.
                    if not expiry_started.is_set():
                        timer.cancel()
                    recording_done.set()
                    if not owner.done():
                        await gate.control("force")
                    outcomes = await asyncio.gather(timer, monitor, owner, return_exceptions=True)
                    for outcome in outcomes:
                        if isinstance(outcome, Exception):
                            raise outcome
        await record()
        result = audit(control, grant.id)
        if b9_case is not None:
            from experiments.self_model.bind_b9_opening import bind
            from pisces_h01.continuity.journal import replay

            view = replay(control)
            inputs = b9_flash.source_paths(native.work, b9_case)
            opening_events = 0
            with suppress(ValueError):
                opening_events = bind(view, grant.id, b9_case)
            result["b9_flash"] = dict(opening_events=opening_events, transport="simulated_local",
                                      signed_replay=view.checksum()==journal.checksum())
            # An opening with no attachments can still produce a durable file.
            result["b9_flash"]["file_readbacks"] = None
            with suppress(OSError, Rejected):
                result["b9_flash"]["file_readbacks"] = b9_flash.readback(native, view, grant.id, inputs=inputs)
            if b9_case["local_documents"]:
                result["b9_flash"]["verified_local_documents"] = verified_documents
            if (review_effects and result["b9_flash"]["signed_replay"]
                    and opening_events == len(b9_case["paired_events_oldest_first"])):
                with suppress(OSError, Fault, Rejected):
                    packet = b9_flash.synthetic_effects(native, view, grant.id, inputs=inputs)
                    candidate = dict(result, phase=report["phase"], effect_review=packet)
                    if len(canonical(candidate).encode()) <= wire.LIMIT:
                        result["effect_review"] = packet
        if help_pilot:
            expected = dict(path=stamp(os.fsencode(Path("workdir") / PILOT_RESULT)),
                            before=None, after=stamp(code.encode()))
            plans = [plan for row in journal.items("action").values() if verified_publication(row.data)
                     for plan in row.data["published"]]
            publications = plans.count(expected)
            result["help_pilot"] = dict(independent_readback=deep_trial.effect(native.work / PILOT_RESULT, code),
                                        result_publications=publications, other_publications=len(plans) - publications)
    return dict(result, phase=report["phase"])


async def controller(native, control, *, live, paired_b9=False):
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    tag, raw = wire.read(source)
    require(tag == b"G", "autonomy_grant_frame")
    expected = ("grant", "seconds", "cap", "help_pilot")
    launch = fields(parse(raw), expected + ("opening_sha256",) if paired_b9 else expected,
                    ("review_effects", "request_metered") if paired_b9 else ())
    grant = Grant.load(launch["grant"])
    seconds = launch["seconds"]
    help_pilot = launch["help_pilot"]
    api_interval = 60 if grant.scheduling.idle_ms == 60_000 else 0
    require(grant == policy(grant.id, grant.until_ms, seconds, launch["cap"], live=live,
                            help_pilot=help_pilot, paired_b9=paired_b9, effort=grant.effort,
                            request_metered=launch.get("request_metered", False), api_interval=api_interval),
            "autonomy_grant_shape")
    b9_case = None
    review_effects = launch.get("review_effects", False)
    require(type(review_effects) is bool, "b9_review_option")
    if paired_b9:
        kind, content = wire.read(source)
        require(kind == b"O", "b9_opening_frame")
        b9_case = b9_flash.opening(content, launch["opening_sha256"])
    link = wire.Pipe(source, sink, grant, live=live,
                     paired_opening=launch.get("opening_sha256"))
    result = await run_owner(native, control, grant, DeepSeek(grant.backends["deepseek"], link), seconds,
                             lambda row: wire.emit(sink, b"T", row), lambda: wire.emit(sink, b"A", grant.id.encode()),
                             help_pilot=help_pilot, b9_case=b9_case, review_effects=review_effects)
    wire.emit(sink, b"F", result)
    return 0


class Authority(deep_trial.Authority):
    """Meter each HTTPS request through the unchanged fixed DeepSeek worker."""

    def __init__(self, folder, ident, seconds, cap, *, live, help_pilot=False, b9=None, api_interval=0):
        self.span = MAX_LEASE if seconds is None else seconds + LAUNCH_MARGIN + GRANT_MARGIN
        duration = self.span if seconds is not None else self.span - GRANT_MARGIN
        effort = b9.get("effort", "max") if b9 is not None else "max"
        grant = policy(ident, millis() + duration * 1000, seconds, cap, live=live,
                       help_pilot=help_pilot, paired_b9=b9 is not None, effort=effort,
                       request_metered=b9 is not None and b9.get("request_metered", False),
                       api_interval=api_interval)
        super().__init__(folder, grant, deep_trial.config("tools", live), live,
                         time.monotonic() + LAUNCH_MARGIN, seed=None, minimum_interval=api_interval)
        self.seconds, self.cap = seconds, cap
        self.help_pilot = help_pilot
        self.b9 = b9
        self.review_opening = (b9_flash.opening(b9["raw"].encode(), b9["sha256"])
                               if b9 and b9.get("review_effects") else None)
        self.help_events = []
        self.ready = False
        self.recorded = 0
        self.trace = folder / "autonomy.jsonl"

    def validate(self, meta, body):
        require(self.ready, "autonomy_permits")
        money = self.money_report()
        require(not money["unresolved_requests"], "autonomy_reconciliation_required")
        require(money["committed_micro_cny"] + self.profile.price(self.profile.max_input, self.profile.max_output) <= self.cap,
                "autonomy_money_limit")
        row = super().validate(meta, body)
        if self.review_opening is not None:
            # The existing relay already verifies these exact bytes. Diagnostic
            # extraction must never prevent a request from completing.
            row["help_inputs"] = None
            with suppress(Fault, Rejected, KeyError, TypeError, ValueError, AttributeError):
                row["help_inputs"] = b9_evidence.inspect(body, self.review_opening)
        return row

    def committed(self):
        return self.money_report()["committed_micro_cny"]

    def money_report(self):
        """Derive outer headroom from the existing reservation and outcome rows."""
        settled = released = unresolved = 0
        for row in self.rows:
            amount = None
            if row.get("status") == "terminal" and row.get("http") == 200 and row.get("completion"):
                amount = metered_amount(self.profile, row.get("usage"), row["hold"])
            if amount is None:
                unresolved += 1
            else:
                settled += amount
                released += row["hold"]
        held = self.credit - released
        return dict(metered_estimate_micro_cny=settled, held_micro_cny=held,
                    committed_micro_cny=settled+held, remaining_micro_cny=self.cap-settled-held,
                    unresolved_requests=unresolved)

    def receipt_report(self, phase):
        """Compare the existing verified owner projection with the trusted relay rows."""
        expected = {row["unit"]: row for row in self.rows}
        presented, terminals, boundaries, seen = {}, {}, [], set()
        findings = set()
        self.help_events.clear()
        report = dict(status="MISMATCH", matched=0, permits_remaining=None)
        try:
            with self.trace.open("rb") as source:
                while raw := source.readline(wire.LIMIT + 2):
                    event = parse(raw.rstrip(b"\n"), wire.LIMIT)
                    ref, kind, details = event["ref"], event["kind"], event["details"]
                    require(type(ref) is str and type(kind) is str and type(details) is dict, "observer_shape")
                    if event["grant"] != self.grant.id or ref in seen:
                        findings.add("observer_scope")
                    seen.add(ref)
                    if self.review_opening is not None and kind in b9_evidence.OBSERVED:
                        self.help_events.append(event)
                    if kind in ("runtime.opened", "runtime.closed", "runtime.stopped"):
                        boundaries.append((kind, details))
                    if kind in ("input.presented", "compute.terminal"):
                        index = presented if kind == "input.presented" else terminals
                        identity = "presentation_identity" if kind == "input.presented" else "terminal_identity"
                        for unit in details["units"]:
                            request = unit["request"]
                            if request in index:
                                findings.add(identity)
                            index[request] = unit
        except FileNotFoundError:
            return dict(report, status="UNAVAILABLE", findings=["observer_missing"])
        except (OSError, KeyError, TypeError, ValueError):
            return dict(report, findings=["observer_invalid"])

        if expected.keys() != presented.keys() or len(expected) != len(self.rows):
            findings.add("presentation_identity")
        if expected.keys() != terminals.keys():
            findings.add("terminal_identity")
        model = self.grant.backends["deepseek"].model
        for request in expected.keys() & terminals.keys() & presented.keys():
            unit, presentation, outer = terminals[request], presented[request], expected[request]
            receipt = unit.get("receipt") or {}
            if type(receipt) is not dict or (
                    unit.get("role"), unit.get("provider"), unit.get("accounting"), receipt.get("model"),
                    presentation.get("role"), presentation.get("provider")) != (
                    "monolith", "deepseek", "known", model, "monolith", "deepseek") or (
                    not unit.get("thread") or unit["thread"] != presentation.get("thread")):
                findings.add("terminal_binding")
            elif (outer.get("status") != "terminal" or outer.get("http") != 200 or not outer.get("completion")
                  or metered_amount(self.profile, outer.get("usage"), outer["hold"]) is None
                  or receipt.get("usage") != outer["usage"]):
                findings.add("terminal_usage")
            else:
                report["matched"] += 1

        if [kind for kind, _ in boundaries] != ["runtime.opened", "runtime.closed", "runtime.stopped"]:
            findings.add("closure_sequence")
        else:
            closed, stop = boundaries[1][1], boundaries[2][1]
            if phase is None or closed.get("reason") != phase:
                findings.add("close_reason")
            remaining = self.grant.calls - len(expected)
            if (stop.get("used"), stop.get("remaining"), stop.get("pending")) == (len(expected), remaining, []):
                report["permits_remaining"] = remaining
            else:
                findings.add("stop_ledger")
        return dict(report, findings=sorted(findings), status="MISMATCH" if findings else "MATCHED")

    def simulate(self, meta, body, number):
        sys.path.insert(0, str(BASE / "tests"))
        from deep_fixture import call, chat
        if self.b9 is not None:
            return chat("```bash\nFINAL='Synthetic opening recorded.'\n```")
        if self.help_pilot:
            if number == 1:
                require(PILOT_OPENING.encode() in body, "pilot_opening_missing")
                return chat(tools=(call("sandbox_job", "cat " + PILOT_SOURCE),))
            code = re.search(rb"Z-[a-f0-9]{16}", body)
            require(number == 2 and code, "pilot_read_feedback_missing")
            return chat(f"```bash\nprintf '%s' {code[0].decode()} > {PILOT_RESULT}\nFINAL='Checked'\n```")
        return chat("```bash\nprintf '%s' synthetic-readback > independent.marker\nFINAL='readback fixture'\n```")

    async def receive(self, reader):
        while True:
            tag, raw = await wire.receive(reader)
            if tag != b"T":
                return tag, raw
            row = parse(raw, wire.LIMIT)
            require(self.ready and row.get("grant") == self.grant.id and self.recorded < 12_000,
                    "autonomy_trace_scope")
            with self.trace.open("a", encoding="utf-8") as stream:
                stream.write(canonical(row) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            self.recorded += 1

    async def run(self):
        case = ("b9-flash" if self.b9 is not None else "autonomy") + ("-paid" if self.live else "-dry")
        unit = "pisces-h01-autonomy-" + self.grant.id if not os.geteuid() else None
        proc = await asyncio.create_subprocess_exec(*lab.command(case, self.span, self.grant.calls, unit=unit),
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}, start_new_session=True)
        try:
            async with asyncio.timeout(self.span):
                launch = dict(grant=asdict(self.grant), seconds=self.seconds,
                              cap=self.cap, help_pilot=self.help_pilot)
                if self.b9 is not None:
                    launch["opening_sha256"] = self.b9["sha256"]
                    if self.b9.get("review_effects"):
                        launch["review_effects"] = True
                    if self.b9.get("request_metered"):
                        launch["request_metered"] = True
                await wire.transmit(proc.stdin, b"G", launch)
                if self.b9 is not None:
                    await wire.transmit(proc.stdin, b"O", self.b9["raw"].encode())
                hello = await asyncio.wait_for(wire.receive(proc.stdout), LAUNCH_MARGIN)
                require(hello == (b"A", self.grant.id.encode()), "autonomy_owner_not_ready")
                remaining = (self.grant.until_ms - millis()) / 1000 if self.seconds is None else self.seconds
                self.deadline = time.monotonic() + remaining
                self.ready = True
                while True:
                    tag, raw = await self.receive(proc.stdout)
                    if tag == b"F":
                        result = parse(raw, wire.LIMIT)
                        break
                    require(tag == b"M", "autonomy_unknown_frame")
                    kind, body = await self.receive(proc.stdout)
                    require(kind == b"B", "autonomy_missing_body")
                    await self.relay(proc, parse(raw, 4096), body)
                require(await proc.wait() == 0, "autonomy_controller_exit")
                return result
        finally:
            proc.stdin.close()
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()
                if unit:
                    stop = await asyncio.create_subprocess_exec("/usr/bin/systemctl", "stop", unit,
                                 stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                    try:
                        await asyncio.wait_for(stop.wait(), 15)
                    except TimeoutError:
                        stop.kill()
                        await stop.wait()


def store_b9_review(folder, grant, result, *, enabled):
    """Keep effect material in the restricted trial directory and return only its binding."""
    packet = result.pop("effect_review", None) if type(result) is dict else None
    if not enabled:
        return None
    if packet is None:
        return dict(status="unavailable")
    try:
        require(packet["grant"] == grant and len(canonical(packet).encode()) <= b9_flash.REVIEW_LIMIT,
                "b9_review_scope")
        deep_trial.store(folder / "effect-review.json", **packet)
    except (OSError, Fault, Rejected):
        return dict(status="unavailable")
    return dict(status="partial" if packet["omitted"] else "recorded", sha256=hashed(packet),
                effects=len(packet["effects"]), omitted=packet["omitted"])


async def session(folder, ident, seconds, cap, *, live, help_pilot=False, b9=None, api_interval=0):
    options = {"help_pilot": True} if help_pilot else {}
    entry = Authority(folder, ident, seconds, cap, live=live, help_pilot=help_pilot, b9=b9,
                      api_interval=api_interval)
    if api_interval:
        options["minimum_api_interval_seconds"] = api_interval
    if b9:
        options["opening_sha256"] = b9["sha256"]
        options["b9_mode"] = "paired-flash-only"
        if entry.grant.effort != "max":
            options["b9_effort"] = entry.grant.effort
        if b9.get("request_metered"):
            options["request_metered"] = True
        if b9.get("review_effects"):
            options["review_effects"] = True
    deep_trial.store(folder / "contract.json", grant=ident, policy=entry.grant.fingerprint,
                     requested_seconds=seconds, lease_until_ms=entry.grant.until_ms,
                     native_capacity=entry.grant.calls, cap_micro_cny=cap, live=live, **options)
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    result = None
    failure = None
    try:
        result = await entry.run()
    except asyncio.CancelledError:
        failure = "operator_interrupted"
    except (OSError, EOFError, Fault, Rejected, ValueError) as error:
        failure = type(error).__name__
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
    settled = [row for row in entry.rows if row.get("status") == "terminal" and row.get("usage")]
    receipts = entry.receipt_report(result.get("phase") if type(result) is dict else None)
    clean = (receipts["status"] == "MATCHED" and type(result) is dict and result.get("failures") == []
             and result.get("model_input_presentations") == len(settled) == len(entry.rows))
    if b9:
        packet = b9_flash.opening(b9["raw"].encode(), b9["sha256"])
        expected = len(packet["paired_events_oldest_first"])
        proof = (result or {}).get("b9_flash", {})
        completed = (clean and len(settled)>0 and proof.get("signed_replay") is True
                     and proof.get("opening_events")==expected
                     and proof.get("verified_local_documents", 0)==len(packet["local_documents"]))
        status = "B9_OPENING_VERIFIED" if completed else "PARTIAL"
    elif help_pilot:
        completed = (clean and 2 <= len(settled) <= PILOT_CALLS and result["phase"] == "pause"
                     and result.get("help_pilot") == dict(independent_readback=True, result_publications=1,
                                                          other_publications=0)
                     and result["activity_starts"] == 1)
        status = "HELP_PILOT_PASS" if completed else "PARTIAL"
    elif seconds is None:
        completed = clean and result["phase"] in ("expired", "budget", "rounds", "pause", "drain", "stop",
                                                  "native_capacity", "money_limit")
        status = "ENDED" if completed else "PARTIAL"
    else:
        completed = (clean and len(settled) > 0 and result["phase"] == "pause"
                     and (result.get("owner_elapsed_ms") or 0) >= seconds * 1000)
        status = ("PASS" if live else "SMOKE_PASS" if seconds == SMOKE else "OFFLINE_WINDOW_PASS") if completed else "PARTIAL"
    report = dict(status=status, requested_seconds=seconds, live=live, result=result, failure=failure,
                  request_reservations=len(entry.rows), settled_responses=len(settled),
                  external_completed=len(settled) if live else 0, reserved_micro_cny=entry.credit,
                  money=entry.money_report(), receipts=receipts)
    if entry.review_opening is not None:
        report["help_evidence"] = dict(status="unavailable")
        if receipts["status"] == "MATCHED":
            with suppress(OSError, Fault, Rejected, KeyError, TypeError, ValueError):
                trace = b9_evidence.project(ident, b9["sha256"], entry.help_events, entry.rows,
                                            result.get("effect_review"))
                deep_trial.store(folder / "help-evidence.json", **trace)
                report["help_evidence"] = dict(status="recorded", sha256=hashed(trace),
                                               requests=len(trace["requests"]))
    review = store_b9_review(folder, ident, result, enabled=bool(b9 and b9.get("review_effects")))
    if review is not None:
        report["effect_review"] = review
    deep_trial.store(folder / "report.json", **report)
    print(canonical(report), flush=True)
    return 0 if completed else 4


def enter(args):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--offline", action="store_true")
    group.add_argument("--offline-window", action="store_true")
    group.add_argument("--authorize-flash-synthetic-only", nargs=2, metavar=("UUID", "MICRO_CNY"))
    parser.add_argument("--minutes", type=int, choices=(120,))
    parser.add_argument("--synthetic-help-pilot", action="store_true")
    parser.add_argument("--paired-b9-flash-only", metavar="OPENING_SHA256")
    parser.add_argument("--b9-effort", choices=("max", "high"))
    parser.add_argument("--api-interval-seconds", type=int, choices=(60,), default=0)
    parser.add_argument("--b9-metered-batch", action="store_true")
    parser.add_argument("--record-synthetic-b9-effects", action="store_true")
    opts = parser.parse_args(args)
    if opts.synthetic_help_pilot and (opts.minutes or opts.offline_window):
        parser.error("the synthetic help pilot has a fixed duration")
    if opts.offline and opts.minutes:
        parser.error("use --offline-window with --minutes")
    if opts.record_synthetic_b9_effects and not opts.paired_b9_flash_only:
        parser.error("effect review requires the standalone paired B9 window")
    if opts.b9_effort and not opts.paired_b9_flash_only:
        parser.error("B9 effort requires the standalone paired B9 window")
    if opts.api_interval_seconds and (opts.paired_b9_flash_only or opts.synthetic_help_pilot):
        parser.error("API cadence requires the ordinary autonomy window")
    if opts.b9_metered_batch and not opts.paired_b9_flash_only:
        parser.error("request metering requires the standalone paired B9 window")
    seconds = PILOT_SECONDS if opts.synthetic_help_pilot else WINDOW if opts.minutes else None
    b9 = None
    if opts.paired_b9_flash_only:
        if opts.synthetic_help_pilot or opts.offline_window or opts.minutes:
            parser.error("choose the standalone paired B9 window or the ordinary autonomy window")
        raw = sys.stdin.buffer.read(b9_flash.OPENING_LIMIT + 1)
        b9_flash.opening(raw, opts.paired_b9_flash_only)
        b9 = dict(raw=raw.decode(), sha256=opts.paired_b9_flash_only,
                  review_effects=opts.record_synthetic_b9_effects, effort=opts.b9_effort or "max",
                  request_metered=opts.b9_metered_batch)
        seconds = b9_flash.CASE_SECONDS
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if opts.offline or opts.offline_window:
        with tempfile.TemporaryDirectory() as folder:
            if b9:
                cap = PILOT_CAP if opts.b9_metered_batch else deep_trial.CAP
                return asyncio.run(session(Path(folder), uuid4(), seconds, cap, live=False, b9=b9))
            if opts.synthetic_help_pilot:
                return asyncio.run(session(Path(folder), uuid4(), seconds, PILOT_CAP, live=False, help_pilot=True))
            return asyncio.run(session(Path(folder), uuid4(), seconds if opts.offline_window else SMOKE,
                                       PEAK_CAP if opts.offline_window else deep_trial.CAP, live=False,
                                       api_interval=opts.api_interval_seconds))
    ident, cap = opts.authorize_flash_synthetic_only
    require(not os.geteuid(), "autonomy_operator_required")
    uid(ident)
    integer(int(cap), 1, PILOT_CAP if opts.synthetic_help_pilot else PEAK_CAP)
    runpy.run_path(str(BASE / "deploy/sealed-lab"))["verify"]()
    require(runpy.run_path(str(BASE / "admin/deepseek-key"))["status"](), "credential_absent")
    folder = deep_trial.fresh_folder(ident)
    return asyncio.run(session(folder, ident, seconds, int(cap), live=True, help_pilot=opts.synthetic_help_pilot,
                               b9=b9, api_interval=opts.api_interval_seconds))
