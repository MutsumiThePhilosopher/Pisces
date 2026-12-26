"""Bound actual controller/authority pipe accounting with a local fake service."""
import asyncio
import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace

from continuity_fixture import AsyncCase, invoke
from deep_fixture import chat
from pisces_h01.codec import Rejected, millis, parse
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.policy import Controls
from pisces_h01.continuity.providers import secure_http as wire
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.threads import Threads
from sandbox import deep_autonomy, deep_trial


class MeterFixture(deep_autonomy.Authority):
    reply = b""

    def simulate(self, meta, body, number):
        return self.reply if self.reply else chat("A metered synthetic terminal.")


class AutonomyMoneyTrials(AsyncCase):
    def measure(self, case):
        async def run():
            profile = deep_trial.config("tools", False)
            hold = profile.price(profile.max_input, profile.max_output)
            measured = profile.price(142, 83, 30)
            cap = hold + 2*measured
            folder = self.home / "authority"
            folder.mkdir()
            entry = MeterFixture(folder, uuid4(), None, cap, live=False)
            entry.ready = True
            if case == "missing_meter":
                entry.reply = chat("Closed text without use counters.", meter=False)
            elif case == "outside_hold":
                entry.reply = chat("Unusable measurement.", completion=wire.OUTPUT + 1)
            journal = Journal(self.control)
            left, right = socket.socketpair()
            child_in, child_out = right.makefile("rb"), right.makefile("wb")
            reader, writer = await asyncio.open_connection(sock=left)
            ctrl = SimpleNamespace(stdin=writer, stdout=reader)
            observed = []

            async def serve():
                while True:
                    tag, raw = await entry.receive(reader)
                    self.assertEqual(tag, b"M")
                    kind, body = await entry.receive(reader)
                    self.assertEqual(kind, b"B")
                    await entry.relay(ctrl, parse(raw), body)

            service = wire.Pipe(child_in, child_out, entry.grant, live=False)
            with journal.owner("money-fixture", entry.grant.id, domain="synthetic"):
                thread = Threads(journal).open("Metered synthetic activity")
                controls = Controls(entry.grant)
                provider = DeepSeek(entry.grant.backends["deepseek"], service)
                async with Gateway(journal, controls, {"deepseek": provider}, workspace=True) as gate:
                    stop = getattr(deep_autonomy, "budget_stop", None)
                    options = dict(budget_stop=lambda: stop(gate.ledger)) if stop else {}
                    host = SimpleNamespace(g=gate, authorize=None, launches={})
                    owner = Cognition(host, **options)
                    task = asyncio.create_task(serve())
                    try:
                        for _ in range(3 if case == "settled" else 1):
                            if owner.stop_reason():
                                break
                            outcome = await asyncio.wait_for(gate.submit(invoke(thread)), 8)
                            unit = journal.get("unit", outcome.id, required=True)
                            observed.append(dict(ref=unit.ref, state=unit.data["state"], amount=unit.data["amount"],
                                                 accounting=unit.data["accounting"], used=gate.ledger.report()["used"]))
                        reason = owner.stop_reason()
                        before_block = len(entry.rows)
                        refused = None
                        # An invalid probe envelope can only be observed if the
                        # existing outer mode failed to refuse on reconciliation or funds.
                        try:
                            entry.validate({}, b"")
                        except (Rejected, KeyError) as error:
                            refused = str(error)
                        budget = getattr(entry, "money_report", lambda: {})()
                        slots = None
                        if case == "settled" and stop:
                            # Exercise the existing worker boundary without opening
                            # 180 processes. Real stop precedence is tested below.
                            report = gate.ledger.report()
                            report["remaining"] = 0
                            report["providers"]["deepseek"]["committed"] = measured
                            slots = stop(SimpleNamespace(grant=entry.grant, report=lambda: report,
                                                        current=gate.ledger.current))
                        await gate.control("pause")
                        pause = owner.stop_reason()
                        row = dict(case=case, hold=hold, metered=measured, cap=cap,
                                   approved_slots=entry.grant.calls, dispatched=observed, outer_rows=len(entry.rows),
                                   outer_peak=entry.credit, budget=budget, reason=reason, refusal=refused,
                                   after_denial=len(entry.rows), before_denial=before_block,
                                   slot_only=slots, pause=pause, external_requests=int(service.external),
                                   actions=len(journal.items("action")), grant_unchanged=controls.grant==entry.grant,
                                   replay=replay(self.control).checksum()==journal.checksum())
                    finally:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
            child_out.close()
            child_in.close()
            right.close()
            writer.close()
            await writer.wait_closed()
            with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")

        asyncio.run(asyncio.wait_for(run(), 35))

    def test_settled(self):
        self.measure("settled")

    def test_missing_meter(self):
        self.measure("missing_meter")

    def test_outside_hold(self):
        self.measure("outside_hold")
