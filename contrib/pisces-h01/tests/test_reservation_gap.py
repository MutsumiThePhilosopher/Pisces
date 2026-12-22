"""Distinguish a live reservation from a spent or unresolved provider account."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
import test_managed_direct as direct
from test_managed_native import bash
from test_native_history import settings
from pisces_h01.codec import Rejected
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.ledger import unknown
from pisces_h01.continuity.native import Host, Launch
from pisces_h01.continuity.policy import TERRA_HOLD, TERRA_TOTAL
from pisces_h01.continuity.threads import Threads


class PairedGap(AsyncCase):
    setUp = direct.Direct.setUp
    post = direct.Direct.post
    count = direct.Direct.count

    def test_notes_in_flight_do_not_close_a_native_reading(self):
        async def scenario(j, thread, g, provider):
            roles = []
            at_tool, at_notes, at_gap = (asyncio.Event() for _ in range(3))

            async def answer(packet, activity, prompt):
                role = packet.envelope["role"]
                roles.append(role)
                if role == "responder":
                    return "I received the correction."
                if role == "notes":
                    at_notes.set()
                    await at_gap.wait()
                    return "The reader corrected the record."
                return bash("printf first" if roles.count(role) == 1 else "FINAL='finished'")

            handle = Launch.handle

            async def cross(launch, op, data):
                # Stop between a real tool and its continuation, outside both clocks.
                if op == "gap" and launch.role == "monolith" and launch.jobs and not at_tool.is_set():
                    at_tool.set()
                    await at_notes.wait()
                    at_gap.set()
                return await handle(launch, op, data)

            provider.respond = answer
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                with patch.object(Launch, "handle", cross):
                    work = asyncio.create_task(host.step(thread))
                    tasks = [work]
                    try:
                        await asyncio.wait_for(at_tool.wait(), 30)
                        ident = self.post("A small correction.")
                        await dm.poll()
                        response = asyncio.create_task(dm.respond())
                        tasks.append(response)
                        await asyncio.wait_for(at_gap.wait(), 35)
                        done, sent = await asyncio.gather(work, response)
                    finally:
                        at_gap.set()
                        at_notes.set()
                        await asyncio.gather(*tasks, return_exceptions=True)
                self.assertEqual((done.code, done.finish, sent.code), (0, "local_final", 0))
                self.assertEqual(roles, ["monolith", "responder", "notes", "monolith"])
                self.assertEqual((self.count(), j.get("reply", ident).data["state"]), (1, "simulated"))
                self.assertFalse(any(m == "chat.postMessage" for m, _ in self.web.calls))
                report = g.ledger.report()
                self.assertEqual((report["used"], report["pending"], provider.peak), (4, [], 1))
                self.assertEqual(j.checksum(), replay(self.control).checksum())

        self.drive(scenario, **settings())


class ReservationGap(AsyncCase):
    def exercise(self, mode):
        options = settings(2 if mode == "last" else 16)
        if mode == "exhausted":
            # A normal fixture result uses 179 tokens. A second one closes the account.
            options["terra_spent"] = TERRA_TOTAL - TERRA_HOLD - 200

        async def scenario(j, thread, g, provider):
            prior = await g.submit(invoke(thread))
            self.assertTrue(prior.usable)
            launch = Launch(SimpleNamespace(g=g, authorize=None), thread, "monolith", None, (), ())
            launch.latest["monolith"] = j.get("unit", prior.id).data
            run = uuid4()

            async def gap():
                return await launch.handle("gap", dict(args=[run], body=""))

            entered, release = asyncio.Event(), asyncio.Event()
            committing = threading.Event()
            loop = asyncio.get_running_loop()
            settle = g.ledger.settle

            def held(*args):
                if mode == "committing":
                    loop.call_soon_threadsafe(entered.set)
                    if not committing.wait(20):
                        raise RuntimeError("test receipt was not released")
                return settle(*args)

            async def reply(packet, activity, prompt):
                if mode != "committing":
                    entered.set()
                    await release.wait()
                if mode == "unknown":
                    return unknown(packet, "transport_or_schema")
                return "A separate result."

            provider.respond = reply
            other = Threads(j).open("Another active task")
            with patch.object(g.ledger, "settle", held):
                inflight = g.enqueue(invoke(other))
                try:
                    await asyncio.wait_for(entered.wait(), 15)
                    self.assertTrue(g.admitting)
                    self.assertEqual(g.active is None, mode == "committing")
                    self.assertEqual(g.ledger.remaining(), g.grant.calls - 2)
                    self.assertEqual(g.ledger.report()["providers"]["codex"]["left"], 0)
                    other_lane = await asyncio.wait_for(g.provider_at_gap("deepseek", "monolith"), 2)
                    # Individual reservations never relax the common call ceiling.
                    self.assertEqual(other_lane["left"] > 0, mode != "last")
                    waiting = asyncio.create_task(gap())
                    await asyncio.sleep(0)
                    if mode == "last":
                        self.assertEqual(await asyncio.wait_for(waiting, 2), {"stop": True})
                        self.assertEqual(launch.finish, "budget")
                        self.assertFalse(inflight.done())
                    else:
                        self.assertFalse(waiting.done())
                    if mode == "pause":
                        g.controls.stop("pause", "monolith")
                        with self.assertRaisesRegex(Rejected, "^not_permitted$"):
                            await asyncio.wait_for(waiting, 2)
                        self.assertFalse(inflight.done())
                    if mode == "cancel":
                        waiting.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await waiting
                        self.assertFalse(inflight.done())
                    if mode == "drain":
                        await g.drain()
                        self.assertEqual(await asyncio.wait_for(waiting, 2), {"stop": True})
                        self.assertEqual(launch.finish, "drain")
                        self.assertFalse(inflight.done())
                finally:
                    committing.set()
                    release.set()
                    outcome = await inflight

            if mode not in ("cancel", "pause", "last"):
                result = await asyncio.wait_for(waiting, 3)
                expected = {"exhausted": "budget", "drain": "drain", "unknown": "yield"}.get(mode)
                self.assertEqual((result["stop"], launch.finish), (expected is not None, expected))
            self.assertEqual(len(provider.calls), 2)
            self.assertEqual(g.ledger.remaining(), g.grant.calls - 2)
            self.assertEqual(bool(g.ledger.pending()), mode == "unknown")
            if mode in ("unknown", "exhausted"):
                self.assertFalse(g.ledger.report()["providers"]["codex"]["left"])
                reason = "reconciliation_required" if mode == "unknown" else "provider_exhausted"
                with self.assertRaisesRegex(Rejected, "^" + reason + "$"):
                    await g.submit(invoke(thread))
                self.assertEqual(len(provider.calls), 2)
            else:
                self.assertEqual(outcome.usable, mode != "pause")
            self.assertEqual(j.checksum(), replay(self.control).checksum())

        self.drive(scenario, **options)

    def test_gap_cancellation_does_not_cancel_the_billed_request(self):
        self.exercise("cancel")

    def test_drain_breaks_the_wait_without_a_new_request(self):
        self.exercise("drain")

    def test_role_revocation_during_wait_cannot_resume(self):
        self.exercise("pause")

    def test_last_permit_already_allocated_does_not_wait(self):
        self.exercise("last")

    def test_wait_includes_commit_after_the_adapter_returned(self):
        self.exercise("committing")

    def test_missing_receipt_remains_unresolved(self):
        self.exercise("unknown")

    def test_actual_token_limit_remains_closed(self):
        self.exercise("exhausted")
