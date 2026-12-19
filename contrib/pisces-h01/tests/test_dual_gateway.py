"""Compute permits, nonblocking reception, stale work, disclosure and failure windows."""
import asyncio
from dataclasses import asdict, replace
import secrets

from continuity_fixture import AsyncCase, invoke, message
from pisces_h01.codec import Rejected, canonical, parse
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt, unknown
from pisces_h01.continuity.policy import Grant
from pisces_h01.continuity.threads import Threads


class SingleSlot(AsyncCase):
    def test_M02_C03_C04_C07_control_while_fifty_events_arrive(self):
        async def hold(p, a, q):
            await release.wait()
            return "late"
        async def exercise(j, tid, g, p):
            nonlocal release
            release = asyncio.Event()
            request = g.enqueue(invoke(tid))
            await p.started.wait()
            rows = [message(tid, i, "data "+str(i)) for i in range(50)]
            ids = await g.inbox.ingest(rows)
            self.assertEqual(len(set(ids)), 50)
            self.assertEqual(await g.inbox.ingest(rows), ids)
            self.assertEqual([k for k, _ in g.inbox.rows()], ids)
            self.assertEqual(j.get("cursor", "inbox").data["watermark"], 50)
            self.assertFalse(request.done())
            queued = [g.enqueue(invoke(tid)) for _ in range(g.cfg.queue)]
            with self.assertRaisesRegex(Rejected, "queue_full"):
                g.enqueue(invoke(tid))
            await g.control("force")
            self.assertEqual(len(p.interrupts), 1)
            self.assertEqual(len(g.ledger.pending()), 1)
            self.assertEqual(j.get("unit", p.interrupts[0]).data["state"], "cancelling")
            self.assertFalse(request.done())
            release.set()
            outcome = await request
            self.assertFalse(outcome.usable)
            self.assertEqual(outcome.state, "rejected")
            denied = await asyncio.gather(*queued, return_exceptions=True)
            self.assertTrue(all(isinstance(e, Rejected) for e in denied))
            self.assertEqual(g.ledger.remaining(), g.grant.calls-1)
            self.assertEqual(p.peak, 1)
            self.assertEqual(len(p.calls), 1)
            self.assertEqual(g.ledger.pending(), {})
        release = None
        self.drive(exercise, respond=hold)

    def test_M04_C05_C06_C15_related_and_unrelated_inputs(self):
        gates = []
        async def hold(p, a, q):
            await gates[len(gates)-1].wait()
            return "still a draft"
        async def exercise(j, tid, g, p):
            for dep in ("weather", "reading"):
                gates.append(asyncio.Event())
                p.started.clear()
                query = g.enqueue(invoke(tid, depends=("reading",)))
                await p.started.wait()
                text = secrets.token_hex(9)
                changed = message(tid, dep, text, affects=(dep,))
                await g.inbox.receive(changed)
                gates[-1].set()
                out = await query
                self.assertEqual(out.usable, dep == "weather")
                self.assertEqual(out.state, "completed")
                self.assertNotIn(text, canonical(p.calls[-1][1]))
            partial = message(tid, 7, "provisional", phase="partial")
            final = message(tid, 7, "corrected", revision=2)
            await g.inbox.ingest([partial, final])
            with self.assertRaisesRegex(Rejected, "segment_conflict"):
                await g.inbox.receive(replace(final, content="different"))
            await g.submit(invoke(tid))
            packet, rendered = p.calls[-1]
            self.assertIn(text, canonical(rendered))
            self.assertIn("corrected", canonical(rendered))
            self.assertNotIn("provisional", rendered["messages"][-1]["content"])
            self.assertEqual(packet.manifest["shown"], [changed.id, final.id])
            self.assertFalse(list(g.inbox.relevant(tid)))
            self.assertEqual(len(g.inbox.rows()), 4)
            self.assertEqual(len(g.inbox.rows(current=True)), 3)
        self.drive(exercise, respond=hold)

    def test_M03_M11_C10_C14_single_permit_all_roles_usage_and_retry(self):
        async def answer(p, a, q):
            return "result"
        async def exercise(j, tid, g, p):
            g2 = Grant.load(parse(canonical(asdict(g.grant))))
            self.assertEqual(g2, g.grant)
            with self.assertRaises(Rejected):
                replace(g.grant, max_outstanding=2)
            with self.assertRaises(Rejected):
                replace(g.grant, rest_ms=0)
            nested = Threads(j).open("Another interest")
            first = await g.submit(invoke(tid))
            self.assertTrue(first.usable)
            results = await asyncio.gather(*(g.submit(invoke(nested, role,
                      body="Choose ONE function for this wakeup")) for role in
                      ("notes", "recap", "responder", "auxiliary")))
            self.assertEqual([i.state for i in results], ["completed"]*4)
            self.assertEqual(p.peak, 1)
            self.assertEqual([x[0].envelope["effort"] for x in p.calls], ["max"]+["high"]*4)
            self.assertEqual([x[1]["max_output"] for x in p.calls], [10000]+[2048]*4)
            count = len(j.order)
            self.assertEqual((await g.reconcile(first.receipt)).data["state"], "completed")
            self.assertEqual(count, len(j.order))
            with self.assertRaisesRegex(Rejected, "wrong_receipt"):
                await g.reconcile(replace(first.receipt, grant=uuid4()))
            with self.assertRaises(Rejected):
                await g.submit(invoke(tid))
            stats = g.ledger.report()["providers"]["codex"]
            self.assertEqual(stats["known"], dict(in_tok=605, out_tok=290, think_tok=80))
            self.assertEqual(stats["units"], 5)
            self.assertEqual(stats["billed"], None)
        self.drive(exercise, respond=answer, calls=5)

    def test_M07_late_terminal_unconfirmed_retry_and_unknown_charge(self):
        async def answer(p, a, q):
            if p.envelope["retry_of"]:
                return "corrected"
            return unknown(p, "lost_stream")
        async def exercise(j, tid, g, p):
            first = await g.submit(invoke(tid))
            self.assertFalse(first.usable)
            with self.assertRaisesRegex(Rejected, "reconciliation_required"):
                await g.submit(invoke(tid))
            self.assertEqual(len(p.calls), 1)
            self.assertEqual(g.ledger.report()["providers"]["codex"]["known"], {})
            actual = bound_receipt(p.calls[0][0], "failed", activity=uuid4(), effective="max",
                                   usage=dict(in_tok=50, out_tok=3))
            await g.reconcile(actual)
            await g.reconcile(actual)
            second = await g.submit(invoke(tid, retry_of=first.id))
            self.assertTrue(second.usable)
            self.assertNotEqual(first.id, second.id)
            self.assertEqual(g.ledger.report()["providers"]["codex"]["known"]["out_tok"], 61)
            self.assertEqual(replay(self.control).checksum(), j.checksum())
        self.drive(exercise, respond=answer)

    def test_heartbeat_never_extends_clock_or_justifies_overlap(self):
        async def answer(p, a, q):
            for i in range(75):
                self.assertFalse(a.progress(a.e["request"], "heartbeat", i))
                self.assertFalse(a.progress("other", "content", i))
                await asyncio.sleep(.08)
        async def exercise(j, tid, g, p):
            first = await g.submit(invoke(tid))
            self.assertEqual(first.state, "unknown")
            self.assertFalse(first.usable)
            self.assertEqual(len(p.interrupts), 1)
            self.assertEqual(g.ledger.report()["providers"]["codex"]["unsettled"], 1)
            with self.assertRaisesRegex(Rejected, "reconciliation_required"):
                await g.submit(invoke(tid))
        self.drive(exercise, respond=answer, inactivity_ms=500)
