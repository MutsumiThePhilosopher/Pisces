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

    def exercise_pre_reservation_drain(self, stage):
        """Drain at either async preparation or inside the reserve worker."""
        import threading
        from unittest.mock import patch

        async def exercise(j, tid, g, p):
            reached = asyncio.Event()
            loop = asyncio.get_running_loop()
            release = threading.Event()
            resume = asyncio.Event()

            if stage == "preparation":
                board = g.compiler.workspace
                original = board.update

                async def hold():
                    reached.set()
                    await asyncio.wait_for(resume.wait(), 5)
                    return await original()

                patched = patch.object(board, "update", hold)
            else:
                original = g.ledger.report

                def hold():
                    # report() executes in Ledger.reserve's worker; after
                    # quota validation starts, but before compute.reserved.
                    loop.call_soon_threadsafe(reached.set)
                    if not release.wait(5):
                        raise RuntimeError("test barrier timed out")
                    return original()

                patched = patch.object(g.ledger, "report", hold)

            with patched:
                before = g.arbiter.snapshot()
                query = g.enqueue(invoke(tid))
                await asyncio.wait_for(reached.wait(), 5)
                self.assertTrue(g.admitting)
                self.assertFalse(g.queue or g.active or j.items("unit"))
                try:
                    await g.drain()
                    self.assertTrue(g.draining)
                    self.assertFalse(j.items("unit"))
                finally:
                    release.set()
                    resume.set()
                result, = await asyncio.gather(asyncio.wait_for(query,5),return_exceptions=True)
                self.assertIsInstance(result,Rejected,
                    (type(result).__name__,len(p.calls),len(j.items("unit")),
                     [j.events[k]["kind"] for k in j.order if j.events[k]["kind"] in
                       ("runtime.drain","compute.reserved","input.presented")]))
                self.assertEqual(str(result),"drain_before_admission")
                self.assertFalse(g.active or g.ledger.pending() or p.calls)
                self.assertFalse(j.items("unit") or j.items("grant"))
                self.assertEqual(g.ledger.remaining(), g.grant.calls)
                self.assertEqual(g.arbiter.snapshot(), before)
                self.assertFalse(g.controls.reason)
                self.assertEqual(replay(self.control).checksum(), j.checksum())
                with self.assertRaisesRegex(Rejected, "drain_before_admission"):
                    g.enqueue(invoke(tid))

        self.drive(exercise, options=dict(workspace=True))

    def test_drain_during_preparation_prevents_compute_reservation(self):
        self.exercise_pre_reservation_drain("preparation")

    def test_drain_inside_reservation_worker_prevents_compute_reservation(self):
        self.exercise_pre_reservation_drain("reserve_worker")

    def test_drain_after_local_reservation_before_adapter_releases_only_proven_zero(self):
        import threading
        from unittest.mock import patch

        async def exercise(j,tid,g,p):
            loop=asyncio.get_running_loop()
            committed=asyncio.Event()
            resume=threading.Event()
            original=g.ledger.reserve

            def hold(*args,**kwargs):
                result=original(*args,**kwargs)
                loop.call_soon_threadsafe(committed.set)
                if not resume.wait(5):
                    raise RuntimeError("test barrier timed out")
                return result

            with patch.object(g.ledger,"reserve",hold):
                query=g.enqueue(invoke(tid))
                await asyncio.wait_for(committed.wait(),5)
                reserved,=j.items("unit").values()
                self.assertEqual(reserved.data["state"],"reserved")
                self.assertFalse(g.active or p.calls)
                try:
                    await g.drain()
                finally:
                    resume.set()
                result=await asyncio.wait_for(query,5)
            self.assertEqual(len(p.calls),0,(
                result.state,len(p.calls),
                [j.events[k]["kind"] for k in j.order if j.events[k]["kind"] in
                 ("compute.reserved","runtime.drain","input.presented")]))
            self.assertEqual(result.id,reserved.data["request"])
            self.assertEqual(result.state,"rejected")
            self.assertFalse(result.usable)
            self.assertEqual(result.receipt.reason,"changed_before_send")
            self.assertEqual(result.receipt.calls,0)
            current=j.get("unit",result.id).data
            self.assertEqual(current["accounting"],"withdrawn")
            self.assertFalse(current.get("presented"))
            self.assertFalse(g.ledger.pending())
            # The already booked local call slot is not refunded.
            self.assertEqual(g.ledger.remaining(),g.grant.calls-1)
            self.assertEqual(replay(self.control).checksum(),j.checksum())

        self.drive(exercise,calls=3)

    def test_drain_after_local_reserve_before_mirror_never_creates_outer_reservation(self):
        import threading
        from unittest.mock import patch
        from pisces_h01.continuity.cognitiond import needs_reconciliation

        async def exercise(j,tid,g,p):
            loop=asyncio.get_running_loop()
            committed=asyncio.Event()
            resume=threading.Event()
            original=g.ledger.reserve
            mirrored=[]

            def hold(*args,**kwargs):
                result=original(*args,**kwargs)
                loop.call_soon_threadsafe(committed.set)
                if not resume.wait(5):
                    raise RuntimeError("test barrier timed out")
                return result

            async def mirror(packet):
                mirrored.append(packet.envelope["request"])
                return None

            g.mirror=mirror
            with patch.object(g.ledger,"reserve",hold):
                query=g.enqueue(invoke(tid))
                await asyncio.wait_for(committed.wait(),5)
                reserved,=j.items("unit").values()
                try:
                    await g.drain()
                finally:
                    resume.set()
                result=await asyncio.wait_for(query,5)
            self.assertFalse(mirrored or p.calls or result.usable)
            self.assertEqual(result.id,reserved.data["request"])
            self.assertEqual(result.receipt.reason,"before_dispatch")
            self.assertIsNone(result.receipt.calls)
            unit=j.get("unit",result.id).data
            self.assertFalse(unit.get("mirror") or unit.get("presented"))
            # Local zero effect is observed, but the managed CLOSED frame
            # binds every local unit to a native/outer budget receipt. Do not
            # claim the missing independent accounting proof as withdrawn.
            self.assertEqual(unit["accounting"],"unknown")
            self.assertTrue(needs_reconciliation(j))
            self.assertEqual(g.ledger.remaining(),g.grant.calls-1)
            self.assertEqual(replay(self.control).checksum(),j.checksum())

        self.drive(exercise,calls=3)

    def test_drain_during_uncertain_mirror_keeps_accounting_pending(self):
        async def exercise(j,tid,g,p):
            entered,resume=asyncio.Event(),asyncio.Event()

            async def mirror(packet):
                entered.set()
                await asyncio.wait_for(resume.wait(),5)
                # No verified outer reservation ticket was returned.
                return None

            g.mirror=mirror
            query=g.enqueue(invoke(tid))
            await asyncio.wait_for(entered.wait(),5)
            reserved,=j.items("unit").values()
            try:
                await g.drain()
            finally:
                resume.set()
            result=await asyncio.wait_for(query,5)
            self.assertEqual(result.id,reserved.data["request"])
            self.assertEqual(result.receipt.reason,"before_dispatch")
            self.assertFalse(result.usable or p.calls)
            self.assertIsNone(result.receipt.calls)
            self.assertEqual(j.get("unit",result.id).data["accounting"],"unknown")
            # Rejected before dispatch is a terminal local state; its
            # unproved accounting still blocks the owner reconciliation.
            from pisces_h01.continuity.cognitiond import needs_reconciliation
            self.assertTrue(needs_reconciliation(j))
            self.assertEqual(g.ledger.remaining(),g.grant.calls-1)
            self.assertEqual(replay(self.control).checksum(),j.checksum())

        self.drive(exercise,calls=3)

    def test_drain_after_mirror_ack_requires_real_outer_withdrawal_proof(self):
        import socket
        from types import SimpleNamespace
        from pisces_h01.codec import hashed
        from pisces_h01.continuity.policy import TERRA_HOLD
        from sandbox.period_channel import Authority,Outgoing,Port,Remote

        async def exercise(j,tid,g,p):
            entered,resume=asyncio.Event(),asyncio.Event()
            a,b=socket.socketpair()
            inside,outside=await asyncio.gather(Port.connect(a),Port.connect(b))
            remote=Remote(inside,p.profile)
            remote.gate=g
            remote.listener=asyncio.create_task(remote.listen())
            g.providers["codex"]=remote
            # Genuine fixed-socket protocol and Authority.withdraw. Only
            # the prior reservation writer is simulated and bound to the
            # exact same packet as the real local journal reservation.
            outer=Authority.__new__(Authority)
            records={}
            outer.p=SimpleNamespace(used=1,record=lambda k,v:records.update({k:v}))
            outer.port,outer.controls,outer.grant=outside,g.controls,g.grant
            outer.providers={"codex":p}
            outer.active=outer.operation=None
            outer.totals=[]
            outer.tokens=TERRA_HOLD
            outer.draining=True

            async def mirror(packet):
                outer.active=Outgoing(outer,packet)
                entered.set()
                await asyncio.wait_for(resume.wait(),5)
                return {"outer":{"ordinal":1,"request":packet.envelope["request"]}}

            async def service():
                frame=await asyncio.wait_for(outside.read(),5)
                self.assertEqual(frame["op"],"withdraw")
                await outer.withdraw(frame)

            g.mirror=mirror
            witness=asyncio.create_task(service())
            query=g.enqueue(invoke(tid))
            try:
                await asyncio.wait_for(entered.wait(),5)
                reserved,=j.items("unit").values()
                try:
                    await g.drain()
                finally:
                    resume.set()
                result=await asyncio.wait_for(query,5)
                await witness
                self.assertEqual(result.id,reserved.data["request"])
                self.assertEqual(result.receipt.calls,0)
                self.assertEqual(result.receipt.reason,"changed_before_send")
                self.assertFalse(result.usable or p.calls)
                proof=records["receipt-001"]
                self.assertEqual(hashed(proof),outer.totals[0])
                self.assertEqual(proof,j.get("unit",result.id).data["receipt"])
                self.assertEqual(j.get("unit",result.id).data["accounting"],"withdrawn")
                self.assertEqual(outer.tokens,0)
                self.assertFalse(outer.active or g.ledger.pending())
                self.assertEqual(g.ledger.remaining(),g.grant.calls-1)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
            finally:
                if not witness.done():
                    witness.cancel()
                    await asyncio.gather(witness,return_exceptions=True)
                await remote.close()
                await inside.close()
                await outside.close()

        self.drive(exercise,calls=3)

    def test_drain_after_wire_release_before_delayed_presentation_ack_keeps_receipt(self):
        from unittest.mock import patch

        async def exercise(j,tid,g,p):
            released,ack=asyncio.Event(),asyncio.Event()

            async def wire(packet,activity):
                # Simulated wire write and delayed adapter acknowledgement:
                # nothing in the hold interval implies no external call.
                q=activity.sending()
                p.calls.append((packet,q))
                released.set()
                await asyncio.wait_for(ack.wait(),5)
                await activity.present(packet.envelope["payload_hash"])
                return bound_receipt(packet,"completed",effective=packet.envelope["effort"],
                        activity=uuid4(),response="One completed response",
                        usage=dict(in_tok=121,out_tok=58,think_tok=16),calls=1)

            with patch.object(p,"run",wire):
                query=g.enqueue(invoke(tid))
                await asyncio.wait_for(released.wait(),5)
                self.assertFalse(g.active.presented)
                try:
                    await g.drain()
                finally:
                    ack.set()
                result=await asyncio.wait_for(query,5)
            self.assertTrue(result.usable)
            self.assertEqual(result.receipt.calls,1)
            self.assertEqual(len(p.calls),1)
            self.assertEqual(j.get("unit",result.id).data["accounting"],"known")
            self.assertFalse(g.ledger.pending() or p.interrupts)
            self.assertEqual(g.ledger.remaining(),g.grant.calls-1)
            self.assertEqual(replay(self.control).checksum(),j.checksum())

        self.drive(exercise,calls=3)

    def test_drain_preserves_presented_operation_and_refuses_queued_work(self):
        async def exercise(j, tid, g, p):
            other = Threads(j).open("Separate queued question")
            release = asyncio.Event()

            async def answer(*args):
                await asyncio.wait_for(release.wait(),5)
                return "Terminal result of already presented work"

            p.respond=answer
            admitted = g.enqueue(invoke(tid))
            await asyncio.wait_for(p.started.wait(),5)
            queued = g.enqueue(invoke(other))
            try:
                self.assertTrue(g.active.presented)
                await g.drain()
            finally:
                release.set()
            first = await asyncio.wait_for(admitted,5)
            self.assertTrue(first.usable)
            self.assertEqual(first.state,"completed")
            with self.assertRaisesRegex(Rejected,"drain_before_admission"):
                await asyncio.wait_for(queued,5)
            self.assertEqual(len(p.calls),1)
            self.assertEqual(len(j.items("unit")),1)
            self.assertEqual(g.ledger.remaining(),g.grant.calls-1)
            self.assertFalse(g.ledger.pending() or p.interrupts)
            self.assertFalse(g.controls.reason)
            self.assertEqual(replay(self.control).checksum(),j.checksum())

        self.drive(exercise, calls=3)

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

    def test_compact_input_withdrawal_fences_only_the_presented_stream(self):
        async def exercise(j, tid, g, p):
            for trial, condition in enumerate(("related", "unrelated", "edited")):
                current = message(tid, trial * 2, "Trusted current reading")
                other = message(uuid4(), trial * 2 + 1, "Separate scoped reading")
                await g.inbox.ingest([current, other])
                original = other if condition == "unrelated" else current
                edit = replace(original, revision=2, phase="edited", content="Corrected ordinary reading")
                withdrawal = replace(original, revision=2, phase="deleted", coverage="missing",
                                     content="The reading was withdrawn.")
                release = asyncio.Event()
                p.started.clear()

                async def respond(_packet, _activity, _wire):
                    await release.wait()
                    return "Based on the reading presented in this request."

                p.respond = respond
                pending = g.enqueue(invoke(tid))
                try:
                    await asyncio.wait_for(p.started.wait(), 5)
                    packet, _ = p.calls[-1]
                    self.assertIn(current.id, packet.manifest["shown"])
                    self.assertNotIn(other.id, packet.manifest["shown"])
                    async with g.inbox.lock:
                        revised = asyncio.create_task(g.inbox.receive(edit if condition == "edited" else withdrawal))
                        await asyncio.sleep(0)
                        usable_inflight = g.valid(packet.envelope, allow_pending=True)
                    await revised
                finally:
                    release.set()
                result = await pending
                self.assertEqual(result.state, "completed")
                self.assertEqual(usable_inflight, condition != "related")
                self.assertEqual(result.usable, condition != "related")
            self.assertEqual(replay(self.control).checksum(), j.checksum())
            self.assertFalse(j.items("action"))

        self.drive(exercise, calls=6)

    def test_M03_M11_C10_C14_single_permit_all_roles_usage_and_retry(self):
        async def answer(p, a, q):
            return "result"
        async def exercise(j, tid, g, p):
            g2 = Grant.load(parse(canonical(asdict(g.grant))))
            self.assertEqual(g2, g.grant)
            with self.assertRaises(Rejected):
                replace(g.grant, max_outstanding=2)
            # Zero is an explicit synthetic or authorized paired cadence.
            self.assertEqual(g.grant.purpose, "synthetic")
            self.assertEqual(replace(g.grant, rest_ms=0).rest_ms, 0)
            for delay in (-1, 1, 299999):
                with self.subTest(delay=delay), self.assertRaises(Rejected):
                    replace(g.grant, rest_ms=delay)
            with self.assertRaises(Rejected):
                replace(g.grant, purpose="private", rest_ms=0)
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
