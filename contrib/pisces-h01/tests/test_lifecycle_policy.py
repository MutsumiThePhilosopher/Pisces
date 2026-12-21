"""Only authoritative facts can end a period or move an ordinary thread."""
import asyncio
from unittest.mock import patch

import test_cognitiond as periods
import test_managed_direct as paired
from continuity_fixture import AsyncCase
from support import Clock
from test_managed_native import bash

from pisces_h01.codec import Rejected
from pisces_h01.continuity.actions import Job
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.communication import CONVERSATION
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import change, replay
from pisces_h01.continuity.ledger import unknown
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads


class Lifecycle(AsyncCase):
    calendar = periods.Period.calendar

    async def wait(self, seconds):
        self.clock.advance(max(1, round(seconds * 1000)))
        await asyncio.sleep(0)

    def test_only_authorized_edges_are_signed(self):
        async def run(j, tid, g, p):
            threads = Threads(j)

            def refuse(operation):
                before = (j.frontier, j.checksum(), self.native.log.stat().st_size)
                with self.assertRaises(Rejected):
                    operation()
                self.assertEqual((j.frontier, j.checksum(), self.native.log.stat().st_size), before)

            def forge(kind, state, **fields):
                row, _ = threads.get(tid)
                data = dict(row.data, state=state, revision=row.version + 1, reason="arbitrary")
                data.update(fields)
                j.emit(kind, [change("thread", tid, row, data)], [row.ref])

            refuse(lambda: threads.transition(tid, True, "archived", "bool version"))
            refuse(lambda: threads.transition(tid, 1, "runnable", "duplicate"))
            refuse(lambda: threads.revise(tid, 1, {"status": "archived", "reason": "tool text"}))
            refuse(lambda: forge("action.terminal", "dormant"))
            refuse(lambda: forge("thread.dormant", "dormant", revision=10))
            refuse(lambda: forge("thread.dormant", "dormant", reason=""))
            refuse(lambda: forge("thread.archived", "dormant"))
            refuse(lambda: forge("thread.waiting", "waiting"))
            threads.revise(tid, 1, {"status": "dormant", "reason": "set aside", "page": "one"})
            refuse(lambda: threads.revise(tid, 2, {"status": "runnable"}))
            refuse(lambda: threads.transition(tid, 1, "runnable", "stale"))
            threads.transition(tid, 2, "runnable", "fresh observation")
            threads.transition(tid, 3, "archived", "explicit retirement")
            refuse(lambda: forge("thread.resumed", "runnable"))
            self.assertEqual(threads.get(tid)[0].data["state"], "archived")
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(run)

    def test_local_rejection_does_not_end_another_threads_opportunity(self):
        params = self.calendar()

        async def run(j, tid, g, p):
            other = Threads(j).open("A second independent question")
            seen = []

            async def answer(packet, active, q):
                seen.append(packet.envelope["thread"])
                target = "forbidden" if len(seen) == 1 else "allowed"
                return bash("printf ok > " + target + "\nFINAL='A conclusion.'")

            p.respond = answer
            async with Host(g, self.native) as host:
                real = host.broker.propose

                async def proposal(*args, **kwargs):
                    if len(seen) == 1:
                        raise Rejected("unfamiliar_local_refusal")
                    return await real(*args, **kwargs)

                with patch.object(host.broker, "propose", proposal):
                    result = await Cognition(host, wait=self.wait).run()
                self.assertEqual((result["phase"], result["ended"], result["failures"]),
                                 ("rounds", 2, []))
                self.assertEqual(set(seen), {tid, other})
                self.assertEqual(len(seen), 2)
                self.assertFalse((self.native.work / "forbidden").exists())
                self.assertEqual((self.native.work / "allowed").read_text(), "ok")
                failed, = [r.data for r in j.items("service").values()
                           if r.data["reason"] == "failed"]
                self.assertIn("unfamiliar_local_refusal", failed["errors"])
                self.assertEqual(j.get("queue", seen[0]).data["finish"], "failed")
                self.assertFalse(g.ledger.pending())
                self.assertEqual(len(j.items("unit")), 2)
                self.assertEqual(len(j.items("action")), 1)
                self.assertEqual(j.checksum(), replay(self.control).checksum())

        self.drive(run, rounds=2, **params)

    def test_unknown_provider_debit_prevents_second_dispatch(self):
        async def run(j, tid, g, p):
            Threads(j).open("Other work")

            async def lost(packet, active, q):
                return unknown(packet, "transport_or_schema")

            p.respond = lost
            async with Host(g, self.native) as host:
                result = await Cognition(host, wait=self.wait).run()
                self.assertEqual(result["phase"], "reconciliation_required")
                self.assertEqual(len(p.calls), 1)
                self.assertEqual(len(g.ledger.pending()), 1)
                self.assertFalse(j.items("action"))

        self.drive(run, rounds=2, **self.calendar())

    def test_unknown_effect_is_not_a_local_refusal(self):
        async def run(j, tid, g, p):
            Threads(j).open("Other work")

            async def answer(*args):
                return bash("printf sample > artifact\nFINAL='A conclusion.'")

            async def interrupted(job, stage):
                await job.begin("publish", "a" * 64)
                raise Rejected("missing_receipt")

            p.respond = answer
            with patch.object(Job, "publish", interrupted):
                async with Host(g, self.native) as host:
                    result = await Cognition(host, wait=self.wait).run()
                self.assertEqual(result["phase"], "force")
                self.assertEqual(len(p.calls), 1)
                action, = j.items("action").values()
                self.assertEqual(action.data["state"], "unknown")
                self.assertTrue(action.data["pending"])
                self.assertFalse((self.native.work / "artifact").exists())

        self.drive(run, rounds=2, **self.calendar())


class RevisionRace(AsyncCase):
    setUp = paired.Direct.setUp
    post = paired.Direct.post
    count = paired.Direct.count
    calendar = periods.Period.calendar

    def test_incoming_message_during_next_compilation_preserves_work_and_reply(self):
        self.clock = Clock()
        params = self.calendar()

        async def run(j, tid, g, p):
            roles, incoming = [], []
            deps = g.inbox.deps
            original = deps.snapshot

            def snapshot(keys):
                if not incoming and roles == ["monolith"]:
                    # Force exactly the interval between begin() and the durable revision.
                    incoming.append(self.post("Is the first page ready?"))
                    deps.begin([CONVERSATION])
                    try:
                        return original(set(keys) | {CONVERSATION})
                    finally:
                        deps.end([CONVERSATION])
                return original(keys)

            async def answer(packet, active, q):
                role = packet.envelope["role"]
                roles.append(role)
                if role == "responder":
                    return "Here is the first page."
                if role == "notes":
                    return "A page was requested."
                if roles.count("monolith") == 1:
                    return bash("printf x >> authored")
                return bash("FINAL='The next opportunity.'")

            p.respond = answer
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)

                async def wait(seconds):
                    if incoming and not self.count():
                        await paired.until(lambda: self.count() == 1, 45)
                        await paired.until(lambda: not host.launches)
                    self.clock.advance(max(1, round(seconds * 1000)))
                    await asyncio.sleep(0)

                with patch.object(deps, "snapshot", snapshot):
                    result = await Cognition(host, direct=dm, wait=wait).run()
                self.assertEqual((result["phase"], result["unanswered"], result["failures"]),
                                 ("rounds", 0, []))
                self.assertEqual((self.native.work / "authored").read_text(), "x")
                self.assertEqual(roles, ["monolith", "responder", "notes", "monolith"])
                self.assertEqual((len(j.items("unit")), self.count()), (4, 1))
                self.assertFalse(g.ledger.pending())
                self.assertEqual(j.get("reply", incoming[0]).data["state"], "simulated")
                first = next(iter(j.items("service").values())).data
                self.assertEqual((first["reason"], first["code"], first["errors"]), ("stale", 1, ["pending_revision"]))
                self.assertEqual(j.checksum(), replay(self.control).checksum())

        self.drive(run, rounds=2, paired_dm=True, **params)
