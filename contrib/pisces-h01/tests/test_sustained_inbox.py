"""Drive the live owner through quiet inbox intervals and actual native effects."""
import asyncio
from shlex import quote

from continuity_fixture import AsyncCase, message
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash
from test_workspace import continuity


class SustainedInbox(AsyncCase):
    def test_later_observations_wake_the_same_owner_without_a_round_cooldown(self):
        async def exercise(journal, thread, gate, provider):
            threads = Threads(journal)
            threads.transition(thread, 1, "dormant", "awaiting_input")
            waiting = asyncio.Queue()
            presented = []
            effects = []
            path = self.native.work / "received"

            async def notify(status):
                if status["phase"] == "waiting":
                    self.assertEqual(status["rest_ms"], 0)
                    waiting.put_nowait(status["ended"])

            async def respond(packet, _active, wire):
                content, = continuity(wire)["deltas"]
                presented.append(content["id"])
                self.assertIn(content["id"], packet.manifest["shown"])
                return bash(f"printf '%s\\n' {quote(content['content'])} >> received\nFINAL='Recorded.'")

            async def displayed(stretch, ended):
                self.assertEqual(stretch.finish, "local_final")
                job, = stretch.jobs
                action = journal.get("action", job, required=True)
                self.assertEqual((action.data["state"], action.data["attempts"]), ("finished", 1))
                effects.append(action.ref)
                if ended == 1:
                    current, _ = threads.get(thread)
                    threads.transition(thread, current.version, "dormant", "awaiting_input")

            provider.respond = respond
            async with Host(gate, self.native) as host:
                owner = Cognition(host, notify=notify, displayed=displayed)

                async def observe():
                    self.assertEqual(await waiting.get(), 0)
                    first = message(thread, 1, "first measured input")
                    await gate.inbox.receive(first)
                    self.assertEqual(await waiting.get(), 1)
                    self.assertEqual(path.read_text(), "first measured input\n")
                    self.assertFalse(owner.done)
                    second = message(thread, 2, "second measured input")
                    duplicates = await asyncio.gather(gate.inbox.receive(second), gate.inbox.receive(second))
                    self.assertEqual(duplicates, [second.id, second.id])
                    return [first.id, second.id]

                status, events = await asyncio.gather(owner.run(), observe())

            self.assertEqual((status["phase"], status["started"], status["ended"]), ("rounds", 2, 2))
            self.assertEqual(status["failures"], [])
            self.assertEqual(presented, events)
            self.assertEqual(set(journal.items("inbox")), set(events))
            self.assertEqual(len(set(effects)), 2)
            self.assertEqual(path.read_text().splitlines(), ["first measured input", "second measured input"])
            self.assertEqual(replay(self.control).checksum(), journal.checksum())

        self.drive(exercise, rounds=2, duration=600_000, rest_ms=0,
                   options={"workspace": True},
                   scheduling=Scheduling(exploration=False, listen_when_idle=True))

    def test_revocation_precedes_new_work_when_an_idle_owner_receives_input(self):
        async def exercise(journal, thread, gate, provider):
            Threads(journal).transition(thread, 1, "dormant", "awaiting_input")
            waiting = asyncio.Event()
            received = message(thread, 1, "observation after authority stops")

            async def notify(status):
                if status["phase"] == "waiting":
                    waiting.set()

            async def observe():
                await waiting.wait()
                await gate.control("pause")
                await gate.inbox.receive(received)

            async with Host(gate, self.native) as host:
                status, _ = await asyncio.gather(Cognition(host, notify=notify).run(), observe())

            self.assertEqual(status["control_reason"], "pause")
            self.assertEqual((status["started"], status["ended"]), (0, 0))
            self.assertIsNotNone(journal.get("inbox", received.id))
            self.assertFalse(provider.calls or journal.items("action"))
            self.assertEqual(replay(self.control).checksum(), journal.checksum())

        self.drive(exercise, rounds=2, duration=600_000, rest_ms=0,
                   options={"workspace": True},
                   scheduling=Scheduling(exploration=False, listen_when_idle=True))

    def test_effect_free_command_failure_allows_a_later_native_action(self):
        async def exercise(journal, failed_thread, gate, provider):
            threads = Threads(journal)
            next_thread = threads.open("Independent local work")
            threads.transition(next_thread, 1, "dormant", "awaiting_input")
            failure_observed = asyncio.Event()
            path = self.native.work / "recovered"

            async def respond(packet, _active, wire):
                if packet.envelope["thread"] == failed_thread:
                    return bash("exit 7")
                content, = continuity(wire)["deltas"]
                return bash(f"printf %s {quote(content['content'])} > recovered\nFINAL='Recorded.'")

            async def displayed(stretch, ended):
                if ended != 1:
                    self.assertEqual(stretch.finish, "local_final")
                    return
                self.assertEqual(stretch.thread, failed_thread)
                self.assertEqual(stretch.finish, "failed")
                self.assertTrue(stretch.jobs)
                for job in stretch.jobs:
                    action = journal.get("action", job, required=True).data
                    self.assertEqual((action["state"], action["reason"], action["rc"], action["attempts"]),
                                     ("failed", "command_error", 7, 1))
                    self.assertFalse(action["effects"] or action.get("pending") or action.get("partial"))
                self.assertEqual(journal.get("queue", failed_thread).data["finish"], "local_command_failed")
                self.assertEqual(threads.get(failed_thread)[0].data["state"], "dormant")
                failure_observed.set()

            async def observe():
                await failure_observed.wait()
                self.assertFalse(path.exists())
                await gate.inbox.receive(message(next_thread, 1, "later observation"))

            provider.respond = respond
            async with Host(gate, self.native) as host:
                status, _ = await asyncio.gather(Cognition(host, displayed=displayed).run(), observe())

            self.assertEqual((status["phase"], status["started"], status["ended"]), ("rounds", 2, 2))
            self.assertEqual(status["failures"], [])
            self.assertEqual(path.read_text(), "later observation")
            self.assertFalse(gate.ledger.pending())
            self.assertEqual(replay(self.control).checksum(), journal.checksum())

        self.drive(exercise, rounds=2, duration=600_000, rest_ms=0,
                   options={"workspace": True},
                   scheduling=Scheduling(exploration=False, listen_when_idle=True))
