"""Two native Monolith wakes with a durable pause and no replayed action."""
import asyncio
import time
from unittest.mock import patch

import test_managed_direct as direct_fixture
from deep_fixture import HTTP, call, chat, profile
from pisces_h01.continuity import tools
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from test_native_sources import AsyncCase, Scheduling, Threads, message, replay


class PausedWake(AsyncCase):
    setUp = direct_fixture.Direct.setUp

    def test_related_event_resumes_same_author_without_redoing_committed_read(self):
        offset = 0
        prior_read = call("memory_read", "index")
        cfg = Scheduling(shared_mind=True, unified_agency=True, exploration=False)

        async def run(j, tid, gate, original):
            nonlocal offset
            threads = Threads(j)
            t, _ = threads.get(tid)
            threads.revise(tid, t.version, {"continuations": ["Retain the inlet question."]})
            other = threads.open("Separate gauge")
            threads.transition(other, 1, "archived", "outside this comparison")
            http = HTTP([chat(tools=[prior_read]), chat(finish="length"), chat(finish="length")])
            gate.providers["deepseek"] = DeepSeek(original.profile, http)
            async with Host(gate, self.native) as host:
                owner = Cognition(host, direct=Paired(host, self.store, self.start))
                host.authorize = owner.authorize

                async def wake():
                    await owner.opportunity()
                    self.assertIsNotNone(owner.foreground)
                    outcome = await asyncio.wait_for(owner.foreground, 20)
                    await owner.finish()
                    self.assertEqual(outcome.finish, "output_limit", outcome)
                    self.assertEqual((outcome.role, outcome.thread), ("monolith", tid))
                    self.assertFalse(gate.ledger.pending())
                    return outcome

                with patch.object(tools, "read", wraps=tools.read) as read:
                    first = await wake()
                    t, w = threads.get(tid)
                    action, = j.items("action").values()
                    self.assertEqual(action.data["state"], "finished")
                    self.assertEqual(action.data["call"], prior_read["id"])
                    self.assertEqual(read.call_count, 1)
                    threads.transition(tid, t.version, "dormant", "wait for inlet evidence",
                                       refs=[action.ref])

                    offset += gate.grant.rest_ms / 1000 + 1
                    unrelated = await gate.inbox.receive(message(
                        other, 1, "Another gauge emitted a pulse.", affects=("other",)))
                    self.assertEqual(await gate.inbox.project(owner.route), 1)
                    await owner.opportunity()
                    self.assertIsNone(owner.foreground)
                    self.assertEqual(threads.get(tid)[0].data["state"], "dormant")
                    self.assertEqual(len(http.calls), 2)

                    relevant = await gate.inbox.receive(message(
                        tid, 2, "The inlet inspection arrived.", affects=("inlet",)))
                    self.assertEqual(await gate.inbox.project(owner.route), 1)
                    updated, retained = threads.get(tid)
                    self.assertEqual(retained, w)
                    self.assertEqual(updated.data["reason"], "linked_input")
                    second = await wake()
                    self.assertNotEqual(first.id, second.id)
                    self.assertEqual(read.call_count, 1)
                    self.assertEqual(tuple(j.items("action").values()), (action,))
                    self.assertEqual(len(http.calls), 3)
                    unit = j.get("unit", second.units[0], required=True).data
                    self.assertIn(relevant, unit["manifest"]["shown"])
                    self.assertNotIn(unrelated, unit["manifest"]["shown"])
                    self.assertEqual({r.data["role"] for r in j.items("unit").values()},
                                     {"monolith"})
                    self.assertEqual(threads.get(tid)[1], w)
                    self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(run, profile=profile(buffer_seconds=900), scheduling=cfg,
                   options={"workspace": True}, clock={"monotonic": lambda: time.monotonic() + offset},
                   duration=720_000, rounds=2, rest_ms=300_000, paired_dm=True)
