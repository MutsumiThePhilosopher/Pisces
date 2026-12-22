"""Owner-driven interruption and resume with one authentic native author."""
import asyncio
import time
from unittest.mock import patch

import test_managed_direct
from deep_fixture import HTTP, call, chat, profile
from pisces_h01.continuity import tools
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from test_native_sources import AsyncCase, Scheduling, Threads, message, replay


class BackgroundInterrupt(AsyncCase):
    setUp = test_managed_direct.Direct.setUp

    def test_terminal_fences_preempted_focus_then_owner_resumes(self):
        offset = 0
        settings = Scheduling(shared_mind=True, unified_agency=True, image_cognition=True)

        async def run(j, tid, gate, provider):
            nonlocal offset
            threads = Threads(j)
            sources = []
            for index in range(2):
                source = threads.open(f"Inlet evidence {index}", delta={"note": "Measured inlet."})
                sources.append(threads.get(source)[1].ref)
                threads.transition(source, 1, "dormant", "retain source")
            threads.revise(tid, 1, {
                "continuations": ["Reconsider the inlet measurement."],
                "impression": {"cue": "survey", "statement": "Independently compare the inlet.",
                                   "assessment": "tentative", "supports": sources, "challenges": []},
            }, impression_refs=sources)
            threads.transition(tid, 2, "dormant", "available for quiet activity")
            prior = threads.get(tid)[1]
            other = threads.open("Separate gauge")
            threads.transition(other, 1, "archived", "outside the active survey")
            read_once = call("memory_read", "index")
            entered, settle = asyncio.Event(), asyncio.Event()

            async def fake_wire(calls):
                if len(calls) == 1:
                    return chat(tools=[read_once])
                if len(calls) == 2:
                    entered.set()
                    await asyncio.wait_for(settle.wait(), 20)
                    # Complete with a metered terminal. Unsupported interruption
                    # alone is neither a terminal nor evidence of failed execution.
                    return chat("Old interpretation of the inlet.")
                self.assertEqual(len(calls), 3)
                return chat(finish="length")

            http = HTTP(fake_wire)
            gate.providers["deepseek"] = DeepSeek(provider.profile, http)
            async with Host(gate, self.native) as host:
                owner = Cognition(host, direct=Paired(host, self.store, self.start))
                host.authorize = owner.authorize
                with patch.object(tools, "read", wraps=tools.read) as read:
                    await owner.opportunity()
                    try:
                        await asyncio.wait_for(entered.wait(), 15)
                        self.assertEqual(owner.current[0], tid)
                        self.assertEqual(owner.status()["phase"], "provider")
                        action, = j.items("action").values()
                        self.assertEqual(action.data["state"], "finished")
                        self.assertEqual(action.data["call"], read_once["id"])

                        unrelated = await gate.inbox.receive(message(
                            other, 1, "Separate gauge reading.", affects=("other",)))
                        self.assertEqual(await gate.inbox.project(owner.route), 1)
                        self.assertFalse(gate.active.stopped)

                        related = await gate.inbox.receive(message(
                            tid, 2, "The inlet reading changed.", affects=("inlet",)))
                        self.assertEqual(await gate.inbox.project(owner.route), 1)
                        active_request = gate.active.e["request"]
                        self.assertEqual(owner.status()["phase"], "cancelling")
                        self.assertEqual(gate.control_log[-1],
                                         ("interrupt", active_request, "unsupported"))
                        self.assertTrue(gate.ledger.pending())
                        await owner.opportunity()
                        self.assertEqual(len(http.calls), 2)
                        self.assertEqual(owner.started, 1)
                        self.assertNotIn(related, gate.active.packet.manifest["shown"])
                    finally:
                        settle.set()

                    first = await asyncio.wait_for(owner.foreground, 15)
                    self.assertEqual(first.finish, "yield")
                    await owner.finish()
                    old = j.get("unit", active_request, required=True).data
                    self.assertEqual(old["accounting"], "known")
                    self.assertFalse(gate.ledger.pending())
                    self.assertEqual(owner.status()["phase"], "rest")
                    await owner.opportunity()
                    self.assertIsNone(owner.foreground)
                    self.assertEqual(len(http.calls), 2)

                    offset += gate.grant.rest_ms / 1000 + 1
                    await owner.opportunity()
                    self.assertIsNotNone(owner.foreground)
                    resumed = await asyncio.wait_for(owner.foreground, 15)
                    await owner.finish()
                    self.assertEqual((resumed.thread, resumed.role), (tid, "monolith"))
                    self.assertNotEqual(resumed.id, first.id)
                    unit = j.get("unit", resumed.units[0], required=True).data
                    self.assertIn(related, unit["manifest"]["shown"])
                    self.assertNotIn(unrelated, unit["manifest"]["shown"])
                    self.assertEqual(threads.get(tid)[1], prior)
                    self.assertEqual(tuple(j.items("action").values()), (action,))
                    self.assertEqual(read.call_count, 1)
                    self.assertEqual(len(http.calls), 3)
                    self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(run, profile=profile(buffer_seconds=900), scheduling=settings,
                   options={"workspace": True}, clock={"monotonic": lambda: time.monotonic() + offset},
                   duration=720_000, rounds=2, rest_ms=300_000, paired_dm=True)
