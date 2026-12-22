"""Measure owner admission while its first real native typed read is parked."""
import asyncio
from threading import Event
from unittest.mock import patch

import test_managed_direct as direct_fixture
from deep_fixture import HTTP, call, chat, profile
from pisces_h01.codec import Rejected
from pisces_h01.continuity import tools
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from test_native_sources import AsyncCase, Scheduling, Threads, replay


class NativeReadPark(AsyncCase):
    setUp = direct_fixture.Direct.setUp

    def test_serial_owner_declines_ready_work_while_provider_slot_is_empty(self):
        async def run(j, tid, gate, original):
            read = tools.read
            issued = asyncio.Event()
            release = Event()
            loop = asyncio.get_running_loop()
            probe = call("memory_read", "index", tag="parked_local_read")
            wire = HTTP([chat(tools=[probe]), chat(finish="length")])
            gate.providers["deepseek"] = DeepSeek(original.profile, wire)

            def held_read(*args, **kwargs):
                loop.call_soon_threadsafe(issued.set)
                if not release.wait(15):
                    raise AssertionError("held read was not released")
                return read(*args, **kwargs)

            async with Host(gate, self.native) as host:
                owner = Cognition(host, direct=Paired(host, self.store, self.start))
                host.authorize = owner.authorize
                with patch.object(tools, "read", side_effect=held_read) as reader:
                    await owner.opportunity()
                    first = owner.foreground
                    self.assertIsNotNone(first)
                    try:
                        await asyncio.wait_for(issued.wait(), 10)
                        other = Threads(j).open("Independent second subject")
                        ready, _ = owner.candidates()
                        self.assertIn(other, [r.thread for r in ready])
                        self.assertFalse(first.done() or gate.active or gate.admitting
                                         or gate.queue or gate.ledger.pending() or host.broker.running)
                        active, = j.items("action").values()
                        self.assertEqual((active.data["thread"], active.data["state"],
                                          active.data["capability"], active.data["attempts"]),
                                         (tid, "running", "memory_read", 1))
                        self.assertIsNone(gate.providers["deepseek"].active)
                        await owner.opportunity()
                        self.assertIs(owner.foreground, first)
                        self.assertEqual((owner.started, len(wire.calls)), (1, 1))
                        with self.assertRaisesRegex(Rejected,"no_autonomous_lease"):
                            owner.authorize(other,"monolith")
                    finally:
                        release.set()
                    stretch = await asyncio.wait_for(first, 20)
                    await owner.finish()
                    self.assertEqual((stretch.thread, stretch.finish), (tid, "output_limit"))
                    self.assertEqual((reader.call_count, len(wire.calls), owner.ended), (1, 2, 1))
                    closed, = j.items("action").values()
                    self.assertEqual((closed.data["state"], closed.data["effects"],
                                      closed.data["attempts"]), ("finished", [], 1))
                    self.assertFalse(gate.ledger.pending())
                    with self.assertRaisesRegex(Rejected,"no_autonomous_lease"):
                        owner.authorize(tid,"monolith")
                    self.assertEqual(replay(self.control).checksum(), j.checksum())
        self.drive(run, profile=profile(buffer_seconds=900),
                   scheduling=Scheduling(shared_mind=True, unified_agency=True, exploration=False),
                   options={"workspace": True}, duration=720000, rounds=2, paired_dm=True)
