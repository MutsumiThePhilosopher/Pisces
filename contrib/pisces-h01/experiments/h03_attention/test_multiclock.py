"""Alpha.4 probe: the real Host waits on a local read worker while input advances."""
import asyncio
from threading import Event
from unittest.mock import patch

from test_native_sources import AsyncCase, Threads, message


class MultiClock(AsyncCase):
    def exercise_parked_read(self, *, invalidated):
        from deep_fixture import HTTP, call, chat, profile
        from pisces_h01.continuity import tools
        from pisces_h01.continuity.native import Host
        from pisces_h01.continuity.providers.deepseek import DeepSeek

        async def run(j, tid, g, provider):
            other = Threads(j).open("independent topic")
            entered = asyncio.Event()
            release = Event()
            loop = asyncio.get_running_loop()
            operation = call("memory_read", "index")
            # End at the second model boundary; local shell execution is not part of this probe.
            link = HTTP([chat(tools=[operation]), chat(finish="length")])
            g.providers["deepseek"] = DeepSeek(provider.profile, link)
            original = tools.read

            def slow_read(*args, **kwargs):
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(12):
                    raise TimeoutError("test did not release worker")
                return original(*args, **kwargs)

            async with Host(g, self.native) as host:
                with patch.object(tools, "read", side_effect=slow_read) as read:
                    work = asyncio.create_task(host.step(tid, dependencies=("original",)))
                    try:
                        await asyncio.wait_for(entered.wait(), 8)
                        event = (message(tid, 1, "correction during local read", affects=("original",))
                                 if invalidated else message(other, 1, "unrelated input during local read",
                                                             affects=("independent",)))
                        incoming = await asyncio.wait_for(g.inbox.receive(event), 2)
                        self.assertIsNotNone(j.get("inbox", incoming))
                        self.assertFalse(work.done())
                        self.assertEqual(len(link.calls), 1)
                        self.assertEqual(read.call_count, 1)
                    finally:
                        release.set()
                        done = await asyncio.wait_for(work, 8)
                    self.assertEqual(done.thread, tid)
                    actions = [row.data for row in j.items("action").values()
                               if row.data["call"] == operation["id"]]
                    self.assertEqual(len(actions), 1)
                    if invalidated:
                        self.assertEqual((done.finish, done.code), ("stale", 0))
                        self.assertEqual(len(link.calls), 1)
                        self.assertEqual(actions[0]["state"], "cancelled")
                        self.assertEqual(actions[0]["reason"], "action_stale")
                        self.assertFalse(actions[0].get("effects"))
                        self.assertFalse(g.ledger.pending())
                    else:
                        self.assertEqual(len(link.calls), 2)
                        returned = [m for m in link.calls[-1]["messages"] if m["role"] == "tool"]
                        self.assertEqual([m["tool_call_id"] for m in returned], [operation["id"]])
                        self.assertEqual(actions[0]["state"], "finished")
                    self.assertEqual(actions[0]["thread"], tid)
                    self.assertEqual(read.call_count, 1)
        self.drive(run, profile=profile())

    def test_unrelated_input_can_land_without_cancelling_a_parked_read(self):
        self.exercise_parked_read(invalidated=False)

    def test_a_correction_cancels_only_the_affected_parked_read(self):
        self.exercise_parked_read(invalidated=True)
