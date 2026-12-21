"""Only a signed effect-free native command failure releases a failed slice."""
import asyncio
import time
from unittest.mock import patch

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call, chat, profile
from test_managed_native import bash

from pisces_h01.continuity.actions import Job, Result
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class NativeRecoverableSlice(AsyncCase):
    def test_known_local_command_failure_releases_only_its_slice(self):
        offset = 0

        async def scenario(j, tid, gate, adapter):
            nonlocal offset
            threads = Threads(j)
            other = threads.open("Another independently runnable thread.")
            failed = None
            owner = None

            async def model(_calls):
                nonlocal failed
                if failed is None:
                    failed = owner.current[0]
                if owner.current[0] == failed:
                    return chat(bash("exit 7"))
                return chat(tools=[call("sandbox_job", "FINAL=''")])

            async def no_effect_worker(job, _stage, _output, code):
                # Replace only the child boundary; nested namespaces are not
                # available in this synthetic executor. The native audit,
                # action, relay, provider, owner and scheduler stay in path.
                await job.audit("dispatching", attempts=1)
                await job.audit(started=j.clock())
                if "exit 7" in code:
                    return Result(7, stderr="Fixture local failure.")
                self.assertIn("FINAL=''", code)
                return Result(0, final="")

            wire = HTTP(model)
            gate.providers["deepseek"] = DeepSeek(adapter.profile, wire)
            with patch.object(Job, "launch", no_effect_worker):
                async with Host(gate, self.native) as host:
                    owner = Cognition(host)
                    host.authorize = owner.authorize
                    await owner.opportunity()
                    first = await asyncio.wait_for(owner.foreground, 15)
                    self.assertEqual(first.finish, "failed")
                    self.assertEqual(first.thread, failed)
                    self.assertTrue(first.jobs)
                    self.assertFalse(gate.ledger.pending())
                    await owner.finish()
                    self.assertIsNone(owner.stop_reason())
                    self.assertEqual(j.get("queue", failed).data["finish"], "local_command_failed")
                    self.assertEqual(threads.get(failed)[0].data["state"], "dormant")
                    survivor = other if failed == tid else tid
                    self.assertEqual(threads.get(survivor)[0].data["state"], "runnable")
                    offset += gate.grant.rest_ms / 1000 + 1
                    await owner.opportunity()
                    second = await asyncio.wait_for(owner.foreground, 15)
                    await owner.finish()
                    self.assertEqual(second.thread, survivor)
                    self.assertEqual(second.finish, "local_final")
                    self.assertEqual((owner.started, owner.ended), (2, 2))
                    self.assertIsNone(gate.controls.reason)
                    self.assertEqual(owner.stop_reason(), "rounds")

        self.drive(scenario, profile=profile(buffer_seconds=900), options={"workspace": True},
                   scheduling=Scheduling(), rounds=2, duration=900_000,
                   clock={"monotonic": lambda: time.monotonic() + offset})
