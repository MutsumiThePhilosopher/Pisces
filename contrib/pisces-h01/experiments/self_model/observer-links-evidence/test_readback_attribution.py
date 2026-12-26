"""Check read-only attribution with actual native Broker receipts."""
import asyncio
import json
import os
from pathlib import Path
import unittest

from experiments.self_model.observe_autonomy import ObservationStream
from experiments.self_model.restart_trials import BrokerAttribution
from pisces_h01 import library, public_read
from pisces_h01.continuity.journal import parents
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.public import ReadLease, read_outcomes
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.runtime import session
from test_managed_native import bash
from test_public_tools import command


class WindowReadback(BrokerAttribution):
    def test_linked_read_is_separate_from_denial_and_ambient_observation(self):
        class OfflineWeb:
            limit = 2

            def perform(self, request):
                if request["index"]:
                    return public_read.failure("denied")
                return dict(status="ok", untrusted=True, url="https://example.org/demo",
                            title="Local fixture", text="A fictional inventory entry.",
                            page=1, links=[], more=False, truncated=False)

        with session(self.control) as runtime:
            runtime.drain()
            library.offer(runtime, "Fictional equipment", [], 1, public_reads=2)
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        (area / "ambient.json").write_text(json.dumps({"value": "Independent fixture."}))
        evidence = {}

        async def scenario():
            run = self.env(web_reads=2, calls=7, scheduling=Scheduling(image_cognition=True),
                           options={"workspace": True, "local_read_trials": True})
            async with run as (journal, thread, gate, provider):
                stream = ObservationStream(self.control, gate.grant.id)
                records = stream.poll()
                client = ReadLease(gate, OfflineWeb())
                gate.compiler.horizon.public = client
                action_observations = {}
                async with Host(gate, self.native, public=client) as host:
                    async def respond(_packet, _activity, _wire):
                        return bash(command("search", query="fictional inventory") + "\nFINAL='Local check'")

                    provider.respond = respond
                    for current in (thread, Threads(journal).open("Independent inventory")):
                        result = await host.step(current)
                        ident, = result.jobs
                        action = journal.get("action", ident, required=True)
                        outcome = read_outcomes(action.data, parents(journal.events[action.ref],
                                                                       journal.detail(action.ref)))
                        observation, = outcome
                        action_observations[outcome[observation]] = (action.ref, observation)
                        records.extend(stream.poll())
                    with session(self.control) as runtime:
                        ambient = runtime.probe("ambient.json", "value")
                    records.extend(stream.poll())
                self.assertEqual(set(action_observations), {"ok", "denied"})
                snapshot = self.control.view.read_bytes()
                self.assertEqual(records, ObservationStream(self.control, gate.grant.id).poll())
                self.assertEqual(stream.poll(), [])
                self.assertEqual(self.control.view.read_bytes(), snapshot)
                by_ref = {row["ref"]: row for row in records}
                positive, accepted = action_observations["ok"]
                negative, denied = action_observations["denied"]
                self.assertEqual(by_ref[ambient]["details"]["attribution"], "window_observation")
                self.assertEqual(by_ref[accepted]["kind"], "h01.web.received")
                self.assertEqual(by_ref[denied]["details"]["status"], "denied")
                first_row, = by_ref[positive]["details"]["actions"]
                second_row, = by_ref[negative]["details"]["actions"]
                self.assertEqual(first_row["verified_readback_refs"], [accepted])
                self.assertEqual(second_row["verified_readback_refs"], [])
            async with self.env() as (_, _, replacement, _):
                new = ObservationStream(self.control, replacement.grant.id).poll()
                self.assertTrue(new)
                self.assertTrue({r["ref"] for r in new}.isdisjoint({accepted, denied, ambient, positive, negative}))
                evidence.update(accepted_receipts=1, accepted_links=1, denied_receipts=1, denied_links=0,
                                ambient_readbacks=1, ambient_links=0, previous_owner_links=0,
                                cold_equals_incremental=True, projection_bytes_unchanged=True,
                                external_model_requests=0)

        asyncio.run(asyncio.wait_for(scenario(), timeout=85))
        if path := os.environ.get("PISCES_AUTONOMY_ATTRIBUTION_RESULTS"):
            Path(path).write_text(json.dumps(evidence, sort_keys=True) + "\n")


if __name__ == "__main__":
    suite = unittest.TestSuite([WindowReadback("test_linked_read_is_separate_from_denial_and_ambient_observation")])
    raise SystemExit(not unittest.TextTestRunner().run(suite).wasSuccessful())
