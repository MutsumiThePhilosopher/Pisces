"""Offline matched histories: real journal, tool receipt and native file effect."""
import os

from continuity_fixture import AsyncCase
from pisces_h01.codec import canonical
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.recall import experiences
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash
from sandbox.period_echo import verified_pair
import test_managed_direct as base


class CounterevidenceReplay(AsyncCase):
    setUp = base.Direct.setUp

    def matched_history(self, confirmed, *, native):
        stale = "north" if confirmed == "south" else "south"
        cue = "estuary survey marker"
        fixed = canonical(dict(query=cue))

        async def scenario(j, tid, gate, provider):
            ledger = Threads(j)
            past = ledger.open("Hydrology", delta={"note": f"{cue} preliminary {stale}"})
            ledger.revise(past, 1, {"note": f"{cue} corrected {confirmed}"})
            for count in range(14):
                ledger.open(f"Unrelated application {count}",
                            delta={"note": f"Workshop record {count}"})
            async with Host(gate, self.native) as host:
                direct = Paired(host, self.store, self.start)
                await direct.poll()
                with self.store.locked():
                    binding = verified_pair(self.store, j.instance, self.store.verify()["binding"])
                gate.compiler.pair_digest = binding
                prof = gate.grant.backends["codex"]
                _, unfiltered = experiences(j, gate.grant, prof, binding, {})
                found, refs = experiences(j, gate.grant, prof, binding, {"query": cue})
                self.assertEqual(len(refs), 2)
                self.assertTrue(set(refs).isdisjoint(unfiltered))
                self.assertEqual([row["version"] for row in found["revisions"]], [2, 1])
                self.assertTrue(all(ref in j.events for ref in refs))
                self.assertEqual([row["material"]["note"] for row in found["revisions"]],
                                 [f"{cue} corrected {confirmed}", f"{cue} preliminary {stale}"])
                if not native:
                    return
                calls = 0
                limitations = []

                async def model(packet, _activity, request):
                    nonlocal calls
                    self.assertEqual(packet.envelope["role"], "monolith")
                    calls += 1
                    raw = packet.raw.decode()
                    if calls == 1:
                        self.assertNotIn("corrected " + confirmed, raw)
                        self.assertNotIn("preliminary " + stale, raw)
                        return bash("printf '%s' '" + fixed + "' | continuity experience")
                    if "bwrap: loopback: Failed to create NETLINK_ROUTE socket: Operation not permitted" in raw:
                        limitations.append("native bwrap network namespace unavailable")
                        return bash("FINAL='Fixture unavailable.'")
                    self.assertIn("corrected " + confirmed, raw)
                    self.assertIn("preliminary " + stale, raw)
                    self.assertNotIn("corrected " + stale, raw)
                    # Scripted consumer demonstrates the causal plumbing, not model quality.
                    choice = "south" if "corrected south" in raw else "north"
                    return bash("printf '%s' '" + choice + "' > survey-result\nFINAL='Checked.'")

                provider.respond = model
                result = await host.step(tid)
                if limitations and os.getenv("H01_STRICT_NATIVE") != "1":
                    self.skipTest(limitations[0])
                self.assertEqual(calls, 2)
                self.assertEqual(result.finish, "local_final", result)
                self.assertEqual((self.native.work / "survey-result").read_text(), confirmed)
        self.drive(scenario, calls=4, paired_dm=True, options={"workspace": True}, tool_seconds=20)

    def test_signed_preflight_north(self):
        self.matched_history("north", native=False)

    def test_signed_preflight_south(self):
        self.matched_history("south", native=False)

    def test_native_north_revision_survives_distraction(self):
        self.matched_history("north", native=True)

    def test_native_south_revision_changes_same_query_result(self):
        self.matched_history("south", native=True)
