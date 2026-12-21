import unittest
from dataclasses import replace

from beta_adaptive_route import Check, plan, requirement, submit
from test_native_sources import (
    MIXED,
    AsyncCase,
    Provider,
    Scheduling,
    Threads,
    companion,
    invoke,
    message,
)


class LocalRequirement(unittest.TestCase):
    def test_change_is_in_the_values_not_the_task_or_permit_label(self):
        self.assertEqual(requirement(8, 12, 10),
                         (("text", "typed_tools"), "contradictory_measurements"))
        self.assertEqual(requirement(12, 8, 10), requirement(8, 12, 10))
        self.assertEqual(requirement(8, 9, 10), (("text",), "agreement_summary"))
        with self.assertRaises(ValueError):
            requirement(8, "12", 10)


class AdaptiveRoute(AsyncCase):
    def test_pair_pins_owner_and_routes_conflict_with_matched_budget(self):
        from pisces_h01.codec import Rejected, canonical
        from pisces_h01.config import Control
        from sandbox.native import Native

        starts = []
        for arm in ("baseline", "adaptive"):
            with self.subTest(arm=arm):
                archive = Native(self.home / arm)
                self.addCleanup(archive.stop)
                self.control = Control.create(
                    self.home / (arm + "-control"), archive.id, archive.root, {"h01_enabled": True}
                )
                peer = Provider(companion(6, "synthetic"))
                peer.cap = {"tool_calls": "probed"}

                async def scenario(j, tid, gate, primary):
                    dep = "calibration.cutoff"
                    body = "Compare these numerical readings using the local acceptance protocol."
                    first_obs = replace(
                        message(tid, 1, canonical({"instrument": "sensor", "value": 8}), affects=(dep,)),
                        source="device-a",
                    )
                    other_obs = replace(
                        message(tid, 2, canonical({"instrument": "sensor", "value": 12}), affects=(dep,)),
                        source="device-b",
                    )
                    first = await gate.inbox.receive(first_obs)
                    other = await gate.inbox.receive(other_obs)
                    check = Check((first, other), 10, dep)
                    inv = invoke(tid, body=body, depends=(dep,))
                    starts.append((
                        gate.ledger.remaining(),
                        sorted((k, v["left"]) for k, v in gate.ledger.report()["providers"].items()),
                    ))
                    route = plan(gate, inv, check)
                    self.assertEqual(route.reason, "contradictory_measurements")
                    self.assertEqual(route.need.required, ("text", "typed_tools"))
                    if arm == "baseline":
                        result = await gate.submit(inv)  # native quota chooser, no pilot admission
                        self.assertEqual(result.receipt.provider, "codex")
                        with self.assertRaisesRegex(Rejected, "pilot_no_capable_lane"):
                            plan(gate, invoke(tid, body=body, depends=(dep,)), check)
                        self.assertEqual((len(primary.calls), len(peer.calls)), (1, 0))
                    else:
                        result = await submit(gate, route)
                        self.assertEqual(result.receipt.provider, "deepseek")
                        packet, _ = peer.calls[-1]
                        refs = {ref for item in packet.manifest["included"] for ref in item.get("refs", ())}
                        self.assertTrue(set(route.need.evidence) <= refs)
                        self.assertEqual((len(primary.calls), len(peer.calls)), (0, 1))
                    self.assertTrue(result.usable, result.receipt.reason)
                    self.assertTrue(j.get("unit", result.id, required=True).data["presented"])
                    self.assertEqual(gate.ledger.remaining(), 5)
                    self.assertFalse(gate.ledger.pending())

                    separate = Threads(j).open("Same request text")
                    newer_a, newer_b = (
                        replace(x, threads=(separate,), segment=x.segment + ".separate")
                        for x in (first_obs, other_obs)
                    )
                    a = await gate.inbox.receive(newer_a)
                    b = await gate.inbox.receive(newer_b)
                    new_inv = invoke(separate, body=body, depends=(dep,))
                    new_check = Check((a, b), 10, dep)
                    peer.cap = {"tool_calls": "advertised"}
                    with self.assertRaisesRegex(Rejected, "pilot_no_capable_lane"):
                        plan(gate, new_inv, new_check)
                    peer.cap = {"tool_calls": "probed"}
                    stale = plan(gate, new_inv, new_check)
                    edited = await gate.inbox.receive(
                        replace(newer_b, revision=2, phase="edited",
                                content=canonical({"instrument": "sensor", "value": 9}))
                    )
                    with self.assertRaisesRegex(Rejected, "compute_evidence_stale"):
                        await submit(gate, stale)
                    with self.assertRaisesRegex(Rejected, "pilot_stale_input"):
                        plan(gate, new_inv, new_check)
                    agreement = plan(gate, new_inv, replace(new_check, ids=(a, edited)))
                    self.assertEqual(agreement.reason, "agreement_summary")
                    self.assertEqual(agreement.need.required, ("text",))
                    self.assertEqual(gate.ledger.remaining(), 5)
                    self.assertEqual(len(primary.calls) + len(peer.calls), 1)

                self.drive(
                    scenario,
                    paired_dm=True,
                    policy_version=MIXED,
                    calls=6,
                    scheduling=Scheduling(image_cognition=True),
                    options={"workspace": True},
                    extra=(peer,),
                )
        self.assertEqual(len(starts), 2)
        self.assertEqual(starts[0], starts[1])


if __name__ == "__main__":
    unittest.main()
