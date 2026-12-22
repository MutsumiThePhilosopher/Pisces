import json

from beta_consolidation import archive_claims, consolidate
from test_native_sources import (
    MIXED,
    AsyncCase,
    Provider,
    Scheduling,
    Threads,
    companion,
    invoke,
)


class BetaConsolidation(AsyncCase):
    def test_selective_reconsolidation_through_native_receipts(self):
        from pisces_h01.codec import Rejected, hashed
        from pisces_h01.config import Control
        from pisces_h01.continuity.actions import Broker
        from pisces_h01.continuity.journal import replay, uuid4
        from sandbox.native import Native

        archive = Native(self.home / "beta-archive", personal=True)
        self.addCleanup(archive.stop)
        self.control = Control.create(
            self.home / "beta-control", archive.id, archive.root, {"h01_enabled": True}
        )
        peer = Provider(companion(8, "synthetic"))

        async def run(j, _, gate, provider):
            threads = Threads(j)
            first = threads.open(
                "First observation", delta={"note": "harbor timetable Monday open"}
            )
            other = threads.open(
                "Separate observation", delta={"note": "harbor timetable Tuesday open"}
            )
            zebra = threads.open(
                "Zebra research", delta={"note": "Zebra population unchanged"}
            )
            old = threads.get(first)[1].ref
            stable = threads.get(other)[1].ref
            independent = threads.get(zebra)[1].ref

            def seed(thread, cue, statement, sources):
                return threads.revise(
                    thread,
                    1,
                    {
                        "impression": {
                            "cue": cue,
                            "statement": statement,
                            "assessment": "tentative",
                            "supports": list(sources),
                            "challenges": [],
                        }
                    },
                    impression_refs=sources,
                )

            independent_thread = threads.open("Zebra estimate")
            independent_revision = seed(
                independent_thread, "Zebra", "Population is unchanged.", (independent,)
            )
            mind = threads.open(
                "harbor timetable", delta={"goal": "Reconcile harbor timetable"}
            )
            prior = seed(
                mind, "harbor timetable", "Monday open; Tuesday open", (old, stable)
            )
            initial = threads.get(mind)[1].data["material"]["impression"]
            latest = threads.revise(
                first, 1, {"note": "harbor timetable Monday closed"}
            )
            bind = hashed("synthetic archive")
            self.assertIn(
                (prior, False, initial),
                archive_claims(
                    j, gate.grant, provider.profile, bind, "harbor timetable"
                ),
            )
            result = await gate.submit(
                invoke(
                    mind,
                    body="Reconcile the current record.",
                    preferred_backend="codex",
                )
            )
            self.assertTrue(result.usable, result.receipt.reason)

            with self.assertRaisesRegex(Rejected, "beta_action_receipt"):
                consolidate(
                    gate, result.id, prior, uuid4(), lambda _: initial["statement"]
                )
            broker = Broker(gate, archive)
            unit = j.get("unit", result.id, required=True)
            # Explicit signed test fixture only. The offline host cannot
            # exercise the successful sandbox path in this acceptance test.
            receipt = await broker.record(
                uuid4(),
                "finished",
                refs=(unit.ref,),
                request=result.id,
                thread=mind,
                rc=0,
                pending=None,
                reason="synthetic_test_receipt_no_sandbox",
            )
            with self.assertRaisesRegex(Rejected, "beta_no_revision"):
                consolidate(
                    gate, result.id, prior, receipt, lambda _: initial["statement"]
                )
            self.assertEqual(threads.get(mind)[1].ref, prior)
            reviewed = []

            def review(readings):
                reviewed.extend(readings)
                return "; ".join(
                    sorted(" ".join(r.text.split()[-2:]) for r in readings)
                )

            current = consolidate(gate, result.id, prior, receipt, review)
            expected = {
                **initial,
                "statement": "Monday closed; Tuesday open",
                "assessment": "revised",
                "challenges": [latest],
            }
            self.assertEqual(
                {(x.ref, x.version) for x in reviewed}, {(latest, 2), (stable, 1)}
            )
            self.assertEqual(
                [x.corrects for x in reviewed if x.ref == latest], [(old,)]
            )
            self.assertEqual(
                threads.get(independent_thread)[1].ref, independent_revision
            )
            self.assertEqual(threads.get(other)[1].ref, stable)
            recovered = Threads(replay(self.control)).get(mind)[1]
            self.assertEqual(recovered.ref, current)
            self.assertIn(receipt, recovered.data["receipts"])
            self.assertEqual(recovered.data["material"]["impression"], expected)
            self.assertEqual(
                archive_claims(
                    j, gate.grant, provider.profile, bind, "harbor timetable"
                ),
                [(current, True, expected), (prior, False, initial)],
            )

            fresh = threads.open("harbor timetable")
            follow = await gate.submit(
                invoke(
                    fresh,
                    body="What is the current position?",
                    preferred_backend="codex",
                )
            )
            self.assertTrue(follow.usable, follow.receipt.reason)
            packet, _ = provider.calls[-1]
            frame = json.loads(
                packet.validate(provider.profile)["messages"][-1]["content"].split(
                    "\n", 1
                )[1]
            )
            recalled = [
                x["body"]["seed"]
                for x in frame["image_workspace"]
                if x["kind"] == "recall"
            ]
            self.assertTrue(
                any(
                    x["ref"] == current and expected["statement"] in x["excerpt"]
                    for x in recalled
                )
            )
            self.assertNotIn(prior, json.dumps(recalled))
            self.assertNotIn(initial["statement"], json.dumps(recalled))
            self.assertTrue(j.get("unit", follow.id, required=True).data["presented"])
            self.assertEqual((len(provider.calls), len(peer.calls)), (2, 0))

        self.drive(
            run,
            paired_dm=True,
            policy_version=MIXED,
            calls=8,
            scheduling=Scheduling(image_cognition=True),
            options={"workspace": True},
            extra=(peer,),
        )
