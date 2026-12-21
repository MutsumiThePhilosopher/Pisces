"""Native image-request integration, with independent deterministic fixture vectors."""

import json

from beta_archive_rank import ArchiveRanker
from test_native_sources import (
    MIXED,
    AsyncCase,
    Provider,
    Scheduling,
    Threads,
    companion,
    invoke,
)


class BetaArchiveRanking(AsyncCase):
    def test_bounded_paged_paraphrase_reaches_native_packet_with_current_scope(self):
        from pisces_h01.codec import hashed
        from pisces_h01.config import Control
        from pisces_h01.continuity.cognition_memory import MAX_RECORDS
        from sandbox.native import Native

        archive = Native(self.home / "beta-archive", personal=True)
        self.addCleanup(archive.stop)
        self.control = Control.create(
            self.home / "beta-control", archive.id, archive.root, {"h01_enabled": True}
        )

        async def run(j, tid, gate, provider):
            threads = Threads(j)
            earlier = threads.open("Chart", delta={"note": "Ferry berth is closed."})
            old = threads.get(earlier)[1].ref
            for i in range(MAX_RECORDS):
                threads.open(
                    f"Recent task {i}", delta={"note": f"Recorded cloud pattern {i}."}
                )
            threads.open(
                "Restricted",
                delta={"note": "Ferry berth secret east diversion."},
                domains=("private",),
            )

            seen = []

            def fixture_encoder(texts):
                seen.extend(texts)
                return [
                    (1, 0) if "港口停用了吗" in x or "ferry berth" in x else (0, 1)
                    for x in texts
                ]

            async def evidence():
                # A fresh native frame uses the task's actual workset goal,
                # not an injected anchor from the historic file.
                question = threads.open("港口停用了吗")
                outcome = await gate.submit(invoke(question, preferred_backend="codex"))
                self.assertTrue(outcome.usable, outcome.receipt.reason)
                packet, _ = provider.calls[-1]
                frame = json.loads(
                    packet.validate(provider.profile)["messages"][-1]["content"].split(
                        "\n", 1
                    )[1]
                )
                evidence = [
                    x["body"]["seed"]
                    for x in frame["image_workspace"]
                    if x["kind"] == "recall"
                ]
                self.assertTrue(
                    j.get("unit", outcome.id, required=True).data["presented"]
                )
                manifest = [
                    m
                    for m in packet.manifest["included"]
                    if m["kind"] == "image_workspace"
                ]
                self.assertTrue(
                    {x["ref"] for x in evidence} <= set(manifest[0]["refs"])
                )
                return evidence

            # Even a functioning encoder can't rescue the stock newest-only candidate set.
            gate.image_cognition.memory_encoder = fixture_encoder
            self.assertEqual(await evidence(), [])
            self.assertFalse(any("ferry berth" in x for x in seen))
            bind = hashed("bounded synthetic archive")
            no_encoder = ArchiveRanker(gate.image_cognition, provider.profile, bind)
            with no_encoder.installed():
                self.assertEqual(await evidence(), [])
            self.assertGreater(no_encoder.last["eligible_records"], MAX_RECORDS)

            ranker = ArchiveRanker(
                gate.image_cognition, provider.profile, bind, encoder=fixture_encoder
            )
            with ranker.installed():
                (seed,) = await evidence()
                self.assertEqual(
                    (seed["ref"], seed["kind"], seed["excerpt"]),
                    (old, "workset", "Ferry berth is closed."),
                )
                self.assertEqual(ranker.last["evidence"], ((old, 1),))
                self.assertGreater(ranker.last["pages"], 1)
                new = threads.revise(earlier, 1, {"note": "Ferry berth reopened."})
                seen.clear()
                (seed,) = await evidence()
                self.assertEqual(
                    (seed["ref"], seed["excerpt"]), (new, "Ferry berth reopened.")
                )
                self.assertEqual(ranker.last["evidence"], ((new, 2),))
                self.assertFalse(any("closed" in x or "secret" in x for x in seen))
            self.assertEqual(len(provider.calls), 4)

        self.drive(
            run,
            calls=6,
            paired_dm=True,
            policy_version=MIXED,
            scheduling=Scheduling(image_cognition=True),
            options={"workspace": True},
            extra=(Provider(companion(6, "synthetic")),),
        )
