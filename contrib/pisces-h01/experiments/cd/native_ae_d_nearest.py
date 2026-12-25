"""Check representative frozen retrieval cases on the signed provider wire."""
from dataclasses import replace
import json
import os
from pathlib import Path
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
from test_multi_reflections import settings
from test_workspace import continuity

from pisces_h01.continuity import cognition_memory as memory
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.local_concepts import encode
from pisces_h01.continuity.threads import Threads

from experiments.cd.d_nearest import ROOTS, cohort, nearest, present, settle
from experiments.cd.native_ae_d_use import claim


class NativeNearest(AsyncCase):
    settings = {"context_token_budget": 6400}

    def arm(self, group, strategy, index_latest):
        case = next(row for row in cohort() if row["group"] == group)
        records = {(row["ref"], row["kind"]): row for row in case["archive"]}
        evidence = dict(case=case["id"], strategy=strategy, expected=case["expected"], index_latest=index_latest)

        async def run(journal, base, gate, provider):
            threads = Threads(journal)
            threads.transition(base, 1, "archived", "Unrelated fixture")

            def archive(label, note=None, impression=None):
                self.clock.advance(1000)
                tid = threads.open(label, delta={"note": note} if note else {})
                if impression:
                    threads.revise(tid, 1, {"impression": impression}, impression_refs=impression["supports"])
                current, work = threads.get(tid)
                threads.transition(tid, current.version, "archived", "Prior episode")
                return work.ref

            cue = case["query"]
            leaf = archive("Measurement", records[("measurement", "workset")]["text"])
            bridge = archive("Calibrated link", records[("bridge", "workset")]["text"],
                             claim("Calibrated link", records[("bridge", "impression")]["text"], [leaf]))
            supports = [bridge]
            opposite = None
            if group == "conflict":
                opposite = archive("Competing measurement", records[("competing", "workset")]["text"])
                supports.append(opposite)
            index_text = records[("index", "impression")]["text"].removeprefix(cue + " ")
            registry = claim(cue, index_text, supports)
            if not index_latest:
                index = archive("Registry", impression=registry)
            for key in ("report", "log", "copy", "old"):
                archive(key, records[(key, "workset")]["text"])
            if index_latest:
                index = archive("Registry", impression=registry)
            task = threads.open(cue)
            nominated = []
            original = memory.propose

            def record_nominations(rows, query, *, authorize, **options):
                if strategy == "nearest":
                    allowed = [row for row in rows if authorize(row["ref"], row["kind"])
                               and row.get("status", "active") not in memory.NON_CURRENT]
                    cards = nearest(allowed, query, ROOTS)
                else:
                    cards = original(rows, query, authorize=authorize, **options)
                if query == cue:
                    nominated.append([card["seed"]["ref"] for card in cards])
                return cards

            with patch.object(memory, "propose", side_effect=record_nominations):
                result = await gate.submit(invoke(task, body="Verify the current destination."))
            self.assertTrue(result.usable)
            packet, wire = provider.calls[0]
            context = continuity(wire)
            cards = [card["body"] for card in context.get("image_workspace", []) if card["kind"] == "recall"]
            manifest, = [part for part in packet.manifest["included"] if part["kind"] == "image_workspace"]
            observations = present(cards)
            refs = {entry["ref"] for entry in observations}
            self.assertTrue(refs <= set(manifest["recall_sources"]))
            self.assertTrue(nominated)
            decision = settle(observations)
            if strategy == "two_hop":
                self.assertEqual((index in nominated[-1], index in refs), (index_latest, index_latest), cards)
                if index_latest:
                    self.assertTrue({bridge, leaf} <= refs, cards)
                    if opposite:
                        self.assertIn(opposite, refs)
                    self.assertEqual(decision, case["expected"])
                else:
                    self.assertNotIn(leaf, refs)
                    self.assertEqual(decision, "hold")
            self.assertFalse(journal.items("action"))
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            evidence.update(decision=decision, evidence=observations, cards=cards, nominated=nominated[-1], source_refs=dict(
                index=index, bridge=bridge, measurement=leaf, competing=opposite), signed_scope=manifest["domains"],
                cold_replay=True)

        config = settings()
        config["scheduling"] = replace(config["scheduling"], image_recall=True, workspace_tokens=6400)
        config["options"]["memory_encoder"] = encode
        def monotonic():
            return self.clock() / 1000

        self.drive(run, rounds=2, journal=Journal(self.control, clock=self.clock, monotonic=monotonic),
                   clock=dict(now=self.clock, monotonic=monotonic), **config)
        if path := os.environ.get("PISCES_AE_D_NEAREST_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_cross_source_nearest_index_older(self):
        self.arm("cross_source", "nearest", False)

    def test_cross_source_nearest_index_latest(self):
        self.arm("cross_source", "nearest", True)

    def test_cross_source_two_hop_index_older(self):
        self.arm("cross_source", "two_hop", False)

    def test_cross_source_two_hop_index_latest(self):
        self.arm("cross_source", "two_hop", True)

    def test_conflict_nearest_index_older(self):
        self.arm("conflict", "nearest", False)

    def test_conflict_nearest_index_latest(self):
        self.arm("conflict", "nearest", True)

    def test_conflict_two_hop_index_older(self):
        self.arm("conflict", "two_hop", False)

    def test_conflict_two_hop_index_latest(self):
        self.arm("conflict", "two_hop", True)
