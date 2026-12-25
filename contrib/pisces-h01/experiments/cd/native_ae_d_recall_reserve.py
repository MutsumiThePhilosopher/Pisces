"""Compare a bounded recall seed reservation on the native signed wire."""
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
from test_multi_reflections import settings
from test_workspace import continuity

from pisces_h01.codec import canonical
from pisces_h01.continuity import cognition_memory as memory
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.local_concepts import encode
from pisces_h01.continuity.threads import Threads

from experiments.cd.d_nearest import cohort, present, settle
from experiments.cd.native_ae_d_use import claim


def has_two_hop(card):
    return any(path["hop"] == 2 for path in card.get("paths", ()))


class RecallReserve(AsyncCase):
    settings = {"context_token_budget": 6400}

    def arm(self, group, index_latest, strategy, *, byte_cap=None):
        append = strategy in ("append", "append_four_slots")
        expanded = append or strategy == "reserve"
        is_direct = group in ("direct_agreement", "direct_conflict")
        case_group = "cross_source" if is_direct else group
        case = next(row for row in cohort() if row["group"] == case_group)
        records = {(row["ref"], row["kind"]): row for row in case["archive"]}
        expected = "hold" if group == "direct_conflict" else case["expected"]
        evidence = dict(group=group, expected=expected, index_latest=index_latest, strategy=strategy)

        async def run(journal, base, gate, provider):
            threads = Threads(journal)
            threads.transition(base, 1, "archived", "Unrelated fixture")

            def archive(label, note=None, impression=None):
                self.clock.advance(1000)
                thread = threads.open(label, delta={"note": note} if note else {})
                if impression:
                    threads.revise(thread, 1, {"impression": impression}, impression_refs=impression["supports"])
                current, workset = threads.get(thread)
                threads.transition(thread, current.version, "archived", "Prior episode")
                return workset.ref

            query = case["query"]
            measurement = records["measurement", "workset"]["text"]
            leaf = archive("Measurement", measurement)
            bridge = archive("Calibrated link", records["bridge", "workset"]["text"],
                             claim("Calibrated link", records["bridge", "impression"]["text"], [leaf]))
            supports = [bridge]
            refs = dict(bridge=bridge, measurement=leaf)
            if group == "conflict":
                opposite = archive("Competing measurement", records["competing", "workset"]["text"])
                supports.append(opposite)
                refs["competing"] = opposite
            index_text = records["index", "impression"]["text"].removeprefix(query + " ")
            registry = claim(query, index_text, supports)
            if not index_latest:
                refs["index"] = archive("Registry", impression=registry)
            distractions = ("old",) if is_direct else ("report", "log", "copy", "old")
            for key in distractions:
                archive(key, records[key, "workset"]["text"])
            if index_latest:
                refs["index"] = archive("Registry", impression=registry)
            if is_direct:
                other = measurement.replace("destination west", "destination east") if group == "direct_conflict" else measurement
                refs["direct_third"] = archive("Independent recent reading A", f"{query}. {other}")
                refs["direct_second"] = archive("Independent recent reading B", f"{query}. {measurement}")
                refs["direct_alias"] = archive("Recent registry extract", f"{query} {index_text}")
            task = threads.open(query)
            observations = []
            original = memory.propose

            def choose(rows, text, *, authorize, **options):
                limit = options["limit"]
                if expanded and text == query:
                    options["limit"] = 6
                candidates = original(rows, text, authorize=authorize, **options)
                nominated = candidates[:limit]
                if expanded and not any(map(has_two_hop, nominated)):
                    linked = next((card for card in candidates[limit:] if has_two_hop(card)), None)
                    if linked is not None:
                        if append:
                            nominated.append(linked)
                        else:
                            nominated[-1] = linked
                if text == query:
                    observations.append(dict(
                        considered=[card["seed"]["ref"] for card in candidates],
                        linked_candidates=[card["seed"]["ref"] for card in candidates if has_two_hop(card)],
                        nominated=[card["seed"]["ref"] for card in nominated],
                    ))
                return nominated

            started = monotonic_ns()
            original_frame = gate.image_cognition.frame
            clip = byte_cap is not None or strategy == "append_four_slots"

            def frame_with_budget(inv, profile, **options):
                if strategy == "append_four_slots":
                    options["slots"] = 4
                if byte_cap is not None:
                    options["byte_cap"] = byte_cap
                return original_frame(inv, profile, **options)

            with ExitStack() as overrides:
                overrides.enter_context(patch.object(memory, "propose", side_effect=choose))
                if clip:
                    overrides.enter_context(patch.object(gate.image_cognition, "frame", side_effect=frame_with_budget))
                result = await gate.submit(invoke(task, body="Verify the current destination."))
            self.assertTrue(result.usable)
            self.assertEqual(len(provider.calls), 1)
            packet, wire = provider.calls[0]
            frame = continuity(wire)["image_workspace"]
            cards = [card["body"] for card in frame if card["kind"] == "recall"]
            manifest, = [part for part in packet.manifest["included"] if part["kind"] == "image_workspace"]
            evidence_rows = present(cards)
            visible = {entry["ref"] for entry in evidence_rows}
            self.assertTrue(visible <= set(manifest["recall_sources"]))
            self.assertTrue(observations)
            self.assertLessEqual(len(observations[-1]["nominated"]), 4 if append else 3)
            self.assertFalse(journal.items("action"))
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            decision = settle(evidence_rows)
            if append or byte_cap is not None or os.environ.get("PISCES_AE_D_RECALL_APPEND"):
                selected = journal.get("cursor", "board", required=True)
                elected = [journal.get("workspace", ident, required=True).data["content"]
                           for ident in selected.data["selected"]]
                elected_refs = [row["data"]["hit"]["seed"]["ref"] for row in elected
                                if row["kind"] == "common_recall"
                                and any(reader["thread"] == task for reader in row["data"]["readers"])]
                wire_refs = {entry["ref"] for card in cards for entry in [card["seed"], *card["linked"]]}
                self.assertTrue(wire_refs <= set(manifest["recall_sources"]))
                evidence.update(presentation_byte_cap=byte_cap or 3200,
                                readout_slots=4 if strategy == "append_four_slots" else 3,
                                elected=elected_refs, wire_seeds=[card["seed"]["ref"] for card in cards],
                                wire_roles=[role for role, ref in refs.items() if ref in wire_refs])
            evidence.update(observations[-1], refs=refs, cards=cards, evidence=evidence_rows,
                            decision=decision, false_closure=decision not in ("hold", expected),
                            visible_roles=[role for role, ref in refs.items() if ref in visible],
                            evidence_bytes=len(canonical(evidence_rows).encode()),
                            frame_bytes=len(canonical(frame).encode()), provider_calls=len(provider.calls),
                            elapsed_ms=(monotonic_ns() - started) / 1e6, cold_replay=True)

        config = settings()
        config["scheduling"] = replace(config["scheduling"], image_recall=True, workspace_tokens=6400)
        config["options"]["memory_encoder"] = encode

        def monotonic():
            return self.clock() / 1000

        self.drive(run, rounds=2, journal=Journal(self.control, clock=self.clock, monotonic=monotonic),
                   clock=dict(now=self.clock, monotonic=monotonic), **config)
        if path := os.environ.get("PISCES_AE_D_RECALL_RESERVE_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as out:
                out.write(json.dumps(evidence, sort_keys=True) + "\n")

    def paired_case(self, group, index_latest, *, strategies=None, byte_cap=None):
        if strategies is None:
            strategies = (("baseline", "append", "append_four_slots")
                          if os.environ.get("PISCES_AE_D_RECALL_APPEND") else ("baseline", "reserve"))
        for strategy in strategies:
            with self.subTest(strategy=strategy):
                case = RecallReserve()
                case.setUp()
                try:
                    case.arm(group, index_latest, strategy, byte_cap=byte_cap)
                finally:
                    case.doCleanups()

    def test_cross_source_older(self):
        self.paired_case("cross_source", False)

    def test_cross_source_latest(self):
        self.paired_case("cross_source", True)

    def test_conflict_older(self):
        self.paired_case("conflict", False)

    def test_conflict_latest(self):
        self.paired_case("conflict", True)

    def test_direct_agreement(self):
        self.paired_case("direct_agreement", False)

    def test_direct_conflict(self):
        self.paired_case("direct_conflict", False)



class RecallAppendPressure(RecallReserve):
    def paired_case(self, group, index_latest, **options):
        if index_latest or group not in ("cross_source", "direct_conflict"):
            self.skipTest("The byte-pressure cohort contains only the two preregistered older-index cases")
        super().paired_case(group, index_latest, strategies=("baseline", "append_four_slots"), byte_cap=2400)
