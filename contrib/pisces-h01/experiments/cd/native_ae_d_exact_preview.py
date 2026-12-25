"""Test same-text index substitution under the native three-slot limit."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from pisces_h01.continuity import cognition_memory as memory

from experiments.cd.native_ae_d_recall_reserve import RecallReserve, has_two_hop


def linked_preview_first(cards):
    for linked_index, linked in enumerate(cards):
        seed = linked["seed"]
        if (seed["kind"] != "impression" or seed["status"] != "tentative"
                or seed["truncated"] or not has_two_hop(linked)):
            continue
        duplicates = [index for index, card in enumerate(cards)
                      if (card["seed"]["kind"] == "workset" and card["seed"]["status"] == "active"
                          and card["seed"]["ref"] != seed["ref"] and not card["seed"]["truncated"]
                          and card["seed"]["excerpt"] == seed["excerpt"]
                          and not card["linked"] and not card.get("paths"))]
        if len(duplicates) != 1:
            continue
        duplicate_index, = duplicates
        first, second = sorted((linked_index, duplicate_index))
        result = list(cards)
        result[first] = linked
        del result[second]
        return result, dict(omitted=cards[duplicate_index]["seed"]["ref"], retained=seed["ref"])
    return cards, None


class ExactPreview(RecallReserve):
    def drive(self, run, **config):
        if os.environ.get("PISCES_AE_D_EXACT_PREVIEW") != "1":
            return super().drive(run, **config)

        async def exercise(journal, base, gate, provider):
            original = memory.propose

            def propose(rows, query, *, authorize, **options):
                cards = original(rows, query, authorize=authorize, **options)
                if options["limit"] != 6:
                    return cards
                ordered, substitution = linked_preview_first(cards)
                output = os.environ.get("PISCES_AE_D_EXACT_PREVIEW_TRACE")
                if substitution and output:
                    record = dict(query=query, before=[card["seed"]["ref"] for card in cards],
                                  after=[card["seed"]["ref"] for card in ordered], **substitution)
                    with Path(output).open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, sort_keys=True) + "\n")
                return ordered

            with patch.object(memory, "propose", side_effect=propose):
                await run(journal, base, gate, provider)

        return super().drive(exercise, **config)

    def paired_case(self, group, index_latest, *, byte_cap=None):
        case = type(self)()
        case.setUp()
        try:
            case.arm(group, index_latest, "append", byte_cap=byte_cap)
        finally:
            case.doCleanups()

    def test_conflict_at_2400(self):
        self.paired_case("direct_conflict", False, byte_cap=2400)

    def test_old_index_at_2400(self):
        self.paired_case("cross_source", False, byte_cap=2400)
