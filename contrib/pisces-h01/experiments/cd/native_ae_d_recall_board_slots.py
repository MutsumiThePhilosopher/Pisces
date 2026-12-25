"""Isolate the election's slot limit from the signed readout and scoring caps."""
import unittest
from unittest.mock import patch

from experiments.cd import native_ae_d_recall_reserve as reserve


class FourSlotFixture(reserve.RecallReserve):
    def drive(self, run, **config):
        async def exercise(journal, base, gate, provider):
            board = gate.compiler.workspace
            collect = board._collect

            def four_slots(*args):
                items, pressure, cap, capacity, revisions, cooldown = collect(*args)
                return items, pressure, 4 if cap == 3 else cap, capacity, revisions, cooldown

            with patch.object(board, "_collect", side_effect=four_slots):
                await run(journal, base, gate, provider)

        return super().drive(exercise, **config)


class FourSlotProbe(unittest.TestCase):
    def check_case(self, group, byte_cap):
        case = FourSlotFixture()
        case.setUp()
        try:
            case.arm(group, False, "append_four_slots", byte_cap=byte_cap)
        finally:
            case.doCleanups()

    def test_older_3200(self):
        self.check_case("cross_source", 3200)

    def test_older_2400(self):
        self.check_case("cross_source", 2400)

    def test_conflict_3200(self):
        self.check_case("direct_conflict", 3200)

    def test_conflict_2400(self):
        self.check_case("direct_conflict", 2400)
