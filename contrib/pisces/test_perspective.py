"""Local proposal tests with synthetic, authenticated, per-author sequence numbers."""

from itertools import permutations
import json
import unittest

from perspective import propose, reports
from perspective_replay import envelope, fixture


def scenario():
    packet, hidden = fixture(2081, 0, "mutual")
    return packet | {"strategy": "tracked"}, hidden["second"]


def update(packet, who, kind, sequence, **fields):
    row = envelope(kind, who, who, sequence, dict(version=2, **fields))
    return row | {"plan": packet["plan"]["id"]}


def decision(packet, rows):
    view = reports(packet | {"history": rows})
    return propose(packet, view)["action"]


def comparison():
    packet, who = scenario()
    rows = packet["history"]
    withdrawal = update(packet, who, "choice", 2, answer="withdraw")
    changed = [update(packet, who, "seen", 3, ready=False),
               update(packet, who, "seen", 4, ready=True)]
    cases = dict(matching=rows,
                 other_plan=[r | {"plan": "different"} if r["author"] == who else r for r in rows],
                 accept_first=rows+[withdrawal], withdraw_first=[withdrawal]+rows,
                 revised=rows+changed, renewed=rows+changed+[update(packet, who, "choice", 5, answer="accept")])
    return {name: decision(packet, history) for name, history in cases.items()}


class PerspectiveTests(unittest.TestCase):
    def test_comparison(self):
        self.assertEqual(comparison(), dict(matching="handoff", other_plan="share", accept_first="hold",
                                            withdraw_first="hold", revised="ask", renewed="handoff"))

    def test_order(self):
        packet, who = scenario()
        other = [r for r in packet["history"] if r["author"] != who]
        own = [r for r in packet["history"] if r["author"] == who]
        conflict = update(packet, who, "choice", 2, answer="withdraw")
        renewed = update(packet, who, "choice", 3, answer="accept")
        for row in permutations(own+[conflict, conflict]):
            self.assertEqual(decision(packet, other+list(row)), "hold")
            self.assertEqual(decision(packet, [renewed]+other+list(row)), "handoff")

    def test_scope(self):
        packet, who = scenario()
        rows = packet["history"]
        withdrawal = update(packet, who, "choice", 3, answer="withdraw")
        for patch in (dict(verified=False), dict(plan="other"), dict(audience=[who]), dict(author="stranger")):
            self.assertEqual(decision(packet, rows+[withdrawal | patch]), "handoff")
        self.assertEqual(decision(packet, rows+[withdrawal]), "hold")
        self.assertEqual(decision(packet, [{k: v for k, v in r.items() if k != "plan"} for r in rows]), "share")

    def test_disagreement(self):
        packet, who = scenario()
        revised = update(packet, who, "seen", 3, ready=False)
        rows = packet["history"]+[revised]
        self.assertEqual(decision(packet, rows), "ask")
        self.assertEqual(decision(packet, rows+[revised | {"data": dict(version=2, ready=True)}]), "hold")
        packet["permissions"]["ask"] = []
        self.assertEqual(decision(packet, rows), "hold")

    def test_no_consensus_by_omission(self):
        packet, who = scenario()
        self.assertEqual(propose(packet, {}), {"action": "hold"})
        views = reports(packet)
        del views[who]
        self.assertEqual(propose(packet, views), {"action": "hold"})


if __name__ == "__main__":
    print(json.dumps(comparison(), indent=2))
    unittest.main()
