from dataclasses import replace
from itertools import permutations
import unittest

from shadow import Unit, encode, fingerprint, project, select


def card(i, root, scope=("synthetic",)):
    return dict(id=i,refs=[root],scope=list(scope),body={"text":i})


def unit(i, cards, priority=1, parent=None, scope=("synthetic",), lane="world"):
    roots=tuple(sorted({(r,1) for c in cards for r in c["refs"]}))
    return Unit(i,tuple(c["id"] for c in cards),scope,roots,lane,priority,parent,fingerprint(cards))


class Shadow(unittest.TestCase):
    def setUp(self):
        self.a,self.b,self.c=card("claim","r1"),card("counterexample","r2"),card("extra","r3")
        self.dup=card("same source new card","r1")
        self.secret=card("private","r4",("private",))
        self.units=[unit("core",[self.a,self.b]),unit("optional",[self.c],10,"core"),
                    unit("duplicate",[self.dup],0),
                    unit("private",[self.secret],.2,scope=("private",))]
        self.cards=[self.a,self.b,self.c,self.dup,self.secret]
        self.live={f"r{i}":1 for i in range(1,5)}

    def run_case(self,slots=2,cap=10000,live=None,units=None,debt=None):
        return select(self.cards,self.units if units is None else units,
                      self.live if live is None else live,slots=slots,byte_cap=cap,debt=debt)

    def test_core_fits_without_optional_even_at_higher_priority(self):
        p=self.run_case()
        self.assertEqual([x["id"] for x in p["selected"]],["core"])
        self.assertEqual(p["reasons"]["optional"],"capacity")

    def test_no_half_of_atomic_core_when_bytes_small(self):
        p=self.run_case(cap=len(encode([self.a,self.b]))-1)
        self.assertNotIn("core",[x["id"] for x in p["selected"]])
        self.assertEqual(p["reasons"]["optional"],"parent_not_selected")

    def test_duplicate_never_amplifies_core_and_extra_can_fit(self):
        p=self.run_case(slots=4)
        self.assertEqual(p["reasons"]["duplicate"],"same_evidence")
        self.assertEqual([x["id"] for x in p["selected"]],["core","private","optional"])

    def test_projection_does_not_merge_domains_or_re_elect(self):
        p=self.run_case(slots=4)
        self.assertEqual([x["id"] for x in project(p,["synthetic"],self.live)],["core","optional"])
        self.assertEqual([x["id"] for x in project(p,["private"],self.live)],["private"])
        self.assertEqual(project(p,["synthetic"],dict(self.live,r2=2)),[])
        self.assertEqual(project(p,["synthetic"],dict(self.live,r3=2))[0]["id"],"core")

    def test_untrusted_payload_and_bad_prerequisite_rejected(self):
        altered=replace(self.units[0],payload="tampered")
        bad=replace(self.units[1],parent="private")
        p=self.run_case(units=[altered,bad,*self.units[2:]])
        self.assertEqual(p["reasons"]["core"],"unverified_cards")
        self.assertEqual(p["reasons"]["optional"],"bad_parent")

    def test_order_independence_of_nominations(self):
        expected=self.run_case(slots=4)
        for ordered in permutations(self.units):
            self.assertEqual(self.run_case(slots=4,units=ordered),expected)

    def test_overdue_lane_gets_first_two_cards(self):
        other=replace(self.units[0],factor=.01,lane="recall")
        p=self.run_case(units=[other,*self.units[1:]],debt={(("synthetic",),"recall"):3})
        self.assertEqual(p["selected"][0]["id"],"core")
