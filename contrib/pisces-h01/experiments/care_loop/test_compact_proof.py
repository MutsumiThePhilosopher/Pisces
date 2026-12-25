"""Reconstructed compact proof regression. Actual native selector required."""
import copy
import dataclasses
import unittest

from pisces_h01.continuity.cognition_attention import select,charge
from .compact_proof import compact_select,public_cards,resolve_selected

S=("care",)

def card(ident,refs,scope=S,kind="care_concern",priority=.8,body=None,question=None):
    return dict(id=ident,kind=kind,refs=list(refs),scope=list(scope),
                priority=priority,question=question,body=body or
                {"goal":"Check available task","subject":"fictional person"})

def refs(n):
    return [f"full-source-proof-{i:040d}" for i in range(n)]

class Compact(unittest.TestCase):
    def setup_card(self,n=101):
        full=card("care:z",refs(n))
        authority={S:set(full["refs"])}
        c=compact_select([full],allowed_by_scope=authority,generation="g1")
        return full,authority,c

    def resolve(self,s,full,auth,c=None,scope=S,generation="g1"):
        return resolve_selected(s,c or public_cards(s)[0],current_scope=scope,
                                allowed_by_scope=auth,current_generation=generation,
                                current_card=full)

    def test_101_and_150_retained_4k(self):
        for n in (65,101,150):
            full,auth,s=self.setup_card(n)
            compact=public_cards(s)
            self.assertEqual(len(compact),1)
            self.assertLessEqual(charge(compact),4096)
            self.assertEqual(len(compact[0]["refs"]),n)
            self.assertEqual(len(set(compact[0]["refs"])),n)
            self.assertEqual(self.resolve(s,full,auth).card,full)
            baseline=select({},[full],trusted_refs=set(full["refs"]),slots=4,
                            bytes_budget=4096)
            if n>=101:self.assertEqual(baseline["decisions"][full["id"]],"capacity")
            self.assertFalse(any(r in str(compact) for r in full["refs"]))

    def test_overlap_same_evidence_native_comparison(self):
        a,b,c=refs(3)
        cards=[card("a",[a,b],question="shared"),card("b",[b,c],priority=.6,question="shared"),
               card("independent",[c],kind="reflect",priority=.5)]
        auth={S:{a,b,c}}
        s=compact_select(cards,allowed_by_scope=auth,generation="g1",bytes_budget=16000)
        full=select({},cards,trusted_refs=auth[S],slots=4,bytes_budget=16000)
        self.assertEqual(s.board["decisions"],full["decisions"])
        self.assertEqual([r["id"] for r in public_cards(s)],
                         [r["id"] for group in full["broadcasts"] for r in group["cards"]])

    def test_shared_short_alias_avoids_real_namespace(self):
        a,b="~0","shared-provenance-0123456789012345"
        # Different scopes can use the same refs with distinct authority.
        cards=[card("a",[a,b]),card("b",[b],scope=("other",))]
        auth={S:{a,b},("other",):{b}}
        s=compact_select(cards,allowed_by_scope=auth,generation="g1")
        public={c["id"]:c for c in public_cards(s)}
        self.assertEqual(public["a"]["refs"][1],public["b"]["refs"][0])
        self.assertNotIn("~0",public["a"]["refs"])
        self.assertEqual(len(set(public["a"]["refs"])),2)

    def test_alias_roundtrip_refuse_revocation(self):
        full,auth,s=self.setup_card()
        self.assertEqual(self.resolve(s,full,{S:set(full["refs"][:-1])}).state,"denied")

    def test_alias_roundtrip_refuse_generation(self):
        full,auth,s=self.setup_card()
        self.assertEqual(self.resolve(s,full,auth,generation="g2").state,"denied")

    def test_alias_roundtrip_refuse_cross_scope(self):
        full,auth,s=self.setup_card()
        self.assertEqual(self.resolve(s,full,{("wrong",):auth[S]},scope=("wrong",)).state,"denied")

    def test_tampering(self):
        full,auth,s=self.setup_card()
        for mut in (lambda c:c["refs"].reverse(),lambda c:c["refs"].pop(),
                    lambda c:c["body"].update(goal="wrong")):
            c=copy.deepcopy(public_cards(s)[0])
            mut(c)
            self.assertEqual(self.resolve(s,full,auth,c).state,"denied")
        corrupt=dataclasses.replace(s,_aliases_json="{}")
        with self.assertRaises(ValueError):public_cards(corrupt)

    def test_current_card_revalidation(self):
        full,auth,s=self.setup_card()
        wrong=copy.deepcopy(full)
        wrong["body"]["goal"]="not the current objective"
        self.assertEqual(self.resolve(s,wrong,auth).state,"denied")

    def test_unselected_card(self):
        a,b=refs(2)
        cards=[card("a",[a]),card("b",[b],priority=.1)]
        auth={S:{a,b}}
        s=compact_select(cards,allowed_by_scope=auth,generation="g1",slots=1)
        c=copy.deepcopy(public_cards(s)[0]);c["id"]="b"
        self.assertEqual(self.resolve(s,cards[1],auth,c).state,"denied")

    def test_scope_grant_not_global(self):
        full=card("bad",refs(1))
        s=compact_select([full],allowed_by_scope={("other",):set(full["refs"])},generation="g1")
        self.assertEqual(s.board["decisions"]["bad"],"ineligible")
        self.assertFalse(public_cards(s))

    def test_fixed_schema_key_is_not_short_ref(self):
        c=card("a",["goal"])
        s=compact_select([c],allowed_by_scope={S:{"goal"}},generation="g1")
        self.assertEqual(len(public_cards(s)),1)
        c["body"]["goal"]="goal"
        other=compact_select([c],allowed_by_scope={S:{"goal"}},generation="g1")
        self.assertEqual(other.board["decisions"]["a"],"ineligible")

    def test_long_ref_leak_in_dynamic_value_and_key(self):
        ref=refs(1)[0]
        for body in ({"goal":"Value includes "+ref},{"tag-"+ref:"unknown"},
                     {"authority":{"x":"y"}}):
            c=card("a",[ref],body=body)
            s=compact_select([c],allowed_by_scope={S:{ref}},generation="g1")
            self.assertEqual(s.board["decisions"]["a"],"ineligible")

    def test_duplicate_id_fails(self):
        c=card("a",refs(1))
        with self.assertRaises(ValueError):
            compact_select([c,c],allowed_by_scope={S:set(c["refs"])},generation="g1")

    def test_native_lane_debt_with_compact_proof(self):
        a,b=refs(2)
        cards=[card("care",[a],priority=.9),card("low",[b],kind="reflect",priority=.1)]
        auth={S:{a,b}}
        s=compact_select(cards,allowed_by_scope=auth,generation="g1",slots=1,
                         lane_age={"reflection:care":3})
        self.assertEqual(public_cards(s)[0]["id"],"low")

    def test_snapshot_is_detached(self):
        full,auth,s=self.setup_card()
        a=s.board
        a["broadcasts"].clear()
        self.assertTrue(public_cards(s))
