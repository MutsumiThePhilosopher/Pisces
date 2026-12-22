import json
import unittest
from threading import RLock
from types import SimpleNamespace as NS
from unittest.mock import patch

from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.recall import SCAN_LIMIT, experiences


class SignedCueRecall(unittest.TestCase):
    def setUp(self):
        self.binding=hashed("paired-user")
        self.grant=NS(id="grant", paired_dm=True,native_history=False)
        self.backend=NS(domains=("synthetic",))
        self.events={}
        self.details={}
        self.hidden=set()
        self.heads={}
        self.j=NS(
            control=NS(cfg={"identity_scope":"single_user"}, identity=NS(name="pisces"),secret=b"fixture"*4+b"1234"),
            grant="grant", _mutex=RLock(), events=self.events, order=[],
            detail=self.details.__getitem__, get=self.get
        )
        from pisces_h01.continuity.workset_history import WorksetHistory
        self.j.intent_index=NS(history=WorksetHistory(self.j.control))

    def get(self, collection, ident, required=False):
        if collection in ("thread","workset"):
            return self.heads.get(ident)
        if collection=="followup" and ident in self.hidden:
            return NS(data={"reply":ident})
        if collection=="reply" and ident in self.hidden:
            return NS(data={"ticket":{"address":"other-user"}})
        return None

    def record(self, note, domains=("synthetic",), hidden=False):
        seq=len(self.events)+1
        event=f"event-{seq}"
        thread=f"thread-{seq}"
        self.events[event]=dict(seq=seq, domains=domains, kind="thread.created",
                                event=event, ingested=1000+seq)
        self.j.order.append(event)
        work=dict(schema="pisces.working_set.v1",revision=1,coverage=[],unavailable=[],
                  material={"note":note},origins=[],receipts=[],versions={},artifacts=[])
        data=dict(topic="Research",goal=None,next_action=None)
        self.details[event]=dict(facts={"thread":thread}, changes=[
            dict(collection="thread",id=thread,data=data),
            dict(collection="workset",id=thread,data=work)])
        self.heads[thread]=NS(ref=event,domains=domains)
        self.j.intent_index.history.consume(self.events[event],self.details[event])
        if hidden:
            self.hidden.add(thread)
        return event

    def test_old_source_wins_over_recency_without_scope_expansion(self):
        source=self.record("检修记录：水泵 ＣＡＶＩＴＡＴＩＯＮ")
        for i in range(12):
            self.record(f"Distractor {i}")
        self.record("水泵 cavitation other domain",("private",))
        self.record("水泵 cavitation different pairing",hidden=True)
        with patch("pisces_h01.continuity.feedback.live",return_value=True):
            _, default_refs=experiences(self.j,self.grant,self.backend,self.binding,{})
            result, refs=experiences(self.j,self.grant,self.backend,self.binding,
                                     {"query":"水泵 CaViTaTiOn"})
        self.assertNotIn(source, default_refs)
        self.assertEqual(refs,[source])
        self.assertEqual(result["revisions"][0]["step"],source)

    def test_query_survives_pagination_and_matches_only_prose(self):
        expected=[self.record(f"cavitation control {i}") for i in range(8)]
        for _ in range(8):
            self.record("no match")
        a, first=experiences(self.j,self.grant,self.backend,self.binding,{"query":"cavitation"})
        self.assertEqual(a["next"]["query"],"cavitation")
        b, second=experiences(self.j,self.grant,self.backend,self.binding,a["next"])
        self.assertEqual(first+second,list(reversed(expected)))
        self.assertNotIn("next",b)
        miss, refs=experiences(self.j,self.grant,self.backend,self.binding,{"query":expected[0]})
        self.assertEqual(miss["revisions"],[])
        self.assertEqual(refs,[])

    def test_large_filtered_record_reassembles_without_losing_the_cue(self):
        source=self.record("cavitation "+"水"*2600)
        material=self.details[source]["changes"][1]["data"]["material"]
        material["draft"]="浪"*2600
        material["position"]="风"*700
        cursor={"query":"cavitation"}
        slices=[]
        while cursor:
            result, refs=experiences(self.j,self.grant,self.backend,self.binding,cursor)
            if "fragment" in result:
                self.assertEqual(refs,[source])
                self.assertEqual(result["offset"],sum(map(len,slices)))
                slices.append(result["fragment"])
            cursor=result.get("next")
            if cursor:
                self.assertEqual(cursor["query"],"cavitation")
        self.assertEqual(json.loads("".join(slices))["step"],source)

    def test_bounded_scan_returns_continuation_even_without_a_match(self):
        source=self.record("cavitation")
        for i in range(SCAN_LIMIT):
            self.record(f"Distractor {i}")
        seen=[]
        def track(ident):
            seen.append(ident)
            return self.details[ident]
        self.j.detail=track
        result, refs=experiences(self.j,self.grant,self.backend,self.binding,{"query":"cavitation"})
        self.assertEqual(refs,[])
        self.assertEqual(len(seen),SCAN_LIMIT)
        self.assertEqual(result["next"],{"before":2,"query":"cavitation"})
        _, refs=experiences(self.j,self.grant,self.backend,self.binding,result["next"])
        self.assertEqual(refs,[source])

    def test_V04_large_filtered_pages_keep_mode_hash_and_authorization(self):
        self.grant.native_history=True
        source=self.record("cavitation "+"水"*2350)
        self.record("cavitation hidden",domains=("other",))
        cursor={"query":"cavitation","page_bytes":1536,"limit":1,"match":"association"}
        slices=[]
        digest=None
        while cursor:
            result,refs=experiences(self.j,self.grant,self.backend,self.binding,cursor)
            if "fragment" in result:
                self.assertEqual(refs,[source])
                self.assertEqual(result["offset"],sum(map(len,slices)))
                slices.append(result["fragment"])
                digest=digest or result["record_hash"]
                self.assertEqual(digest,result["record_hash"])
            cursor=result.get("next")
            if cursor:
                self.assertEqual(cursor["query"],"cavitation")
                self.assertEqual(cursor["match"],"association")
                self.assertEqual(cursor["page_bytes"],1536)
                self.assertEqual(cursor["limit"],1)
                if cursor.get("offset"):
                    self.assertEqual(cursor["record_hash"],digest)
                    with self.assertRaisesRegex(Rejected,"history_offset"):
                        experiences(self.j,self.grant,self.backend,self.binding,
                                    dict(cursor,record_hash=hashed("forged")))
        self.assertGreater(len(slices),1)
        row=json.loads("".join(slices))
        self.assertEqual(row["step"],source)
        self.assertEqual(hashed(row),digest)
        self.assertNotIn("hidden",str(row))

    def test_invalid_query_is_rejected(self):
        for query in ("", "a"*513, ["abc"],None,"multi\nline"):
            with self.subTest(query=query), self.assertRaisesRegex(Rejected,"history_query"):
                experiences(self.j,self.grant,self.backend,self.binding,{"query":query})
