import unittest

from pisces_h01.continuity.cognition_memory import MAX_RECORDS, propose


def ref(name, kind="work_revision"):
    return dict(ref=name,kind=kind)


def row(name, text, **extra):
    return {**ref(name), "text":text, **extra}


class MemoryProposals(unittest.TestCase):
    def test_zero_overlap_paraphrase_only_needs_injected_encoder(self):
        rows = [row("target","The ferry berth is closed."),
                row("distractor","The swimming pool is open."),
                row("forbidden","PRIVATE SENTINEL")]
        seen = []
        def local(texts):
            seen.extend(texts)
            return [(1,0),(1,0),(0,1)]
        auth = lambda rid,kind: rid!="forbidden"
        self.assertEqual(propose(rows,"何处不能靠船",authorize=auth),[])
        found, = propose(rows,"何处不能靠船",authorize=auth,encoder=local)
        self.assertEqual(found["seed"]["ref"],"target")
        self.assertEqual(found["match"],["dense"])
        self.assertNotIn("private sentinel",seen)

    def test_one_hop_reauthorizes_links_and_excludes_revoked_and_grandchildren(self):
        asked = []
        def authorize(rid,kind):
            asked.append((rid,kind))
            return rid != "closed"
        rows = [row("seed","Question about rain",links=[ref("mid"),ref("closed"),ref("old"),ref("mid")]),
                row("mid","Meteorology experiments",links=[ref("leaf")]),
                row("leaf","Station construction records"),
                row("closed","Private endpoint"),
                row("old","Obsolete notes",status="revoked")]
        found, = propose(rows,"rain",authorize=authorize)
        self.assertEqual(found["seed"]["ref"],"seed")
        self.assertEqual([r["ref"] for r in found["linked"]],["mid"])
        self.assertEqual(asked.count(("mid","work_revision")),2)
        old, = propose(rows,"obsolete",authorize=authorize,mode="historical")
        self.assertEqual(old["seed"]["status"],"revoked")
        self.assertEqual(propose(rows,"obsolete",authorize=authorize),[])

    def test_recency_cannot_create_a_match_and_bad_encoder_falls_back(self):
        rows = [row("good","tide chart",when=0),row("popular","Museum",when=1,accessed=200)]
        bad = lambda x: [(float("nan"),)]*len(x)
        found, = propose(rows,"tide",authorize=lambda *_:True,now=1,encoder=bad)
        self.assertEqual(found["seed"]["ref"],"good")
        self.assertEqual(found["match"],["exact"])

    def test_revocation_during_ranking_removes_seed_before_return(self):
        available={"A","B"}
        def encoder(texts):
            available.remove("A")
            return [(1,)]*len(texts)
        found, = propose([row("A","alpha"),row("B","beta")],"question",
                         authorize=lambda rid,_:rid in available,encoder=encoder)
        self.assertEqual(found["seed"]["ref"],"B")

    def test_input_and_output_bounds(self):
        def records():
            for i in range(MAX_RECORDS):
                yield row(str(i),"水"*4096)
            raise AssertionError("must not consume beyond scan cap")
        result=propose(records(),"水",authorize=lambda *_:True)
        self.assertEqual(len(result),6)
        self.assertTrue(all(r["seed"]["truncated"] for r in result))
        self.assertTrue(all(len(r["seed"]["excerpt"].encode())<=2048 for r in result))

    def test_two_hops_require_a_typed_current_bridge_and_cap_paths(self):
        def edge(r, rel="supports"):
            return dict(ref(r), relation=rel)
        data = [
            row("seed", "rain", links=[edge("mid")]),
            row("mid", "weather station", bridge=ref("mid", "impression")),
            dict(row("mid", "calibration interpretation",
                     links=[edge("seed"), edge("leaf", "challenges"), edge("leaf"),
                            edge("branch")]), kind="impression"),
            row("leaf", "calibration ledger"),
            row("branch", "irrelevant flood of competing sources"),
        ]
        auth = lambda *_: True
        hit, = propose(data, "rain", authorize=auth, hops=2)
        self.assertEqual([x["ref"] for x in hit["linked"]], ["mid", "leaf"])
        self.assertEqual(hit["paths"][-1],
                         dict(source="mid", target="leaf", hop=2, relation="supports",
                              via_claim="mid"))
        for denied in (("mid", "impression"), ("leaf", "work_revision")):
            hit, = propose(data, "rain", authorize=lambda *v: v != denied and v[0]!="branch",
                           hops=2)
            self.assertEqual([x["ref"] for x in hit["linked"]], ["mid"])
        data[2]["status"]="superseded"
        hit, = propose(data,"rain",authorize=auth,hops=2)
        self.assertEqual([x["ref"] for x in hit["linked"]],["mid"])
        data[2]["status"]="active"
        data[0]["links"]=[edge("mid","challenges")]
        hit,=propose(data,"rain",authorize=auth,hops=2)
        self.assertEqual([x["ref"] for x in hit["linked"]],["mid"])

    def test_two_hops_do_not_follow_a_rejected_bridge_retarget(self):
        entries = [
            row("seed","rain",links=[dict(ref("mid"),relation="supports")]),
            row("mid","first record",bridge=ref("foreign","impression")),
            dict(row("foreign","unrelated pointer",links=[dict(ref("leaf"),relation="supports")]),
                 kind="impression"),
            row("leaf","must not follow alias"),
        ]
        hit,=propose(entries,"rain",authorize=lambda *_:True,hops=2)
        self.assertEqual([x["ref"] for x in hit["linked"]],["mid"])

    def test_related_navigation_fills_one_slot_without_creating_an_evidence_path(self):
        def related(name):
            return dict(ref(name), relation="related")

        data = [
            row("seed", "rain", links=[related("middle")]),
            row("middle", "station", links=[related("seed"), related("leaf")]),
            row("leaf", "sensor log"),
            row("direct", "manual"),
        ]

        def search(rows=data, authorize=lambda *_: True, **options):
            result, = propose(rows, "rain", authorize=authorize, hops=2, **options)
            return result

        plain = search()
        found = search(related_navigation=True)
        self.assertNotIn("navigation", plain)
        self.assertEqual(found["paths"], plain["paths"])
        self.assertEqual([item["ref"] for item in found["linked"]], ["middle"])
        navigation = found["navigation"]
        self.assertEqual(navigation["via"], ref("middle"))
        self.assertEqual(navigation["document"]["ref"], "leaf")
        self.assertEqual(navigation["relation"], "related")
        self.assertIs(navigation["evidence"], False)

        for denied in ("middle", "leaf"):
            with self.subTest(denied=denied):
                self.assertNotIn("navigation", search(authorize=lambda rid, _: rid != denied,
                                                       related_navigation=True))
        replaced = [dict(item, status="revoked") if item["ref"] == "leaf" else item for item in data]
        self.assertNotIn("navigation", search(replaced, related_navigation=True))
        conflicting = [dict(item, links=[dict(ref("leaf"), relation="challenges")])
                       if item["ref"] == "middle" else item for item in data]
        self.assertNotIn("navigation", search(conflicting, related_navigation=True))
        full = [dict(data[0], links=[related("middle"), related("direct")]), *data[1:]]
        self.assertNotIn("navigation", search(full, related_navigation=True))
        with self.assertRaises(ValueError):
            search(mode="historical", related_navigation=True)

        reads = []

        def revoke_intermediate_on_leaf_read(rid, kind):
            reads.append(rid)
            return rid != "middle" or reads.count("leaf") < 2

        self.assertEqual(propose(data, "rain", authorize=revoke_intermediate_on_leaf_read,
                                 hops=2, related_navigation=True), [])

    def test_two_pages_global_rank_and_signed_links_cross_page(self):
        data=[row("weak","rainfall estimate"),
              row("seed","wet weather",links=[dict(ref("mid"),relation="supports")])]
        data += [row("item"+str(i),"museum") for i in range(MAX_RECORDS-len(data))]
        data += [row("mid","station calibration",bridge=ref("mid","impression")),
                 dict(row("mid","instrument interpretation",
                          links=[dict(ref("leaf"),relation="supports")]),kind="impression"),
                 row("leaf","calibration ledger"),row("best","rain")]
        calls=[]
        def encoder(texts):
            calls.append(tuple(texts))
            return [(1.,0.) if x in ("rain","wet weather") else (0.,1.) for x in texts]
        hits=propose(data,"rain",authorize=lambda *_:True,encoder=encoder,limit=3,hops=2,pages=2)
        self.assertEqual(hits[0]["seed"]["ref"],"best")
        seed=next(h for h in hits if h["seed"]["ref"]=="seed")
        self.assertEqual([x["ref"] for x in seed["linked"]],["mid","leaf"])
        self.assertEqual(len(calls),2)
        self.assertTrue(all(len(batch)<=MAX_RECORDS+1 for batch in calls))

    def test_second_page_encoder_failure_falls_back_for_entire_query(self):
        data=[row("dense","wet weather")] + [row(str(i),"museum") for i in range(MAX_RECORDS-1)]
        data += [row("exact","rain")]
        available={"dense","exact",*(str(i) for i in range(MAX_RECORDS-1))}
        calls=[]
        def encoder(texts):
            calls.append(tuple(texts))
            if len(calls)==1:
                available.remove("exact")
                return [(1.,0.)]*len(texts)
            raise RuntimeError("page failed")
        # Later revoked record must never enter the encoder.
        data.append(row("other","rain"))
        available.add("other")
        hits=propose(data,"rain",authorize=lambda rid,_:rid in available,
                     encoder=encoder,pages=2)
        self.assertEqual([h["seed"]["ref"] for h in hits],["other"])
        self.assertEqual(calls[1],("rain","rain"))
        self.assertTrue(all(h["match"]==["exact"] for h in hits))

    def test_two_pages_never_consume_a_third(self):
        def records():
            for i in range(MAX_RECORDS*2):
                yield row(str(i),"unrelated")
            raise AssertionError("outside two-page boundary")
        self.assertEqual(propose(records(),"rain",authorize=lambda *_:True,pages=2),[])
        with self.assertRaises(ValueError):
            propose([],"rain",authorize=lambda *_:True,pages=3)
