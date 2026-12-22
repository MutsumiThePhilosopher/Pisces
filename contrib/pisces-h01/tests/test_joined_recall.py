"""Local-only concept match across scripts, without changing source permissions."""
from unittest import TestCase
from unittest.mock import patch
from pisces_h01.continuity import cognition_memory as memory,native_recall
from pisces_h01.continuity.local_concepts import encode


class Recall(TestCase):
    def test_only_local_authorized_before_and_after(self):
        records=[dict(ref="denied",kind="note",text="borrowed confidential"),
                 dict(ref="old",kind="note",text="Borrowed a book",status="revoked"),
                 dict(ref="m",kind="note",text="borrow a book"),
                 dict(ref="n",kind="note",text="rain tomorrow")]
        access={"m","n"}
        query="借阅"
        def allow(ref,kind):
            return ref in access and kind=="note" or ref=="old"
        def checked(texts):
            self.assertEqual(texts,(query,"borrow a book","rain tomorrow"))
            return encode(texts)
        with patch("socket.socket",side_effect=AssertionError("remote")):
            result=memory.propose(records,query,authorize=allow,encoder=checked)
            self.assertEqual([x["seed"]["ref"] for x in result],["m"])
            self.assertEqual(result[0]["match"],["dense"])
            def revoke(texts):
                access.remove("m")
                return checked(texts)
            self.assertFalse(memory.propose(records,query,authorize=allow,encoder=revoke))

    def test_semantic_modes_are_distinct(self):
        for q,a,b in (("图书馆","Library","temperature"),("假说","hypothesis","误差"),
                      ("预报","forecast","借阅"),("核验","verify","waiting"),
                      ("天空降雨","rain","loan"),("计费","cost","草稿")):
            with self.subTest(q=q):
                matches,used=native_recall.texts_match(q,"semantic",[a,b],encode)
                self.assertTrue(used)
                self.assertEqual(matches,[True,False])
                self.assertEqual(native_recall.texts_match(q,"exact",[a,b],encode),([False,False],None))
                self.assertEqual(native_recall.texts_match(q,"semantic",[a,b],None),([False,False],False))
        self.assertEqual(encode(["", "EXAMPLE"]),encode(["","example"]))


    def test_classifier_inflection_and_short_phrases(self):
        for phrase, target, distractor in (
            ("他看了两本杂志", "reading", "a railway station"),
            ("想借一册小说", "library loans", "water temperature"),
            ("修改一下草稿", "editing drafts", "a rain forecast"),
            ("她忙着什么呢", "another assignment", "tides by the coast"),
            ("计价", "billing", "frequency"),
            ("修补", "fixes", "tricks"),
            ("检索", "looked up", "lookout"),
            ("超时", "timed out", "time series"),
            ("回复", "replies", "clothes"),
            ("计划", "ＰＬＡＮＮＥＤ", "a photograph"),
        ):
            with self.subTest(phrase=phrase):
                match, used = native_recall.texts_match(
                    phrase, "semantic", [target, distractor], encode
                )
                self.assertTrue(used)
                self.assertEqual(match, [True, False])
                self.assertEqual(
                    native_recall.texts_match(phrase, "exact", [target, distractor], encode),
                    ([False, False], None),
                )

    def test_short_homographs_do_not_decide_a_topic(self):
        for phrase, unrelated in (
            ("借口", "loans"), ("忙乱的脚步", "office work"), ("匆忙", "assignment"),
            ("证书", "reading"), ("文书", "lending"), ("花了半个小时", "price"),
            ("剩余时间", "budget"), ("雨林", "precipitation"),
            ("楼下的图书馆", "files"), ("entry code", "plants"),
            ("最近刮风", "recent messages"), ("当前进度", "current weather"),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(
                    native_recall.texts_match(phrase, "semantic", [unrelated], encode),
                    ([False], True),
                )

    def test_vector_shape_unique_aliases_and_no_cross_page_text(self):
        import math
        from pisces_h01.continuity import local_concepts as lexicon
        words = [word for axis in lexicon._AXES for word in axis.split()]
        self.assertEqual(len(words), len(set(words)))
        self.assertTrue(all(word.isascii() or len(word) >= 2 for word in words))
        texts = ["请读一本书", "ordinary unseen words", "修补", "looked up", "", "时间"] * 2
        vectors = encode(texts)
        self.assertEqual(vectors, [encode([t])[0] for t in texts])
        self.assertEqual(vectors, list(reversed(encode(reversed(texts)))))
        self.assertTrue(all(len(v) == len(lexicon._AXES) + 512 for v in vectors))
        self.assertTrue(all(math.isfinite(x) for v in vectors for x in v))
        self.assertEqual(encode(["数" * 4096]), encode(["数" * 4096 + "工作"]))
        self.assertFalse(any(encode([""])[0]))

    def test_inbox_owner_resolves_distant_alias_but_not_its_superseded_source(self):
        from test_joined_owner import JoinedOwner
        from pisces_h01.continuity.journal import replay
        from pisces_h01.continuity.threads import Threads

        owner = JoinedOwner()
        owner.setUp()
        self.addCleanup(owner.doCleanups)
        gate = owner.open_owner()
        self.assertTrue(gate.grant.research_inbox)
        self.assertIs(gate.image_cognition.memory_encoder, encode)
        j = gate.j
        threads = Threads(j)
        tid = threads.open("Prior comparison", delta={"note": "The manuscripts were revised."})
        old = threads.get(tid)[1].ref
        threads.transition(tid, 1, "dormant", "saved")
        for i in range(memory.MAX_PAGES * memory.MAX_RECORDS + 1):
            threads.open("Inventory", delta={"note": f"Unrelated museum inventory {i}."})
        query = "改写过的底稿"
        def seeds(lane):
            allowed = set(gate.grant.backends[lane].domains)
            results = gate.image_cognition._memory(allowed, query, include_intentions=True)
            return [r["seed"]["ref"] for r in results]
        for lane in ("deepseek", "codex"):
            self.assertIn(old, seeds(lane))
        threads.revise(tid, threads.get(tid)[0].version, {"note": "Different subject."})
        for lane in ("codex", "deepseek"):
            self.assertNotIn(old, seeds(lane))
        self.assertFalse(any(r.ref == old for r, _, _ in j.intent_index.facts.dense.rows.values()))
        self.assertFalse(j.items("unit") or j.items("part") or j.items("reply") or gate.runner)
        recovered = replay(j.control)
        self.assertIsNone(recovered.intent_index.facts.dense)
        self.assertEqual(recovered.checksum(), j.checksum())
