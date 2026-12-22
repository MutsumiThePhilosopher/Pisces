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
