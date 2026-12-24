"""Positive regression tests for the two historical independent audit gaps."""
from pathlib import Path
import tempfile,unittest
from dataclasses import asdict,replace
from .harness_safe import SafeJournal
from .harness import Backed,LoggedFixture
from .contracts import Concern,Candidate
from .intervention import ActionEvent,Authority,Fixture,GoalCheck,execute,_digest

class SafeJournalFixes(unittest.TestCase):
    def test_detached_rows_and_original_input_cannot_change_view_or_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            with SafeJournal(root,create=True) as j:
                data={"at":1,"nested":{"tag":"original"}}
                j.add("tick","scope",data);cp=j.checkpoint()
                data["nested"]["tag"]="forged"
                snapshot=j.rows;snapshot[-1]["data"]["nested"]["tag"]="forged"
                self.assertEqual(j.rows[-1]["data"]["nested"]["tag"],"original")
                self.assertEqual(j.checkpoint(),cp)
                with self.assertRaises(AttributeError):j.rows=[]
                with self.assertRaises(AttributeError):j.last="0"*64
            with SafeJournal(root,checkpoint=cp) as r:self.assertEqual(r.rows[-1]["data"]["nested"]["tag"],"original")
    def test_malformed_action_before_write_not_poisoning(self):
        with tempfile.TemporaryDirectory() as root:
            with SafeJournal(root,create=True) as j:
                cp=j.checkpoint();p=Path(root)/"journal.jsonl";raw=p.read_bytes()
                with self.assertRaises(ValueError):j.add("action","scope",{"bad":True})
                self.assertEqual(j.checkpoint(),cp);self.assertEqual(p.read_bytes(),raw)
                j.add("tick","scope",{"at":1})
                new=j.checkpoint()
            with SafeJournal(root,checkpoint=new) as r:self.assertEqual(len(r.rows),2)
    def test_semantic_invalid_action_and_receipt_transitions_rejected_atomically(self):
        with tempfile.TemporaryDirectory() as root:
            with SafeJournal(root,create=True) as j:
                a=ActionEvent("action","a"*64,_digest(("scope","prepare_draft","key")),"scope","goal",1,"accepted",1.,("ref",),operation="prepare_draft")
                j.add("action","scope",asdict(a));cp=j.checkpoint();p=Path(root)/"journal.jsonl";raw=p.read_bytes()
                terminal=replace(a,kind="succeeded",cost=0.)
                bad=[
                    ("action","scope",asdict(a)),
                    ("action","other",asdict(a)),
                    ("action","scope",asdict(terminal)),
                    ("effect","scope",dict(action_id="action",operation="prepare_draft",key="wrong",content="x")),
                    ("effect","scope",dict(action_id="other",operation="prepare_draft",key="key",content="x")),
                    ("effect","scope",dict(action_id="action",operation="check_info",key="key",content="x")),
                ]
                for kind,scope,data in bad:
                    with self.assertRaises(ValueError):j.add(kind,scope,data)
                    self.assertEqual(j.checkpoint(),cp);self.assertEqual(p.read_bytes(),raw)
                receipt=dict(action_id="action",operation="prepare_draft",key="key",content="x")
                j.add("effect","scope",receipt)
                with self.assertRaises(ValueError):j.add("effect","scope",receipt)
                j.add("action","scope",asdict(terminal));new=j.checkpoint()
            with SafeJournal(root,checkpoint=new) as r:self.assertEqual(len(r.rows),4)
    def test_real_synthetic_ask_then_terminal_normal(self):
        with tempfile.TemporaryDirectory() as root:
            refs=("r",);scope="scope";goal="g";c=Concern("c","person",scope,goal,refs,"active",.7,0,0)
            a=Authority(scope,frozenset(refs),frozenset({"ask_user"}),frozenset({goal}),2.,channels=frozenset({"synthetic_inbox"}),question_cap=2)
            cand=Candidate("ask","c",scope,goal,refs,"ask_user",(("key","k"),("question","Q?"),("channel","synthetic_inbox")),"known response",.5,10)
            with SafeJournal(root,create=True) as j:
                f=LoggedFixture.wrap(Fixture(scope,{}, {goal:GoalCheck("ask_user","k","A","Q?")},responses={"k":"A"}),j)
                self.assertEqual(execute(cand,c,a,f,Backed(j,"action",scope),now=1,utility_verified=True).state,"succeeded")
                self.assertEqual([r["kind"] for r in j.rows],["header","action","message","effect","action"])
                cp=j.checkpoint()
            with SafeJournal(root,checkpoint=cp) as r:self.assertEqual(len(r.rows),5)
