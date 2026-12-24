from pathlib import Path
import tempfile,unittest,os,json
from hashlib import sha256
from .harness_safe import SafeJournal
from .harness import enc,Backed,LoggedFixture,decode
from .intervention import Authority,Fixture,GoalCheck,execute
from .contracts import Concern,Candidate

class SafeJournalTests(unittest.TestCase):
    def test_resume_exact_checkpoint_and_stale_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            with SafeJournal(root,create=True) as j:
                j.add("tick","synthetic",{"at":1}); cp=j.checkpoint()
                with self.assertRaises(BlockingIOError):SafeJournal(root)
            with self.assertRaises(ValueError):SafeJournal(root,resume=True)
            with SafeJournal(root,resume=True,checkpoint=cp) as j:
                j.add("tick","synthetic",{"at":2}); new=j.checkpoint()
                self.assertNotEqual(new,cp)
            with self.assertRaises(ValueError):SafeJournal(root,resume=True,checkpoint=cp)
            with SafeJournal(root,checkpoint=new) as r:
                with self.assertRaises(ValueError):r.add("tick","synthetic",{})
    def test_completed_tail_and_rehash_detected_with_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            with SafeJournal(root,create=True) as j:
                j.add("tick","synthetic",{"at":1});j.add("tick","synthetic",{"at":2});cp=j.checkpoint()
            p=Path(root)/"journal.jsonl";original=p.read_bytes()
            p.write_bytes(b"".join(original.splitlines(keepends=True)[:-1]))
            with self.assertRaises(ValueError):SafeJournal(root,resume=True,checkpoint=cp)
            frames=[json.loads(l) for l in original.splitlines()]
            frames[1]["data"]["at"]=99;prev="0"*64;buf=b""
            for frame in frames:
                frame.pop("digest");frame["prev"]=prev;prev=sha256(enc(frame)).hexdigest()
                buf+=enc(dict(frame,digest=prev))+b"\n"
            p.write_bytes(buf)
            with self.assertRaises(ValueError):SafeJournal(root,resume=True,checkpoint=cp)
    def test_hardlink_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as root,tempfile.TemporaryDirectory() as other:
            with SafeJournal(root,create=True) as j: cp=j.checkpoint()
            p=Path(root)/"journal.jsonl";h=Path(root)/"hard"
            os.link(p,h)
            with self.assertRaises(ValueError):SafeJournal(root,checkpoint=cp)
            h.unlink()
            alias=Path(other)/"alias";alias.symlink_to(root,target_is_directory=True)
            with self.assertRaises(OSError):SafeJournal(alias,checkpoint=cp)
            leaf=Path(root)/"sym";leaf.symlink_to(p)
            with self.assertRaises(OSError):SafeJournal(root,"sym",checkpoint=cp)
            with self.assertRaises(FileExistsError):SafeJournal(root,create=True)

    def test_resume_accepted_without_terminal(self):
        with tempfile.TemporaryDirectory() as root:
            scope="synthetic";goal="g";refs=("r",)
            c=Concern("c","fixture_user",scope,goal,refs,"active",.7,0,0)
            candidate=Candidate("a","c",scope,goal,refs,"prepare_draft",(("key","draft1"),("text","safe draft")),"expected",1.,10)
            auth=Authority(scope,frozenset(refs),frozenset({"prepare_draft"}),frozenset({goal}),2.)
            with SafeJournal(root,create=True) as j:
                log=Backed(j,"action",scope);f=LoggedFixture.wrap(Fixture(scope,{}, {goal:GoalCheck("prepare_draft","draft1","safe draft")},faults={"a":"crash"}),j)
                with self.assertRaises(KeyboardInterrupt):execute(candidate,c,auth,f,log,now=2,utility_verified=True)
                self.assertEqual([r["kind"] for r in j.rows],["header","action","effect"]);cp=j.checkpoint()
            with SafeJournal(root,resume=True,checkpoint=cp) as j:
                self.assertIn((scope,goal),j.action_state()[scope][5])
                log=Backed(j,"action",scope,[decode("action",r["data"]) for r in j.rows if r["kind"]=="action"])
                f=LoggedFixture.wrap(Fixture(scope,{},{}),j)
                r=execute(candidate,c,auth,f,log,now=3,utility_verified=True)
                self.assertTrue(r.replayed);self.assertEqual(r.state,"unknown");self.assertFalse(f.effects)
                self.assertEqual(j.checkpoint(),cp)
