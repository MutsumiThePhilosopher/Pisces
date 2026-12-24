"""Independent fault tests for optional checkpoint journal; synthetic only."""
import json,os,subprocess,sys,tempfile,unittest
from dataclasses import asdict
from pathlib import Path
from hashlib import sha256
from .harness_safe import SafeJournal,Checkpoint
from .harness import enc,Backed,decode
from .intervention import Fixture,Authority,GoalCheck,execute
from .contracts import Candidate,Concern

class IndependentSafeJournal(unittest.TestCase):
    def test_external_checkpoint_rejects_complete_tail_and_full_rehash(self):
        with tempfile.TemporaryDirectory() as root:
            with SafeJournal(root,create=True) as j:
                j.add("tick","scope",{"at":1});j.add("tick","scope",{"at":2})
                cp=Checkpoint(**json.loads(json.dumps(asdict(j.checkpoint()))))
            p=Path(root)/"journal.jsonl";raw=p.read_bytes()
            p.write_bytes(b"".join(raw.splitlines(keepends=True)[:-1]))
            with self.assertRaises(ValueError):SafeJournal(root,checkpoint=cp)
            rows=[json.loads(line) for line in raw.splitlines()]
            rows[1]["data"]["at"]=42;prev="0"*64
            buf=[]
            for r in rows:
                r.pop("digest");r["prev"]=prev;prev=sha256(enc(r)).hexdigest()
                buf.append(enc(dict(r,digest=prev))+b"\n")
            p.write_bytes(b"".join(buf))
            with self.assertRaises(ValueError):SafeJournal(root,checkpoint=cp)
            # Explicit absence of external trust means fully rehashed data is accepted.
            with SafeJournal(root) as r:self.assertEqual(r.rows[1]["data"]["at"],42)
    def test_actual_two_process_lock(self):
        with tempfile.TemporaryDirectory() as root:
            with SafeJournal(root,create=True) as j:
                cp=j.checkpoint()
                code=("import sys;from experiments.care_loop.harness_safe import SafeJournal,Checkpoint;"
                      "j=SafeJournal(sys.argv[1],resume=True,checkpoint=Checkpoint(int(sys.argv[2]),sys.argv[3]));j.close()")
                a=[sys.executable,"-c",code,root,str(cp.count),cp.digest]
                proc=subprocess.run(a,capture_output=True,text=True,timeout=10)
                self.assertNotEqual(proc.returncode,0);self.assertIn("BlockingIOError",proc.stderr)
            proc=subprocess.run(a,capture_output=True,text=True,timeout=10)
            self.assertEqual(proc.returncode,0,proc.stderr)
    def test_root_rename_descriptor_pinning_and_leaf_swap(self):
        with tempfile.TemporaryDirectory() as parent:
            base=Path(parent);root=base/"root";root.mkdir(mode=0o700)
            with SafeJournal(root,create=True) as j:
                root.rename(base/"original");root.mkdir(mode=0o700)
                (root/"journal.jsonl").write_text("unrelated")
                j.add("tick","scope",{"at":1})
                self.assertEqual((root/"journal.jsonl").read_text(),"unrelated")
                cp=j.checkpoint()
                current=base/"original"/"journal.jsonl";renamed=current.with_name("previous")
                current.rename(renamed);current.write_text("replacement")
                with self.assertRaises(ValueError):j.add("tick","scope",{"at":2})
                self.assertEqual(current.read_text(),"replacement")
            current.unlink();renamed.rename(current)
            with SafeJournal(base/"original",checkpoint=cp) as r:self.assertEqual(len(r.rows),2)
            alias=base/"alias";alias.symlink_to(base/"original",target_is_directory=True)
            with self.assertRaises(OSError):SafeJournal(alias,checkpoint=cp)
    def test_actual_child_crash_external_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            ref=("ref",);c=Concern("c","person","scope","goal",ref,"active",.8,0,0)
            a=Authority("scope",frozenset(ref),frozenset({"prepare_draft"}),frozenset({"goal"}),2.)
            cand=Candidate("action","c","scope","goal",ref,"prepare_draft",(("key","draft"),("text","test")),"test",1.,10)
            rfd,wfd=os.pipe();pid=os.fork()
            if pid==0:
                os.close(rfd)
                class CrashFixture(Fixture):
                    def _execute(self,*args):
                        super()._execute(*args)
                        j.add("effect",self.scope,asdict(self.effects[-1]))
                        # Send latest durable checkpoint to independent parent.
                        os.write(wfd,enc(asdict(j.checkpoint())))
                        os._exit(73)
                try:
                    j=SafeJournal(root,create=True)
                    f=CrashFixture("scope",{},{"goal":GoalCheck("prepare_draft","draft","test")})
                    execute(cand,c,a,f,Backed(j,"action","scope"),now=1,utility_verified=True)
                except BaseException:os._exit(74)
                os._exit(75)
            os.close(wfd)
            raw=os.read(rfd,4096);os.close(rfd)
            _,status=os.waitpid(pid,0)
            self.assertEqual(os.waitstatus_to_exitcode(status),73)
            cp=Checkpoint(**json.loads(raw))
            with SafeJournal(root,resume=True,checkpoint=cp) as j:
                self.assertEqual([r["kind"] for r in j.rows],["header","action","effect"])
                self.assertIn(("scope","goal"),j.action_state()["scope"][5])
                vals=[decode("action",r["data"]) for r in j.rows if r["kind"]=="action"]
                f=Fixture("scope",{},{"goal":GoalCheck("prepare_draft","draft","test")})
                out=execute(cand,c,a,f,Backed(j,"action","scope",vals),now=2,utility_verified=True)
                self.assertEqual((out.state,out.replayed),("unknown",True))
                self.assertEqual(f.effects,[]);self.assertEqual(j.checkpoint(),cp)
