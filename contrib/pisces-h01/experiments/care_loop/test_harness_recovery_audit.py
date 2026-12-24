"""Independent tests for reconstructed single-writer harness; synthetic only."""
from dataclasses import replace
from pathlib import Path
import hashlib,json,os,tempfile,unittest
from .harness import Journal,Backed,LoggedFixture,decode,summarize,enc,LIMIT
from .contracts import Candidate,Concern
from .intervention import Authority,Fixture,GoalCheck,execute

class RecoveryAudit(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"journal.jsonl"
    def create(self):
        j=Journal(self.path,create=True)
        j.add("grant","scope",{"goal":"goal","operations":["prepare_draft"]})
        j.add("allow","scope",{"ref":"ref"})
        j.close()
        return self.path.read_bytes()
    def test_replay_and_no_overwrite(self):
        raw=self.create();j=Journal(self.path)
        self.assertEqual(len(j.rows),3)
        self.assertEqual(j.last,json.loads(raw.splitlines()[-1])["digest"])
        with self.assertRaises(ValueError):j.add("tick","scope",{})
        with self.assertRaises(FileExistsError):Journal(self.path,create=True)
        self.assertEqual(self.path.read_bytes(),raw)
    def test_corrupt_reordered_duplicate_truncated_rejected(self):
        raw=self.create();rows=raw.splitlines(keepends=True)
        for data in (raw.replace(b'"ref":"ref"',b'"ref":"bad"'),b"".join([rows[0],rows[2],rows[1]]),
                     raw+rows[-1],raw[:-1],raw+b'{"incomplete":'):
            self.path.write_bytes(data)
            with self.assertRaises((ValueError,KeyError,TypeError)):Journal(self.path)
    def test_limit_and_nonregular(self):
        with self.path.open("wb") as f:f.truncate(LIMIT+1)
        with self.assertRaises(ValueError):Journal(self.path)
        self.path.unlink();os.mkfifo(self.path)
        with self.assertRaises(ValueError):Journal(self.path)
    def test_leaf_symlink_and_existing_hardlink_no_overwrite(self):
        raw=self.create();other=self.path.with_name("link")
        other.symlink_to(self.path)
        with self.assertRaises(OSError):Journal(other)
        with self.assertRaises(OSError):Journal(other,create=True)
        other.unlink();os.link(self.path,other)
        with self.assertRaises(FileExistsError):Journal(other,create=True)
        self.assertEqual(self.path.read_bytes(),raw)
    def test_observed_limitations_valid_prefix_and_rehashed_frames(self):
        """These succeed, documenting no authenticated tail or signatures."""
        raw=self.create();rows=raw.splitlines(keepends=True)
        self.path.write_bytes(b"".join(rows[:-1]))
        self.assertEqual(len(Journal(self.path).rows),2)
        frame=json.loads(rows[-1]);frame.pop("digest");frame["data"]={"ref":"forged"}
        frame["digest"]=hashlib.sha256(enc(frame)).hexdigest()
        self.path.write_bytes(b"".join(rows[:-1])+enc(frame)+b"\n")
        self.assertEqual(Journal(self.path).rows[-1]["data"],{"ref":"forged"})
    def test_observed_limitation_parent_symlink_and_hardlink_reads(self):
        raw=self.create();other=self.path.with_name("hard")
        os.link(self.path,other)
        self.assertEqual(len(Journal(other).rows),3)
        real=self.path.parent/"inside";real.mkdir();link=real.with_name("parentlink");link.symlink_to(real,target_is_directory=True)
        j=Journal(link/"new",create=True);j.close()
        self.assertTrue((real/"new").exists())
        self.assertEqual(self.path.read_bytes(),raw)
    def test_actual_child_crash_after_reservation_before_effect(self):
        ref=("ref",);c=Concern("c","person","scope","goal",ref,"active",.8,0,0)
        a=Authority("scope",frozenset(ref),frozenset({"prepare_draft"}),frozenset({"goal"}),2.)
        cand=Candidate("action","c","scope","goal",ref,"prepare_draft",(("key","draft"),("text","test")),"test",1.,10)
        class CrashAfterReserve(Backed):
            def append(self,x):
                super().append(x)
                if x.kind=="accepted":os._exit(76)
        pid=os.fork()
        if pid==0:
            try:
                j=Journal(self.path,create=True)
                j.add("grant","scope",{"goal":"goal","operations":["prepare_draft"]})
                f=LoggedFixture.wrap(Fixture("scope",{},{"goal":GoalCheck("prepare_draft","draft","test")}),j)
                execute(cand,c,a,f,CrashAfterReserve(j,"action","scope"),now=1,utility_verified=True)
            except BaseException:os._exit(74)
            os._exit(75)
        _,status=os.waitpid(pid,0)
        self.assertEqual(os.waitstatus_to_exitcode(status),76)
        j=Journal(self.path);report=summarize(j)["scopes"]["scope"]
        self.assertEqual(report["unresolved"],["action"])
        self.assertEqual(report["effects"],0)
        vals=[decode("action",r["data"]) for r in j.rows if r["kind"]=="action"]
        fresh=Fixture("scope",{},{"goal":GoalCheck("prepare_draft","draft","test")})
        result=execute(cand,c,a,fresh,vals,now=2,utility_verified=True)
        self.assertEqual((result.state,result.replayed),("unknown",True))
        self.assertEqual(fresh.effects,[])
    def test_actual_child_crash_after_effect_before_terminal(self):
        ref=("ref",);c=Concern("c","person","scope","goal",ref,"active",.8,0,0)
        a=Authority("scope",frozenset(ref),frozenset({"prepare_draft"}),frozenset({"goal"}),2.)
        cand=Candidate("action","c","scope","goal",ref,"prepare_draft",(("key","draft"),("text","test")),"test",1.,10)
        pid=os.fork()
        if pid==0:
            try:
                j=Journal(self.path,create=True)
                j.add("grant","scope",{"goal":"goal","operations":["prepare_draft"]})
                f=LoggedFixture.wrap(Fixture("scope",{},{"goal":GoalCheck("prepare_draft","draft","test")},faults={"action":"crash"}),j)
                execute(cand,c,a,f,Backed(j,"action","scope"),now=1,utility_verified=True)
            except KeyboardInterrupt:os._exit(73) # intentional process death, no close
            except BaseException:os._exit(74)
            os._exit(75)
        _,status=os.waitpid(pid,0)
        self.assertEqual(os.waitstatus_to_exitcode(status),73)
        j=Journal(self.path);report=summarize(j)["scopes"]["scope"]
        self.assertEqual(report["unresolved"],["action"])
        self.assertEqual(report["effects"],1)
        self.assertEqual(report["actions"],{"accepted":1})
        vals=[decode("action",r["data"]) for r in j.rows if r["kind"]=="action"]
        fresh=Fixture("scope",{},{"goal":GoalCheck("prepare_draft","draft","test")})
        before=self.path.read_bytes()
        result=execute(cand,c,a,fresh,vals,now=2,utility_verified=True)
        self.assertEqual((result.state,result.replayed),("unknown",True))
        new=replace(cand,id="alternate",args=(("key","other"),("text","test")))
        self.assertEqual(execute(new,c,a,fresh,vals,now=2,utility_verified=True).reason,"unresolved_goal_quarantine")
        revoked=replace(a,refs=frozenset())
        self.assertEqual(execute(cand,c,revoked,fresh,vals,now=2,utility_verified=True).reason,"evidence_not_current")
        self.assertEqual(fresh.effects,[])
        self.assertEqual(self.path.read_bytes(),before)

if __name__=="__main__":unittest.main()
