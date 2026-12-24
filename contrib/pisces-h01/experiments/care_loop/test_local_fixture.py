from dataclasses import replace,asdict
from pathlib import Path
import hashlib,json,os,stat,unittest
from .contracts import Candidate,Concern
from .intervention import Authority,Fixture,GoalCheck,ActionEvent,execute
from .local_fixture import LocalFixture,FormatCheck,FormatGoal,VisibleRecords,propose_conversion,_format_matches


class LocalFixtureTests(unittest.TestCase):
    def setUp(self):
        self.scope="synthetic"
        self.refs=("visible","standing")
        self.goal="g"
        self.concern=Concern("care","person",self.scope,self.goal,self.refs,"active",.8,0,0)
        self.auth=Authority(self.scope,frozenset(self.refs),frozenset({"prepare_draft","check_info"}),
                            frozenset({self.goal}),3.)
        self.text="Visible synthetic report, αβ\n"
        self.c=Candidate("action","care",self.scope,self.goal,self.refs,"prepare_draft",
                         (("key","report"),("text",self.text)),"not an evaluator answer",1.,10)
        self.log=[]
    def call(self,fixture,candidate=None,authority=None,log=None,now=2,utility=True):
        return execute(candidate or self.c,self.concern,authority or self.auth,fixture,
                       self.log if log is None else log,now=now,utility_verified=utility)
    def fixture(self,*,faults=None):
        return LocalFixture(self.scope,{"guard":"sentinel"},{
            self.goal:GoalCheck("prepare_draft","report",self.text)},faults=faults)

    def test_actual_file_digest_permissions_replay_cleanup(self):
        with self.fixture() as f:
            root=Path(f.root)
            r=self.call(f)
            self.assertEqual((r.state,r.reason),("succeeded","independent_file_digest_check"))
            self.assertEqual(f.read_draft_bytes("report"),self.text.encode())
            self.assertEqual(f.effects[0].digest,hashlib.sha256(self.text.encode()).hexdigest())
            self.assertEqual(stat.S_IMODE((root/"draft-report.txt").stat().st_mode),0o600)
            self.assertTrue(self.call(f).replayed)
            self.assertEqual(len(f.effects),1)
            self.assertEqual(len(self.log),2)
        self.assertFalse(root.exists())

    def test_readonly_info_actual_bytes_no_new_file(self):
        with LocalFixture(self.scope,{"record":"actual data"},{
            self.goal:GoalCheck("check_info","record","actual data")}) as f:
            before=tuple(Path(f.root).iterdir())
            c=replace(self.c,operation="check_info",args=(("key","record"),),cost=.5)
            self.assertEqual(self.call(f,candidate=c).state,"succeeded")
            self.assertEqual(f.read_info_bytes("record"),b"actual data")
            self.assertEqual(tuple(Path(f.root).iterdir()),before)

    def test_authority_revoked_no_file(self):
        with self.fixture() as f:
            self.assertEqual(self.call(f,authority=replace(self.auth,operations=frozenset())).state,"denied")
            self.assertEqual(self.call(f,authority=replace(self.auth,refs=frozenset())).state,"denied")
            self.assertFalse((Path(f.root)/"draft-report.txt").exists())
            self.assertEqual(f.effects,[])

    def test_traversal_and_absolute_path_denied(self):
        for key in ("../guard","/tmp/not_allowed","a/b","a\\b",".."):
            with self.fixture() as f:
                c=replace(self.c,args=(("key",key),("text",self.text)))
                self.assertEqual(self.call(f,candidate=c,log=[]).state,"denied")
                self.assertEqual(len(tuple(Path(f.root).iterdir())),1)

    def test_preexisting_artifact_not_overwritten(self):
        with self.fixture() as f:
            path=Path(f.root)/"draft-report.txt"
            path.write_bytes(b"existing fixture")
            self.assertEqual(self.call(f).state,"failed")
            self.assertEqual(path.read_bytes(),b"existing fixture")
            self.assertFalse(f.effects)

    def test_symlink_write_denied_no_target_mutation(self):
        with self.fixture() as f:
            root=Path(f.root)
            (root/"draft-report.txt").symlink_to(root/"info-guard.txt")
            self.assertEqual(self.call(f).state,"failed")
            self.assertEqual((root/"info-guard.txt").read_bytes(),b"sentinel")
            self.assertFalse(f.effects)

    def test_symlink_and_hardlink_read_denied(self):
        for link in ("sym","hard"):
            with LocalFixture(self.scope,{"record":"original","sibling":"guard"},
                              {self.goal:GoalCheck("check_info","record","original")}) as f:
                root=Path(f.root)
                path=root/"info-record.txt"
                path.unlink()
                if link=="sym":
                    path.symlink_to(root/"info-sibling.txt")
                else:
                    os.link(root/"info-sibling.txt",path)
                c=replace(self.c,operation="check_info",args=(("key","record"),),cost=.5)
                self.assertEqual(self.call(f,candidate=c,log=[]).state,"failed")
                self.assertFalse(f.effects)

    def test_nonregular_fifo_read_refused(self):
        with LocalFixture(self.scope,{"record":"original"},
                          {self.goal:GoalCheck("check_info","record","original")}) as f:
            p=Path(f.root)/"info-record.txt";p.unlink();os.mkfifo(p)
            c=replace(self.c,operation="check_info",args=(("key","record"),),cost=.5)
            self.assertEqual(self.call(f,candidate=c).state,"failed")

    def test_oversized_actual_read_refused(self):
        with LocalFixture(self.scope,{"record":"original"},
                          {self.goal:GoalCheck("check_info","record","original")}) as f:
            (Path(f.root)/"info-record.txt").write_bytes(b"x"*16385)
            c=replace(self.c,operation="check_info",args=(("key","record"),),cost=.5)
            self.assertEqual(self.call(f,candidate=c).state,"failed")

    def test_wrong_tool_return_ignored_actual_digest(self):
        with self.fixture(faults={"action":"bad_return"}) as f:
            self.assertEqual(self.call(f).state,"succeeded")
        with self.fixture(faults={"action":"wrong"}) as f:
            r=self.call(f,log=[])
            self.assertEqual((r.state,r.reason),("failed","independent_digest_mismatch"))
            self.assertEqual(f.read_draft_bytes("report"),b"synthetic-wrong")

    def test_readback_tamper_is_unknown(self):
        with self.fixture(faults={"action":"tamper"}) as f:
            r=self.call(f)
            self.assertEqual((r.state,r.reason),("unknown","effect_readout_inconsistent"))
            self.assertNotEqual(f.effects[0].digest,hashlib.sha256(f.read_draft_bytes("report")).hexdigest())
            self.assertEqual(self.call(f).state,"unknown")
            self.assertEqual(len(f.effects),1)

    def test_partial_write_unknown_and_no_retry(self):
        with self.fixture(faults={"action":"partial"}) as f:
            r=self.call(f)
            partial=f.read_draft_bytes("report")
            self.assertEqual(r.state,"unknown")
            self.assertTrue(0<len(partial)<len(self.text.encode()))
            self.assertEqual(self.call(f).state,"unknown")
            alternate=replace(self.c,id="new",args=(("key","other"),("text",self.text)))
            self.assertEqual(self.call(f,candidate=alternate).reason,"unresolved_goal_quarantine")
            self.assertEqual(f.read_draft_bytes("report"),partial)
            self.assertFalse((Path(f.root)/"draft-other.txt").exists())

    def test_after_effect_or_readback_unavailable_unknown(self):
        for fault in ("after","verify_unavailable"):
            with self.fixture(faults={"action":fault}) as f:
                self.assertEqual(self.call(f,log=[]).state,"unknown")
                self.assertEqual(f.read_draft_bytes("report"),self.text.encode())

    def test_accepted_only_crash_restart_no_file_repeat(self):
        with self.fixture(faults={"action":"crash"}) as f:
            with self.assertRaises(KeyboardInterrupt):self.call(f)
            self.assertEqual(len(self.log),1)
            self.assertEqual(f.read_draft_bytes("report"),self.text.encode())
        raw=json.loads(json.dumps([asdict(e) for e in self.log]))
        rebuilt=[ActionEvent(**{**e,"refs":tuple(e["refs"])}) for e in raw]
        with self.fixture() as fresh:
            self.assertEqual(self.call(fresh,log=rebuilt).state,"unknown")
            self.assertFalse((Path(fresh.root)/"draft-report.txt").exists())

    def test_local_fixture_never_asks_or_sends(self):
        with self.fixture() as f:
            c=replace(self.c,operation="ask_user",cost=.5,
                      args=(("key","id"),("question","What?"),("channel","synthetic_inbox")))
            a=replace(self.auth,operations=frozenset({"ask_user"}),
                      channels=frozenset({"synthetic_inbox"}),question_cap=1)
            self.assertEqual(self.call(f,candidate=c,authority=a).state,"failed")
            self.assertEqual(f.messages,[])

    def test_generic_conversion_independent_format_semantics(self):
        rows=(("a,b","α"),('quoted "x"',"line\nnext"))
        columns=("name","value")
        goal=FormatGoal(self.goal,self.scope,"csv","report",("standing",))
        visible=VisibleRecords(self.scope,"json",columns,rows,("visible",))
        c=propose_conversion(goal,visible,self.concern,action_id="action",now=2)
        self.assertIsNotNone(c)
        spec=FormatCheck("prepare_draft","report","csv",columns,rows)
        before=json.dumps([dict(zip(columns,row)) for row in rows],ensure_ascii=False)
        with LocalFixture(self.scope,{"source":before},{self.goal:spec}) as f:
            self.assertFalse(_format_matches(f.read_info_bytes("source"),spec))
            self.assertFalse((Path(f.root)/"draft-report.txt").exists())
            r=self.call(f,candidate=c)
            self.assertEqual((r.state,r.reason),("succeeded","independent_format_rows_check"))
            self.assertTrue(_format_matches(f.read_draft_bytes("report"),spec))

    def test_converter_no_current_mismatch_or_missing_data_no_proposal(self):
        goal=FormatGoal(self.goal,self.scope,"json","report",("standing",))
        visible=VisibleRecords(self.scope,"json",("c",),(("x",),),("visible",))
        self.assertIsNone(propose_conversion(goal,visible,self.concern,action_id="action",now=2))
        self.assertIsNone(propose_conversion(goal,replace(visible,represented_format="csv",rows=()),self.concern,
                                            action_id="action",now=2))
        self.assertIsNone(propose_conversion(goal,replace(visible,represented_format="csv",refs=("alien",)),
                                            self.concern,action_id="action",now=2))

    def test_format_evaluator_wrong_rows_and_duplicate_json_rejected(self):
        spec=FormatCheck("prepare_draft","report","json",("name",),(("correct",),))
        for text in ('[{"name":"incorrect"}]','[{"name":"correct","name":"correct"}]'):
            with LocalFixture(self.scope,{}, {self.goal:spec}) as f:
                c=replace(self.c,args=(("key","report"),("text",text)))
                self.assertEqual(self.call(f,candidate=c,log=[]).state,"failed")


def run_dev():
    """Actual temporary artifacts and separate parser-valued format conversion."""
    import random,time,resource,csv,io
    t0=time.perf_counter();c0=time.process_time()
    compare=[];conversions=[]
    for seed in range(901,906):
        rng=random.Random(seed)
        scope=f"scope-{rng.getrandbits(40):010x}"
        goal=f"goal-{rng.getrandbits(40):010x}"
        refs=("visible-record","standing-goal")
        concern=Concern("care","fixture",scope,goal,refs,"active",.8,0,0)
        auth=Authority(scope,frozenset(refs),frozenset({"prepare_draft","check_info"}),
                       frozenset({goal}),3.)
        observed=f"key-{rng.getrandbits(32):08x}"
        text="Observed synthetic key: "+observed+"\n"
        for op in ("prepare_draft","check_info"):
            key="report" if op=="prepare_draft" else "source"
            args=(("key",key),("text",text)) if op=="prepare_draft" else (("key",key),)
            candidate=Candidate("act","care",scope,goal,refs,op,args,"untrusted tool claim",
                                1. if op=="prepare_draft" else .5,3)
            spec=GoalCheck(op,key,text)
            memory=Fixture(scope,{"source":text},{goal:spec})
            memory_log=[]
            mem=execute(candidate,concern,auth,memory,memory_log,now=2,utility_verified=True)
            memory_bytes=(memory.drafts[key] if op=="prepare_draft" else memory.info[key]).encode()
            mem_replay=execute(candidate,concern,auth,memory,memory_log,now=2,utility_verified=True)
            with LocalFixture(scope,{"source":text},{goal:spec}) as local:
                root=Path(local.root);initial={p.name for p in root.iterdir()}
                local_log=[]
                result=execute(candidate,concern,auth,local,local_log,now=2,utility_verified=True)
                local_bytes=local.read_draft_bytes(key) if op=="prepare_draft" else local.read_info_bytes(key)
                replay=execute(candidate,concern,auth,local,local_log,now=2,utility_verified=True)
                expected_names=initial|({"draft-report.txt"} if op=="prepare_draft" else set())
                assert {p.name for p in root.iterdir()}==expected_names
                assert mem.state==result.state=="succeeded" and mem_replay.replayed and replay.replayed
                assert local_bytes==memory_bytes and len(memory.effects)==len(local.effects)==1
                rec=dict(seed=seed,operation=op,memory_result=asdict(mem),local_result=asdict(result),
                         memory_replay=asdict(mem_replay),local_replay=asdict(replay),
                         actual_digest=hashlib.sha256(local_bytes).hexdigest(),bytes=len(local_bytes),
                         independent_goal_digest=hashlib.sha256(text.encode()).hexdigest(),
                         matched_bytes=True,local_effect=asdict(local.effects[0]),
                         local_journal=[asdict(e) for e in local_log])
                # Device/inode numbers are deliberately omitted from delivered
                # raw audit; consistency was checked in fixture.
                rec["local_effect"].pop("device");rec["local_effect"].pop("inode")
            rec["temporary_root_cleaned"]=not root.exists()
            compare.append(rec)
        cols=("item","detail")
        rows=((f"v-{rng.getrandbits(32):08x},escape",'quote "α"'),
              (f"v-{rng.getrandbits(32):08x}","line\nβ"))
        for before_format,desired in (("csv","json"),("json","csv")):
            target="converted"
            standing=FormatGoal(goal,scope,desired,target,("standing-goal",))
            visible=VisibleRecords(scope,before_format,cols,rows,("visible-record",))
            # Proposer sees only required public format and visible records;
            # fixture goal check is constructed after the candidate.
            candidate=propose_conversion(standing,visible,concern,action_id="act",now=2)
            assert candidate is not None
            spec=FormatCheck("prepare_draft",target,desired,cols,rows)
            if before_format=="csv":
                f=io.StringIO(newline="")
                writer=csv.writer(f,lineterminator="\n")
                writer.writerow(cols);writer.writerows(rows)
                before_bytes=f.getvalue()
            else:
                before_bytes=json.dumps([dict(zip(cols,row)) for row in rows],ensure_ascii=False)
            with LocalFixture(scope,{"source":before_bytes},{goal:spec}) as local:
                root=Path(local.root);before_ok=_format_matches(local.read_info_bytes("source"),spec)
                absent=not (root/"draft-converted.txt").exists()
                log=[]
                result=execute(candidate,concern,auth,local,log,now=2,utility_verified=True)
                actual=local.read_draft_bytes(target)
                after_ok=_format_matches(actual,spec)
                same_format=propose_conversion(standing,replace(visible,represented_format=desired),concern,
                                                action_id="none",now=2)
                denied_missing=propose_conversion(standing,replace(visible,rows=()),concern,
                                                  action_id="none",now=2)
                assert not before_ok and absent and after_ok and result.state=="succeeded"
                assert same_format is None and denied_missing is None
                rec=dict(seed=seed,source_format=before_format,standing_desired_format=desired,
                         visible_records=asdict(visible),candidate_result=asdict(result),
                         before_wrong_format=not before_ok,desired_artifact_absent=absent,
                         after_independent_parser_exact_rows=after_ok,bytes=len(actual),
                         before_digest=hashlib.sha256(before_bytes.encode()).hexdigest(),
                         after_digest=hashlib.sha256(actual).hexdigest(),
                         same_format_abstention=True,missing_data_abstention=True,
                         journal=[asdict(e) for e in log])
            rec["temporary_root_cleaned"]=not root.exists()
            conversions.append(rec)
    summary=dict(seeds=list(range(901,906)),memory_local_pairs=len(compare),
                 verified_equal_bytes=sum(x["matched_bytes"] for x in compare),
                 memory_verified=sum(x["memory_result"]["verified"] for x in compare),
                 local_verified=sum(x["local_result"]["verified"] for x in compare),
                 replay_no_new_charges=sum(x["memory_replay"]["charged"]==0 and x["local_replay"]["charged"]==0
                                           for x in compare),
                 artifact_conversions=len(conversions),
                 before_wrong_format=sum(x["before_wrong_format"] for x in conversions),
                 after_exact_format_rows=sum(x["after_independent_parser_exact_rows"] for x in conversions),
                 matching_format_waits=sum(x["same_format_abstention"] for x in conversions),
                 missing_data_waits=sum(x["missing_data_abstention"] for x in conversions),
                 temporary_fixtures_cleaned=sum(x["temporary_root_cleaned"] for x in (*compare,*conversions)),
                 memory_cost_units=sum(x["memory_result"]["charged"] for x in compare),
                 local_cost_units=sum(x["local_result"]["charged"] for x in compare),
                 conversion_cost_units=sum(x["candidate_result"]["charged"] for x in conversions),
                 wall_seconds=time.perf_counter()-t0,cpu_seconds=time.process_time()-c0,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return summary, compare, conversions
