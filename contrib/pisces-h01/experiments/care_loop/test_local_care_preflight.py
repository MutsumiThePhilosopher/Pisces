from dataclasses import replace
import unittest,json
from .contracts import Concern
from .intervention import Authority,GoalCheck,execute
from .local_fixture import LocalFixture,FormatGoal,VisibleRecords,FormatCheck,propose_conversion
from .local_care_preflight import PreflightGrant,pulse_source_preflight

class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.refs=("standing","source","read-permit")
        self.scope="world"; self.goal=FormatGoal("goal",self.scope,"csv","draft",self.refs)
        self.rows=(("one","α"),); self.columns=("name","value")
        self.visible=VisibleRecords(self.scope,"json",self.columns,self.rows,self.refs)
        self.read=Concern("readc","subject",self.scope,"readgoal",self.refs,"active",.8,0,0)
        self.write=replace(self.read,id="writec",goal="goal")
        self.grant=PreflightGrant("goal","readgoal","source",self.refs)
        self.auth=Authority(self.scope,frozenset(self.refs),frozenset({"check_info","prepare_draft"}),frozenset({"readgoal","goal"}),2.)
    def pulse(self,f,log=None,auth=None):
        return pulse_source_preflight(self.goal,self.visible,self.read,self.write,auth or self.auth,self.grant,f,[] if log is None else log,action_id="action",now=1,utility_verified=True)
    def fixture(self,source,faults=None,rows=None):
        return LocalFixture(self.scope,{"source":source},{"goal":FormatCheck("prepare_draft","draft","csv",self.columns,rows or self.rows),"readgoal":GoalCheck("check_info","source",source)},faults=faults)
    def test_verified_changed_rows_used(self):
        new=(("two","β"),)
        with self.fixture('[{"name":"two","value":"β"}]',rows=new) as f:
            r=self.pulse(f)
            self.assertEqual(r.conversion.state,"succeeded")
            self.assertEqual(r.measured.rows,new)
            self.assertEqual(f.read_draft_bytes("draft"),"name,value\ntwo,β\n".encode())
    def test_already_valid_no_write(self):
        with self.fixture("name,value\none,α\n") as f:
            r=self.pulse(f);self.assertEqual(r.reason,"verified_already_satisfied")
            self.assertEqual(len(f.effects),1)
    def test_unknown_no_duplicate_or_write(self):
        with self.fixture('[{"name":"one","value":"α"}]',{"action-read":"verify_unavailable"}) as f:
            log=[]
            for _ in range(2):self.assertEqual(self.pulse(f,log).reason,"read_not_freshly_verified")
            self.assertEqual(len(f.effects),1)
    def test_revocation(self):
        with self.fixture('[{"name":"one","value":"α"}]') as f:
            self.assertEqual(self.pulse(f,auth=replace(self.auth,operations=frozenset({"prepare_draft"}))).reason,"no_authorized_visible_mismatch")
            self.assertEqual(f.effects,[])
    def test_malformed_source(self):
        with self.fixture("not a source") as f:
            self.assertEqual(self.pulse(f).reason,"source_format_unknown")
            self.assertEqual(len(f.effects),1)
