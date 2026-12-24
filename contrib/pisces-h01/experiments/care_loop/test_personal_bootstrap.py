"""Synthetic fixtures only; never read a real archive."""
import unittest
from dataclasses import replace
from .personal_bootstrap import ArchiveSelection,Review,load_source,combine,digest

HEAD="对话名,时间,顺序,角色,文本内容\n"
A=(HEAD+"fiction,2030-01-01 01:00:00,1,user,synthetic view alpha\n"
   +"fiction,2030-01-01 02:00:00,2,assistant,not owner\n").encode()
B=(HEAD+"fiction2,2030-01-02 01:00:00,1,user,synthetic view beta\n").encode()
CUT="2030-01-04T00:00:00Z"
R1=Review("r1",2,"format","historical alpha","2030-01-01T01:00:00Z","2030-01-10T00:00:00Z")
R2=Review("r2",2,"format","historical beta","2030-01-02T01:00:00Z","2030-01-10T00:00:00Z","r1")
def grant(src,raw):
 return ArchiveSelection("fixture-consent",src,"fictional-owner","fixture-scope",digest(raw),
   frozenset({2}),frozenset({"format"}),"2030-01-01T00:00:00Z",CUT,nominal_utc=True)

class TestPersonalBootstrap(unittest.TestCase):
 def test_revision(self):
  a=load_source(A,grant("a",A),(R1,),cutoff=CUT)
  b=load_source(B,grant("b",B),(R2,),cutoff=CUT)
  v=combine((a,b),owner_id="fictional-owner",scope="fixture-scope",as_of=CUT)
  self.assertEqual(v["snapshot"].beliefs[0].value,"historical beta")
  self.assertEqual(v["current_goal"],"unknown");self.assertFalse(v["action_authorized"])
  self.assertNotIn("synthetic view",repr(v))
 def test_hash_lock(self):
  with self.assertRaises(ValueError):load_source(A+b"\n",grant("a",A),(R1,),cutoff=CUT)
 def test_role_bound(self):
  with self.assertRaises(ValueError):load_source(A,replace(grant("a",A),rows=frozenset({3})),(replace(R1,row=3),),cutoff=CUT)
 def test_time_bound(self):
  with self.assertRaises(ValueError):load_source(B,grant("b",B),(R2,),cutoff="2030-01-01T23:59:59Z")
 def test_explicit_time_interpretation(self):
  with self.assertRaises(ValueError):load_source(A,replace(grant("a",A),nominal_utc=False),(R1,),cutoff=CUT)
 def test_revocation_dependency(self):
  a=load_source(A,grant("a",A),(R1,),cutoff=CUT)
  b=load_source(B,grant("b",B),(R2,),cutoff=CUT)
  for sources,blocked in [((b,),frozenset()),((a,b),frozenset({"r2"})),((a,b),frozenset({"r1"}))]:
   v=combine(sources,owner_id="fictional-owner",scope="fixture-scope",as_of=CUT,blocked_review_ids=blocked)
   self.assertEqual(v["snapshot"].beliefs,())
   self.assertEqual(v["held_keys"],("format",))
 def test_future_revision_no_leak(self):
  a=load_source(A,grant("a",A),(R1,),cutoff=CUT)
  b=load_source(B,grant("b",B),(R2,),cutoff=CUT)
  v=combine((a,b),owner_id="fictional-owner",scope="fixture-scope",as_of="2030-01-01T02:00:00Z")
  self.assertEqual(v["snapshot"].beliefs[0].value,"historical alpha")
