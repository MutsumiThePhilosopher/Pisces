"""Dependency-light data/protocol tests only; actual torch/upstream absent => NOT_RUN."""
from pathlib import Path
import ast
import hashlib
import unittest
import numpy as np
from p01_schema import event,query,decode_event,UNKNOWN,EVENT_DIM,QUERY_DIM
from p01.env.plastic_support import (
    sample_support,sample_queries_after_encoding,visible_oracle,visible_oracle_reference,world_hash,
)
from p01.models.upstream_interventions import source_status,PINS

class TestSupport(unittest.TestCase):
    def test_visible_oracle_and_old_skill_holdout_pairs(self):
        # Diagnostic namespaces only. No independently committed formal confirm.
        for mode in ("association","affine"):
            for s in range(64):
                w=sample_support("diagnostic",s,mode,distractors=s%33)
                q=sample_queries_after_encoding(w,10000+s)
                self.assertEqual(w.old.shape[-1],EVENT_DIM)
                self.assertEqual(q.features.shape,(8,QUERY_DIM))
                for i,st in enumerate(q.strata):
                    if st=="old":
                        self.assertEqual(q.truth_before[i],q.truth_after[i])
                        self.assertEqual(q.truth_after[i],q.truth_donor[i])
                    else:
                        self.assertEqual(q.truth_before[i],UNKNOWN)
                        self.assertNotEqual(q.truth_after[i],q.truth_donor[i])
                self.assertEqual(sum(x=="new_unseen" for x in q.strata), 2 if mode=="affine" else 0)
    def test_optimized_oracle_matches_original_reference(self):
        for mode in ("association","affine"):
            for seed in range(16):
                w=sample_support("diagnostic",seed,mode,seed%8)
                qs=sample_queries_after_encoding(w,909+seed)
                for q,old,after,donor in zip(qs.features,qs.truth_before,qs.truth_after,qs.truth_donor):
                    self.assertEqual(old,visible_oracle_reference(w.old,q))
                    self.assertEqual(after,visible_oracle_reference(np.concatenate([w.old,w.support]),q))
                    self.assertEqual(donor,visible_oracle_reference(np.concatenate([w.old,w.donor_support]),q))
    def test_future_query_not_stored_in_history(self):
        w=sample_support("diagnostic",19,"affine",13)
        before=world_hash(w)
        for s in (1001,1002,1003):
            sample_queries_after_encoding(w,s)
            self.assertEqual(world_hash(w),before)
        self.assertFalse(hasattr(w,"answers"))
        self.assertFalse(hasattr(w,"query_seed"))
    def test_visible_context_cues_and_donor_change(self):
        w=sample_support("diagnostic",17,"affine",16)
        self.assertNotEqual(w.old_context,w.new_context)
        for a,b in zip(w.support,w.donor_support):
            a=decode_event(a);b=decode_event(b)
            if a["op"]=="RULE_OBS" and a["entity"]==w.new_context:
                self.assertNotEqual(a["value"],b["value"])
                a.pop("value");b.pop("value")
            self.assertEqual(a,b)
    def test_no_magic_rule_when_underobserved(self):
        one=event("RULE_OBS",entity=0,relation=1,action=0,value=5)
        self.assertEqual(visible_oracle([one],query("RULE",entity=0,relation=1,actions=(1,))),UNKNOWN)
        self.assertEqual(visible_oracle([],query("RULE",entity=0,relation=0,actions=(1,))),UNKNOWN)
    def test_source_group_and_determinism(self):
        a=sample_support("train",123,"association",2)
        b=sample_support("train",123,"association",2)
        c=sample_support("dev",123,"association",2)
        self.assertEqual(world_hash(a),world_hash(b))
        self.assertNotEqual(world_hash(a),world_hash(c))
        self.assertNotEqual(a.source_group,c.source_group)
    def test_public_rule_can_be_solved_only_from_visible_examples(self):
        hist=[event("RULE_OBS",entity=1,relation=1,action=0,value=2),
              event("RULE_OBS",entity=1,relation=1,action=1,value=5)]
        self.assertEqual(visible_oracle(hist,query("RULE",entity=1,relation=1,actions=(2,))),0)
        self.assertEqual(visible_oracle(hist,query("RULE",entity=1,relation=1,actions=(3,))),3)

class TestSourceBoundary(unittest.TestCase):
    def test_missing_checkout_declares_not_run(self):
        for fam in PINS:
            out=source_status(fam,Path("/tmp/h05-nonexistent-expected-checkout"),{})
            self.assertEqual(out["status"],"NOT_RUN")
    def test_numeric_adapter_does_not_import_evaluator(self):
        text=Path("p01/models/upstream_interventions.py").read_text()
        tree=ast.parse(text)
        imports=[]
        for x in ast.walk(tree):
            if isinstance(x,ast.Import):imports.extend(y.name for y in x.names)
            elif isinstance(x,ast.ImportFrom):imports.append(x.module or "")
        self.assertFalse(any(t.startswith("p01_data") or "plastic_support" in t for t in imports))
        self.assertIn("p01_schema",imports)
        self.assertFalse(any(t in ("socket","requests","urllib","httpx") for t in imports))

if __name__=="__main__":unittest.main(verbosity=2)
