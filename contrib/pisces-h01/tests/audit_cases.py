"""Re-run a fixed subset of unchanged unit cases and audit their synthetic stores.

No path to a user identity is accepted. Use only a NEW output directory. In
particular, the revocation test never exports the revoked subjects or bodies.
"""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import time
import unittest

from test_experience import Experience
from test_prediction import Predict
from test_soma import Soma
from test_store import Persistence
from test_world import World, Limited
from pisces_h01 import ALGORITHM
from pisces_h01.runtime import replay, describe
from pisces_h01.store import connect, rows, state_digest

CASES = {
    Persistence: ("T02_roundtrip_pending_duplicate_and_replay",
                  "T02_kill_at_each_boundary_recovers_once",
                  "T02_derived_outbox_kill_before_after_publish_and_duplicate",
                  "T07_real_child_merge_and_simulation"),
    Experience: ("T03_account_message_person_and_report_are_distinct",
                 "T10_original_links_belief_then_and_later", "T10_withdrawal_contact_and_revocation"),
    World: ("T03_nary_version_alias_reversible_mapping_and_hypotheses",
            "T04_independent_chains_cycle_contraction_and_model_dependency",
            "T04_conflict_overlap_perspective_exclusive_and_explicit_negative"),
    Limited: ("T04_bounded_incomplete_and_replay_under_changed_settings",),
    Predict: ("T05_real_file_change_and_versioned_derived_path",
              "T05_T06_late_disproof_of_precommit_and_unique_opposite_result",
              "T06_coverage_fragments_late_revision_duplicate_and_after_grace",
              "T06_observation_order_conditions_and_multi_category",
              "T07_hypothesis_and_actual_child_not_root_measurements"),
    Soma: ("T09_actual_limits_pause_resume_and_concurrent_callers",),
}

QUERIES = {
    "events": "SELECT id,kind,branch,mode,occurred,observed,producer,refs,seq FROM events ORDER BY seq",
    "requests": "SELECT id,receipt,status,seq FROM requests ORDER BY seq",
    "branches": "SELECT id,fork,mode,authorized_by FROM branches",
    "lineage": "SELECT id,child,last_step,mode FROM lineage",
    "entities": "SELECT id,kind,created_ref FROM entities",
    "atoms": "SELECT id,pred,version,scope,perspective,since,until FROM atoms",
    "supports": """SELECT id,atom,polarity,class,ref_step,created_ref,active,withdrawn_by
                    FROM evidence ORDER BY observed,id""",
    "justifications": "SELECT id,atom,polarity,premises,rule,version,active FROM justifications",
    "revisions": """SELECT atom,revision_ref,cause,seq,json_extract(previous,'$.status') AS was,
                   json_extract(current,'$.status') AS became,json_extract(current,'$.incomplete')
                   AS incomplete FROM revisions ORDER BY seq,atom""",
    "predictions": """SELECT id,seq,created,branch,matcher,probabilities,start,deadline,digest
                       FROM predictions ORDER BY seq""",
    "outcomes": """SELECT id,prediction,status,evidence,brier,surprise,received,seq,reason,previous,
                    sample_at FROM outcomes ORDER BY seq""",
    "excluded": "SELECT prediction,observation,reason FROM excluded",
    "relations": "SELECT id,account,kind,message,source,active,withdrawn_by FROM relations",
    "episodes": "SELECT id,started,ended,steps,linked,source,seq FROM episodes ORDER BY seq",
}


def snapshot(case):
    c = case.control
    method = case._testMethodName
    source = case.native.log.read_bytes()
    begin = time.perf_counter_ns()
    with closing(connect(c.view, read_only=True)) as db:
        data = dict(describe(db), digest=state_digest(db))
        if "revocation" in method:
            projection = dict(hidden=rows(db, """SELECT count(*) AS accounts, sum(contact) AS contact
                                                  FROM accounts WHERE NOT visible"""),
                              active_scoped=rows(db, """SELECT count(*) AS active FROM evidence
                                    WHERE active AND access_scope IN
                                    (SELECT id FROM accounts WHERE NOT visible)"""))
        else:
            projection = {name: entries for name, sql in QUERIES.items() if (entries := rows(db, sql))}
    observed = time.perf_counter_ns()
    rebuilt = replay(c)
    end = time.perf_counter_ns()
    case.assertEqual(data, rebuilt)
    case.assertEqual(source, case.native.log.read_bytes())
    return dict(test=method, algorithm=ALGORITHM, clock="explicit test clock",
                source_sha256=hashlib.sha256(source).hexdigest(),
                read_ms=round((observed-begin)/1e6, 3), replay_ms=round((end-observed)/1e6, 3),
                stored=data, rebuilt=rebuilt, projection=projection)


def audit(target):
    target.mkdir(mode=0o700)
    class Audit:
        def tearDown(self):
            try:
                payload = snapshot(self)
                output = target / (self._testMethodName[5:]+".json")
                with output.open("x") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
                    f.write("\n")
            finally:
                super().tearDown()

    suite = unittest.TestSuite()
    for base, methods in CASES.items():
        cls = type("Audit"+base.__name__, (Audit, base), {})
        suite.addTests(cls("test_"+method) for method in methods)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    raise SystemExit(0 if audit(parser.parse_args().destination) else 1)
