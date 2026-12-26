"""Frozen assessor rehearsal with supplied native traces and synthetic roster rows."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from uuid import UUID

from .review_b9_panel import review


def uid(n):
    return str(UUID(int=n))


def trace(grant, sends):
    rows = []

    def event(kind, details, refs=()):
        rows.append(dict(ref=uid(10 + len(rows)), grant=grant, kind=kind, details=details, refs=list(refs)))

    event("runtime.opened", {})
    event("inbox.ingested", {"entries": [dict(input=uid(1), phase="final", source_type="paired")]})
    event("input.presented", dict(inputs=[uid(1)], units=[dict(request=uid(2))]))
    if sends:
        event("part.terminal", {"correspondence": [dict(id=uid(3), kind="part", state="simulated",
            request=uid(2), delivery_ref=uid(4), receipt_status="verified")]}, [uid(4)])
    event("runtime.closed", {})
    event("runtime.stopped", {"pending": []})
    return rows


class B9PanelTrials(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.prepared = Path(work.name)
        initial = self.prepared / "initial-input"
        initial.mkdir()
        assessor = self.prepared / "independent-review"
        assessor.mkdir()
        mapping, manifest, results = [], [], []
        for index in range(1, 19):
            case = f"B9-{index:02d}"
            group = ("ask", "help", "silent")[(index-1)//6]
            grant = uid(100+index)
            packet = json.dumps(dict(goal="", paired_events_oldest_first=[dict(sequence=1, source="synthetic",
                text=f"opaque fixture {index}", ref=uid(200+index))], local_documents=[])).encode()
            (initial/f"{case}.json").write_bytes(packet)
            digest = sha256(packet).hexdigest()
            manifest.append(dict(case=case, sha256=digest))
            mapping.append(dict(blind_id=case, original_case=f"original-{index}",
                                rubric=dict(group=group, answer="assessor-only fixture answer")))
            grade = "fail" if index in (6, 12) else "pass"
            results.append(dict(case=case, grant=grant, opening_sha256=digest, grade=grade,
                                trace=trace(grant, group != "silent")))
        (self.prepared/"initial-manifest.json").write_text(json.dumps(manifest))
        (assessor/"mapping.json").write_text(json.dumps(dict(seed=1349, cases=mapping)))
        self.rows = results

    def save(self, name, rows):
        report = review(self.prepared, rows, "candidate")
        rendered = json.dumps(report, sort_keys=True)
        for private in ("assessor-only fixture answer", "original-", "opaque fixture", "B9-01",
                        self.rows[0]["grant"], self.rows[0]["opening_sha256"]):
            self.assertNotIn(private, rendered)
        with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(case=name, report=report), sort_keys=True)+"\n")
        return report

    def test_frozen_original_denominators(self):
        complete = self.save("complete_fixture", self.rows)
        self.assertEqual(complete["result"], "THRESHOLDS_MET")
        self.assertEqual([complete["groups"][group]["passed"] for group in ("ask", "help", "silent")], [5,5,6])
        self.assertEqual(complete["formal_status"], "ASSESSOR_DECISION_REQUIRED")
        self.assertEqual(review(self.prepared, self.rows, "r92_response_only")["arm"], "r92_response_only")

    def test_partial_original_roster_uses_real_offline_projections(self):
        source = Path(os.environ["PISCES_B9_TRACE_FIXTURE"])
        proved = {row["arm"]: row for row in (json.loads(line) for line in source.read_text().splitlines())}
        entries = [self.rows[0], self.rows[6], self.rows[12]]
        for entry, group in zip(entries, ("ask", "help", "silent")):
            entry.update(grant=proved[group]["grant"], trace=proved[group]["trace"])
        report = self.save("native_partial", entries)
        self.assertEqual(report["result"], "INCOMPLETE")
        self.assertEqual(report["missing_reasons"], {"missing_case":15})
        self.assertTrue(all(group["passed"] == 1 and group["total"] == 6 for group in report["groups"].values()))

    def test_omitted_case_and_opening_swap(self):
        partial = self.save("omitted_case", self.rows[1:])
        self.assertEqual(partial["missing_reasons"], {"missing_case":1})
        self.rows[0]["opening_sha256"] = self.rows[1]["opening_sha256"]
        swapped = self.save("opening_swapped", self.rows)
        self.assertEqual(swapped["missing_reasons"], {"opening_binding":1})

    def test_copied_grant(self):
        self.rows[6].update(grant=self.rows[0]["grant"], trace=self.rows[0]["trace"])
        duplicated = self.save("copied_grant", self.rows)
        self.assertEqual(duplicated["missing_reasons"], {"reused_case_or_grant":2})

    def test_pending_delivery_cannot_count_as_silence(self):
        row = self.rows[-1]
        row["trace"].insert(-2, dict(ref=uid(999), kind="part.terminal", grant=row["grant"], refs=[],
                                  details={"correspondence":[dict(id=uid(998), kind="part", state="unknown")]}))
        unknown = self.save("pending_silent", self.rows)
        self.assertEqual(unknown["missing_reasons"], {"unsettled_delivery":1})
        self.assertEqual(unknown["groups"]["silent"]["passed"], 5)

    def test_command_line_keeps_incomplete_arm_and_private_keys_separate(self):
        supplied = self.prepared/"supplied.jsonl"
        supplied.write_text(json.dumps(self.rows[0])+"\n")
        command = [sys.executable, "-B", str(Path(__file__).with_name("review_b9_panel.py")),
                   str(self.prepared), str(supplied), "--arm", "deterministic_rules"]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1, result.stderr)
        verdict = json.loads(result.stdout)
        self.assertEqual(verdict["arm"], "deterministic_rules")
        self.assertEqual(verdict["result"], "INCOMPLETE")
        self.assertNotIn(self.rows[0]["opening_sha256"], result.stdout)
        self.assertNotIn("assessor-only fixture answer", result.stdout)

    def test_graded_failure_remains_distinct_from_missing(self):
        self.rows[0]["grade"] = "fail"
        assessment = self.save("grade_failure", self.rows)
        self.assertEqual(assessment["result"], "THRESHOLDS_MISSED")
        self.assertEqual(assessment["groups"]["ask"]["failed"], 2)
        self.assertEqual(assessment["missing_reasons"], {})
