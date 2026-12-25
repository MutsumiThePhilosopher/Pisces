"""Matched attribution withdrawals with real CWM compilation and a staged local effect."""
import json
import os
from pathlib import Path
import unittest

import test_cwm_owner
from test_world import atom

from pisces_h01 import budget
from pisces_h01.codec import key, millis
from pisces_h01.continuity.cwm_scope import OBSERVER, REPORT
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.stage import stamp


class SourceAttribution(test_cwm_owner.PairedSources):
    def exercise(self, document_positive, visible_withdrawal):
        self.now = millis()
        with self.session() as runtime:
            a = runtime.probe(self.path.name, "version")
            b = runtime.probe(self.path.name, "rule")
            proposition = atom("file.field", self.path.name, "rule", "local")
            document = runtime.report(proposition, self.control.root, "written-record", "Fixture document",
                                      polarity=document_positive, source_class="document_claim")
            report = runtime.report(proposition, self.control.root, "reported-account", "Fixture account",
                                    polarity=not document_positive)
            unseen = runtime.report(atom("file.field", "elsewhere.json", "rule", "future"),
                                    self.control.root, "uncited-source", "Separate source")
        measured = {a, b}
        other = self.threads.open()
        self.cite(a, b, document, report)
        self.project()

        def check_read(packet, data, expected_reports, conflicted):
            review = data["cwm_review"]
            self.assertIsNone(review["authority"])
            observed = {row["ref"]: row["applicability"] for row in review["observations"]}
            self.assertEqual(set(observed), measured)
            self.assertTrue(all("current_latest_reading" in meanings for meanings in observed.values()))
            rows = {row["source_ref"]: row for row in review["reports"]}
            self.assertEqual(set(rows), expected_reports)
            self.assertNotIn(unseen, rows)
            self.assertFalse(any(row["truth_verified"] for row in rows.values()))
            if document in rows:
                self.assertEqual((rows[document]["category"], rows[document]["attribution"]),
                                 ("document_claim", "written-record"))
                self.assertEqual(rows[document]["polarity"], "positive" if document_positive else "negative")
            if report in rows:
                self.assertEqual((rows[report]["category"], rows[report]["attribution"]),
                                 ("external_report", "reported-account"))
                self.assertEqual(rows[report]["polarity"], "negative" if document_positive else "positive")
            if conflicted:
                conflict, = review["conflicts"]
                self.assertEqual(set(conflict["refs"]), expected_reports)
                self.assertFalse(conflict["truth_verified"])
            else:
                self.assertFalse(review.get("conflicts"))
            pins = packet.manifest["cwm_witnesses"]
            self.assertEqual(set(pins["reports"]), expected_reports)
            self.assertEqual(len(pins["snapshots"]), 1)
            part, = [part for part in packet.manifest["included"] if part["kind"] == "cwm_review"]
            self.assertNotIn(unseen, part["refs"])
            self.assertTrue(measured | expected_reports <= set(part["refs"]))
            return observed, pins

        def latest_measurements():
            with self.session() as runtime:
                return {ref: dict(runtime.db.execute("""SELECT e.id, e.active, a.scope, a.args
                    FROM evidence e JOIN atoms a ON a.id = e.atom
                    WHERE e.id = ? AND e.ref_step = ? AND e.owner = 'observer'
                    AND e.class = 'instrumented_observation'""", (key(ref, "latest", "file.field"), ref)).fetchone())
                        for ref in measured}

        packet, data, rows = self.packet()
        initial, pins = check_read(packet, data, {report, document}, True)
        instrument = latest_measurements()
        self.assertEqual([json.loads(instrument[ref]["args"]) for ref in (a, b)],
                         [[self.path.name, "version", 1], [self.path.name, "rule", "local"]])
        self.assertTrue(all(row["active"] and row["scope"] == "latest:world" for row in instrument.values()))
        draft = self.native.work / "attribution-draft.txt"
        code = "printf '%s' 'synthetic draft' > attribution-draft.txt"
        budget.create(self.control.directory, "offline-h01", max_calls=8, max_output=512, max_seconds=300)
        self.host.broker.n = self.native
        job = self.complete(packet, rows, code)
        self.assertFalse(draft.exists())
        with self.session() as runtime:
            withdrawal = runtime.contract([report if visible_withdrawal else unseen], "Fixture withdraws one report")
        self.assertEqual(self.g.valid(job.u), not visible_withdrawal)
        directory = self.native.home / "tmp" / ("shellm-run." + job.run)
        directory.mkdir()
        self.runner.run(self.host.broker.execute(job.id, job.run, code, directory,
                                                 "set +x\n" + code + "\nset +x\n"))
        action = self.j.get("action", job.id, required=True)
        if visible_withdrawal:
            self.assertFalse(draft.exists())
            self.assertEqual((action.data["state"], action.data["reason"]), ("cancelled", "action_stale"))
            self.assertFalse(action.data.get("published"))
        else:
            self.assertEqual(draft.read_text(), "synthetic draft")
            self.assertEqual(action.data["state"], "finished")
            self.assertEqual(action.data["attempts"], 1)
            committed, = action.data["published"]
            self.assertEqual(committed["path"], stamp(os.fsencode(draft.relative_to(self.control.identity))))
        self.project()
        fresh, data, _ = self.packet()
        expected = {document} if visible_withdrawal else {report, document}
        current, fresh_pins = check_read(fresh, data, expected, not visible_withdrawal)
        self.assertEqual(latest_measurements(), instrument)
        with self.session() as runtime:
            flags = {ref: runtime.db.execute("SELECT active FROM evidence WHERE id = ?", (ref,)).fetchone()[0]
                     for ref in (document, report, unseen)}
        self.assertEqual(flags, {document: 1, report: int(not visible_withdrawal), unseen: int(visible_withdrawal)})
        if not visible_withdrawal:
            self.assertEqual(initial, current)
        self.assertEqual(pins["snapshots"], fresh_pins["snapshots"])
        _, excluded, _ = self.packet(thread=other)
        self.assertNotIn("cwm_review", excluded)
        self.assertFalse(any(row["source"] in (OBSERVER, REPORT) for row in excluded["deltas"]))
        self.assertFalse(self.g.ledger.pending())
        self.assertEqual(replay(self.control).checksum(), self.j.checksum())

        if output := os.environ.get("PISCES_AE_A_SOURCES_EVIDENCE"):
            evidence = dict(document_positive=document_positive, visible_withdrawal=visible_withdrawal,
                            withdrawn=report if visible_withdrawal else unseen, withdrawal=withdrawal,
                            document=document, report=report, unseen=unseen, measurements=sorted(measured),
                            before_reports=pins["reports"], after_reports=fresh_pins["reports"],
                            independent_measurements_retained=True, other_thread_excluded=True,
                            measurement_applicability_before=initial, measurement_applicability_after=current,
                            conflict_retained=bool(data["cwm_review"].get("conflicts")),
                            action=action.ref, action_status=action.data["state"], draft_published=draft.exists(),
                            old_request=packet.envelope["request"], new_request=fresh.envelope["request"], cold_replay=True)
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_positive_document_visible_withdrawal(self):
        self.exercise(True, True)

    def test_positive_document_unseen_withdrawal(self):
        self.exercise(True, False)

    def test_negative_document_visible_withdrawal(self):
        self.exercise(False, True)

    def test_negative_document_unseen_withdrawal(self):
        self.exercise(False, False)


def load_tests(loader, _standard, _pattern):
    """Run these four conditions when the experiment module is named."""
    return unittest.TestSuite(SourceAttribution(name) for name in loader.getTestCaseNames(SourceAttribution)
                              if name not in test_cwm_owner.PairedSources.__dict__)
