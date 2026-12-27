"""Exercise succession, accounting and recovery without the paid adapter."""
import hashlib
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    here = Path(__file__).resolve().parent
    program = here.parents[2] / "deploy/b9-fish2-continuous.py"
    spec = importlib.util.spec_from_file_location("b9_test_entry", program)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)

    class FixtureGate:
        CASE_MICRO_CNY = 491_520
        total = 2 * CASE_MICRO_CNY
        remaining = total
        unresolved = 0
        invocations = 0

        def read_json(self, path):
            return json.loads(path.read_bytes())

        def save(self, name, record):
            with (self.STATE / name).open("x") as stream:
                json.dump(record, stream)

        def opening(self, raw, *, fingerprint, count, documents):
            entry.require(hashlib.sha256(raw).hexdigest() == fingerprint, "frozen_opening_mismatch")
            row = json.loads(raw)
            entry.require((row["messages"], row["documents"]) == (count, documents), "frozen_opening_scope")
            return raw

        def budget(self):
            return dict(remaining_micro_cny=self.remaining, unresolved=self.unresolved)

        def effect_view(self, trial):
            return {"bound_readbacks": 0}

        def diagnostic(self, raw, *, entry, release, fingerprint, opening_count, documents):
            return dict(status="B9_OPENING_VERIFIED", release=release, opening_sha256=fingerprint,
                        opening_events=opening_count, live_shape=True, signed_replay=True,
                        fixture_responses=1, actual_requests=0, case_cap_micro_cny=self.CASE_MICRO_CNY,
                        verified_local_documents=documents)

        def invoke(self, raw, arguments, *, entry, fingerprint):
            self.invocations += 1
            self.remaining -= self.CASE_MICRO_CNY
            trial = arguments[1]
            folder = self.TRIALS / trial
            folder.mkdir()
            enabled = "--record-synthetic-b9-effects" in arguments
            (folder / "contract.json").write_text(json.dumps(dict(grant=trial, live=True,
                opening_sha256=fingerprint, cap_micro_cny=self.CASE_MICRO_CNY, b9_mode="paired-flash-only",
                review_effects=enabled)))
            report = dict(status="PARTIAL", phase="pause", signed_replay=True, receipt_status="MATCHED",
                          money=dict(unresolved_requests=0))
            if enabled:
                packet = dict(schema="pisces.b9-effect-review/1", grant=trial, journal="0" * 64,
                              effects=[{"text": "synthetic review content"}], omitted=0)
                payload = json.dumps(packet, sort_keys=True, separators=(",", ":")).encode()
                (folder / "effect-review.json").write_bytes(payload)
                binding = dict(status="recorded", sha256=hashlib.sha256(payload).hexdigest(), effects=1, omitted=0)
                (folder / "report.json").write_text(json.dumps(dict(report, effect_review=binding)))
            return report

    with TemporaryDirectory() as directory:
        root = Path(directory)
        gate = FixtureGate()
        gate.STATE = root / "state"
        gate.TRIALS = root / "trials"
        gate.STATE.mkdir()
        gate.TRIALS.mkdir()
        gate.LOCK = root / "lock"
        slot = root / "release"
        version = "a" * 40
        command = slot / version / "contrib/pisces-h01/deploy/deepseek-study"
        command.parent.mkdir(parents=True)
        command.write_bytes(b"synthetic isolated test fixture")
        entry.RELEASES = slot
        entry.root_bytes = Path.read_bytes
        new = json.loads((here / "frozen-allowlist.json").read_text())
        raw = {}
        for row in new:
            case = row["case"]
            raw[case] = json.dumps(dict(case=case, messages=row["messages"], documents=row["documents"])).encode()
            row["sha256"] = hashlib.sha256(raw[case]).hexdigest()
        gate.OPENING_SHA256 = new[0]["sha256"]
        gate.FOLLOWUPS = {row["case"]: (version, row["sha256"]) for row in new[1:3]}
        def stamp(t):
            return t.isoformat(timespec="seconds").replace("+00:00", "Z")
        now = datetime.now(timezone.utc)
        cfg = dict(cases=new, starts_at=stamp(now - timedelta(seconds=1)),
                   expires_at=stamp(now + timedelta(minutes=55)), release=version,
                   permission="synthetic fixture", entry_sha256=hashlib.sha256(command.read_bytes()).hexdigest())
        series = entry.Series(gate, cfg)
        for row in new[:3]:
            case = row["case"]
            prefix = entry.HISTORY[case]
            trial = entry.HISTORICAL_TRIALS[case]
            report = gate.invoke(raw[case], ["fixture", trial], entry=command, fingerprint=row["sha256"])
            gate.save(f"{prefix}-launch.json", dict(release=version, trial=trial, opening_sha256=row["sha256"]))
            gate.save(f"{prefix}-result.json", dict(report, trial=trial))
        gate.remaining = gate.total
        gate.invocations = 0

        def call(verb, case=None, opening=None):
            return series.command(verb if case is None else f"{verb} {case}",
                                  lambda: opening if opening is not None else raw[case])

        def denied(verb, case, why, opening=None):
            try:
                call(verb, case, opening)
            except entry.Refused as found:
                assert str(found) == why
            else:
                raise AssertionError(why)

        assert call("b9-next")["case"] == "B9-04"
        assert call("b9-receipt", "B9-01")["trial"] == entry.HISTORICAL_TRIALS["B9-01"]
        denied("b9-run-synthetic", "B9-01", "restricted_or_historical_case")
        denied("b9-preflight", "B9-04", "frozen_opening_mismatch", b"wrong")
        denied("b9-run-synthetic", "B9-04", "verified_preflight_required")
        assert call("b9-preflight", "B9-05")["actual_requests"] == 0
        denied("b9-run-synthetic", "B9-05", "not_next_frozen_case")
        call("b9-preflight", "B9-04")
        gate.unresolved = 1
        denied("b9-run-synthetic", "B9-04", "budget_unavailable")
        gate.unresolved = 0
        four = call("b9-run-synthetic", "B9-04")
        assert four == call("b9-receipt", "B9-04")
        denied("b9-run-synthetic", "B9-04", "not_next_frozen_case")
        assert call("b9-next")["case"] == "B9-05"
        never_closed = gate.STATE / "b9-04-result.json"
        (gate.TRIALS / four["trial"] / "report.json").write_bytes(never_closed.read_bytes())
        saved = never_closed.read_bytes()
        never_closed.unlink()
        gate.report_view = lambda report: report
        assert call("b9-receipt", "B9-04")["recovered_from_host_report"]
        never_closed.write_bytes(saved)
        denied("b9-effect-review", "B9-04", "effect_review_not_authorized")
        series = entry.Series(gate, dict(cfg, review_effects=True))
        denied("b9-effect-review", "B9-01", "effect_review_not_authorized")
        denied("b9-effect-review", "B9-04", "effect_review_not_authorized")
        denied("b9-effect-review", "B9-05", "effect_review_requires_closed_receipt")
        five = call("b9-run-synthetic", "B9-05")
        assert five["trial"] != four["trial"] and gate.invocations == 2
        assert "synthetic review content" not in json.dumps(five)
        before = (gate.invocations, gate.remaining)
        review = call("b9-effect-review", "B9-05")
        assert review["trial"] == five["trial"] and review["opening_sha256"] == new[4]["sha256"]
        assert review["packet"]["effects"][0]["text"] == "synthetic review content"
        assert before == (gate.invocations, gate.remaining)
        reviewed = gate.TRIALS / five["trial"] / "effect-review.json"
        reviewed.write_bytes(reviewed.read_bytes().replace(b"review content", b"tampered text"))
        denied("b9-effect-review", "B9-05", "effect_review_binding")
        assert call("b9-next")["case"] == "B9-06"
        call("b9-preflight", "B9-06")
        denied("b9-run-synthetic", "B9-06", "budget_unavailable")
        series.expires = now - timedelta(seconds=1)
        denied("b9-run-synthetic", "B9-06", "series_lease_expired")
        denied("b9-effect-review", "B9-05", "effect_review_not_authorized")
        assert call("b9-receipt", "B9-05")["trial"] == five["trial"]
        print("Frozen succession, protection, recovery and accounting checks passed")


if __name__ == "__main__":
    main()
