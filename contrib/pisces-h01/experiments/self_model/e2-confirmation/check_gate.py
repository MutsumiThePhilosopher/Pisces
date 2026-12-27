"""Exercise the budget-limited E2 prefix through the existing B9 series."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def main(frozen):
    repo = Path(__file__).resolve().parents[5]
    program = runpy.run_path(repo / "contrib/pisces-h01/deploy/e2-confirmation.py")
    source = subprocess.check_output([
        "git", "-C", repo, "show", "a8910114:contrib/pisces-h01/deploy/b9-fish2-continuous.py",
    ])
    assert sha256(source).hexdigest() == "7962a62d354bcc7a686680b0d039bdb449b93d9bbc62c4af72c1f042d5f904d4"
    review_code = {"__name__": "e2_review_series"}
    exec(compile(source, "existing B9 series", "exec"), review_code)
    review = SimpleNamespace(**review_code)
    manifest = (frozen / "manifest.json").read_bytes()
    assert sha256(manifest).hexdigest() == program["OPENINGS_SHA"]
    raw = {(filename.stem): filename.read_bytes() for filename in (frozen / "openings").glob("*.json")}
    for row in json.loads(manifest)["cases"]:
        assert sha256(raw[row["case"]]).hexdigest() == row["opening_sha256"]

    with TemporaryDirectory() as root:
        fixture = Path(root)
        review.RELEASES = fixture / "releases"
        release = review.RELEASES / program["RELEASE"]
        entry = release / program["ENTRY"]
        entry.parent.mkdir(parents=True)
        entry.write_bytes(b"local fixture\n")
        catalog = release / program["CATALOG"]
        catalog.parent.mkdir(parents=True)
        catalog.write_bytes((repo / program["CATALOG"]).read_bytes())
        release_raw = json.dumps(dict(commit=release.name, files={
            program["ENTRY"]: dict(sha256=sha256(entry.read_bytes()).hexdigest()),
            program["CATALOG"]: dict(sha256=sha256(catalog.read_bytes()).hexdigest()),
        })).encode()
        (release / "H01-RELEASE.json").write_bytes(release_raw)
        program["prepare"].__globals__["RELEASE_SHA"] = sha256(release_raw).hexdigest()
        now = datetime.now(timezone.utc).replace(microsecond=0)
        fmt = lambda value: value.isoformat().replace("+00:00", "Z")
        config = dict(starts_at=fmt(now - timedelta(seconds=1)), expires_at=fmt(now + timedelta(minutes=55)),
                      account_cap_micro_cny=50_000_000, prior_peak_micro_cny=46_694_400,
                      approved_cases=3, paid=False, permission="isolated fixture")

        class Gate:
            CASE_MICRO_CNY = 491_520
            LOCK, STATE, TRIALS = (fixture / name for name in ("lock", "state", "trials"))
            paid = 0
            unresolved = 0
            other_peak = 0

            def budget(self):
                used = config["prior_peak_micro_cny"] + self.paid * self.CASE_MICRO_CNY + self.other_peak
                return dict(prior_reserved_micro_cny=used, remaining_micro_cny=self.TOTAL_MICRO_CNY-used,
                            unresolved=self.unresolved)

            def opening(self, data, *, fingerprint, count, documents):
                review.require(sha256(data).hexdigest() == fingerprint, "frozen_opening_mismatch")
                obj = json.loads(data)
                assert len(obj["paired_events_oldest_first"]) == count
                assert len(obj["local_documents"]) == documents
                return data

            def diagnostic(self, _data, *, entry, release, fingerprint, opening_count, documents):
                return dict(status="B9_OPENING_VERIFIED", release=release, opening_sha256=fingerprint,
                            opening_events=opening_count, verified_local_documents=documents, signed_replay=True,
                            live_shape=True, actual_requests=0, fixture_responses=1,
                            case_cap_micro_cny=self.CASE_MICRO_CNY)

            def invoke(self, _data, args, *, entry, fingerprint):
                assert entry == release / program["ENTRY"]
                assert args[0] == "--authorize-flash-synthetic-only" and args[3] == "--record-synthetic-b9-effects"
                trial = args[1]
                self.paid += 1
                folder = self.TRIALS / trial
                folder.mkdir()
                (folder / "contract.json").write_text(json.dumps(dict(
                    grant=trial, opening_sha256=fingerprint, live=True, cap_micro_cny=self.CASE_MICRO_CNY,
                    b9_mode="paired-flash-only")))
                peak = self.CASE_MICRO_CNY // 3
                for number in range(1, 4):
                    unit = str(number)
                    self.write(folder / f"dispatch-{number:02d}", dict(unit=unit))
                    self.write(folder / f"reserve-{number:02d}", dict(unit=unit, hold=peak))
                    self.write(folder / f"outcome-{number:02d}", dict(
                        unit=unit, hold=peak, status="terminal", http=200, completion=f"{number:064x}",
                        usage=dict(in_tok=1000, uncached=1000, cached=0, out_tok=1000)))
                money = dict(unresolved_requests=0, held_micro_cny=0, metered_estimate_micro_cny=30_000,
                             committed_micro_cny=30_000, remaining_micro_cny=self.CASE_MICRO_CNY - 30_000)
                self.write(folder / "report.json", dict(result=dict(phase="pause", b9_flash=dict(signed_replay=True)),
                    receipts=dict(status="MATCHED", matched=3, findings=[]), external_completed=3,
                    request_reservations=3, reserved_micro_cny=self.CASE_MICRO_CNY, money=money))
                return dict(status="B9_OPENING_VERIFIED", phase="pause", signed_replay=True, receipt_status="MATCHED", money=money)

            def effect_view(self, _trial):
                return {"bound_readbacks": 0}

            def save(self, name, record):
                with (self.STATE / name).open("x") as stream:
                    json.dump(record, stream)

            @staticmethod
            def read_json(path):
                return json.loads(path.read_bytes())

            @staticmethod
            def write(path, record):
                path.write_text(json.dumps(record))

            def indexed(self, folder, pattern):
                rows = {}
                for path in folder.glob(pattern):
                    row = self.read_json(path)
                    review.require(row["unit"] not in rows, "duplicate_budget_record")
                    rows[row["unit"]] = row
                return rows

        gate = Gate()
        gate.TRIALS.mkdir()
        gate.STATE.mkdir()
        raw_budget = gate.budget
        series = program["prepare"](review, gate, config, manifest, lambda path, limit=0: path.read_bytes())

        def query(verb, slot=None, data=None):
            command = verb if slot is None else f"{verb} {slot}"
            return series.dispatch(command, lambda: raw[slot] if data is None else data)

        def denied(verb, slot, reason, data=None):
            try:
                query(verb, slot, data)
            except review.Refused as error:
                assert str(error) == reason, str(error)
            else:
                raise AssertionError(reason)

        assert query("e2-next")["remaining_micro_cny"] == 1_474_560
        denied("e2-run-synthetic", "E2-01", "e2_paid_not_enabled")
        denied("e2-preflight", "E2-01", "frozen_opening_mismatch", raw["E2-01"] + b" ")
        denied("e2-receipt", "B9H-N01-1", "restricted_command")
        config["paid"] = True
        for slot in program["SLOTS"][:3]:
            assert query("e2-next")["case"] == slot
            query("e2-preflight", slot)
            gate.unresolved = 1
            denied("e2-run-synthetic", slot, "budget_unavailable")
            gate.unresolved = 0
            receipt = query("e2-run-synthetic", slot)
            assert query("e2-receipt", slot) == receipt
            denied("e2-run-synthetic", slot, "not_next_frozen_case")
        for slot in program["SLOTS"][3:]:
            denied("e2-run-synthetic", slot, "e2_case_outside_approved_prefix")
            assert query("e2-receipt", slot)["status"] == "NOT_RUN"
        final = query("e2-next")
        assert final["status"] == "AWAITING_AUTHORIZED_BUDGET" and final["next_slot"] == "E2-04"
        assert final["formal_cases"] == 18 and gate.paid == 3 and final["remaining_micro_cny"] == 0
        old = query("e2-receipt", "E2-03")
        meeting = dict(config, allocated_micro_cny=1_644_160)
        del meeting["approved_cases"]
        gate.budget = raw_budget
        series = program["prepare"](review, gate, meeting, manifest, lambda path, limit=0: path.read_bytes())
        snapshot = query("e2-next")
        assert snapshot["case"] == "E2-04" and snapshot["settled_runs"] == 3
        assert snapshot["remaining_micro_cny"] == 1_554_160
        assert snapshot["committed_micro_cny"] == 90_000 and snapshot["released_micro_cny"] == 1_384_560
        assert query("e2-receipt", "E2-03") == old
        folder = gate.TRIALS / old["trial"]
        path = folder / "outcome-01"
        authentic = path.read_bytes()
        row = gate.read_json(path)
        row["usage"]["out_tok"] = 20
        gate.write(path, row)
        blocked = query("e2-next")
        assert blocked["status"] == "AWAITING_RECONCILIATION" and blocked["held_micro_cny"] == gate.CASE_MICRO_CNY
        query("e2-preflight", "E2-04")
        denied("e2-run-synthetic", "E2-04", "budget_unavailable")
        path.write_bytes(authentic)
        query("e2-run-synthetic", "E2-04")
        after = query("e2-next")
        assert after["case"] == "E2-05" and after["committed_micro_cny"] == 120_000
        assert after["remaining_micro_cny"] == 1_524_160
        gate.other_peak = 1_100_000
        blocked = query("e2-next")
        assert blocked["status"] == "AWAITING_AUTHORIZED_BUDGET" and blocked["remaining_micro_cny"] == 424_160
        assert query("e2-receipt", "E2-18")["status"] == "NOT_RUN"
    print("PASS: frozen cases and receipts, signed usage reconciliation, continued admissions, and fail-closed budget limits")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
