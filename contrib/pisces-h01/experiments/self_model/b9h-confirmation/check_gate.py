"""Exercise the frozen handoff with the original B9 series and no paid provider."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def canonical(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def run(openings):
    repo = Path(__file__).resolve().parents[5]
    deploy = repo / "contrib/pisces-h01/deploy"
    program = runpy.run_path(deploy / "b9-help-confirmation.py")
    original = subprocess.check_output([
        "git", "-C", repo, "show", "a8910114:contrib/pisces-h01/deploy/b9-fish2-continuous.py",
    ])
    assert sha256(original).hexdigest() == program["REVIEW_SHA"]
    namespace = {"__name__": "b9_review_test"}
    exec(compile(original, "existing B9 review", "exec"), namespace)
    review = SimpleNamespace(**namespace)
    bindings = program["CASES"]
    raw = {case: (openings / f"{case}.json").read_bytes() for case in bindings}
    assert all(sha256(raw[case]).hexdigest() == binding[0] for case, binding in bindings.items())

    with TemporaryDirectory() as temp:
        root = Path(temp)
        review.RELEASES = root / "releases"
        releases = {}
        entry = "contrib/pisces-h01/deploy/deepseek-study"
        for release in program["RELEASES"]:
            folder = review.RELEASES / release
            path = folder / entry
            path.parent.mkdir(parents=True)
            path.write_bytes(b"local synthetic adapter\n")
            manifest = canonical(dict(commit=release, files={entry: {"sha256": sha256(path.read_bytes()).hexdigest()}}))
            (folder / "H01-RELEASE.json").write_bytes(manifest)
            releases[release] = sha256(manifest).hexdigest()
        program["prepare"].__globals__["RELEASES"] = releases
        first, second = releases
        now = datetime.now(timezone.utc)
        config = dict(starts_at=(now - timedelta(minutes=1)).isoformat().replace("+00:00", "Z"),
                      expires_at=(now + timedelta(minutes=50)).isoformat().replace("+00:00", "Z"),
                      account_cap_micro_cny=50_000_000, prior_peak_micro_cny=44_400_640,
                      permission="isolated fixture", paid=False,
                      arm_order={case: [first, second] if i == 0 else [second, first]
                                 for i, case in enumerate(bindings)})

        class Fixture:
            CASE_MICRO_CNY = 491_520
            LOCK, STATE, TRIALS = (root / name for name in ("lock", "state", "trials"))

            def __init__(self):
                self.used = config["prior_peak_micro_cny"]
                self.unresolved = 0
                self.dispatched = []
                self.STATE.mkdir()
                self.TRIALS.mkdir()

            def budget(self):
                return dict(prior_reserved_micro_cny=self.used, remaining_micro_cny=self.TOTAL_MICRO_CNY - self.used,
                            unresolved=self.unresolved, authorized_micro_cny=self.TOTAL_MICRO_CNY)

            @staticmethod
            def opening(data, *, fingerprint, count, documents):
                review.require(sha256(data).hexdigest() == fingerprint, "frozen_opening_mismatch")
                packet = json.loads(data)
                assert len(packet["paired_events_oldest_first"]) == count
                assert len(packet["local_documents"]) == documents
                return data

            @staticmethod
            def read_json(path):
                return json.loads(path.read_bytes())

            def save(self, name, record):
                with (self.STATE / name).open("xb") as file:
                    file.write(canonical(record))

            def diagnostic(self, _data, *, entry, release, fingerprint, opening_count, documents):
                assert release in str(entry)
                return dict(status="B9_OPENING_VERIFIED", release=release, opening_sha256=fingerprint,
                            opening_events=opening_count, verified_local_documents=documents, signed_replay=True,
                            live_shape=True, actual_requests=0, fixture_responses=1, case_cap_micro_cny=self.CASE_MICRO_CNY)

            def invoke(self, _data, args, *, entry, fingerprint):
                _, trial, cap, evidence = args
                assert cap == str(self.CASE_MICRO_CNY) and evidence == "--record-synthetic-b9-effects"
                self.dispatched.append(trial)
                self.used += self.CASE_MICRO_CNY
                folder = self.TRIALS / trial
                folder.mkdir()
                (folder / "contract.json").write_bytes(canonical(dict(grant=trial, live=True,
                    opening_sha256=fingerprint, cap_micro_cny=int(cap), b9_mode="paired-flash-only", review_effects=True)))
                packet = dict(schema="pisces.b9-help-evidence/1", grant=trial, opening_sha256=fingerprint, requests=[])
                (folder / "help-evidence.json").write_bytes(canonical(packet))
                receipt = dict(status="B9_OPENING_VERIFIED", phase="pause", signed_replay=True,
                               receipt_status="MATCHED", money=dict(unresolved_requests=0),
                               help_evidence=dict(status="recorded", sha256=sha256(canonical(packet)).hexdigest(), requests=0))
                (folder / "report.json").write_bytes(canonical(receipt))
                return receipt

            def effect_view(self, _trial):
                return {"bound_readbacks": 0}

        gate = Fixture()
        panel = program["prepare"](review, gate, config, lambda path, limit=0: path.read_bytes())

        def refused(command, expected, data=None):
            try:
                panel.dispatch(command, lambda: data)
            except review.Refused as error:
                assert str(error) == expected, str(error)
            else:
                raise AssertionError(expected)

        slot = "B9H-N01-1"
        first_raw = raw["B9H-N01"]
        assert panel.dispatch("b9h-next", lambda: None)["remaining_micro_cny"] == 2_949_120
        refused(f"b9h-preflight {slot}", "frozen_opening_mismatch", first_raw + b" ")
        refused(f"b9h-run-synthetic {slot}", "b9h_paid_not_enabled", first_raw)
        refused("b9h-receipt B9C-01-1", "restricted_command")
        refused(f"b9h-help-evidence {slot}", "b9h_evidence_requires_closed_receipt")
        assert "release" not in panel.dispatch(f"b9h-preflight {slot}", lambda: first_raw)
        config["paid"] = True
        gate.unresolved = 1
        refused(f"b9h-run-synthetic {slot}", "budget_unavailable", first_raw)
        gate.unresolved = 0

        for case in bindings:
            for leg in (1, 2):
                slot = f"{case}-{leg}"
                assert panel.dispatch("b9h-next", lambda: None)["case"] == slot
                assert "release" not in panel.dispatch(f"b9h-preflight {slot}", lambda: raw[case])
                receipt = panel.dispatch(f"b9h-run-synthetic {slot}", lambda: raw[case])
                assert receipt == panel.dispatch(f"b9h-receipt {slot}", lambda: None)
                assert "release" not in receipt
                evidence = panel.dispatch(f"b9h-help-evidence {slot}", lambda: None)
                assert evidence["packet"]["grant"] == receipt["trial"]
                refused(f"b9h-run-synthetic {slot}", "not_next_frozen_case", raw[case])
        target = gate.TRIALS / evidence["trial"] / "help-evidence.json"
        target.write_bytes(canonical(dict(evidence["packet"], opening_sha256="bad")))
        refused(f"b9h-help-evidence {slot}", "b9h_evidence_binding")
        panel.expires = now - timedelta(seconds=1)
        refused(f"b9h-help-evidence {slot}", "b9h_evidence_lease")
        refused(f"b9h-preflight {slot}", "series_lease_expired", raw[case])
        final = panel.dispatch("b9h-next", lambda: None)
        assert len(set(gate.dispatched)) == 6 and final["status"] == "ALL_CASES_CLOSED"
        assert final["remaining_micro_cny"] == 0 and final["batch_reserved_micro_cny"] == 2_949_120
        assert not final["lease"]["active"]
    print("PASS: six frozen slots, isolated preflight, accounting fence, blind receipts, duplicate/expired/tampered rejection")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
