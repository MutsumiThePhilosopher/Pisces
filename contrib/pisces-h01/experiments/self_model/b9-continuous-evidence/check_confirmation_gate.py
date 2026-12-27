"""Exercise the paired forced command with a zero-cost test gateway."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def main(series_path):
    contrib = Path(__file__).resolve().parents[3]
    program = runpy.run_path(contrib / "deploy/b9-confirmation.py")
    series = SimpleNamespace(**runpy.run_path(series_path))
    # Series method globals are shared with its exported class in this script.
    original_globals = series.Series.__init__.__globals__
    setup_globals = program["prepare"].__globals__
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "trials").mkdir()
        (root / "state").mkdir()
        entries = {}
        original_globals["RELEASES"] = series.RELEASES = root / "release"
        for release in program["RELEASES"]:
            folder = series.RELEASES / release
            relative = "contrib/pisces-h01/deploy/deepseek-study"
            entry = folder / relative
            entry.parent.mkdir(parents=True)
            entry.write_bytes(b"synthetic executable fixture\n")
            raw = json.dumps(dict(commit=release, files={relative: {"sha256": sha256(entry.read_bytes()).hexdigest()}})).encode()
            (folder / "H01-RELEASE.json").write_bytes(raw)
            entries[release] = sha256(raw).hexdigest()
        setup_globals["root_bytes"] = lambda path, limit=0: path.read_bytes()
        setup_globals["RELEASES"] = entries
        base, changed = tuple(entries)
        openings = {case: json.dumps(dict(goal="", local_documents=[], paired_events_oldest_first=[
            dict(sequence=1, source="fixture", ref=case, text="Synthetic receipt test")])).encode()
                    for case in program["CASES"]}
        frozen = [dict(case=case, sha256=sha256(raw).hexdigest()) for case, raw in openings.items()]
        setup_globals["FROZEN_SHA"] = sha256((json.dumps(frozen, indent=2) + "\n").encode()).hexdigest()
        now = datetime.now(timezone.utc)
        config = dict(starts_at=(now - timedelta(minutes=1)).isoformat().replace("+00:00", "Z"),
                      expires_at=(now + timedelta(minutes=55)).isoformat().replace("+00:00", "Z"),
                      permission="synthetic fixture", account_cap_micro_cny=50_000_000,
                      prior_peak_micro_cny=38_993_920, frozen_cases=frozen,
                      arm_order={case: [base, changed] if i < 3 else [changed, base]
                                 for i, case in enumerate(openings)})

        class Gate:
            CASE_MICRO_CNY = 491_520
            MAX_OPENING_BYTES = 32 * 1024
            LOCK = root / "lock"
            STATE = root / "state"
            TRIALS = root / "trials"
            invoked = []
            used = config["prior_peak_micro_cny"]

            def budget(self):
                return dict(prior_reserved_micro_cny=self.used, remaining_micro_cny=self.TOTAL_MICRO_CNY-self.used,
                            unresolved=0, authorized_micro_cny=self.TOTAL_MICRO_CNY)

            def opening(self, raw, *, fingerprint, count, documents):
                assert sha256(raw).hexdigest() == fingerprint and (count, documents) == (1, 0)
                return raw

            @staticmethod
            def read_json(path):
                return json.loads(path.read_bytes())

            def save(self, name, record):
                with (self.STATE / name).open("x") as stream:
                    json.dump(record, stream)

            def diagnostic(self, raw, *, entry, release, fingerprint, opening_count, documents):
                assert release in str(entry)
                return dict(status="B9_OPENING_VERIFIED", release=release, opening_sha256=fingerprint,
                            opening_events=opening_count, signed_replay=True, live_shape=True,
                            actual_requests=0, fixture_responses=1, case_cap_micro_cny=self.CASE_MICRO_CNY)

            def invoke(self, raw, args, *, entry, fingerprint):
                _, trial, cap, review = args
                assert review == "--record-synthetic-b9-effects" and int(cap) == self.CASE_MICRO_CNY
                self.invoked.append(entry.parents[3].name)
                self.used += self.CASE_MICRO_CNY
                folder = self.TRIALS / trial
                folder.mkdir()
                (folder / "contract.json").write_text(json.dumps(dict(grant=trial, opening_sha256=fingerprint,
                    live=True, cap_micro_cny=int(cap), b9_mode="paired-flash-only")))
                return dict(status="B9_OPENING_VERIFIED", phase="pause", signed_replay=True,
                            receipt_status="MATCHED", money=dict(unresolved_requests=0))

            def effect_view(self, _trial):
                return {"bound_readbacks": 0}

        gate = Gate()
        runner = program["prepare"](series, gate, config)

        def command(verb, slot=None, raw=None):
            return runner.request(verb if slot is None else f"{verb} {slot}", lambda: raw)

        def denied(verb, slot, reason, raw=None):
            try:
                command(verb, slot, raw)
            except series.Refused as error:
                assert str(error) == reason, str(error)
            else:
                raise AssertionError(reason)

        assert command("b9c-next")["remaining_micro_cny"] == 5_898_240
        denied("b9c-receipt", "B9-01", "restricted_command")
        opening = openings["B9C-01"]
        denied("b9c-preflight", "B9C-01-1", "frozen_opening_mismatch", opening + b" ")
        denied("b9c-run-synthetic", "B9C-01-1", "verified_preflight_required", opening)
        command("b9c-preflight", "B9C-01-2", opening)
        denied("b9c-run-synthetic", "B9C-01-2", "not_next_frozen_case", opening)
        for case, raw in openings.items():
            for leg in (1, 2):
                slot = f"{case}-{leg}"
                assert command("b9c-next")["case"] == slot
                assert "release" not in command("b9c-preflight", slot, raw)
                opened = command("b9c-run-synthetic", slot, raw)
                assert "release" not in opened and opened == command("b9c-receipt", slot)
                denied("b9c-run-synthetic", slot, "not_next_frozen_case", raw)
        assert gate.invoked == [release for order in config["arm_order"].values() for release in order]
        final = command("b9c-next")
        assert final["status"] == "ALL_CASES_CLOSED" and final["remaining_micro_cny"] == 0
        assert final["batch_reserved_micro_cny"] == 5_898_240
    print("Frozen digest, arm joins, confirmation-only budget, origin scope and 12 unique simulated trial admissions verified.")


if __name__ == "__main__":
    main(sys.argv[1])
