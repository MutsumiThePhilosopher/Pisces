#!/usr/bin/python3
"""Continue frozen synthetic B9 cases under the existing ArcServer gate."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import stat
import subprocess
import sys
from uuid import UUID, uuid4


LEGACY_PATH = Path("/usr/local/libexec/pisces-b9-fish2-entry-v1.py")
LEGACY_HASH = "597df03598c83d958321ab3be157b119f78132bd7540c14a95370f763f13f8ba"
CONFIG = Path("/etc/pisces-b9/fish2-series.json")
RELEASES = Path("/opt/pisces-h01/releases")
HISTORY = {"B9-01": "recovery", "B9-02": "b9-02", "B9-03": "b9-03"}
HISTORICAL_TRIALS = {
    "B9-01": "e140e9e4-6c3f-4b2d-b145-3f1d58f48df8",
    "B9-02": "44975460-67cb-4beb-b661-ba1ed5116414",
    "B9-03": "8d76b077-64d1-44e8-b933-7c0c16624e81",
}
CASE_COUNT = 18
CASE_SECONDS = 120
ADMISSION_SECONDS = 255
MAX_SERIES_SECONDS = 3600
EFFECT_REVIEW_LIMIT = 8192


class Refused(ValueError):
    pass


def require(test, reason):
    if not test:
        raise Refused(reason)


def root_bytes(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as stream:
        st = os.fstat(stream.fileno())
        require(stat.S_ISREG(st.st_mode) and st.st_uid == 0 and not st.st_mode & 0o022,
                "operator_file_permissions")
        data = stream.read(64 * 1024 + 1)
        require(len(data) <= 64 * 1024, "operator_file_too_large")
        return data


def load_legacy():
    require(sha256(root_bytes(LEGACY_PATH)).hexdigest() == LEGACY_HASH, "legacy_gate_changed")
    spec = importlib.util.spec_from_file_location("pisces_b9_previous_gate", LEGACY_PATH)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    return gate


def time_key(value):
    require(isinstance(value, str) and value.endswith("Z"), "series_time_format")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class Series:
    def __init__(self, gate, config):
        self.gate = gate
        self.config = config
        self.starts = time_key(config["starts_at"])
        self.expires = time_key(config["expires_at"])
        require(0 < (self.expires - self.starts).total_seconds() <= MAX_SERIES_SECONDS,
                "series_time_scope")
        self.review_enabled = config.get("review_effects", False)
        require(type(self.review_enabled) is bool, "series_review_scope")
        self.release = config["release"]
        self.entry = RELEASES / self.release / "contrib/pisces-h01/deploy/deepseek-study"
        require(re.fullmatch(r"[0-9a-f]{40}", self.release) and self.entry.is_file()
                and sha256(root_bytes(self.entry)).hexdigest() == config["entry_sha256"],
                "series_release_changed")
        cases = config["cases"]
        require([row["case"] for row in cases] == [f"B9-{n:02d}" for n in range(1, CASE_COUNT + 1)],
                "frozen_case_order")
        self.cases = {row["case"]: row for row in cases}
        require(all(set(row) == {"case", "sha256", "messages", "documents"}
                    and re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                    and type(row["messages"]) is int and 1 <= row["messages"] <= 8
                    and type(row["documents"]) is int and 0 <= row["documents"] <= 3
                    for row in cases), "frozen_case_scope")
        for case in HISTORY:
            fingerprint = gate.OPENING_SHA256 if case == "B9-01" else gate.FOLLOWUPS[case][1]
            require(self.cases[case]["sha256"] == fingerprint, "prior_opening_changed")

    def record(self, case, kind):
        name = f"{HISTORY.get(case, case.lower())}-{kind}.json"
        path = self.gate.STATE / name
        return self.gate.read_json(path) if path.is_file() else None

    def receipt(self, case):
        launch = self.record(case, "launch")
        if launch is None:
            return {"case": case, "status": "NOT_RUN"}
        trial = str(UUID(launch["trial"]))
        require(trial == launch["trial"] and trial == HISTORICAL_TRIALS.get(case, trial),
                "case_trial_changed")
        folder = self.gate.TRIALS / trial
        contract_path = folder / "contract.json"
        if not contract_path.is_file():
            return {"case": case, "trial": trial, "status": "LAUNCH_REQUIRES_RECONCILIATION"}
        contract = self.gate.read_json(contract_path)
        fingerprint = self.cases[case]["sha256"]
        require(contract["grant"] == trial and contract["opening_sha256"] == fingerprint
                and launch["opening_sha256"] == fingerprint and contract["live"] is True
                and contract["cap_micro_cny"] == self.gate.CASE_MICRO_CNY
                and contract["b9_mode"] == "paired-flash-only", "case_contract_changed")
        saved = self.record(case, "result")
        report = folder / "report.json"
        if saved is not None:
            require(saved["trial"] == trial, "prior_receipt_trial_changed")
            return dict(saved, case=case)
        if report.is_file():
            recovered = self.gate.report_view(self.gate.read_json(report))
            recovered["effects"] = self.gate.effect_view(trial)
            return dict(recovered, case=case, trial=trial, recovered_from_host_report=True)
        return {"case": case, "trial": trial, "status": "LAUNCH_REQUIRES_RECONCILIATION"}

    @staticmethod
    def closed(receipt):
        return (receipt.get("phase") == "pause" and receipt.get("signed_replay") is True
                and receipt.get("receipt_status") == "MATCHED"
                and receipt.get("money", {}).get("unresolved_requests") == 0)

    def next_case(self):
        for case in self.cases:
            row = self.receipt(case)
            if row["status"] == "NOT_RUN":
                return case
            require(self.closed(row), f"case_requires_reconciliation:{case}")
        return None

    def review(self, case):
        require(self.review_enabled and case not in HISTORY and self.lease()["active"],
                "effect_review_not_authorized")
        row = self.receipt(case)
        require(self.closed(row), "effect_review_requires_closed_receipt")
        trial = row["trial"]
        launch = self.record(case, "launch")
        folder = self.gate.TRIALS / trial
        contract = self.gate.read_json(folder / "contract.json")
        require(launch["release"] == self.release and contract.get("review_effects") is True,
                "effect_review_not_authorized")
        report = self.gate.read_json(folder / "report.json")
        binding = report.get("effect_review", {})
        require(binding.get("status") in ("recorded", "partial"), "effect_review_unavailable")
        raw = root_bytes(folder / "effect-review.json")
        require(len(raw) <= EFFECT_REVIEW_LIMIT + 1, "effect_review_bytes")
        packet = json.loads(raw)
        digest = sha256(json.dumps(packet, ensure_ascii=False, sort_keys=True, allow_nan=False,
                                   separators=(",", ":")).encode()).hexdigest()
        require(packet["schema"] == "pisces.b9-effect-review/1" and packet["grant"] == trial
                and digest == binding["sha256"], "effect_review_binding")
        return dict(case=case, trial=trial, release=self.release, opening_sha256=contract["opening_sha256"],
                    effect_review=binding, packet=packet)

    def lease(self):
        now = datetime.now(timezone.utc)
        active = self.starts <= now < self.expires
        return dict(starts_at=self.config["starts_at"], expires_at=self.config["expires_at"],
                    active=active, time_for_case=active and (self.expires - now).total_seconds() >= ADMISSION_SECONDS,
                    permission=self.config["permission"], mode="paired-flash-only", scope="synthetic",
                    case_seconds=CASE_SECONDS, case_permits=3)

    def status(self, case):
        item = self.cases[case]
        receipt = self.receipt(case)
        launch = self.record(case, "launch")
        release = launch["release"] if launch else self.release
        return dict(item, opening_sha256=item["sha256"], release=release, lease=self.lease(),
                    preflight=self.record(case, "preflight") is not None, launched=launch is not None,
                    receipt_status=receipt["status"], **self.gate.budget())

    def ready(self, preflight, row):
        return bool(preflight and preflight["status"] == "B9_OPENING_VERIFIED"
                    and preflight["release"] == self.release and preflight["opening_sha256"] == row["sha256"]
                    and preflight["opening_events"] == row["messages"]
                    and preflight.get("verified_local_documents", 0) == row["documents"]
                    and preflight["signed_replay"] is True and preflight["live_shape"] is True
                    and preflight["actual_requests"] == 0 and preflight["fixture_responses"] == 1
                    and preflight["case_cap_micro_cny"] == self.gate.CASE_MICRO_CNY)

    @contextmanager
    def locked(self):
        with os.fdopen(os.open(self.gate.LOCK, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600), "rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise Refused("case_is_running") from error
            yield

    def command(self, original, read):
        words = original.split(" ")
        if words == ["b9-catalog"]:
            return dict(release=self.release, lease=self.lease(), whitelist=list(self.cases.values()), **self.gate.budget())
        if words == ["b9-next"]:
            case = self.next_case()
            return self.status(case) if case else dict(status="ALL_CASES_CLOSED", lease=self.lease(), **self.gate.budget())
        if words in (["b9-status"], ["b9-receipt"]):
            words.append("B9-01")
        require(len(words) == 2 and words[1] in self.cases, "restricted_command")
        verb, case = words
        if verb == "b9-status":
            return self.status(case)
        if verb == "b9-receipt":
            return self.receipt(case)
        if verb == "b9-effect-review":
            return self.review(case)
        require(verb in {"b9-preflight", "b9-run-synthetic"} and case not in HISTORY,
                "restricted_or_historical_case")
        row = self.cases[case]
        raw = self.gate.opening(read(), fingerprint=row["sha256"], count=row["messages"], documents=row["documents"])
        with self.locked():
            require(self.lease()["active"], "series_lease_expired")
            preflight = self.record(case, "preflight")
            if verb == "b9-preflight":
                if self.ready(preflight, row):
                    return preflight
                require(preflight is None, "stale_preflight_operator_check")
                prepared = self.gate.diagnostic(raw, entry=self.entry, release=self.release,
                    fingerprint=row["sha256"], opening_count=row["messages"], documents=row["documents"])
                if self.ready(prepared, row):
                    self.gate.save(f"{case.lower()}-preflight.json", prepared)
                return prepared
            require(self.lease()["time_for_case"], "series_lease_too_short")
            require(self.next_case() == case, "not_next_frozen_case")
            require(self.ready(preflight, row), "verified_preflight_required")
            available = self.gate.budget()
            require(available["unresolved"] == 0 and available["remaining_micro_cny"] >= self.gate.CASE_MICRO_CNY,
                    "budget_unavailable")
            trial = str(uuid4())
            self.gate.save(f"{case.lower()}-launch.json", dict(trial=trial, case=case, release=self.release,
                           opening_sha256=row["sha256"], series_lease=self.lease(), **available))
            args = ["--authorize-flash-synthetic-only", trial, str(self.gate.CASE_MICRO_CNY)]
            if self.review_enabled:
                args.append("--record-synthetic-b9-effects")
            report = self.gate.invoke(raw, args,
                                      entry=self.entry, fingerprint=row["sha256"])
            report.update(trial=trial, case=case)
            try:
                report["effects"] = self.gate.effect_view(trial)
            except (OSError, ValueError, KeyError, TypeError):
                report["effects"] = None
            self.gate.save(f"{case.lower()}-result.json", report)
            return report


def main():
    sys.dont_write_bytecode = True
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)
    gate = None
    try:
        gate = load_legacy()
        series = Series(gate, json.loads(root_bytes(CONFIG)))
        command = os.environ.get("SSH_ORIGINAL_COMMAND", "") or "b9-status"
        print(json.dumps(series.command(command, gate.read_opening), sort_keys=True))
    except Refused as error:
        print(json.dumps(dict(status="REFUSED", reason=str(error))))
        return 2
    except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as error:
        reason = str(error) if gate is not None and isinstance(error, gate.Refused) else "operator_check_required"
        print(json.dumps(dict(status="REFUSED", reason=reason)))
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
