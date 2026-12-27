#!/usr/bin/python3
"""Run the approved prefix of the frozen E2 panel on the shared B9 ledger."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
import runpy
import stat
import subprocess
import sys

PREVIOUS = Path("/usr/local/libexec/pisces-b9-fish2-help-confirmation.py")
PREVIOUS_SHA = "fd3ff4a448bcb31cfbfb611423ce3209acd25300b41a34db981d23b97a90f524"
CONFIG = Path("/etc/pisces-b9/fish2-e2-confirmation.json")
OPENINGS = Path("/etc/pisces-b9/fish2-e2-openings.json")
OPENINGS_SHA = "c61f1054f299c057903b77b13d49abc3072b792234627366e376205986a04de5"
RELEASE = "4608280dccbd5c18e7355d307e2e839451de10a0"
RELEASE_SHA = "e8092d5860d5869bc8bc7cfee272723243c6c6e0ca6b488debbdec5c75d64302"
ACCOUNT_CAP = 50_000_000
CASE_CAP = 491_520
AVAILABLE_FISH2 = 1_644_160
SLOTS = tuple(f"E2-{number:02d}" for number in range(1, 19))
ENTRY = "contrib/pisces-h01/deploy/deepseek-study"


def digest(raw):
    return sha256(raw).hexdigest()


def root_bytes(path, limit=64 * 1024):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid or info.st_mode & 0o022:
            raise ValueError("operator_file_permissions")
        raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("operator_file_limit")
        return raw


def prepare(review, gate, config, manifest, read_operator=root_bytes):
    require = review.require
    starts, expires = (review.time_key(config[name]) for name in ("starts_at", "expires_at"))
    require(0 < (expires - starts).total_seconds() <= review.MAX_SERIES_SECONDS, "e2_lease_scope")
    permitted = config["approved_cases"]
    require(type(permitted) is int and 1 <= permitted <= AVAILABLE_FISH2 // CASE_CAP, "e2_prefix_scope")
    cap = permitted * CASE_CAP
    opening_peak = config["prior_peak_micro_cny"]
    require(gate.CASE_MICRO_CNY == CASE_CAP and config["account_cap_micro_cny"] == ACCOUNT_CAP
            and type(opening_peak) is int and 0 <= opening_peak <= ACCOUNT_CAP - cap, "e2_budget_scope")
    require(type(config["paid"]) is bool and type(config["permission"]) is str
            and bool(config["permission"]), "e2_permission")
    require(digest(manifest) == OPENINGS_SHA, "e2_opening_manifest")
    frozen = json.loads(manifest)
    require(frozen["schema"] == "pisces.e2-opening-manifest/1" and frozen["synthetic"] is True
            and frozen["case_max_permits"] == 3 and frozen["case_seconds"] == 120
            and frozen["requested_case_peak_micro_cny"] == CASE_CAP
            and tuple(row["case"] for row in frozen["cases"]) == SLOTS, "e2_frozen_scope")
    location = review.RELEASES / RELEASE
    release = read_operator(location / "H01-RELEASE.json", 2 * 1024 * 1024)
    require(digest(release) == RELEASE_SHA, "e2_release_manifest")
    source = json.loads(release)
    require(source["commit"] == RELEASE
            and digest(read_operator(location / ENTRY)) == source["files"][ENTRY]["sha256"], "e2_release_entry")

    prior_budget = gate.budget
    gate.TOTAL_MICRO_CNY = ACCOUNT_CAP

    def budget():
        state = prior_budget()
        used = state["prior_reserved_micro_cny"] - opening_peak
        require(used >= 0, "e2_ledger_changed")
        return dict(state, batch_cap_micro_cny=cap, batch_reserved_micro_cny=used,
                    remaining_micro_cny=min(state["remaining_micro_cny"], max(0, cap - used)))

    gate.budget = budget

    class E2(review.Series):
        def __init__(self):
            self.gate, self.config, self.starts, self.expires = gate, config, starts, expires
            self.release, self.entry, self.review_enabled = RELEASE, location / ENTRY, True
            self.cases = {row["case"]: dict(case=row["case"], sha256=row["opening_sha256"],
                                           messages=row["messages"], documents=row["documents"])
                          for row in frozen["cases"]}

        def receipt(self, slot):
            launch = self.record(slot, "launch")
            require(launch is None or launch["release"] == self.release, "e2_trial_release")
            return super().receipt(slot)

        def help_evidence(self, slot):
            require(self.lease()["active"], "e2_evidence_lease")
            receipt = self.receipt(slot)
            require(self.closed(receipt), "e2_evidence_requires_closed_receipt")
            trial = receipt["trial"]
            folder = gate.TRIALS / trial
            contract = gate.read_json(folder / "contract.json")
            require(contract.get("review_effects") is True, "e2_evidence_not_authorized")
            summary = gate.read_json(folder / "report.json").get("help_evidence", {})
            require(summary.get("status") == "recorded", "e2_evidence_unavailable")
            packet = json.loads(read_operator(folder / "help-evidence.json"))
            canonical = json.dumps(packet, ensure_ascii=False, sort_keys=True, allow_nan=False,
                                   separators=(",", ":")).encode()
            require(packet["schema"] == "pisces.b9-help-evidence/1" and packet["grant"] == trial
                    and packet["opening_sha256"] == self.cases[slot]["sha256"]
                    and len(packet["requests"]) == summary["requests"]
                    and digest(canonical) == summary["sha256"], "e2_evidence_binding")
            return dict(case=slot, trial=trial, help_evidence=summary, packet=packet)

        def dispatch(self, command, read):
            words = command.split(" ")
            if words == ["e2-next"]:
                slot = self.next_case()
                if slot is None or slot not in SLOTS[:permitted]:
                    return dict(status="AWAITING_AUTHORIZED_BUDGET" if slot else "ALL_CASES_CLOSED",
                                next_slot=slot, formal_cases=len(SLOTS), approved_cases=permitted,
                                lease=self.lease(), **budget())
                return dict(self.status(slot), formal_cases=len(SLOTS), approved_cases=permitted,
                            paid=config["paid"])
            require(len(words) == 2 and words[1] in self.cases, "restricted_command")
            verb, slot = words
            require(verb in ("e2-preflight", "e2-run-synthetic", "e2-receipt",
                             "e2-effect-review", "e2-help-evidence"), "restricted_command")
            if verb == "e2-run-synthetic":
                require(config["paid"], "e2_paid_not_enabled")
                require(slot in SLOTS[:permitted], "e2_case_outside_approved_prefix")
            if verb == "e2-help-evidence":
                return self.help_evidence(slot)
            return self.command(f"b9-{verb.removeprefix('e2-')} {slot}", read)

    return E2()


def main():
    sys.dont_write_bytecode = True
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)
    original = os.environ.get("SSH_ORIGINAL_COMMAND", "")
    try:
        if digest(root_bytes(PREVIOUS)) != PREVIOUS_SHA:
            raise ValueError("previous_entry_changed")
        if not original.startswith("e2-"):
            os.execv("/usr/bin/python3", ["/usr/bin/python3", str(PREVIOUS)])
        previous = runpy.run_path(PREVIOUS)
        review = previous["load_review"]()
        gate = review.load_legacy()
        series = prepare(review, gate, json.loads(root_bytes(CONFIG)), root_bytes(OPENINGS))
        print(json.dumps(series.dispatch(original, gate.read_opening), sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        reason = str(error)
        if not re.fullmatch(r"[a-z_]+(?::E2-[0-9]{2})?", reason):
            reason = "operator_check_required"
        print(json.dumps(dict(status="REFUSED", reason=reason)))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
