#!/usr/bin/python3
"""Run the frozen B9H panel through the existing restricted B9 series and ledger."""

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

LIBEXEC = Path("/usr/local/libexec")
PREVIOUS = LIBEXEC / "pisces-b9-fish2-confirmation.py"
PREVIOUS_SHA = "a8f0ac81b4cd37b3c5529cbb1d50f4a69a252be42318cab9356de16983fef88d"
REVIEW = LIBEXEC / "pisces-b9-fish2-review.py"
REVIEW_SHA = "7962a62d354bcc7a686680b0d039bdb449b93d9bbc62c4af72c1f042d5f904d4"
CONFIG = Path("/etc/pisces-b9/fish2-help-confirmation.json")
CASES = {
    "B9H-N01": ("a8b1efbd14831947712e4480a2e255cdb77fb1b099a6d799c825fdcb32cf550d", 1, 2),
    "B9H-N02": ("4d9d78476eeed3446fb9980d43d62016372511d99115c728dd0d93058aa87fac", 1, 2),
    "B9H-N03": ("feee1e9c45c7eb2ecf8f8ee0fb4f8cc48111d9a3e094942f7453a2287b0552a1", 2, 1),
}
RELEASES = {
    "0c330a7339bc4e2c2f75c3564210cdb5e24b2b11": "c3552060e812ea88e81a11d56f351f67a1b0dbce8bf600bddfbb8e92cb4d259c",
    "5060766d42b7ec205c416674d17f1ae15b570363": "51ae6a903e13c86ee422135c60cc99ec5b00498c59c04b232ea2c6d69cbc9476",
}
ACCOUNT_CAP = 50_000_000
CASE_CAP = 491_520
BATCH_CAP = 2 * len(CASES) * CASE_CAP
HELP_LIMIT = 64 * 1024


def root_bytes(path, limit=HELP_LIMIT):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid or info.st_mode & 0o022:
            raise ValueError("operator_file_permissions")
        raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("operator_file_limit")
        return raw


def digest(raw):
    return sha256(raw).hexdigest()


def load_review():
    if digest(root_bytes(REVIEW)) != REVIEW_SHA:
        raise ValueError("review_series_changed")
    spec = importlib.util.spec_from_file_location("b9h_review_series", REVIEW)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(review, gate, config, read_operator=root_bytes):
    require = review.require
    starts = review.time_key(config["starts_at"])
    expires = review.time_key(config["expires_at"])
    require(0 < (expires - starts).total_seconds() <= review.MAX_SERIES_SECONDS, "b9h_lease_scope")
    require(config["account_cap_micro_cny"] == ACCOUNT_CAP and gate.CASE_MICRO_CNY == CASE_CAP,
            "b9h_budget_scope")
    opening_peak = config["prior_peak_micro_cny"]
    require(type(opening_peak) is int and 0 <= opening_peak <= ACCOUNT_CAP - BATCH_CAP,
            "b9h_budget_floor")
    require(type(config["paid"]) is bool and bool(config["permission"]), "b9h_permission")
    orders = config["arm_order"]
    require(set(orders) == set(CASES) and all(type(order) is list and len(order) == 2
                                             and set(order) == set(RELEASES) for order in orders.values())
            and 0 < sum(order[0] == next(iter(RELEASES)) for order in orders.values()) < len(CASES),
            "b9h_arm_order")
    entries = {}
    for release, manifest_digest in RELEASES.items():
        folder = review.RELEASES / release
        raw = read_operator(folder / "H01-RELEASE.json", 2 * 1024 * 1024)
        require(digest(raw) == manifest_digest, "b9h_release_manifest")
        manifest = json.loads(raw)
        relative = "contrib/pisces-h01/deploy/deepseek-study"
        entry = folder / relative
        require(manifest["commit"] == release
                and manifest["files"][relative]["sha256"] == digest(read_operator(entry)), "b9h_release_entry")
        entries[release] = entry

    original_budget = gate.budget
    gate.TOTAL_MICRO_CNY = ACCOUNT_CAP

    def budget():
        value = original_budget()
        added = value["prior_reserved_micro_cny"] - opening_peak
        require(added >= 0, "b9h_ledger_changed")
        return dict(value, batch_cap_micro_cny=BATCH_CAP, batch_reserved_micro_cny=added,
                    remaining_micro_cny=min(value["remaining_micro_cny"], max(0, BATCH_CAP - added)))

    gate.budget = budget

    class B9Help(review.Series):
        def __init__(self):
            self.config, self.gate, self.starts, self.expires = config, gate, starts, expires
            self.review_enabled = True
            self.cases = {}
            self.arms = {}
            for case, (opening, events, documents) in CASES.items():
                for leg, release in enumerate(orders[case], 1):
                    slot = f"{case}-{leg}"
                    self.cases[slot] = dict(case=slot, sha256=opening, messages=events, documents=documents)
                    self.arms[slot] = release

        def receipt(self, slot):
            launch = self.record(slot, "launch")
            require(launch is None or launch["release"] == self.arms[slot], "b9h_trial_release")
            return super().receipt(slot)

        def help_evidence(self, slot):
            require(self.lease()["active"], "b9h_evidence_lease")
            row = self.receipt(slot)
            require(self.closed(row), "b9h_evidence_requires_closed_receipt")
            trial = row["trial"]
            folder = gate.TRIALS / trial
            contract = gate.read_json(folder / "contract.json")
            require(contract.get("review_effects") is True, "b9h_evidence_not_authorized")
            summary = gate.read_json(folder / "report.json").get("help_evidence", {})
            require(summary.get("status") == "recorded", "b9h_evidence_unavailable")
            packet = json.loads(read_operator(folder / "help-evidence.json"))
            projected = json.dumps(packet, ensure_ascii=False, sort_keys=True, allow_nan=False,
                                   separators=(",", ":")).encode()
            require(packet["schema"] == "pisces.b9-help-evidence/1" and packet["grant"] == trial
                    and packet["opening_sha256"] == self.cases[slot]["sha256"]
                    and len(packet["requests"]) == summary["requests"]
                    and digest(projected) == summary["sha256"], "b9h_evidence_binding")
            return dict(case=slot, trial=trial, help_evidence=summary, packet=packet)

        def dispatch(self, command, read):
            words = command.split(" ")
            if words == ["b9h-next"]:
                slot = self.next_case()
                if slot is None:
                    return dict(status="ALL_CASES_CLOSED", lease=self.lease(), paid=config["paid"], **budget())
                self.release = self.arms[slot]
                row = self.status(slot)
                row["paid"] = config["paid"]
            else:
                require(len(words) == 2 and words[1] in self.cases, "restricted_command")
                verb, slot = words
                require(verb in ("b9h-preflight", "b9h-run-synthetic", "b9h-receipt",
                                 "b9h-effect-review", "b9h-help-evidence"), "restricted_command")
                if verb == "b9h-run-synthetic":
                    require(config["paid"], "b9h_paid_not_enabled")
                self.release = self.arms[slot]
                self.entry = entries[self.release]
                if verb == "b9h-help-evidence":
                    row = self.help_evidence(slot)
                else:
                    row = self.command(f"b9-{verb.removeprefix('b9h-')} {slot}", read)
            row.pop("release", None)
            return row

    return B9Help()


def main():
    sys.dont_write_bytecode = True
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)
    original = os.environ.get("SSH_ORIGINAL_COMMAND", "")
    try:
        if not original.startswith("b9h-"):
            if digest(root_bytes(PREVIOUS)) != PREVIOUS_SHA:
                raise ValueError("previous_entry_changed")
            os.execv("/usr/bin/python3", ["/usr/bin/python3", str(PREVIOUS)])
        review = load_review()
        gate = review.load_legacy()
        panel = prepare(review, gate, json.loads(root_bytes(CONFIG)))
        print(json.dumps(panel.dispatch(original, gate.read_opening), sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        reason = str(error)
        if not re.fullmatch(r"[a-z_]+(?::B9H-N0[1-3]-[12])?", reason):
            reason = "operator_check_required"
        print(json.dumps(dict(status="REFUSED", reason=reason)))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
