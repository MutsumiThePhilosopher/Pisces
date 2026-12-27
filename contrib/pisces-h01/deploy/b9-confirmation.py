#!/usr/bin/python3
"""Add an explicitly leased paired confirmation to the existing forced B9 command."""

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
ORIGINAL = LIBEXEC / "pisces-b9-fish2-original.py"
ORIGINAL_SHA = "3eaafdf304ce80892b40efe42c9413781871ce7e2bd459c40aa311768f937c32"
SERIES = LIBEXEC / "pisces-b9-fish2-review.py"
SERIES_SHA = "7962a62d354bcc7a686680b0d039bdb449b93d9bbc62c4af72c1f042d5f904d4"
CONFIG = Path("/etc/pisces-b9/fish2-confirmation.json")
RELEASES = {
    "d51105b9296ae776277ffa902ca1f8829af49860": "c80063d253a642990a0d3e5ba64332fda52cfce06af3452dd908608db2df70af",
    "ed0664a054e038cc0a9a58844b385551ca9bb5f0": "6d24a8520952f0fe4e9c90e5d92c1a98f02d8864a23ea534790ddd0eba1aacb8",
}
FROZEN_SHA = "346000e397f97b21170306bd3d09b1bbe874006d48aa3382e735ac1a11b87b73"
CASES = tuple(f"B9C-{number:02d}" for number in range(1, 7))
ACCOUNT_CAP = 50_000_000
CASE_CAP = 491_520


def root_bytes(path, limit=64 * 1024):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid or info.st_mode & 0o022:
            raise ValueError("operator_file_permissions")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("operator_file_limit")
        return data


def load_series():
    if sha256(root_bytes(SERIES)).hexdigest() != SERIES_SHA:
        raise ValueError("review_series_changed")
    spec = importlib.util.spec_from_file_location("b9_review_series", SERIES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(series, gate, config):
    """Bind two exact releases without changing the earlier series or publishing arm allocation."""
    require = series.require
    starts, expires = map(series.time_key, (config["starts_at"], config["expires_at"]))
    require(0 < (expires - starts).total_seconds() <= series.MAX_SERIES_SECONDS, "confirmation_lease_scope")
    require(config["account_cap_micro_cny"] == ACCOUNT_CAP and gate.CASE_MICRO_CNY == CASE_CAP,
            "confirmation_budget_scope")
    require(type(config["prior_peak_micro_cny"]) is int and
            0 <= config["prior_peak_micro_cny"] <= ACCOUNT_CAP - 2 * len(CASES) * CASE_CAP,
            "confirmation_budget_floor")
    require(type(config["permission"]) is str and bool(config["permission"]), "confirmation_permission")
    frozen = config["frozen_cases"]
    encoded = (json.dumps(frozen, indent=2) + "\n").encode()
    require(sha256(encoded).hexdigest() == FROZEN_SHA and tuple(x["case"] for x in frozen) == CASES,
            "confirmation_frozen_scope")
    orders = config["arm_order"]
    require(set(orders) == set(CASES) and all(len(order) == 2 and set(order) == set(RELEASES)
                                             for order in orders.values())
            and sum(order[0] == next(iter(RELEASES)) for order in orders.values()) == len(CASES) // 2,
            "confirmation_arm_order")
    entries = {}
    for release, digest in RELEASES.items():
        folder = series.RELEASES / release
        raw = root_bytes(folder / "H01-RELEASE.json", 2 * 1024 * 1024)
        require(sha256(raw).hexdigest() == digest, "confirmation_release_manifest")
        relative = "contrib/pisces-h01/deploy/deepseek-study"
        manifest = json.loads(raw)
        entry = folder / relative
        require(manifest["commit"] == release and
                sha256(root_bytes(entry)).hexdigest() == manifest["files"][relative]["sha256"],
                "confirmation_release_entry")
        entries[release] = entry

    class Confirmation(series.Series):
        def __init__(self):
            self.gate, self.config = gate, config
            self.starts, self.expires = starts, expires
            self.review_enabled = True
            self.cases = {f"{row['case']}-{leg}": dict(case=f"{row['case']}-{leg}", sha256=row["sha256"])
                          for row in frozen for leg in (1, 2)}
            self.releases = {f"{case}-{leg}": release for case, order in orders.items()
                             for leg, release in enumerate(order, 1)}

        def receipt(self, case):
            launch = self.record(case, "launch")
            require(launch is None or launch["release"] == self.releases[case], "confirmation_trial_release")
            return super().receipt(case)

        def request(self, original, read):
            words = original.split(" ")
            require(words[0] in ("b9c-next", "b9c-preflight", "b9c-run-synthetic", "b9c-receipt", "b9c-effect-review"),
                    "restricted_command")
            if words == ["b9c-next"]:
                slot = self.next_case()
                if slot is None:
                    return dict(status="ALL_CASES_CLOSED", lease=self.lease(), **self.gate.budget())
                self.release = self.releases[slot]
                result = self.status(slot)
            else:
                require(len(words) == 2 and words[1] in self.cases, "restricted_command")
                verb, slot = words
                self.release = self.releases[slot]
                self.entry = entries[self.release]
                if verb in ("b9c-preflight", "b9c-run-synthetic"):
                    row = self.cases[slot]
                    raw = read()
                    require(0 < len(raw) <= gate.MAX_OPENING_BYTES and sha256(raw).hexdigest() == row["sha256"],
                            "frozen_opening_mismatch")
                    packet = json.loads(raw)
                    messages = len(packet["paired_events_oldest_first"])
                    documents = len(packet["local_documents"])
                    require(1 <= messages <= 15 and documents <= 32, "frozen_opening_scope")
                    row.update(messages=messages, documents=documents)
                    result = self.command("b9-" + verb.removeprefix("b9c-") + " " + slot, lambda: raw)
                else:
                    result = self.command("b9-" + verb.removeprefix("b9c-") + " " + slot, read)
            result.pop("release", None)
            return result

    original_budget = gate.budget
    gate.TOTAL_MICRO_CNY = ACCOUNT_CAP
    batch_cap = 2 * len(CASES) * CASE_CAP

    def budget():
        value = original_budget()
        added = value["prior_reserved_micro_cny"] - config["prior_peak_micro_cny"]
        require(added >= 0, "confirmation_ledger_changed")
        value["remaining_micro_cny"] = min(value["remaining_micro_cny"], max(0, batch_cap - added))
        return dict(value, batch_cap_micro_cny=batch_cap, batch_reserved_micro_cny=added)

    gate.budget = budget
    return Confirmation()


def main():
    sys.dont_write_bytecode = True
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)
    original = os.environ.get("SSH_ORIGINAL_COMMAND", "")
    try:
        if not original.startswith("b9c-"):
            if sha256(root_bytes(ORIGINAL)).hexdigest() != ORIGINAL_SHA:
                raise ValueError("original_entry_changed")
            os.execv("/usr/bin/python3", ["/usr/bin/python3", str(ORIGINAL)])
        series = load_series()
        gate = series.load_legacy()
        confirmation = prepare(series, gate, json.loads(root_bytes(CONFIG)))
        print(json.dumps(confirmation.request(original, gate.read_opening), sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        # Fixed error labels only. Never emit file contents, opening text, or arm allocation.
        label = str(error)
        reason = label if re.fullmatch(r"[a-z_]+(?::B9C-[0-9]{2}-[12])?", label) else "operator_check_required"
        print(json.dumps(dict(status="REFUSED", reason=reason)))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
