#!/usr/bin/python3
"""Run the frozen E2D comparison using the original E2 allocation."""

from hashlib import sha256
import asyncio
import json
import os
from pathlib import Path
import re
import resource
import runpy
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

LIBEXEC = Path("/usr/local/libexec")
FORMAL = LIBEXEC / "pisces-b9-fish2-e2-formal.py"
FORMAL_SHA = "049fc5a9d8fde2aefcddc1a05f0c7b94d1ddad376e771f9837117c1f4ac3fb31"
CONFIG = Path("/etc/pisces-b9/fish2-e2d-batch.json")
OPENINGS = Path("/etc/pisces-b9/fish2-e2d-openings.json")
OPENINGS_SHA = "0e89de2d9ea63ace23f0a196561065e01a3e00c9aa926b0d42f950790fc47c8b"
CASES = ("E2D-01", "E2D-02", "E2D-03")
REPAIR_CONFIG = Path("/etc/pisces-b9/fish2-e2r-batch.json")
REPAIR_OPENINGS = Path("/etc/pisces-b9/fish2-e2r-openings.json")
REPAIR_OPENINGS_SHA = "4b7aaad7cb6220a88014623f017e023bd97c1baa542d6932b62dbabd1714be42"
REPAIR_CASES = tuple(f"E2R-{number:02d}" for number in range(1, 19))
CASE_CAP = 491_520
REQUEST_HOLD = 163_840
ACCOUNT_CAP = 50_000_000
E2_ALLOCATION = 1_474_560
CLOSED_PHASES = ("pause", "money_limit", "native_capacity")
ENTRY = "contrib/pisces-h01/deploy/deepseek-study"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def root_bytes(path, limit=64 * 1024):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as stream:
        st = os.fstat(stream.fileno())
        require(stat.S_ISREG(st.st_mode) and st.st_uid == 0 and not st.st_mode & 0o022, "operator_file_permissions")
        raw = stream.read(limit + 1)
        require(len(raw) <= limit, "operator_file_limit")
        return raw


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def formal_scope(formal, gate, read):
    config = json.loads(read(formal["CONFIG"]))
    frozen = read(formal["OPENINGS"])
    require(digest(frozen) == formal["OPENINGS_SHA"], "original_openings_changed")
    openings = {row["case"]: {"sha256": row["opening_sha256"]} for row in json.loads(frozen)["cases"]}
    require(tuple(openings) == formal["SLOTS"], "original_opening_order")
    location = Path("/opt/pisces-h01/releases") / formal["RELEASE"]
    quote = read(location / formal["CATALOG"])
    require(digest(quote) == formal["CATALOG_SHA"], "original_quote_changed")
    rates = tuple(map(max, zip(*json.loads(quote)["rates"]["CNY"]["deepseek-flash"], strict=True)))
    allocation = config["allocated_micro_cny"]
    opening_peak = config["prior_peak_micro_cny"]
    require(config["account_cap_micro_cny"] == ACCOUNT_CAP
            and type(allocation) is int and allocation == E2_ALLOCATION
            and type(opening_peak) is int and 0 <= opening_peak <= ACCOUNT_CAP - allocation,
            "original_allocation_changed")
    verified, billed, pending, completed = formal["settlements"](gate, openings, opening_peak, rates, read)
    require(pending == 0 and completed == len(openings) and billed <= allocation, "formal_batch_unresolved")
    return allocation, opening_peak, verified, billed, rates


def charged_trial(gate, formal, read, trial, source, effort, cap, rates):
    folder = gate.TRIALS / trial
    contract = json.loads(read(folder / "contract.json"))
    require(contract["grant"] == trial and contract["opening_sha256"] == source["sha256"]
            and contract["live"] is True and contract["b9_mode"] == "paired-flash-only"
            and contract["review_effects"] is True and contract.get("request_metered") is True
            and contract.get("b9_effort", "max") == effort and contract["native_capacity"] == 3
            and contract["cap_micro_cny"] == cap and contract["requested_seconds"] == 120,
            "metered_contract")
    report = json.loads(read(folder / "report.json"))
    result, receipt, money = (report[name] for name in ("result", "receipts", "money"))
    phase = result["phase"]
    reserves, dispatches, outcomes = (gate.indexed(folder, glob) for glob in ("reserve-*", "dispatch-*", "outcome-*"))
    calls = len(dispatches)
    require(phase in CLOSED_PHASES and result["b9_flash"]["signed_replay"] is True
            and result["b9_flash"]["opening_events"] == source["messages"]
            and result["b9_flash"].get("verified_local_documents", 0) == source["documents"]
            and receipt["status"] == "MATCHED" and receipt["findings"] == []
            and 0 < calls <= 3 and reserves.keys() == dispatches.keys() == outcomes.keys()
            and calls == receipt["matched"] == report["external_completed"] == report["request_reservations"],
            "metered_unmatched")
    billed, completions = 0, set()
    ordered = sorted(dispatches, key=lambda unit: reserves[unit]["number"])
    for number, unit in enumerate(ordered, 1):
        reserve, sent, row = reserves[unit], dispatches[unit], outcomes[unit]
        completion = row["completion"]
        require(reserve["number"] == row["number"] == number
                and reserve["hold"] == row["hold"] == REQUEST_HOLD and reserve["wire"] == row["wire"]
                and reserve["at"] <= sent["at"] == row["sent_at"] <= row["ended_at"]
                and row["status"] == "terminal" and row["http"] == 200
                and row["request_effort"] == effort and row["effort_basis"] == "request_ack"
                and re.fullmatch(r"[0-9a-f]{64}", completion) and completion not in completions,
                "metered_relay")
        amount = formal["peak_amount"](row["usage"], rates)
        require(amount <= REQUEST_HOLD and billed + REQUEST_HOLD <= cap, "metered_overspend")
        billed += amount
        completions.add(completion)
    peak = calls * REQUEST_HOLD
    require(report["reserved_micro_cny"] == peak and money["unresolved_requests"] == money["held_micro_cny"] == 0
            and money["metered_estimate_micro_cny"] == money["committed_micro_cny"] == billed
            and money["remaining_micro_cny"] == cap - billed, "metered_receipt_totals")
    require((phase != "money_limit" or cap - billed < REQUEST_HOLD)
            and (phase != "native_capacity" or calls == 3), "metered_stop_reason")
    return peak, billed, report


def preflight(gate, raw, source, entry, release, effort):
    sys.path.insert(0, str(entry.parents[1]))
    from sandbox.deep_autonomy import Authority

    class Fixture(Authority):
        async def relay(self, controller, meta, body):
            self.live = False
            try:
                await super().relay(controller, meta, body)
            finally:
                self.live = True

    launch = dict(raw=raw.decode(), sha256=source["sha256"], effort=effort, request_metered=True)
    with TemporaryDirectory(prefix="pisces-e2d-preflight-") as folder:
        authority = Fixture(Path(folder), str(uuid4()), 120, REQUEST_HOLD, live=True, b9=launch)
        result = asyncio.run(authority.run())
        receipt = authority.receipt_report(result["phase"])
    proof = result["b9_flash"]
    ok = (receipt["status"] == "MATCHED" and receipt["permits_remaining"] == 2
          and len(authority.rows) == receipt["matched"] == 1 and result["failures"] == []
          and authority.rows[0]["request_effort"] == effort)
    return dict(status="B9_OPENING_VERIFIED" if ok else "PARTIAL", release=release,
                opening_sha256=source["sha256"], opening_events=proof["opening_events"],
                signed_replay=proof["signed_replay"], verified_local_documents=proof.get("verified_local_documents", 0),
                fixture_responses=receipt["matched"], actual_requests=0, live_shape=True,
                case_cap_micro_cny=gate.CASE_MICRO_CNY)


def prepare(formal, review, gate, config, opening_manifest, read=root_bytes, diagnose=preflight, *, previous=None):
    prefix = "e2r" if previous is not None else "e2d"
    archive, cases = (REPAIR_OPENINGS_SHA, REPAIR_CASES) if previous is not None else (OPENINGS_SHA, CASES)
    require(gate.CASE_MICRO_CNY == CASE_CAP and digest(opening_manifest) == archive, "frozen_openings")
    frozen = json.loads(opening_manifest)
    require(tuple(row["case"] for row in frozen["cases"]) == cases, "frozen_case_order")
    starts = review.time_key(config["starts_at"])
    expires = review.time_key(config["expires_at"])
    require(0 < (expires - starts).total_seconds() <= review.MAX_SERIES_SECONDS, "e2d_lease_scope")
    require(type(config["paid"]) is bool and type(config["permission"]) is str and config["permission"],
            "e2d_permission")
    occupants = []
    if previous is None:
        orders = config["arm_order"]
        require(set(orders) == set(CASES) and all(type(arms) is list and len(arms) == 2 and set(arms) == {"high", "max"}
                                                 for arms in orders.values()), "e2d_blind_pairs")
        for row in frozen["cases"]:
            for leg, effort in enumerate(orders[row["case"]], 1):
                occupants.append((f'{row["case"]}-{leg}', row, effort))
    else:
        require("arm_order" not in config and config["effort"] in ("high", "max"), "e2r_fixed_effort")
        require(frozen["schema"] == "pisces.e2-repair-formal-openings/1" and frozen["synthetic"] is True
                and frozen["case_seconds"] == 120 and frozen["case_max_permits"] == 3
                and frozen["requested_case_peak_micro_cny"] == CASE_CAP, "e2r_frozen_scope")
        occupants = [(row["case"], row, config["effort"]) for row in frozen["cases"]]
    release = config["release"]
    require(re.fullmatch(r"[0-9a-f]{40}", release), "e2d_release")
    location = review.RELEASES / release
    release_bytes = read(location / "H01-RELEASE.json", 2 * 1024 * 1024)
    manifest = json.loads(release_bytes)
    require(digest(release_bytes) == config["release_manifest_sha256"] and manifest["commit"] == release
            and manifest["files"][ENTRY]["sha256"] == digest(read(location / ENTRY))
            and manifest["files"][formal["CATALOG"]]["sha256"] == digest(read(location / formal["CATALOG"]))
            == formal["CATALOG_SHA"], "e2d_installed_release")

    class Batch(review.Series):
        def __init__(self):
            self.gate, self.config, self.starts, self.expires = gate, config, starts, expires
            self.release, self.entry, self.review_enabled = release, location / ENTRY, True
            self.raw_budget = previous.raw_budget if previous is not None else gate.budget
            self.cases = {slot: dict(case=slot, sha256=row["opening_sha256"],
                                     messages=row["messages"], documents=row["documents"])
                          for slot, row, _ in occupants}
            self.arms = {slot: effort for slot, _, effort in occupants}
            gate.budget = self.budget

        def settlement(self, slot, launch, rates):
            trial = str(UUID(launch["trial"]))
            cap = launch["trial_cap_micro_cny"]
            require(trial == launch["trial"] and launch["case"] == slot and launch["release"] == self.release
                    and launch["opening_sha256"] == self.cases[slot]["sha256"]
                    and type(cap) is int and REQUEST_HOLD <= cap <= CASE_CAP, "e2d_launch_binding")
            return charged_trial(gate, formal, read, trial, self.cases[slot], self.arms[slot], cap, rates)

        def verified_settlements(self, rates, seen, *, require_closed=False):
            verified = billed = pending = 0
            for slot in self.cases:
                launch = self.record(slot, "launch")
                if launch is None:
                    pending += int(require_closed)
                    continue
                require(launch["trial"] not in seen, "reused_trial")
                seen.add(launch["trial"])
                try:
                    peak, charge, _ = self.settlement(slot, launch, rates)
                except (OSError, ValueError, TypeError, KeyError):
                    pending += 1
                    continue
                verified += peak
                billed += charge
            return verified, billed, pending

        def budget(self):
            allocation, opening_peak, formal_peak, formal_billed, rates = formal_scope(formal, gate, read)
            raw = self.raw_budget()
            seen = set()
            prior_peak, prior_billed, prior_pending = (0, 0, 0)
            if previous is not None:
                prior_peak, prior_billed, prior_pending = previous.verified_settlements(rates, seen, require_closed=True)
            verified, billed, pending = self.verified_settlements(rates, seen)
            verified += prior_peak
            billed += prior_billed
            pending += prior_pending
            held = raw["prior_reserved_micro_cny"] - opening_peak - formal_peak - verified
            require(held >= 0, "e2d_ledger_changed")
            committed = formal_billed + billed + held
            unresolved = max(raw["unresolved"], pending, int(held > 0))
            if unresolved == 0:
                require(committed <= allocation and opening_peak + committed <= ACCOUNT_CAP, "e2d_total_overrun")
            remaining = max(0, min(allocation - committed, ACCOUNT_CAP - opening_peak - committed))
            return dict(raw, batch_cap_micro_cny=allocation, metered_estimate_micro_cny=formal_billed + billed,
                        held_micro_cny=held, unresolved=unresolved, remaining_micro_cny=remaining,
                        next_request_hold_micro_cny=REQUEST_HOLD, prior_e2d_metered_micro_cny=prior_billed)

        def receipt(self, slot):
            launch = self.record(slot, "launch")
            if launch is None:
                return dict(case=slot, status="NOT_RUN")
            trial = launch["trial"]
            try:
                _, _, _, _, rates = formal_scope(formal, gate, read)
                _, _, report = self.settlement(slot, launch, rates)
            except (OSError, ValueError, TypeError, KeyError):
                return dict(case=slot, trial=trial, status="LAUNCH_REQUIRES_RECONCILIATION")
            row = gate.report_view(report)
            return dict(row, case=slot, trial=trial, effects=gate.effect_view(trial),
                        budget_limited=row["request_reservations"] < 3
                        and row["money"]["remaining_micro_cny"] < REQUEST_HOLD)

        @staticmethod
        def closed(receipt):
            return (receipt.get("phase") in CLOSED_PHASES and receipt.get("signed_replay") is True
                    and receipt.get("receipt_status") == "MATCHED"
                    and receipt.get("money", {}).get("unresolved_requests") == 0)

        def help_evidence(self, slot):
            receipt = self.receipt(slot)
            require(self.lease()["active"] and self.closed(receipt), "e2d_help_lease")
            folder = gate.TRIALS / receipt["trial"]
            binding = gate.read_json(folder / "report.json")["help_evidence"]
            packet = json.loads(read(folder / "help-evidence.json"))
            require(binding["status"] == "recorded" and packet["grant"] == receipt["trial"]
                    and packet["schema"] == "pisces.b9-help-evidence/1" and digest(canonical(packet)) == binding["sha256"]
                    and packet["opening_sha256"] == self.cases[slot]["sha256"]
                    and len(packet["requests"]) == binding["requests"], "e2d_help_binding")
            return dict(case=slot, trial=receipt["trial"], help_evidence=binding, packet=packet)

        def dispatch(self, command, read_opening):
            words = command.split(" ")
            if words == [prefix + "-next"]:
                funds = self.budget()
                if funds["unresolved"]:
                    return dict(status="AWAITING_RECONCILIATION", **funds)
                case = self.next_case()
                if case is None:
                    return dict(status="ALL_CASES_CLOSED", **funds)
                if funds["remaining_micro_cny"] < REQUEST_HOLD:
                    return dict(status="AWAITING_AUTHORIZED_BUDGET", case=case, **funds)
                return dict(self.status(case), paid=config["paid"], settlement="verified-request-usage")
            require(len(words) == 2 and words[1] in self.cases, "restricted_command")
            verb, slot = words
            if verb == prefix + "-receipt":
                return self.receipt(slot)
            if verb == prefix + "-effect-review":
                return self.review(slot)
            if verb == prefix + "-help-evidence":
                return self.help_evidence(slot)
            require(verb in (prefix + "-preflight", prefix + "-run-synthetic"), "restricted_command")
            row = self.cases[slot]
            raw = gate.opening(read_opening(), fingerprint=row["sha256"], count=row["messages"], documents=row["documents"])
            with self.locked():
                require(self.lease()["active"], "e2d_lease_expired")
                ready = self.record(slot, "preflight")
                if verb == prefix + "-preflight":
                    if self.ready(ready, row):
                        return ready
                    require(ready is None, "stale_preflight_operator_check")
                    checked = diagnose(gate, raw, row, self.entry, self.release, self.arms[slot])
                    if self.ready(checked, row):
                        gate.save(f"{slot.lower()}-preflight.json", checked)
                    return checked
                require(config["paid"] and self.lease()["time_for_case"], "e2d_paid_scope")
                require(self.next_case() == slot and self.ready(ready, row), "e2d_next_preflight")
                available = self.budget()
                cap = min(CASE_CAP, available["remaining_micro_cny"])
                require(available["unresolved"] == 0 and cap >= REQUEST_HOLD, "budget_unavailable")
                trial = str(uuid4())
                gate.save(f"{slot.lower()}-launch.json", dict(trial=trial, case=slot, release=self.release,
                          opening_sha256=row["sha256"], trial_cap_micro_cny=cap, **available))
                gate.invoke(raw, ["--authorize-flash-synthetic-only", trial, str(cap), "--b9-metered-batch",
                                  "--b9-effort", self.arms[slot], "--record-synthetic-b9-effects"],
                            entry=self.entry, fingerprint=row["sha256"])
                return self.receipt(slot)

    return Batch()


def main():
    sys.dont_write_bytecode = True
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)
    command = os.getenv("SSH_ORIGINAL_COMMAND", "")
    try:
        require(digest(root_bytes(FORMAL)) == FORMAL_SHA, "formal_entry_changed")
        if not command.startswith(("e2d-", "e2r-")):
            os.execv("/usr/bin/python3", ["/usr/bin/python3", str(FORMAL)])
        formal = runpy.run_path(str(FORMAL))
        require(digest(root_bytes(formal["PREVIOUS"])) == formal["PREVIOUS_SHA"], "previous_entry_changed")
        previous = runpy.run_path(str(formal["PREVIOUS"]))
        review = previous["load_review"]()
        gate = review.load_legacy()
        batch = prepare(formal, review, gate, json.loads(root_bytes(CONFIG)), root_bytes(OPENINGS))
        if command.startswith("e2r-"):
            batch = prepare(formal, review, gate, json.loads(root_bytes(REPAIR_CONFIG)),
                            root_bytes(REPAIR_OPENINGS), previous=batch)
        print(canonical(batch.dispatch(command, gate.read_opening)).decode())
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        reason = str(error)
        print(canonical(dict(status="REFUSED", reason=reason if re.fullmatch(
            r"[a-z_]+(?::(?:E2D-0[1-3]-[12]|E2R-(?:0[1-9]|1[0-8])))?", reason)
                             else "operator_check_required")).decode())
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
