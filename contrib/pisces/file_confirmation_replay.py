"""Check an independently published file observation through the native action path."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

from duplex_replay import wait_for
from file_confirmations import FileConfirmations, confirmation_key
from ledger import Ledger, encode
from portable_replay import bundle_from_stopped_fixture, restore_fixture, settle_current
from prediction import FOUND, MISSING
from prediction_replay import NOW
from shadow_replay import stage, submit
from shadow_store_replay import GROUPS, SUBJECT, controller, grant, push


def publish(backing, inbox, subject, expectation, version):
    scope = {"subject": subject, "expectation": expectation, "version": version}
    key = confirmation_key(**scope)
    try:
        evidence = json.loads((backing / f"{key}.ready").read_text())
    except FileNotFoundError:
        found = False
    else:
        if evidence != scope:
            raise ValueError("independent backing marker identifies a different appointment")
        found = True
    payload = (encode(scope | {"found": found}) + "\n").encode()
    with tempfile.NamedTemporaryFile(prefix=".observation-", dir=inbox) as temporary:
        temporary.write(payload)
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, inbox / f"{key}.json")
    directory = os.open(inbox, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return {"source": "file_confirmation", "key": key, "sha256": hashlib.sha256(payload).hexdigest()}


def world_result(backing, inbox, version, found, *, target=None):
    target = target or f"{SUBJECT}-{version}"
    scope = {"subject": SUBJECT, "expectation": target, "version": version}
    if found:
        key = confirmation_key(**scope)
        (backing / f"{key}.ready").write_text(encode(scope) + "\n", encoding="utf-8")
    result = subprocess.run([sys.executable, __file__, "--publish", str(backing), str(inbox),
                             SUBJECT, target, str(version)], capture_output=True, text=True, check=True, timeout=10)
    return json.loads(result.stdout)


def expect(ask, version, *, future=0):
    target = f"{SUBJECT}-{version}"
    if version == 1:
        grant(ask, 1, True)
        push(ask, "health", "calendar-healthy", {"healthy": True})
    push(ask, "expectation", target, {"label": "File confirmation", "due": int(time.time()) + future - 1}, version=version)
    return target


def candidate_for(process, ask, target, *, skip=None):
    return wait_for(process, lambda: next((row for row in ask("status")["candidates"]
                                           if row["expectation"] == target and row["action"] == "check"
                                           and row["id"] != skip), None))["id"]


def score(ask, identifier, outcome, proof):
    receipt = ask("settle", candidate=identifier)
    assert receipt["observed"] == outcome and receipt["evidence"] == proof
    assert ask("settle", candidate=identifier) == receipt
    return {"observed": receipt["observed"], "evidence": receipt["evidence"]}


def native(directory, manifest):
    state, backing = directory / "state", directory / "backing"
    backing.mkdir(mode=0o700)
    inbox, found_target = state / "file-confirmations", f"{SUBJECT}-1"
    with controller(state, manifest, predictor="experience", file_confirmations=True,
                    file_workbench="keyed", subject_budget=True) as (process, ask):
        assert ask("status")["check_source"] == "file_confirmations"
        target = expect(ask, 1)
        assert target == found_target
        identifier = candidate_for(process, ask, target)
        # A valid simulated observation cannot stand in for a missing file response.
        push(ask, "lookup", "simulated-first", {"expected_version": 1, "found": False})
        unavailable = ask("settle", candidate=identifier)
        assert unavailable["reason"] == "file_confirmation_unverified"
        unavailable_status = ask("status")
        assert not unavailable_status["effects"] and unavailable_status["shadow"]["updates"] == 0
        assert unavailable_status["shadow"]["subject_budget"]["updates"] == 0

        proof = world_result(backing, inbox, 1, True)
        push(ask, "note", "publisher-ready", {"text": "The isolated publisher completed its check."})
        observed = score(ask, candidate_for(process, ask, target, skip=identifier), FOUND, proof)
        learned = ask("status")["shadow"]
        assert learned["updates"] == learned["subject_budget"]["updates"] == 1
        assert learned["subject_budget"]["p_found"][SUBJECT] == .775

        target = expect(ask, 2)
        push(ask, "lookup", "simulated-opposite", {"expected_version": 2, "found": True}, version=2)
        missing = score(ask, candidate_for(process, ask, target), MISSING, world_result(backing, inbox, 2, False))
        push(ask, "grant", "prepare-approved", {"action": "continue", "allowed": True})
        _, prepared = settle_current(process, ask, "continue", target)
        assert prepared["observed"] == "backup_prepared"
        assert len(list((state / "file-effects").glob("*.json"))) == 1

        target = expect(ask, 3)
        malformed = {"subject": SUBJECT, "expectation": target, "version": 2, "found": True}
        (inbox / f"{confirmation_key(SUBJECT, target, 3)}.json").write_text(encode(malformed), encoding="utf-8")
        wrong = ask("settle", candidate=candidate_for(process, ask, target))
        assert wrong["reason"] == "file_confirmation_unverified"

        target = expect(ask, 4)
        pending = candidate_for(process, ask, target)
        world_result(backing, inbox, 4, True)
        grant(ask, 2, False)
        revoked = ask("settle", candidate=pending)
        assert revoked["reason"] == "revoked_or_ungranted"
        before_stop = ask("status")["shadow"]
        assert before_stop["updates"] == before_stop["subject_budget"]["updates"] == 2

    with controller(state, manifest, predictor="experience", subject_budget=True) as (process, ask):
        reopened = ask("status")
        assert reopened["check_source"] == "file_confirmations"
        assert reopened["shadow"] == before_stop
        grant(ask, 3, True)
        target = expect(ask, 5)
        after_restart = score(ask, candidate_for(process, ask, target), FOUND, world_result(backing, inbox, 5, True))
        final = ask("status")["shadow"]
        assert final["updates"] == final["subject_budget"]["updates"] == 3

    bundle, restored = directory / "bundle", directory / "restored"
    inventory = bundle_from_stopped_fixture(state, bundle)
    assert inventory[f"file-confirmations/{proof['key']}.json"] == proof["sha256"]
    restore_fixture(bundle, restored)
    with controller(restored, manifest, predictor="experience", subject_budget=True) as (_, ask):
        recovered = ask("status")
        assert recovered["check_source"] == "file_confirmations" and recovered["shadow"] == final
        assert recovered["file_workbench"]["paused"]
    return {"file_found": observed, "file_missing": missing, "file_absent_rejected": unavailable["reason"],
            "wrong_scope_rejected": wrong["reason"], "revoked_rejected": revoked["reason"],
            "downstream_file_written": prepared["observed"], "reopened_file_observation": after_restart,
            "verified_updates": final["updates"], "restored_identical_shadow": True}


def automatic(directory, manifest):
    state, backing = directory / "state", directory / "backing"
    backing.mkdir(mode=0o700)
    with controller(state, manifest, automatically=True, file_confirmations=True, subject_budget=True) as (process, ask):
        target = expect(ask, 1, future=4)
        proof = world_result(backing, state / "file-confirmations", 1, True, target=target)

        def applied():
            state = ask("status")
            return state if state["shadow"]["subject_budget"]["updates"] == 1 else None

        result = wait_for(process, applied)
        receipt, = [row for row in result["receipts"] if row["action"] == "check"]
        assert receipt["evidence"] == proof and receipt["observed"] == FOUND
        assert result["shadow"]["updates"] == 1
    return {"receipt": receipt["observed"], "evidence": proof, "background_shadow_updates": 1}


def guards(directory):
    ledger = Ledger(":memory:", replay=True)
    with closing(ledger.db):
        source = FileConfirmations.open(ledger, directory, True)
        # A check with a simulated return has the same insert shape as an older executable.
        stage(ledger, SUBJECT, 1, True, NOW)
        issued = submit(ledger, "check", NOW)
        try:
            ledger.settle(issued["id"], NOW)
        except sqlite3.IntegrityError as error:
            assert str(error) == "file confirmation evidence is required"
        else:
            raise AssertionError("simulated result entered a file-confirmation ledger")
        assert ledger.receipt(issued["id"]) is None and ledger.observed(SUBJECT, issued["expectation"], "check") is None
        ledger.file_confirmations = source
        result = ledger.settle(issued["id"], NOW)
        assert result["reason"] == "file_confirmation_unverified"

        stage(ledger, SUBJECT, 2, True, NOW + 1)
        second = submit(ledger, "check", NOW + 1)
        target = second["expectation"]
        base = encode({"subject": SUBJECT, "expectation": target, "version": 2, "found": False})
        duplicate = base[:-1] + ',"found":true}'
        path = source.directory / f"{confirmation_key(SUBJECT, target, 2)}.json"
        path.write_text(duplicate, encoding="utf-8")
        result = ledger.settle(second["id"], NOW + 1)
        assert result["reason"] == "file_confirmation_unverified"
    return {"simulated_commit_rolled_back": True, "explicit_absence_required": True, "duplicate_fields_rejected": True}


def experiment(directory):
    manifest = directory / "enrolled.json"
    manifest.write_text(json.dumps(GROUPS) + "\n", encoding="utf-8")
    folders = [directory / name for name in ("manual", "automatic", "guards")]
    for path in folders:
        path.mkdir(mode=0o700)
    return {"protocol": "native-file-confirmation-v1", "manual": native(folders[0], manifest),
            "automatic": automatic(folders[1], manifest), "guards": guards(folders[2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--publish", nargs=5, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.umask(0o077)
    if args.publish is not None:
        backing, inbox, subject, target, version = args.publish
        print(json.dumps(publish(Path(backing), Path(inbox), subject, target, int(version))))
        return
    if args.evidence is None:
        parser.error("--evidence is required")
    args.evidence.mkdir(mode=0o700, parents=True)
    result = experiment(args.evidence)
    with (args.evidence / "replay.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
