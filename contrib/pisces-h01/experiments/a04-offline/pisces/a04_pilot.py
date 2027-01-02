"""Short, reproducible A04 S0 gateway and storage checks."""

from contextlib import closing
import csv
from pathlib import Path
import subprocess
import sys

from .control import Denied
from .evidence import _json, _manifest, frame
from .gateway import DEDUP_SECONDS
from .runtime import FAULT_EXIT, open_runtime
from .storage import backup_database, database, sqlite_runtime


ROADMAP = "Pisces A04/S0 isolated gateway protocol"
SUBJECT = "reminder"


def _worker(directory, point, adapter):
    with open_runtime(Path(directory)) as runtime:
        runtime.accept(frame(1))
        runtime.send_simulation(SUBJECT, 1, adapter, crash=point)


def _interrupt(directory, point, adapter):
    completed = subprocess.run(
        [sys.executable, "-m", "pisces.a04_pilot", str(directory), point, adapter],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
    )
    if completed.returncode != FAULT_EXIT:
        raise RuntimeError(f"{point}: expected exit {FAULT_EXIT}, got {completed.returncode}\n{completed.stderr[-1600:]}")


def _counts(directory):
    with closing(database(directory / "control.sqlite3")) as db:
        activity = dict(db.execute("""SELECT
            (SELECT count(*) FROM gateway_call) AS signed,
            (SELECT count(*) FROM gateway_call WHERE dispatched_at IS NOT NULL) AS dispatched,
            (SELECT count(*) FROM gateway_reply) AS matched_replies,
            (SELECT count(*) FROM gateway_settlement WHERE consumed_at IS NOT NULL) AS consumed,
            (SELECT count(*) FROM gateway_settlement WHERE ledger_only=1) AS old_generation_consumed,
            (SELECT count(*) FROM gateway_quarantine) AS quarantined""").fetchone())
    with closing(database(directory / "gateway-simulator.sqlite3")) as db:
        activity["effects"] = db.execute("SELECT count(*) FROM simulated_effect").fetchone()[0]
    with closing(database(directory / "runtime.sqlite3")) as db:
        activity["inbox_receipts"] = db.execute("SELECT count(*) FROM inbox WHERE source='_gateway'").fetchone()[0]
    return activity


def _denied(operation, *args):
    try:
        operation(*args)
    except Denied:
        return True
    return False


def _action(runtime):
    return runtime.gateway.recent()[0]["action_id"]


def _original_call(runtime, action):
    with closing(database(runtime.control.path)) as db:
        return dict(db.execute("SELECT * FROM gateway_call WHERE action_id=? ORDER BY rowid LIMIT 1", (action,)).fetchone())


def _case(output, name, point, adapter, evaluate):
    directory = output / name
    _interrupt(directory, point, adapter)
    before = _counts(directory)
    with open_runtime(directory) as runtime:
        passed, observed = evaluate(runtime, _action(runtime), before)
    return {"case": name, "passed": passed, "fault": point, "adapter": adapter, "before": before,
            "after": _counts(directory), **observed}


def _before_sign(runtime, action, before):
    runtime.control.change("revoke")
    runtime.control.change("resume")
    denied = _denied(runtime.send_simulation, SUBJECT, 1, "lookup")
    return denied and before["signed"] == 0 and before["effects"] == 0, {"old_authority_denied": denied}


def _after_sign(runtime, action, before):
    result = runtime.reconcile_simulation(action)
    return result["status"] == "NOT_SENT" and before["signed"] == 1 and before["dispatched"] == before["effects"] == 0, result


def _authority_lookup(runtime, action, before):
    result = runtime.reconcile_simulation(action)
    counts = _counts(runtime.control.path.parent)
    expected = (before["effects"] == 1 and before["matched_replies"] == 0 and result["status"] == "DONE"
                and counts["effects"] == counts["inbox_receipts"] == counts["consumed"] == 1
                and counts["old_generation_consumed"] == 1)
    call = _original_call(runtime, action)
    reply = runtime.gateway.receipt_for(call["call_id"], result["external_ref"])
    duplicate = runtime.gateway.receive(reply)
    conflict = runtime.gateway.receive({**reply, "external_ref": "conflicting-ref"})
    bad_parent = runtime.gateway.receive({**reply, "run_id": "different-owner"})
    no_parent = runtime.gateway.receive({**reply, "call_id": "unknown-call"})
    return expected and (duplicate, conflict, bad_parent, no_parent) == (
        "duplicate", "quarantined", "quarantined", "quarantined"
    ), {**result, "duplicate": duplicate, "conflict": conflict, "wrong_parent": bad_parent, "no_parent": no_parent}


def _already_received(runtime, action, before):
    result = runtime.reconcile_simulation(action)
    after = _counts(runtime.control.path.parent)
    return (result["status"] == "DONE" and before["matched_replies"] == 1 and before["consumed"] == 0
            and after["consumed"] == after["effects"] == after["inbox_receipts"] == 1
            and after["old_generation_consumed"] == 1), result


def _dedup_retry(runtime, action, before):
    call = _original_call(runtime, action)
    first = runtime.reconcile_simulation(action)
    runtime.gateway.clock = lambda: call["dispatched_at"] + 1
    result = runtime.retry_simulation(action)
    denied = _denied(runtime.retry_simulation, action)
    reply = runtime.gateway.receipt_for(call["call_id"], result["external_ref"])
    late = runtime.gateway.receive(reply)
    counts = _counts(runtime.control.path.parent)
    return (first["status"] == "UNKNOWN" and result["status"] == "DONE" and denied and late == "duplicate_effect"
            and counts["signed"] == 2 and counts["effects"] == counts["inbox_receipts"] == counts["consumed"] == 1
            and counts["old_generation_consumed"] == 0), {**result, "late_reply": late, "second_retry_denied": denied}


def _expired_retry(runtime, action, before):
    call = _original_call(runtime, action)
    runtime.gateway.clock = lambda: call["dispatched_at"] + DEDUP_SECONDS
    denied = _denied(runtime.retry_simulation, action)
    result = runtime.reconcile_simulation(action)
    return denied and result["status"] == "UNKNOWN", {**result, "retry_denied": denied}


def _missing_effect(runtime, action, before):
    result = runtime.reconcile_simulation(action)
    denied = _denied(runtime.retry_simulation, action)
    return (result["status"] == "UNKNOWN" and denied and before["dispatched"] == 1 and before["effects"] == 0
            and before["consumed"] == 0), {**result, "retry_denied": denied}


def _draft_and_reserve(output):
    directory = output / "draft"
    with open_runtime(directory) as runtime:
        runtime.accept(frame(1))
        draft = runtime.send_simulation(SUBJECT, 1, "draft")
        runtime.accept(frame(2))
        runtime.gateway.free_space = lambda: 0
        gated = _denied(runtime.send_simulation, SUBJECT, 2, "dedupe")
        paused = runtime.control.change("pause")["mode"] == "paused"
    counts = _counts(directory)
    passed = draft["status"] == "DRAFT" and gated and paused and counts["signed"] == counts["effects"] == 0
    return {"case": "draft_and_reserve", "passed": passed, "after": counts, "no_new_sign": gated, "can_pause": paused}


def _worker_takeover(output):
    directory = output / "takeover"
    with open_runtime(directory) as runtime:
        runtime.accept(frame(1))
        action = runtime.prepare_simulation(SUBJECT, 1, "lookup")
        old_gateway = runtime.gateway
    with open_runtime(directory) as current:
        changed = current.gateway.executor_epoch > old_gateway.executor_epoch
        denied = _denied(old_gateway.dispatch, action)
        result = current.send_simulation(SUBJECT, 1, "lookup")
    counts = _counts(directory)
    return {"case": "worker_takeover", "after": counts, "old_worker_denied": denied,
            "passed": changed and denied and result["status"] == "DONE" and counts["signed"] == counts["effects"] == 1}


def _receipt_flood(output):
    directory = output / "flood"
    count = 129
    with open_runtime(directory) as runtime:
        for revision in range(1, count + 1):
            runtime.accept(frame(revision))
            action = runtime.prepare_simulation(SUBJECT, revision, "lookup")
            runtime.gateway.dispatch(action)
        before = _counts(directory)
    with open_runtime(directory) as runtime:
        runtime.sync_gateway()
    after = _counts(directory)
    return {"case": "receipt_flood", "before": before, "after": after,
            "passed": before["consumed"] == 0 and after["effects"] == after["consumed"] == after["inbox_receipts"]
            == after["old_generation_consumed"] == count}


def _wal_backup(output):
    source, target = output / "live", output / "restored"
    target.mkdir()
    with open_runtime(source) as runtime:
        runtime.accept(frame(1))
        result = runtime.send_simulation(SUBJECT, 1, "lookup")
        control_path = runtime.control.path
        with closing(database(control_path)) as reader, closing(database(control_path)) as checker:
            reader.execute("BEGIN")
            reader.execute("SELECT count(*) FROM policy_log").fetchone()
            for _ in range(8):
                runtime.control.change("revoke")
                runtime.control.change("resume")
            checker.execute("PRAGMA busy_timeout=0")
            pinned = tuple(checker.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())
            reader.rollback()
            reclaimed = tuple(checker.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())
        expected = _counts(source)
        for name in ("runtime.sqlite3", "control.sqlite3", "gateway-simulator.sqlite3"):
            backup_database(source / name, target / name)

    with open_runtime(target) as recovered:
        same_status = recovered.reconcile_simulation(result["action_id"]) == result
        observed = _counts(target)
    passed = pinned[0] == 1 and reclaimed == (0, 0, 0) and expected == observed and same_status
    return {"case": "long_reader_and_online_backup", "passed": passed,
            "checkpoint_with_reader": pinned, "checkpoint_after_reader": reclaimed, "after": observed,
            "restored_same_effect_and_receipt": same_status}


def gateway_report(output):
    sqlite = sqlite_runtime()
    if not sqlite["wal_reset_fixed"]:
        raise RuntimeError(f"本进程 SQLite {sqlite['version']} 未达到 A04 WAL 修复门槛")
    output.mkdir(parents=True, exist_ok=False)
    cases = [
        _case(output, "before_sign", "gateway-before-sign", "lookup", _before_sign),
        _case(output, "after_sign_before_io", "gateway-after-sign", "lookup", _after_sign),
        _case(output, "effect_without_receipt", "gateway-after-effect", "lookup", _authority_lookup),
        _case(output, "receipt_not_consumed", "gateway-after-receipt", "lookup", _already_received),
        _case(output, "dedup_window_retry", "gateway-after-effect", "dedupe", _dedup_retry),
        _case(output, "dedup_window_expired", "gateway-after-effect", "dedupe", _expired_retry),
        _case(output, "dispatched_effect_unknown", "gateway-after-dispatch", "lookup", _missing_effect),
        _draft_and_reserve(output),
        _worker_takeover(output),
        _receipt_flood(output),
        _wal_backup(output),
    ]
    manifest = _manifest()
    manifest.update(roadmap="A04 §§13, 14, 24, 39", roadmap_url=ROADMAP, sqlite=sqlite,
                    scope="isolated_synthetic_gateway", formal_acceptance=False)
    _json(output / "manifest.json", manifest)
    _json(output / "cases.json", cases)
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "passed", "signed", "dispatched", "effects", "receipts_consumed", "quarantined"))
        for case in cases:
            counts = case["after"]
            writer.writerow((case["case"], int(case["passed"]), counts["signed"], counts["dispatched"],
                             counts["effects"], counts["consumed"], counts["quarantined"]))
    failed = [case["case"] for case in cases if not case["passed"]]
    report = {"passed": not failed, "cases_passed": len(cases) - len(failed), "total_cases": len(cases),
              "failed": failed, "sqlite": sqlite, "formal_acceptance": False, "scope": "isolated_synthetic"}
    _json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    _worker(*sys.argv[1:])
