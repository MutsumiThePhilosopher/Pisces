"""A02 §30 synthetic rescheduling, recovery and two departure branches."""

from contextlib import closing
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys

from .control import Denied
from .evidence import _json, _manifest
from .runtime import FAULT_EXIT, open_runtime
from .storage import backup_database, database, digest, encode


MONDAY = datetime(2026, 1, 5, 9, tzinfo=timezone(timedelta(hours=8))).timestamp()
WEDNESDAY = MONDAY + 2 * 86400
FRIDAY = WEDNESDAY + 2 * 86400
SUBJECT = "simulation-reminder"
SCOPE = "synthetic"


def _revision(seq, day, due, *, occurred):
    return {"event_id": f"change-{seq}", "source": "simulated-user", "seq": seq, "kind": "set",
            "subject_ref": SUBJECT, "occurred_at": occurred, "value": f"Reminder on {day}",
            "schedule": {"due_at": due, "timezone": "Asia/Shanghai", "recipient_ref": "simulated-self"}}


def _observe(seq, occurred):
    return {"event_id": f"observation-{seq}", "source": "synthetic-clock", "seq": seq, "kind": "observe",
            "subject_ref": SUBJECT, "occurred_at": occurred, "value": "wake"}


def _worker(directory, point, action):
    if point == "reschedule":
        with open_runtime(Path(directory), schedule_clock=lambda: MONDAY) as runtime:
            runtime.accept(_revision(1, "Wednesday", WEDNESDAY, occurred=MONDAY))
            runtime.drain()
            runtime.prepare(SUBJECT, 1)
            ticket, _ = runtime.ticket(SUBJECT, 120, SCOPE, 1)
            runtime.accept(_observe(1, MONDAY + 1))
            runtime.drain()
            if not runtime.ticket_current(ticket) or runtime.run_due():
                raise RuntimeError("无关观测改变了咨询，或提醒提前签出")
            runtime.accept(_revision(2, "Friday", FRIDAY, occurred=MONDAY + 2))
            runtime.drain(crash="after-state-commit")
    elif point == "lost_receipt":
        with open_runtime(Path(directory), schedule_clock=lambda: FRIDAY) as runtime:
            runtime.execute(action, crash="after-effect")


def _force_exit(directory, point, action=""):
    result = subprocess.run(
        [sys.executable, "-c", "import sys; from pisces.scenario import _worker; _worker(*sys.argv[1:])",
         str(directory), point, action],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=25,
    )
    if result.returncode != FAULT_EXIT:
        raise RuntimeError(f"{point} 未在预期位置中断，退出码 {result.returncode}。{result.stderr[-1200:]}")


def _fork(source, target):
    target.mkdir()
    for name in ("runtime.sqlite3", "control.sqlite3"):
        backup_database(source / name, target / name)


def _counts(directory):
    with closing(database(directory / "runtime.sqlite3")) as state:
        receipts = state.execute("SELECT count(*) FROM inbox WHERE source='_executor'").fetchone()[0]
    with closing(database(directory / "control.sqlite3")) as policy:
        effects = [dict(row) for row in policy.execute("SELECT action_id, subject, revision FROM effects")]
    return {"effects": effects, "receipt_count": receipts}


def _denied(runtime, action):
    try:
        runtime.execute(action)
    except Denied:
        return True
    return False


def _paired(output):
    outcomes = []
    for label, order in (
        ("wednesday_then_friday", (("Wednesday", WEDNESDAY), ("Friday", FRIDAY))),
        ("friday_then_wednesday", (("Friday", FRIDAY), ("Wednesday", WEDNESDAY))),
    ):
        with open_runtime(output / label, schedule_clock=lambda: MONDAY) as runtime:
            for seq, (day, due) in enumerate(order, 1):
                runtime.accept(_revision(seq, day, due, occurred=MONDAY + seq))
            final = _observe(1, MONDAY + 3)
            runtime.accept(final)
            runtime.drain()
            due = runtime.state["objects"][SUBJECT]["schedule"]["due_at"]
            outcomes.append({"arm": label, "expected": order[-1][1], "observed": due, "final_frame": final,
                             "schedule_inventory": sorted(order), "interval_seconds": [1, 1, 1]})
    return outcomes


def scenario_report(output):
    output.mkdir(parents=True, exist_ok=False)
    shared = output / "shared"
    checks, recovery = [], []

    def record(name, passed, **details):
        checks.append({"step": name, "passed": bool(passed), "scope": SCOPE,
                       "observed_at": datetime.now(timezone.utc).isoformat(), **details})

    _force_exit(shared, "reschedule")
    with open_runtime(shared, schedule_clock=lambda: WEDNESDAY + 1) as runtime:
        obj = runtime.state["objects"][SUBJECT]
        old_id = runtime.db.execute("SELECT action_id FROM intent").fetchone()[0]
        ticket = runtime.db.execute("SELECT id FROM semantic_ticket").fetchone()[0]
        record("offline_restart_across_wednesday",
               obj["rev"] == 2 and obj["schedule"]["due_at"] == FRIDAY and not runtime.run_due()
               and _denied(runtime, old_id) and not _counts(shared)["effects"],
               state_rev=obj["rev"], action_id=old_id, source="runtime")
        late = runtime.receive_advice(ticket, "Reminder on Wednesday")
        duplicate = runtime.receive_advice(ticket, "Reminder on Wednesday")
        actual = runtime.db.execute("SELECT count(*) FROM semantic_receipt WHERE ticket_id=?", (ticket,)).fetchone()[0]
        record("late_reply_and_replay", late == {"status": "stale", "notify": False} and duplicate is None and actual == 1,
               source="replayed_provider_reply", ticket=ticket, recorded_replies=actual)
        friday = runtime.prepare(SUBJECT, obj["rev"])["action_id"]
        recovery.append({"branch": "shared", "cursor": runtime.cursor, "checkpoint_hash": runtime.head,
                         "epoch": runtime.control.status()["epoch"], "unresolved_effects": []})

    withdrawn = output / "withdrawn"
    delivered = output / "delivered"
    _fork(shared, withdrawn)
    _fork(shared, delivered)
    with open_runtime(withdrawn, schedule_clock=lambda: FRIDAY - 1) as runtime:
        runtime.accept({"event_id": "withdrawal-3", "source": "simulated-user", "seq": 3, "subject_ref": SUBJECT,
                        "kind": "withdraw", "occurred_at": FRIDAY - 1})
        runtime.drain()
    with open_runtime(withdrawn, schedule_clock=lambda: FRIDAY) as runtime:
        obj = runtime.state["objects"][SUBJECT]
        no_action = not runtime.run_due() and _denied(runtime, friday)
        withdrawn_counts = _counts(withdrawn)
        record("withdraw_before_friday",
               obj["withdrawn"] and no_action and withdrawn_counts == {"effects": [], "receipt_count": 0},
               state_rev=obj["rev"], source="runtime", action_id=friday, **withdrawn_counts)
        recovery.append({"branch": "withdrawn", "cursor": runtime.cursor, "checkpoint_hash": runtime.head,
                         "epoch": runtime.control.status()["epoch"], "unresolved_effects": []})

    _force_exit(delivered, "lost_receipt", friday)
    before = _counts(delivered)
    expected = [{"action_id": friday, "subject": SUBJECT, "revision": 2}]
    record("friday_effect_without_receipt", before == {"effects": expected, "receipt_count": 0},
           source="simulated_executor", action_id=friday, **before)
    with open_runtime(delivered, schedule_clock=lambda: FRIDAY) as runtime:
        runtime.reconcile(replay=True)
        result = runtime.run_due()
        after = _counts(delivered)
        record("recover_receipt_without_second_effect",
               after == {"effects": expected, "receipt_count": 1}
               and result == [{"action_id": friday, "subject_ref": SUBJECT, "status": "completed"}],
               source="durable_receipt", action_id=friday, **after)
        recovery.append({"branch": "delivered", "cursor": runtime.cursor, "checkpoint_hash": runtime.head,
                         "epoch": runtime.control.status()["epoch"], "unresolved_effects": [] if after == {
                             "effects": expected, "receipt_count": 1} else [friday]})

    paired = _paired(output)
    first, second = paired
    record("matched_history_order", all(first[k] == second[k] for k in
           ("final_frame", "schedule_inventory", "interval_seconds")) and first["observed"] != second["observed"]
           and all(arm["observed"] == arm["expected"] for arm in paired), source="explicit_state_baseline", arms=paired)

    manifest = _manifest()
    manifest.update(scope="A02 §30 synthetic scenario", seed=None, split_hash=digest(encode({
        "arms": [arm["arm"] for arm in paired], "schedule_inventory": first["schedule_inventory"],
    })), transport="simulated_replay", formal_acceptance=False)
    _json(output / "manifest.json", manifest)
    _json(output / "recovery.json", recovery)
    (output / "events.jsonl").write_text("".join(encode(row) + "\n" for row in checks), encoding="utf-8")
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        metrics = csv.writer(stream)
        metrics.writerow(("paired_group", "arm", "metric", "numerator", "denominator", "unit"))
        metrics.writerows(("section30", row["step"], "passed", int(row["passed"]), 1, "check") for row in checks)
        metrics.writerows(("history_order", row["arm"], "day_correct", int(row["observed"] == row["expected"]), 1, "arm")
                          for row in paired)
    failed = [row["step"] for row in checks if not row["passed"]]
    note = "\n".join(f"- {name}" for name in failed) if failed else "场景检查全部通过。"
    (output / "failures.md").write_text(
        f"# A02 第 30 节合成回放\n\n{note}\n\n"
        "语义回件来自可控回放。前史分组测量显式状态对改期顺序的保留。现实联系人、网络通道和模型隐状态均不参与本次测量。\n",
        encoding="utf-8",
    )
    summary = {"passed": not failed, "checks_passed": len(checks) - len(failed), "checks": len(checks),
               "same_tail_arms_correct": sum(arm["observed"] == arm["expected"] for arm in paired),
               "withdrawn_effects": len(withdrawn_counts["effects"]),
               "delivered_effects": len(after["effects"]), "delivered_receipts": after["receipt_count"],
               "provider": "simulated_replay", "formal_acceptance": False}
    _json(output / "summary.json", summary)
    return summary
