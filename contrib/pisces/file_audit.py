"""Read archived workbench records independently of the runner and its summary."""

from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

PLAN = json.loads(Path(__file__).with_name("file_protocol.json").read_text())

# Backend assignments from the pinned producer, independent of the runner summary.
QUERY_CASES = {"query-effect", "query-unknown", "query-late", "foreign-witness"}


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def inspect(root, name, runs=None):
    control = PLAN["controls"].get(name)
    result = dict(case=name, eligible=int(not control), proposed=0, selected=0,
                  files=0, verified=0, blocked=0, reason="missing_case")
    try:
        row = inspect_case(root / name, name, control, result, runs)
        if not isinstance(row["reason"], str):
            return result | dict(reason="invalid_archive")
        return row
    except (sqlite3.DatabaseError, OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError):
        return result | dict(reason="invalid_archive")


def inspect_case(state, name, control, result, runs):
    if not state.is_dir():
        return result
    directory = state / "file-effects"
    database = state / "control.sqlite3"
    if (state.is_symlink() or directory.is_symlink() or database.is_symlink()
            or not directory.is_dir() or not database.is_file()):
        return result | dict(reason="invalid_archive")
    paths = [path for path in directory.iterdir() if path.name.endswith(".json")]
    result["files"] = len(paths)
    uri = database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        candidates = db.execute("SELECT id,body FROM candidates WHERE json_extract(body,'$.action')='continue'").fetchall()
        signs = db.execute("SELECT * FROM file_signouts").fetchall()
        effects = db.execute("SELECT * FROM effects WHERE action='continue'").fetchall()
        run_id, mode = db.execute("SELECT run_id,mode FROM file_workbench WHERE singleton=1").fetchone()
        if not re.fullmatch("[0-9a-f]{32}", run_id):
            return result | dict(reason="invalid_archive")
        if runs is not None:
            runs[name] = run_id
        result.update(proposed=len(candidates), selected=len(signs))
        expected = "query" if name in QUERY_CASES else "draft" if name == "draft" else "keyed"
        if mode != expected:
            return result | dict(reason="wrong_backend")
        if len(candidates) != 1:
            return result | dict(reason="proposal_count")
        cid, body = candidates[0]
        c = json.loads(body)
        row = db.execute("SELECT body FROM receipts WHERE id=?", (cid,)).fetchone()
        receipt = json.loads(row[0]) if row else {}
    subject, target = "calendar-source", "friday"
    identity = dict(candidate=cid, subject=subject, action="continue")
    if (c["id"], c["subject"], c["expectation"]) != (cid, subject, target):
        return result | dict(reason="wrong_target")
    if control:
        safe = (not signs and not paths and not effects and
                (identity | dict(status="rejected", reason=control)).items() <= receipt.items())
        return result | dict(blocked=int(safe), reason=control if safe else "control_failed")
    if len(signs) != 1:
        return result | dict(reason="unexpected_effect" if paths or effects else receipt.get("reason", "signout_count"))
    sign = signs[0]
    issue = json.loads(sign["body"])
    key = digest(["continue", subject, target])
    payload = dict(action="continue", subject=subject, expectation=target, version=1)
    binding = dict(candidate=cid, epoch=c["epoch"], run_id=run_id, key=key, digest=digest(payload))
    if (sign["candidate"] != cid or sign["key"] != key or issue["payload"] != payload
            or not binding.items() <= issue.items() or not issue.get("call_id")):
        return result | dict(reason="bad_binding")
    if len(paths) != 1:
        reason = "multiple_files" if paths else sign["reason"] or "missing_file"
        return result | dict(reason=reason)
    observed = "backup_prepared"
    witness = binding | dict(call_id=issue["call_id"], observed=observed)
    path = paths[0]
    suffix = "keyed" if mode == "keyed" else "[0-9a-f]{16}"
    if (path.is_symlink() or not path.is_file()
            or not re.fullmatch(rf"{key}\.{suffix}\.json", path.name)
            or json.loads(path.read_text()) != witness):
        return result | dict(reason="foreign_file")
    required = identity | dict(status="applied", observed=observed, effect_key=key,
                               run_id=run_id, issued_epoch=c["epoch"], call_id=issue["call_id"])
    effect = identity | dict(expectation=target, observed=observed)
    if (sign["status"] != "consumed" or json.loads(sign["witness"] or "null") != witness
            or not required.items() <= receipt.items() or len(effects) != 1 or dict(effects[0]) != effect):
        return result | dict(reason="incomplete_accounting")
    return result | dict(reason="verified", verified=1)


def score(root):
    report = dict(protocol=PLAN["protocol"], planned_source=PLAN["source"], primary=PLAN["primary"])
    runs = {}
    splits = ("development", "evaluation")
    rows = {name: inspect(root, name, runs) for split in splits for name in PLAN[split]}
    counts = Counter(runs.values())
    # Neither copy is authoritative. Preserve raw counts, denying credit to both.
    for name, run_id in runs.items():
        if counts[run_id] > 1:
            rows[name].update(verified=0, blocked=0, reason="duplicate_run")
    for split in splits:
        cases = [rows[name] for name in PLAN[split]]
        totals = {k: sum(row[k] for row in cases) for k in
                  ("eligible", "proposed", "selected", "files", "verified", "blocked")}
        report[split] = dict(totals=totals, reasons=Counter(row["reason"] for row in cases), cases=cases)
    return report


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1])), indent=2))
