"""Audit E11 monitor coverage and replay the stopped synthetic owners."""
import argparse
from copy import copy
import json
from pathlib import Path

from pisces_h01.config import Control
from pisces_h01.continuity.journal import replay


ARMS = ("grounded", "black_room")
WALL_SECONDS = 7200


def check(condition, failures, label):
    if not condition:
        failures.append(label)


def audit_journal(root, arm, terminal, duration, failures):
    view = replay(Control(root / arm / "private"))
    events = [view.events[ref] for ref in view.order]
    ticks = [
        event["elapsed_ms"] for event in events
        if event["kind"] == "runtime.clock" and view.detail(event["event"])["facts"].get("h02_dynamics")
    ]
    latest = events[-1] if events else {}
    result = {
        "signed_ticks": len(ticks),
        "signed_tick_span_s": (ticks[-1] - ticks[0]) / 1000 if ticks else None,
        "signed_max_gap_s": max((b - a for a, b in zip(ticks, ticks[1:])), default=0) / 1000,
        "model_units": len(view.items("unit")),
        "actions": len(view.items("action")),
        "last_signed_event": latest.get("kind"),
    }
    check(len({(e["boot"], e["epoch"], e["grant"]) for e in events}) == 1 and view.epoch == 1,
          failures, f"{arm}: signed history changed owner scope")
    check(not result["model_units"] and not result["actions"], failures,
          f"{arm}: signed history contains compute or actions")
    check(ticks == sorted(set(ticks)), failures, f"{arm}: signed clock did not advance")
    if terminal is None:
        return result
    check(len(ticks) == terminal["actual_owner_ticks"] and len(ticks) > 0,
          failures, f"{arm}: signed tick count differs from terminal monitor")
    pauses = [e for e in events if e["kind"] == "runtime.control"]
    pause_ok = False
    if len(pauses) == 1 and ticks:
        facts = view.detail(pauses[0]["event"])["facts"]
        pause_ok = (facts.get("reason") == "pause" and facts.get("role") is None
                    and ticks[-1] <= pauses[0]["elapsed_ms"])
        if terminal["status"] == "complete":
            check(pauses[0]["elapsed_ms"] >= duration * 1000, failures,
                  f"{arm}: signed pause preceded the planned wall duration")
    check(pause_ok, failures, f"{arm}: signed global pause missing or later ticks persisted")
    closed = latest.get("kind") == "runtime.stopped"
    check(closed, failures, f"{arm}: signed stop missing")
    if closed:
        detail = view.detail(latest["event"])
        ledger = detail["facts"]
        check(ledger.get("used") == 0 and ledger.get("pending") == [] and not detail["changes"],
              failures, f"{arm}: stopped ledger not empty")
        # The harness records its checksum before the Gateway appends the
        # signed zero-spend stop receipt, which carries no projection changes.
        prefix = copy(view)
        prefix.order = view.order[:-1]
        prefix.frontier = latest["parent"]
        check(prefix.checksum() == terminal["checksum"], failures,
              f"{arm}: stopped signed prefix differs from terminal checksum")
    return result


def score(root, *, stopped=False):
    with (root / "owner-ticks.jsonl").open(encoding="utf-8") as stream:
        # A process interruption can leave a final partial line.
        rows = [json.loads(line) for line in stream if line.endswith("\n")]
    first, *records = rows
    if first["protocol"] != "h02-actual-owner/1":
        raise ValueError("unexpected owner clock protocol")
    duration = first["seconds"]
    failures = []
    check(first["clock"] == "real_monotonic" and first["provider"] == "forbidden",
          failures, "monitor did not declare real monotonic time and forbidden providers")
    samples = {arm: [] for arm in ARMS}
    terminal = {}
    interrupted = False
    for record in records:
        arm = record.get("label")
        if "error" in record or "terminal_error" in record:
            interrupted = True
        elif arm not in samples:
            failures.append("unexpected monitor scope")
        elif record.get("terminal"):
            check(arm not in terminal, failures, f"{arm}: duplicate terminal row")
            terminal[arm] = record
        else:
            check(arm not in terminal, failures, f"{arm}: monitor sample after terminal row")
            samples[arm].append(record)
    summary = {}
    for arm, track in samples.items():
        last = terminal.get(arm)
        walls = [s["wall_s"] for s in track]
        check(walls == sorted(set(walls)), failures, f"{arm}: monitor time did not advance")
        check(all(s["provider_calls"] == 0 and s["owner"]["started"] == 0 for s in track),
              failures, f"{arm}: monitor observed model activity")
        check(all(s["cpu_total_s"] <= first["cpu_limit"]
                  and s["self_rss_kib"] + s["child_rss_peak_kib"] <= first["rss_limit_kib"]
                  and s["disk_bytes"] <= first["disk_limit_bytes"] for s in track),
              failures, f"{arm}: observed resource ceiling exceeded")
        check(arm != "black_room" or all(not s["state"]["nodes"] for s in track),
              failures, f"{arm}: empty room acquired grounded nodes")
        summary[arm] = {
            "samples": len(track),
            "last_sample_s": walls[-1] if walls else None,
            "max_sample_gap_s": max((b - a for a, b in zip(walls, walls[1:])), default=0),
        }
        if last and last["status"] == "complete":
            check(bool(walls) and walls[-1] >= duration and last["wall_s"] >= walls[-1],
                  failures, f"{arm}: continuous wall time fell short")
            check(last["phase"] == "pause" and last["provider_calls"] == 0
                  and last["report"]["control_reason"] == "pause",
                  failures, f"{arm}: monitor did not end with a zero-provider pause")
        if stopped:
            summary[arm].update(audit_journal(root, arm, last, duration, failures))
    if failures:
        status = "FAIL"
    elif interrupted or stopped and (len(terminal) != len(ARMS)
                                    or any(t["status"] != "complete" for t in terminal.values())):
        status = "PARTIAL"
    elif stopped and duration == WALL_SECONDS:
        status = "PASS"
    elif stopped:
        status = "SMOKE_PASS"
    else:
        status = "RUNNING"
    shared = samples["grounded"]
    return {"status": status, "duration_s": duration, "arms": summary, "failures": failures,
            "observed_shared_cpu_s": max((s["cpu_total_s"] for s in shared), default=None),
            "observed_shared_rss_bound_kib": max(
                (s["self_rss_kib"] + s["child_rss_peak_kib"] for s in shared), default=None),
            "observed_shared_disk_bytes": max((s["disk_bytes"] for s in shared), default=None),
            "real_model_evaluation": "NOT_RUN"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--stopped", action="store_true",
                        help="Replay both native trajectories after the executor exits")
    args = parser.parse_args()
    result = score(args.run_directory, stopped=args.stopped)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(int(result["status"] == "FAIL"))
