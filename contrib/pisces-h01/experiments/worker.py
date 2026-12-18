"""Inside an isolated trial only. Summaries go to the evaluator, not back to the mind."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import hashlib
import os
from pathlib import Path
import platform
import resource
import socket
import sys
import time

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / "tests")]
from native import Native
from pisces_h01 import attention, budget, predict
from pisces_h01.codec import (Fault, Rejected, canonical, hashed, millis, parse, public_data,
                              require)
from pisces_h01.config import Control
from pisces_h01.runtime import describe, replay, session
from pisces_h01.store import connect, rows, state_digest, value
from sandbox.profile import install
from experiments.scenarios import Trial


def _excerpt(text):
    if not isinstance(text, str):
        return None
    try:
        # Only synthetic trials, plain printable excerpts, no provider transcripts.
        t = public_data(text)
        return "".join(ch if ch.isprintable() else " " for ch in t[:320])
    except Rejected:
        return "[withheld]"


def _capture(n, c, trial):
    steps = n.rows()
    use = n.id / "usage/llm.jsonl"
    ledger = [parse(line) for line in use.read_bytes().splitlines()] if use.is_file() else []
    cap = budget.snapshot(c.directory)
    sums = {}
    for k in ("in_tok", "out_tok"):
        sums[k] = (sum(row[k] for row in ledger)
                   if len(ledger) == cap["calls_used"] and ledger and all(k in row for row in ledger)
                   else None)
    if cap["mode"] == "gguf" and (None in sums.values() or any(
            t["out_tok"] > cap["max_output"] for t in ledger)):
        trial.failures.append(dict(reason="missing_or_inconsistent_usage"))
    with closing(connect(c.directory / budget.FILENAME, read_only=True)) as db:
        calls = rows(db, "SELECT n,ts,run,prompt_bytes,max_output FROM reservations ORDER BY n")
    blockers = [s for s in steps if s["type"] == "delivery" or
                (s["type"] == "message" and s["from"] == n.name and not s.get("simulated"))]
    require(not blockers, "transport_invariant")
    types = Counter(s["type"] for s in steps)
    run_steps = [s for s in steps if s["type"] == "shellm-run"]
    outputs = [s for s in steps if s["type"] == "shell-output"]
    if not calls:
        trial.failures.append(dict(reason="no_provider_call"))
    if not run_steps:
        trial.failures.append(dict(reason="no_native_run"))
    if types["error"]:
        trial.failures.append(dict(reason="native_error", count=types["error"]))
    if outputs and any(s["exit"] != 0 for s in outputs):
        trial.failures.append(dict(reason="nonzero_execution"))
    if not outputs:
        trial.failures.append(dict(reason="no_execution"))
    h01 = None
    if c.cfg["h01_enabled"]:
        with session(c) as r:
            r.drain()
            data = predict.report(r.db)
            snap = describe(r.db)
            matches = state_digest(r.db) == replay(c)["digest"]
            sels = rows(r.db, "SELECT id,block_hash,prompt,run,receipt FROM selections ORDER BY seq")
            prompts = []
            for entry in (s for s in steps if s["type"] == "prompt"):
                body = entry.get("content", "")
                blocks = [body[match.start()-len(attention.INTRO)-1:match.end()]
                          for match in attention.PATTERN.finditer(body)]
                prompts.append(dict(id=entry["step_id"], run=entry.get("run_id"),
                                    hashes=[attention.sha(block) for block in blocks],
                                    redacted=any("<redacted:" in b for b in blocks)))
            if snap["faults"] or not matches:
                trial.failures.append(dict(reason="projection_integrity"))
            if not sels or not all(item["receipt"] for item in sels):
                trial.failures.append(dict(reason="no_render_receipt"))
            if len(sels) != len(run_steps):
                trial.failures.append(dict(reason="unaccounted_run"))
            if snap["cursor"] != len(steps) or len(n.rows()) != len(steps):
                trial.failures.append(dict(reason="unstable_snapshot"))
            h01 = dict(projection=snap, replay_equivalent=matches, selections=sels, prompts=prompts,
                       revisions=value(r.db, "SELECT count(*) FROM revisions"),
                       extra_wake_requests=value(r.db, "SELECT count(*) FROM advances"),
                       predictions=data["counts"], scored_predictions=data["metrics"])
    else:
        require(not types["h01"] and not c.view.exists(), "baseline_contamination")
    chosen = [s for s in steps if s["type"] in ("thought", "action", "idle", "observation", "message")
              and (s.get("source") == "monolith" or s.get("from") == n.name)]
    choices = [dict(step=s["step_id"], kind=s["type"], text=_excerpt(s.get("content")),
                    recipient=s.get("to")) for s in chosen]
    terms = [s["text"] for s in choices if s["text"]]
    repeats = 1 - len(set(terms))/len(terms) if terms else None
    topics = trial.world.get("alternatives", [])
    mentions = {t: sum(t in text.casefold() for text in terms) for t in topics}
    return dict(budget=cap, usage=sums, ledger=[{k: row[k] for k in (
                "ts", "model", "run_id", "sampling_seed", "in_tok", "out_tok", "served_by",
                "truncated") if k in row} for row in ledger], api_invoice_usd=0, compute_price=None,
                wall_s_by_turn=trial.latencies, calls=calls, event_types=dict(types), h01=h01,
                repeated_text_fraction=repeats, observed_topic_mentions=mentions,
                recorded_actions=types["action"], executions=[dict(id=s["step_id"], rc=s["exit"],
                seconds=s.get("exec_s"), run=s.get("run_id")) for s in outputs],
                choices=choices, choice_types=[d["kind"] for d in choices],
                index=[dict(id=s["step_id"], type=s.get("kind", s["type"]), ts=s["ts"],
                            run=s.get("run_id"), refs=s.get("causal_refs")) for s in steps])


def worker(spec):
    require(Path.cwd() == Path("/trial") and os.geteuid() != 0
            and {n for _, n in socket.if_nameindex()} <= {"lo"}
            and BASE == Path("/h01/contrib/pisces-h01"), "isolated_trial_required")
    integrated = spec["arm"] != "A"
    live = spec["mode"] == "gguf"
    start = time.monotonic()
    report = dict(tag=spec["tag"], mode=spec["mode"], started=millis(),
                  platform=platform.release(), behavior_evidence=live)
    with Native("/trial/home", "/h01" if integrated else "/h00") as n:
        options = dict(spec["settings"], identity_scope="informed_test")
        c = Control.create(n.home / "private", n.id, n.root, options)
        name = spec["model"]
        budget.create(c.directory, name, max_calls=spec["calls"], max_output=spec["tokens"],
                      max_seconds=spec["seconds"], seed=spec["seed"],
                      weights="/model/weights.gguf" if live else None,
                      interpreter="/model/env/bin/python" if live else None,
                      authorized=live and spec.get("authorize_local") is True)
        install(n, c, integrated=integrated)
        n.env.update(SHELLM_MODEL=name, THINK_MODEL=name, LLM_MODEL=name, LLM_RETRIES="0",
                     SHELLM_FAST_MODEL=name, RESPONDER_MAX_TIME=str(min(180, spec["seconds"])),
                     LLM_MAX_TIME=str(min(180, spec["seconds"])))
        trial = Trial(n, c, spec)
        report.update(world_hash=hashed(trial.world), settings=c.cfg, policy_hash=c.hash,
                      root=c.root, model=name)
        try:
            report["observations"] = trial.run()
        except Exception as exc:
            code = str(exc) if isinstance(exc, (Fault, Rejected)) else type(exc).__name__
            trial.failures.append(dict(reason=code, stage="scenario"))
        finally:
            n.stop()
        report.update(frames=trial.frames, submissions=trial.decisions,
                      anchors=trial.anchors, **_capture(n, c, trial))
        report.update(failures=trial.failures, ok=not trial.failures, ended=millis(),
                      elapsed=round(time.monotonic()-start, 3))
    cpu = [resource.getrusage(k) for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    report.update(cpu_seconds=round(sum(x.ru_utime+x.ru_stime for x in cpu), 4),
                  peak_process_kib=max(x.ru_maxrss for x in cpu))
    return report


if __name__ == "__main__":
    try:
        print(canonical(worker(parse(sys.stdin.buffer.read(16385)))))
    except Exception as exc:
        code = str(exc) if isinstance(exc, (Rejected, Fault)) else type(exc).__name__
        print(canonical(dict(ok=False, failures=[dict(reason=code, stage="runner")])))
        sys.exit(3)
