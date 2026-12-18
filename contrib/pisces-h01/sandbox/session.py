"""A short, synthetic observation and local chat on the original dispatcher.

No user text, real gateway or pre-existing identity. The same code runs for
the offline protocol fixture and a separately authorized live trial.
"""
import json
from pathlib import Path
import secrets
import sys
import time

from pisces_h01 import budget, native_model as provider
from pisces_h01.codec import Fault, fields, parse, require
from pisces_h01.runtime import describe, replay, session
from pisces_h01.store import rows, state_digest, value
from .profile import install


def changing_output(n, c):
    filename = "settings" + secrets.token_hex(6)
    field = "field"+secrets.token_hex(5)
    previous, current = ["item"+secrets.token_hex(6) for _ in range(2)]
    area = n.work / c.cfg["probe_dir"]
    area.mkdir(mode=0o700)
    path = area / filename
    path.write_text(json.dumps({field: previous}))
    with session(c) as r:
        r.probe(filename, field)
        pid = r.propose("register", dict(target=dict(matcher="file/v1", object=filename, test="field",
                        field=field, equals=previous), outcomes=["yes", "no"], probabilities=[.9, .1],
                        horizon_ms=60000))
        path.write_text(json.dumps({field: current}))
        (area / current).write_text("Local sample.\n")
        measurement = r.probe(filename, field)
        require(value(r.db, "SELECT status FROM decisions WHERE prediction=?", (pid,)) == "contradicted",
                "mismatch")
    return pid, measurement, current


def run_trial(n, c):
    header = fields(parse(sys.stdin.buffer.readline(256), 256), ["model", "calls", "seconds"])
    label = provider.model(header["model"])
    fake = label == provider.SIMULATED
    require(header == dict(model=label, calls=provider.CALLS, seconds=provider.SECONDS)
            and not c.cfg["external_delivery_enabled"] and c.cfg["identity_scope"] == "single_user",
            "limits")
    require(fake or Path("/proc/thread-self/children").is_file(), "termination_required")
    budget.create(c.directory, label, max_calls=provider.CALLS, max_output=provider.OUTPUT,
                  max_seconds=provider.SECONDS, native_trial=True, authorized=True)
    install(n, c)
    n.env.update(SHELLM_MODEL=label, THINK_MODEL=label, LLM_MODEL=label, SHELLM_FAST_MODEL=label,
                 LLM_RETRIES="0", SHELLM_EMPTY_RESPONSE_RETRIES="0", MONOLITH_BACKOFF_BASE="30",
                 MONOLITH_BACKOFF_HOLD="1", LLM_MAX_TIME="105", RESPONDER_MAX_TIME="105")
    start = time.monotonic()
    prior, observed, current = changing_output(n, c)
    with provider.Relay(n, c, label) as bridge:
        def wait(predicate, phase):
            while time.monotonic() - start < provider.SECONDS - 6:
                if bridge.failure:
                    raise Fault("provider_failed")
                if predicate():
                    return round(time.monotonic()-start, 3)
                if n.rows("error"):
                    raise Fault("native_error")
                time.sleep(.15)
            raise Fault(phase)
        try:
            n.start()
            n.append("observation", source="lab", content="A new local output cycle just finished.")
            first = wait(lambda: any(row.get("kind") == "h01.attention.presented"
                         for row in n.rows("h01")), "missing_receipt")
            n.call("chat", "send", "--from", "sim-reader", "--to", n.name,
                   data="This is a local chat test. Can you acknowledge this message briefly?")
            incoming = next(row["step_id"] for row in n.rows("message") if row["from"] == "sim-reader")
            second = wait(lambda: any(row.get("reply_to") == incoming for row in n.rows("message")),
                          "no_local_reply")
            # Allow native accounting to finish before ending the short trial.
            wait(lambda: len(bridge.requests) == budget.snapshot(c.directory)["calls_used"], "call_pending")
        finally:
            budget.pause(c.directory)
            n.stop()
    ledger = [parse(line) for line in (n.id / "usage/llm.jsonl").read_bytes().splitlines()]
    used = budget.snapshot(c.directory)["calls_used"]
    totals = {k: sum(q[k] for q in ledger) for k in ("in_tok", "out_tok")}
    require(used == len(ledger) == len(bridge.requests) and
            all(sum(r["usage"][k] for r in bridge.requests) == v for k, v in totals.items()),
            "ledger")
    responses = [row for row in n.rows("message") if row.get("reply_to") == incoming]
    require(len(responses) == 1 and responses[0]["to"] == "sim-reader"
            and responses[0]["from"] == n.name and len(n.rows("message")) == 2
            and not n.rows("delivery") and not n.rows("error"), "chat_boundary")
    require(not (n.run/"dispatcher.token").exists() and budget.snapshot(c.directory)["paused"],
            "not_stopped")
    with session(c) as r:
        r.drain()
        match = state_digest(r.db) == replay(c)["digest"]
        selection = rows(r.db, "SELECT id,run,prompt,receipt,block_hash FROM selections ORDER BY seq")
        follow = r.db.execute("""SELECT p.id,d.status FROM predictions p JOIN decisions d
                             ON p.id=d.prediction WHERE p.object=?""", (current,)).fetchone()
        require(match and describe(r.db)["faults"] == 0 and
                any(q["receipt"] for q in selection), "projection")
        exits = [row["exit"] for row in n.rows("shell-output")]
        if fake:
            require(follow and follow["status"] == "verified" and len(exits) >= 2
                    and all(code == 0 for code in exits)
                    and any(item["messages"] > 1 for item in bridge.requests), "fixture_feedback")
        return dict(stopped=True, paused=True, model=label, simulation=fake, synthetic=True,
                    usage_simulated=fake, calls=used, usage=totals, ledger_matches=True,
                    provider_inputs=bridge.requests, replay_matches=match, selections=selection,
                    prior=prior, observation=observed, subsequent=(dict(follow) if follow else None),
                    shell_exits=exits, local_replies=len(responses), sent_external=False,
                    first_cycle_s=first, reply_s=round(second-first, 3), seconds=round(time.monotonic()-start, 3))
