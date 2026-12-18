"""A short, synthetic observation and local chat on the original dispatcher.

No user text, real gateway or pre-existing identity. The same code runs for
the offline protocol fixture and a separately authorized live trial.
"""
import json
from collections import Counter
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


def trial_report(n, c):
    state = {"phase": "bootstrap"}
    try:
        return dict(result=run_trial(n, c, state))
    except Exception as exc:
        # Preserve evidence even when a temporary controller dies, without
        # handing any exceptions, personal data or model text to its caller.
        category = str(exc) if isinstance(exc, (Fault, ValueError)) else type(exc).__name__
        info = dict.fromkeys(provider.COUNTS, -1)
        try:
            cap = budget.snapshot(c.directory)
            if cap:
                info.update(reserved=cap["calls_used"], paused=int(cap["paused"]))
            info["dispatcher"] = int((n.run/"dispatcher.token").exists())
            info["ledger"] = ledger_count(n)
            info["presentations"] = sum(row.get("kind") == "h01.attention.presented"
                                        for row in n.rows("h01"))
            info["shell_blocks"] = len(n.rows("shell-output"))
            info["bad_exits"] = sum(row.get("exit") != 0 for row in n.rows("shell-output"))
            info["messages"] = len(n.rows("message"))
            info["local_replies"] = sum(bool(row.get("reply_to")) for row in n.rows("message"))
            info["deliveries"] = len(n.rows("delivery"))
            info["errors"] = len(n.rows("error"))
            candidates = [item for row in n.rows("h01") if row["kind"] == "h01.attention.selected"
                          for item in row["payload"]["ranked"] if item["kind"] == "prediction_error"]
            info["selected_errors"] = sum(i["reason"].startswith("selected") for i in candidates)
            info["sensitive_drops"] = sum(i["reason"] == "sensitive" for i in candidates)
            info["limited"] = sum(i["reason"] in ("byte_budget", "count_limit") for i in candidates)
            info["actions"] = len(n.rows("action"))
            info["idle"] = len(n.rows("idle"))
            info["proposals"] = len(n.rows("h01.request"))
            info["registered"] = sum(row["kind"] == "h01.prediction.registered" for row in n.rows("h01"))
        except Exception:
            pass
        info.update(phase=state["phase"], category=category if category in provider.FAILURES
                    else "controller_error")
        return dict(failure=provider.failure_report(info))


def ledger_count(n):
    path = n.id / "usage/llm.jsonl"
    return path.read_bytes().count(b"\n") if path.exists() else 0


def drain(n, c, bridge, wait, remaining):
    """Deactivate routing before waiting for native step and LLM accounting.

    A reply on a socket is not a usage receipt. The llm adapter still has to
    deliver the response and bin/llm has to append its own ledger. The last
    shell block and responder's person notes can still be in flight, too.
    """
    require(remaining > 6, "drain_timeout")
    n.drain_steps(max(1, min(105, int(remaining)-6)), wait=wait, timeout=min(20, remaining-1))
    wait(lambda: ledger_count(n) == len(bridge.requests) == budget.snapshot(c.directory)["calls_used"],
         "call_pending")


def run_trial(n, c, state):
    header = fields(parse(sys.stdin.buffer.readline(256), 256), ["model", "calls", "seconds"], ["overlap"])
    label = provider.model(header["model"])
    fake = label == provider.SIMULATED
    overlap = header.pop("overlap", False)
    require((overlap is False or (overlap is True and fake))
            and header == dict(model=label, calls=provider.CALLS, seconds=provider.SECONDS)
            and not c.cfg["external_delivery_enabled"] and c.cfg["identity_scope"] == "single_user",
            "limits")
    require(fake or Path("/proc/thread-self/children").is_file(), "termination_required")
    budget.create(c.directory, label, max_calls=provider.CALLS, max_output=provider.OUTPUT,
                  max_seconds=provider.SECONDS, native_trial=True, authorized=True)
    install(n, c)
    n.env.update(SHELLM_MODEL=label, THINK_MODEL=label, LLM_MODEL=label, SHELLM_FAST_MODEL=label,
                 LLM_RETRIES="0", SHELLM_EMPTY_RESPONSE_RETRIES="0", MONOLITH_BACKOFF_BASE="30",
                 MONOLITH_BACKOFF_HOLD="1", LLM_MAX_TIME="105", RESPONDER_MAX_TIME="105",
                 RESPONDER_PERSON_NOTES_SYNC="1")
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
            state["phase"] = "dispatch"
            n.start()
            n.append("observation", source="lab", content="A new local output cycle just finished.")
            state["phase"] = "presentation"
            first = wait(lambda: any(row.get("kind") == "h01.attention.presented"
                         for row in n.rows("h01")), "missing_receipt")
            state["phase"] = "reply"
            n.call("chat", "send", "--from", "sim-reader", "--to", n.name,
                   data="This is a local chat test. Can you acknowledge this message briefly?")
            incoming = next(row["step_id"] for row in n.rows("message") if row["from"] == "sim-reader")
            if overlap:
                n.append("observation", source="lab", content="Another local interval just ended.")
            second = wait(lambda: any(row.get("reply_to") == incoming for row in n.rows("message")),
                          "no_local_reply")
            state["phase"] = "accounting"
            drain(n, c, bridge, wait, provider.SECONDS-(time.monotonic()-start)-6)
        finally:
            budget.pause(c.directory)
            n.stop()
    state["phase"] = "verification"
    ledger = [parse(line) for line in (n.id / "usage/llm.jsonl").read_bytes().splitlines()]
    used = budget.snapshot(c.directory)["calls_used"]
    totals = {k: sum(q[k] for q in ledger) for k in ("in_tok", "out_tok")}
    require(used == len(ledger) == len(bridge.requests) and
            Counter((q["in_tok"], q["out_tok"]) for q in ledger) ==
            Counter((r["usage"]["in_tok"], r["usage"]["out_tok"]) for r in bridge.requests),
            "ledger")
    responses = [row for row in n.rows("message") if row.get("reply_to") == incoming]
    require(len(responses) == 1 and responses[0]["to"] == "sim-reader"
            and responses[0]["from"] == n.name and len(n.rows("message")) == 2
            and not n.rows("delivery") and not n.rows("error"), "chat_boundary")
    require(not (n.run/"dispatcher.token").exists() and not (n.run/"step_pids").exists()
            and budget.snapshot(c.directory)["paused"],
            "not_stopped")
    state["phase"] = "projection"
    with session(c) as r:
        r.drain()
        match = state_digest(r.db) == replay(c)["digest"]
        selection = rows(r.db, "SELECT id,run,prompt,receipt,block_hash FROM selections ORDER BY seq")
        follow = r.db.execute("""SELECT p.id,d.status FROM predictions p JOIN decisions d
                             ON p.id=d.prediction WHERE p.object=?""", (current,)).fetchone()
        require(match and describe(r.db)["faults"] == 0 and
                any(q["receipt"] for q in selection), "projection")
        exits = [row["exit"] for row in n.rows("shell-output")]
        require(exits and all(code == 0 for code in exits), "execution")
        if fake:
            require(follow and follow["status"] == "verified" and len(exits) >= 2
                    and all(code == 0 for code in exits)
                    and any(item["messages"] > 1 for item in bridge.requests), "fixture_feedback")
        return dict(stopped=True, paused=True, drained=True, model=label, simulation=fake, synthetic=True,
                    usage_simulated=fake, calls=used, usage=totals, ledger_matches=True,
                    provider_inputs=bridge.requests, replay_matches=match, selections=selection,
                    prior=prior, observation=observed, subsequent=(dict(follow) if follow else None),
                    shell_exits=exits, local_replies=len(responses), sent_external=False,
                    first_cycle_s=first, reply_s=round(second-first, 3), seconds=round(time.monotonic()-start, 3))
