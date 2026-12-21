"""A single bounded, private Monolith wake. No chat stimulus, detached process or new agent."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from collections import Counter

from pisces_h01 import attention, budget, library, limits, native_model as provider
from pisces_h01.codec import (Fault, canonical, fields, number, parse, require, uid)
from pisces_h01.runtime import describe, replay, session
from pisces_h01.store import rows, state_digest
from . import archive_policy, vault
from .profile import install
from .session import ledger_count

LIMIT = 3 * 1024**2
TURNS = 3
ACTIVITY = ("action", "observation", "thought", "idle", "final", "error", "shell-output",
            "h01.request", "shellm-run", "message", "delivery")


def ending(report):
    """Use receipts, not the model's explanation. Preserve uncertainty at a ceiling."""
    result = report.get("result", {})
    requests = report.get("requests", [])
    last = requests[-1] if requests else {}
    if not result:
        return report.get("failure", "no_checkpoint")
    if result["interrupted"]:
        label = last.get("unavailable", "network")
        require(label in provider.UNAVAILABLE, "unknown_outage")
        return "provider_" + label
    if report.get("cut"):
        require(report["cut"] in provider.STOPS and not result["complete"],"invalid_boundary")
        return report["cut"]
    if result["complete"]:
        return "final_at_limit" if last.get("wake_turns") == 1 else "voluntary_final"
    if result["counts"]["final"]:
        return "final_with_error"
    if result["calls"] >= report["calls_limit"]:
        return "call_limit_without_final"
    return "native_error" if result["counts"]["error"] or result["native_exit"] else "no_final"


def check_boundary(value, complete, missing):
    """Checked separately from the native ledger, which contains accepted answers only."""
    from pisces_h01.diagnostic import usage
    from pisces_h01.limits import EFFORTS
    fields(value, ("reason", "effort", "max_output", "elapsed_ms"),
           ("refused_usage", "worker_seconds","window_ms","progress_events","quiet_ms"))
    success = ("voluntary_final", "final_at_limit")
    stopped = ("final_with_error", "call_limit_without_final", "native_error", "no_final",*provider.STOPS)
    rejected = tuple("provider_" + x for x in provider.UNAVAILABLE)
    require(value["reason"] in (success if complete else rejected if missing else stopped)
            and value["effort"] in EFFORTS and not (complete and missing), "boundary")
    number(value["max_output"], 1, limits.SHARED_OUTPUT, integer=True)
    number(value["elapsed_ms"], 0, 10800000, integer=True)
    if "worker_seconds" in value:
        number(value["worker_seconds"], 1, limits.SHARED_SECONDS, integer=True)
    if "window_ms" in value:
        require("worker_seconds" in value, "missing_clock")
        number(value["window_ms"],1,10800000,integer=True)
    if "quiet_ms" in value or "progress_events" in value:
        require("window_ms" in value and "quiet_ms" in value and "progress_events" in value,"clock")
        for k in ("progress_events","quiet_ms"):
            number(value[k],0,10800000,integer=True)
    if "refused_usage" in value:
        require(missing == 1 and value["reason"] in rejected, "not_refused")
        counts = usage(value["refused_usage"])
        require(counts.get("think_tok", 0) <= counts.get("out_tok", 0), "refusal_usage")
    return value


def boundary(report):
    r, last = report["result"], report["requests"][-1]
    detail = dict(reason=ending(report), effort=last["requested_effort"],
                  max_output=last["max_output"], elapsed_ms=round(last["rtt_s"] * 1000))
    for k in ("worker_seconds","window_ms","quiet_ms","progress_events"):
        if k in last:
            detail[k] = last[k]
    if "measured" in last:
        detail["refused_usage"] = last["measured"]
    return check_boundary(detail, r["complete"], len(r["interrupted"]))


def run_private(n, c):
    state = {"phase": "bootstrap"}
    try:
        return {"result": step(n, c, state)}
    except Exception as e:
        info = dict.fromkeys(provider.COUNTS, -1)
        try:
            cap = budget.snapshot(c.directory)
            if cap:
                budget.pause(c.directory)
                info.update(reserved=cap["calls_used"], paused=1)
            info.update(ledger=ledger_count(n), errors=len(n.rows("error")),
                        shell_blocks=len(n.rows("shell-output")), presentations=sum(
                            r["kind"] == "h01.attention.presented" for r in n.rows("h01")))
        except Exception:
            pass
        category = str(e) if isinstance(e, (ValueError, Fault)) else type(e).__name__
        info.update(phase=state["phase"], category=category if category in provider.FAILURES
                    else "controller_error")
        return {"failure": provider.failure_report(info)}


def verify_context(prompt, events, reference, edition):
    """Require the selected block in the real first Monolith request, before sending."""
    chosen = [s for s in events if s.get("kind")=="h01.attention.selected" and
              s.get("payload",{}).get("library_ref")==reference]
    require(len(chosen)==1,"missing_receipt")
    item=chosen[0]
    meta=item["payload"]
    matches=[m[1] for q in prompt["messages"] if q["role"]=="user"
             for m,block in attention.blocks(q["content"])
             if attention.sha(block)==meta["block_hash"]]
    require(len(matches)==1,"missing_receipt")
    data=parse(matches[0],32768)
    reading=data.get("library") or {}
    offers=[s["payload"] for s in events if s.get("kind")=="h01.library.offered"
            and s.get("step_id")==reference]
    offer=offers[0] if len(offers)==1 else None
    require(data["selection"]==attention.compact(item["step_id"]) and
            reading.get("ref")==reference and library.matches_listing(reading,edition,offer) and
            ("untrusted_opening" in reading) is (edition==1),"missing_receipt")


def step(n, c, state):
    header = fields(parse(sys.stdin.buffer.readline(LIMIT+1), LIMIT),
                    ("model", "calls", "seconds", "edition", "draft", "feeds"),
                    ["book", "public_reads", "session", "slack", "max_output", "shared_output", "shared_timeout","inline"])
    reads = header.get("public_reads", 0)
    pin = provider.model(header["model"])
    extended="session" in header
    connected="inline" in header
    if connected:
        require(extended and header["inline"] is True and "slack" not in header,"priority_only")
    grant=None
    if "slack" in header:
        from . import slack_gate,slack_native
        grant=slack_gate.ticket(header["slack"],pin!=provider.SIMULATED)
        require(grant["kind"]=="note" and not reads and not extended and header["edition"]>1,
                "one_note_only")
    window=library.validate_window(header["session"]) if extended else {}
    maximum = number(header.get("max_output",provider.OUTPUT), 1, provider.OUTPUT, integer=True)
    require(extended or not {"shared_output","shared_timeout"}.intersection(header), "not_a_session")
    worker_seconds = number(header.get("shared_timeout", limits.WORKER_SECONDS), 1,
                            limits.SHARED_SECONDS if extended else limits.WORKER_SECONDS, integer=True)
    shared_output = number(header.get("shared_output",maximum), 1,
                           limits.SHARED_OUTPUT if extended else provider.OUTPUT, integer=True)
    turns = window["requests_left"] if extended else number(header["calls"],1,TURNS,integer=True)
    seconds=window.get("seconds_left", provider.SECONDS)
    require(header["calls"] == turns and header["seconds"] == seconds and seconds >= 130 and
            (not extended or header["edition"]>1 and header["draft"] is None and not header["feeds"]) and
            n.name == "pisces" and c.cfg["h01_enabled"] and not c.cfg["external_delivery_enabled"]
            and c.cfg["identity_scope"] == "single_user", "limits")
    require(pin == provider.SIMULATED or Path("/proc/thread-self/children").is_file(), "termination_required")
    require(not (n.run/"dispatcher.token").exists() and not (n.run/"step_pids").exists(), "not_stopped")
    prior = len(n.rows())
    offset = ledger_count(n)
    budget.create(c.directory, pin, max_calls=turns, max_output=maximum, max_seconds=seconds,
                  native_trial=not extended, private_session=extended, authorized=True,
                  shared_output=shared_output if extended else None,
                  shared_timeout=worker_seconds if extended else None)
    install(n, c)
    n.env.update(SHELLM_MODEL=pin, THINK_MODEL=pin, LLM_MODEL=pin, SHELLM_FAST_MODEL=pin,
                 LLM_RETRIES="0", SHELLM_EMPTY_RESPONSE_RETRIES="0",
                 LLM_MAX_TIME=str(seconds if extended else limits.adapter_seconds(worker_seconds)),
                 HEADLONG_H01_WINDOW="1" if extended else "0",
                 # The stock rollup builder can cross more than one tier
                 # boundary at once. Defer excess seals to the next wake so
                 # two calls remain for a native command and its feedback.
                 ROLLUP_MAX_SEALS="1", SHELLM_MAX_ITERATIONS="" if extended else str(turns),
                 SHELLM_MAX_TOKENS=str(shared_output),
                 MONOLITH_SHARE_HINT_EVERY="0")
    edition = number(header["edition"], 1, archive_policy.EXTENDED, integer=True)
    with session(c) as r:
        r.drain()
        ref = library.offer(r, header["draft"], header["feeds"], edition,
                            book=header.get("book"), public_reads=reads, window=header.get("session"),
                            slack="note" if grant else None)
        if grant:
            anchor=slack_native.at_root(r,grant)
    del header
    state["phase"] = "dispatch"
    try:
        with provider.Relay(n, c, pin, allow_outage=True, public_reads=reads,
                            session_calls=turns if extended else None) as bridge:
            def first_request(prompt):
                if provider.task_hint(prompt)=="monolith":
                    verify_context(prompt,n.rows("h01"),ref,edition)
                    bridge.check_prompt=None
            bridge.check_prompt=first_request
            if connected:
                from .inline import Responder
                bridge.inline=Responder(bridge)
                bridge.stack.callback(bridge.inline.close)
            # One operator interval uses the stock foreground step. A concurrent
            # dispatcher would arm its own timer and exceed the interval grant.
            command = n.call("setsid", "--wait", "thinkers", "step", "monolith",
                             timeout=seconds-15, check=False)
            require(bridge.failure!="missing_receipt","missing_receipt")
            require(not bridge.failure, "provider_failed")
    finally:
        budget.pause(c.directory)
    state["phase"] = "accounting"
    cap = budget.snapshot(c.directory)
    usage_file = n.id/"usage/llm.jsonl"
    ledger = [parse(l) for l in usage_file.read_bytes().splitlines()[offset:]] if usage_file.exists() else []
    usage = {k:sum(l[k] for l in ledger) for k in ("in_tok","out_tok")}
    require(len(ledger) == len(bridge.requests) and len(bridge.interrupted) <= 1
            and 1 <= len(ledger) + len(bridge.interrupted) == cap["calls_used"] <= turns
            and Counter((l["in_tok"],l["out_tok"]) for l in ledger) ==
            Counter((l["usage"]["in_tok"],l["usage"]["out_tok"]) for l in bridge.requests), "ledger")
    state["phase"] = "projection"
    with session(c) as r:
        r.drain()
        require(state_digest(r.db) == replay(c)["digest"] and not describe(r.db)["faults"], "projection")
        selected = rows(r.db, "SELECT decision,run,prompt,receipt FROM selections WHERE seq>?", (prior,))
        require(len(selected) == 1 and all(selected[0][q] for q in ("run","prompt","receipt")),
                "missing_receipt")
        meta = json.loads(selected[0]["decision"])
        require(meta.get("library_ref") == ref and (edition > 1 or meta.get("draft_opening")),
                "missing_receipt")
    new = n.rows()[prior:]
    counts = {k:sum(i["type"] == k for i in new) for k in ACTIVITY}
    embedded=bridge.inline.entries if connected else []
    posted=sum(item["decision"] not in ("no-reply","reply-failed") for item in embedded)
    require(counts["shellm-run"] == 1 and counts["message"]==len(embedded)+posted
            and counts["delivery"]==posted and not (connected and any(s["type"]=="slack-draft" for s in new)),
            "chat_boundary")
    require(not (n.run/"dispatcher.token").exists() and not (n.run/"step_pids").exists()
            and cap["paused"], "not_stopped")
    exits = [i["exit"] for i in new if i["type"] == "shell-output"]
    data=dict(model=pin, root=n.root, prior_steps=prior, steps=len(n.rows()), edition=edition,
                draft_opening=meta["draft_opening"], presented=True, ledger_matches=True,
                replay_matches=True, paused=True, stopped=True, sent_external=False,
                calls=cap["calls_used"], usage=usage, counts=counts, shell_exits=exits,
                interrupted=bridge.interrupted,
                request_hashes=[s["sha256"] for s in bridge.requests],
                native_exit=command.returncode, complete=(not bridge.interrupted and command.returncode == 0 and
                counts["final"] > 0 and counts["error"] == 0 and bool(exits) and exits[-1] == 0))
    if bridge.cut:
        require(extended and not counts["final"] and not bridge.interrupted, "unexpected_cut")
        data["cut"]=bridge.cut
    if embedded:
        data["inline"]=embedded
        data["sent_external"]=any(item["decision"]=="delivered" for item in embedded)
    if grant:
        if data["complete"] and not any(exits):
            outcome=slack_native.finish(n,c,grant,prior,anchor)
        else:
            outcome="no-reply"
        new=n.rows()[prior:]
        counts.update({k:sum(i["type"]==k for i in new) for k in ("message","delivery")})
        data.update(slack=outcome,sent_external=outcome=="delivered",steps=len(n.rows()))
    return data


def audit(data, pin, requests, edition, *, turns=TURNS,exchange=None,cut=None,channel=None):
    """Only finite numeric metrics, booleans and opaque references leave the private namespace."""
    number(turns,1,180,integer=True)
    fields(data, ["model","root","prior_steps","steps","edition","draft_opening","presented",
                  "ledger_matches","replay_matches","paused","stopped","sent_external","calls",
                  "usage","counts","shell_exits","request_hashes","native_exit","complete","interrupted"],
                  ("slack",) if exchange else (("cut",) if cut else ())+(("inline",) if channel else ()))
    embedded=[]
    if channel:
        require(not exchange and channel.period.real is (pin!=provider.SIMULATED),"inline_transport")
        channel.audited(data)
        embedded=channel.entries
    if cut:
        require(not exchange and cut in provider.STOPS and data.get("cut")==cut and not data["complete"]
                and not data["counts"]["final"] and not data["interrupted"],"cut_receipt")
    if exchange:
        exchange.expect(data)
    uid(data["root"])
    require(number(data["steps"], 1, integer=True) > number(data["prior_steps"], integer=True)
            and data["edition"] == edition and data["draft_opening"] is (edition == 1), "continuity")
    require(all(data[k] is True for k in ("presented","ledger_matches","replay_matches","paused","stopped"))
            and (exchange is not None or data["sent_external"] is any(
                e["decision"]=="delivered" for e in embedded)), "permissions")
    interrupted = [x["sha256"] for x in requests if x.get("unavailable") in provider.UNAVAILABLE]
    valid = [x for x in requests if "usage" in x]
    require(len(interrupted) <= 1 and len(interrupted)+len(valid)==len(requests)
            and data["interrupted"] == interrupted
            and data["model"] == pin and number(data["calls"], 1, turns, integer=True) == len(requests)
            and data["request_hashes"] == [x["sha256"] for x in valid]
            and data["request_hashes"]+interrupted == [x["sha256"] for x in requests]
            and data["usage"] == {k:sum(x["usage"][k] for x in valid) for k in ("in_tok","out_tok")},
            "usage_mismatch")
    counts = fields(data["counts"], ACTIVITY)
    for n in counts.values():
        number(n, 0, 256, integer=True)
    expected=int(exchange is not None and data["slack"]!="no-reply")
    expected+=sum(item["decision"] not in ("no-reply","reply-failed") for item in embedded)
    require(counts["delivery"]==expected and counts["message"]==expected+len(embedded)
            and counts["shellm-run"] == 1, "scope")
    codes = data["shell_exits"]
    require(type(codes) is list and len(codes) == counts["shell-output"] <= turns, "execution")
    for code in codes:
        number(code, 0, 255, integer=True)
    code = number(data["native_exit"], -255, 255, integer=True)
    require(data["complete"] is (not interrupted and code == 0 and counts["final"] > 0 and counts["error"] == 0
                                 and bool(codes) and codes[-1] == 0), "completion")
    return data
