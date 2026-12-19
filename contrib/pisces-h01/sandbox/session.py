"""Bounded trials on the original dispatcher.

The synthetic trial accepts no user text or history. The separate local
operator command uses a private, version-bound slot and one stdin message.
Both are closed to external delivery. Only a separate private DM grant can
hand one validated native reply to an operator outside the namespace.
"""
import json
from collections import Counter
from pathlib import Path
import secrets
import sys
import time

from pisces_h01 import budget, native_model as provider
from pisces_h01.codec import Fault, fields, number, parse, require
from pisces_h01.runtime import describe, replay, session
from pisces_h01.store import rows, state_digest, value
from .profile import install
from . import archive_policy, vault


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


def trial_report(n, c, *, local=False):
    state = {"phase": "bootstrap"}
    try:
        return dict(result=run_trial(n, c, state, local=local))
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


def drain(n, c, bridge, wait, remaining, offset=0, *, active_reply=False):
    """Deactivate routing before waiting for native step and LLM accounting.

    A reply on a socket is not a usage receipt. The llm adapter still has to
    deliver the response and bin/llm has to append its own ledger. The last
    shell block and responder's person notes can still be in flight, too.
    """
    require(remaining > 6, "drain_timeout")
    seconds=min(provider.SECONDS-12 if active_reply else 105,int(remaining)-6)
    n.drain_steps(max(1,seconds), wait=wait, timeout=min(20, remaining-1))
    wait(lambda: ledger_count(n)-offset == len(bridge.requests) == budget.snapshot(c.directory)["calls_used"],
         "call_pending")


def run_trial(n, c, state, *, local=False):
    limit = 16384 if local else 256
    private = local and n.name == "pisces"
    required = ["model", "calls", "seconds"] + (["edition"] if private else [])
    header = fields(parse(sys.stdin.buffer.readline(limit), limit), required,
                    ["message", "book", "public_reads","slack", "max_output"] if private else ["message"] if local else ["overlap"])
    maximum = number(header.pop("max_output", provider.OUTPUT), 1, provider.OUTPUT, integer=True)
    reads = header.pop("public_reads", 0) if private else 0
    if private:
        edition = number(header.pop("edition"), 2, archive_policy.EXTENDED, integer=True)
        book = header.pop("book", None)
    msg = (vault.message(header.pop("message", None)) if local else
           "This is a local chat test. Can you acknowledge this message briefly?")
    sender = "local-operator" if local else "sim-reader"
    prior_steps = len(n.rows())
    offset = ledger_count(n)
    label = provider.model(header["model"])
    fake = label == provider.SIMULATED
    grant=None
    if private and "slack" in header:
        from . import slack_gate,slack_native
        grant=slack_gate.ticket(header.pop("slack"),not fake)
        require(grant["kind"]=="reply" and not reads,"reply_only")
        sender=grant["address"]
    overlap = header.pop("overlap", False)
    require((overlap is False or (overlap is True and fake))
            and header == dict(model=label, calls=provider.CALLS, seconds=provider.SECONDS)
            and not c.cfg["external_delivery_enabled"] and c.cfg["identity_scope"] == "single_user",
            "limits")
    require(fake or Path("/proc/thread-self/children").is_file(), "termination_required")
    budget.create(c.directory, label, max_calls=provider.CALLS, max_output=maximum,
                  max_seconds=provider.SECONDS, native_trial=True, authorized=True)
    install(n, c)
    n.env.update(SHELLM_MODEL=label, THINK_MODEL=label, LLM_MODEL=label, SHELLM_FAST_MODEL=label,
                 LLM_RETRIES="0", SHELLM_EMPTY_RESPONSE_RETRIES="0",
                 LLM_MAX_TIME="105", RESPONDER_MAX_TIME="105",
                 RESPONDER_PERSON_NOTES_SYNC="1")
    start = time.monotonic()
    if private:
        from pisces_h01 import library
        n.env.update(SHELLM_MAX_TOKENS=str(maximum), SHELLM_MAX_ITERATIONS="3", MONOLITH_SHARE_HINT_EVERY="0", ROLLUP_MAX_SEALS="1")
        with session(c) as r:
            r.drain()
            library.offer(r, None, [], edition, dialog=True, book=book, public_reads=reads,
                          slack="reply" if grant else None)
            if grant:
                anchor=slack_native.at_root(r,grant)
    if not local:
        prior, observed, current = changing_output(n, c)
    def new_rows(kind):
        return [s for s in n.rows()[prior_steps:] if s["type"] == kind]

    def presented():
        return any(s.get("kind") == "h01.attention.presented" for s in new_rows("h01"))

    delivered=[]
    with provider.Relay(n, c, label, public_reads=reads) as bridge:
        def wait(predicate, phase):
            while time.monotonic() - start < provider.SECONDS - 6:
                if bridge.failure:
                    raise Fault("provider_failed")
                if predicate():
                    return round(time.monotonic()-start, 3)
                if new_rows("error"):
                    raise Fault("native_error")
                time.sleep(.15)
            raise Fault(phase)
        try:
            state["phase"] = "dispatch"
            n.start()
            if not local:
                n.append("observation", source="lab", content="A new local output cycle just finished.")
                state["phase"] = "presentation"
                first = wait(presented, "missing_receipt")
            state["phase"] = "reply"
            stamp=["--key","slack."+anchor] if grant else []
            n.call("chat", "send", "--from", sender, "--to", n.name, *stamp, data=msg)
            source = next(row for row in new_rows("message") if row["from"] == sender)
            require(source["content"] == msg and source["to"] == n.name, "chat_boundary")
            incoming = source["step_id"]
            if overlap:
                # Exercise the native privacy filter during the offline race.
                # A valid UUID can contain a run of three numeric groups.
                ref = secrets.token_hex(4)+"-1234-4556-8789-"+secrets.token_hex(6)
                n.append("observation", source="lab", content="Another local interval just ended. Ref "+ref)
            if local:
                with session(c) as r:
                    r.drain()
                    if grant:
                        require(source.get("key")=="slack."+anchor,"unverified_sender")
                    r.attest(incoming, slack_native.transport(grant) if grant else "local", sender)
                if grant:
                    def notify():
                        if delivered:
                            return
                        outcome=slack_native.ready_reply(n,c,grant,prior_steps,anchor,incoming)
                        if outcome is not None:
                            delivered.append(outcome)
                            bridge.after_reply=None
                    bridge.after_reply=notify
                def decisions():
                    return [s["decision"] for s in new_rows("observation")
                            if s.get("trigger_step") == incoming and s.get("source") == "responder"
                            and s.get("decision") in ("replied", "no-reply", "reply-failed")]
                wait(decisions, "no_local_reply")
                require(decisions() != ["reply-failed"], "chat_boundary")
                if grant:
                    # The subscriber's observation has triggered its one native
                    # reaction. Stop accepting new triggers as soon as it starts.
                    # Waiting for the post-run receipt before disabling routing
                    # races the stock reactive step's immediate next wake.
                    wait(lambda:new_rows("shellm-run"), "missing_receipt")
                else:
                    state["phase"] = "presentation"
                    wait(presented, "missing_receipt")
            else:
                second = wait(lambda: any(row.get("reply_to") == incoming for row in new_rows("message")),
                              "no_local_reply")
            state["phase"] = "accounting"
            drain(n, c, bridge, wait, provider.SECONDS-(time.monotonic()-start)-6, offset,
                  active_reply=bool(grant))
            if grant:
                wait(lambda:delivered,"delivery_pending")
                require(len(new_rows("shellm-run"))==1 and presented(), "missing_receipt")
        finally:
            budget.pause(c.directory)
            n.stop()
    state["phase"] = "verification"
    ledger = [parse(line) for line in (n.id / "usage/llm.jsonl").read_bytes().splitlines()[offset:]]
    used = budget.snapshot(c.directory)["calls_used"]
    totals = {k: sum(q[k] for q in ledger) for k in ("in_tok", "out_tok")}
    require(used == len(ledger) == len(bridge.requests) and
            Counter((q["in_tok"], q["out_tok"]) for q in ledger) ==
            Counter((r["usage"]["in_tok"], r["usage"]["out_tok"]) for r in bridge.requests),
            "ledger")
    responses = [row for row in new_rows("message") if row.get("reply_to") == incoming]
    decision = "no-reply" if local and decisions() == ["no-reply"] else "replied"
    require((not local or decisions() == [decision]) and len(responses) == int(decision == "replied")
            and all(s["to"] == sender and s["from"] == n.name for s in responses)
            and len(new_rows("message")) == 1+len(responses)
            and len(new_rows("delivery"))==(len(responses) if grant else 0)
            and not new_rows("error"), "chat_boundary")
    require(not (n.run/"dispatcher.token").exists() and not (n.run/"step_pids").exists()
            and budget.snapshot(c.directory)["paused"],
            "not_stopped")
    state["phase"] = "projection"
    with session(c) as r:
        r.drain()
        match = state_digest(r.db) == replay(c)["digest"]
        selection = rows(r.db, "SELECT id,run,prompt,receipt,block_hash FROM selections WHERE seq>? ORDER BY seq",
                         (prior_steps,))
        require(match and describe(r.db)["faults"] == 0 and
                any(q["receipt"] for q in selection), "projection")
        exits = [row["exit"] for row in new_rows("shell-output")]
        require(exits and all(code == 0 for code in exits), "execution")
        if local:
            require(len(selection) == len(new_rows("shellm-run")) and all(q["receipt"] for q in selection),
                    "missing_receipt")
            result=dict(stopped=True, paused=True, drained=True, model=label, root=c.root,
                        incoming=incoming, incoming_hash=vault.digest(msg), decision=decision,
                        reply=responses[0]["step_id"] if responses else None,
                        reply_text=vault.message(responses[0]["content"]) if responses else None,
                        calls=used, usage=totals, ledger_matches=True,
                        request_hashes=[q["sha256"] for q in bridge.requests],
                        prior_steps=prior_steps, steps=len(n.rows()), replay_matches=match,
                        presentations=len(selection), shell_exits=exits, sent_external=False)
            if not grant:
                return result
        else:
            follow = r.db.execute("""SELECT p.id,d.status FROM predictions p JOIN decisions d
                                 ON p.id=d.prediction WHERE p.object=?""", (current,)).fetchone()
            if fake:
                if overlap:
                    require(any("<redacted:card>" in item.get("content","") and ref not in item["content"]
                                for item in new_rows("prompt")), "fixture_feedback")
                require(follow and follow["status"] == "verified" and len(exits) >= 2
                        and all(code == 0 for code in exits)
                        and any(item["messages"] > 1 for item in bridge.requests), "fixture_feedback")
            return dict(stopped=True, paused=True, drained=True, model=label, simulation=fake, synthetic=True,
                        usage_simulated=fake, calls=used, usage=totals, ledger_matches=True,
                        provider_inputs=bridge.requests, replay_matches=match, selections=selection,
                        prior=prior, observation=observed, subsequent=(dict(follow) if follow else None),
                        shell_exits=exits, local_replies=len(responses), sent_external=False,
                        first_cycle_s=first, reply_s=round(second-first, 3), seconds=round(time.monotonic()-start, 3))
    outcome,=delivered
    with session(c) as r:
        r.drain()
        require(not value(r.db,"SELECT contact FROM accounts WHERE id=?",(slack_native.account(grant),))
                and not c.cfg["external_delivery_enabled"],"slack_replay")
    return dict(result,slack=outcome,sent_external=outcome=="delivered",steps=len(n.rows()))
