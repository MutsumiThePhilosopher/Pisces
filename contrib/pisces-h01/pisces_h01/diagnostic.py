"""A single-use bin/llm adapter for a synthetic, consented provider check.

No network, user inputs, credentials, or action requests. Only one rendered
H01 candidate leaves the disposable namespace. Return a literal FINAL to
shellm only on an exact match to the independently measured challenge.
"""
import hashlib
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

from . import attention, budget, limits
from .codec import canonical, fields, number, parse, public_data, require
from .config import Control, private, write_private
from .runtime import session
from .store import state_digest

LIMIT = 8192
KEYS = ("object", "actual", "status")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def validate(value):
    fields(value, KEYS)
    require(re.fullmatch(r"sample[a-f0-9]{20}", value["object"])
            and value["actual"] in ("yes", "no")
            and value["status"] in ("verified", "contradicted"), "invalid_diagnostic")
    return value


def selected(text):
    """Keep the original rendered section. Do not send system or chat history."""
    match = attention.PATTERN.findall(text)
    require(len(match) == 1, "selection_count")
    item = public_data(parse(match[0], LIMIT))
    require(len(item["candidates"]) == 1, "scope")
    candidate = item["candidates"][0]
    entry = candidate["data"]
    target = entry["target"]
    require(candidate["kind"] == "prediction_error" and target["matcher"] == "file/v1"
            and target["test"] == "exists", "scope")
    return match[0], validate(dict(object=target["object"], actual=entry["actual"],
                                    status=entry["status"]))


def usage(value):
    fields(value, (), ("in_tok", "out_tok", "think_tok"))
    return {k: number(v, 0, 10000000, integer=True) for k, v in value.items()}


def literal(answer):
    # All three atoms checked against finite alphabets before shellm sees them.
    validate(answer)
    return " ".join(answer[k] for k in KEYS)


def atomic(directory, name, data):
    tmp = directory / (name + ".tmp")
    write_private(tmp, canonical(data).encode())
    os.replace(tmp, directory / name)


def exchange(directory, args):
    messages = sys.stdin.buffer.read(131073)
    body = parse(messages, 131072)
    require(len(body) == 1 and body[0]["role"] == "user", "diagnostic_messages")
    content = body[0]["content"]
    expected_prompt=Path(__file__).resolve().parents[1]/"thinkers/monolith/prompt.md"
    template=expected_prompt.read_text().split("{{goals}}")[0].strip()
    require(template.replace("{{identity_name}}","testfish") in content, "monolith_required")
    system = Path(args[args.index("--system-prompt-file")+1]).read_bytes()
    require(len(system)<=65536 and limits.private_shell(system.decode()), "system")
    block, expected = selected(content)
    atomic(directory, "outgoing", dict(block=block, messages_sha256=digest(messages),
                                      system_sha256=digest(system)))
    end = time.monotonic() + 85
    response = directory / "incoming"
    while not response.exists():
        require(time.monotonic() < end, "diagnostic_timeout")
        time.sleep(.05)
    data = fields(parse(private(response).read_bytes(), 2048), ("result", "usage"))
    require(validate(data["result"]) == expected, "diagnostic_mismatch")
    counts = usage(data["usage"])
    if counts and os.environ.get("LLM_USAGE_FILE"):
        Path(os.environ["LLM_USAGE_FILE"]).write_text(canonical(counts))
    fence = chr(96) * 3
    print(f"{fence}bash\nFINAL='{literal(data['result'])}'\n{fence}")


def trial(home, send):
    """Run inside an isolated tmpfs. The only possible output program is a literal assignment."""
    from sandbox.native import BASE, Native
    from sandbox.profile import render_tree
    from .runtime import replay
    with Native(home) as n:
        c = Control.create(n.home / "private", n.id, n.root,
                           dict(h01_enabled=True, context_max_candidates=1, low_calls=0))
        d = c.directory
        budget.create(d, "h01-diagnostic", max_calls=1, max_seconds=140, max_output=192,
                      challenge=True, authorized=True)
        n.env.update(HEADLONG_H01_CONTROL=str(d), HEADLONG_HOME=str(n.id / ".shellm"),
                     HEADLONG_H01_HOOK=str(BASE / "admin/headlong-h01-boundary"),
                     LLM_ADAPTER=str(budget.GATE), SHELLM_MODEL="h01-diagnostic",
                     THINK_MODEL="h01-diagnostic", SHELLM_MAX_ITERATIONS="1",
                     SHELLM_EMPTY_RESPONSE_RETRIES="0", LLM_MAX_TIME="95")
        render_tree(n)
        target = "sample" + secrets.token_hex(10)
        exists = bool(secrets.randbits(1))
        area = n.work / c.cfg["probe_dir"]
        area.mkdir(mode=0o700)
        p = .05 if exists else .95
        with session(c) as r:
            pid = r.propose("register", dict(target=dict(matcher="file/v1", object=target, test="exists"),
                                             outcomes=["yes", "no"], probabilities=[p, round(1-p, 2)],
                                             horizon_ms=120000))
            if exists:
                (area / target).write_text("synthetic\n")
            r.probe(target)
            verdict = r.db.execute("SELECT status FROM decisions WHERE prediction=?", (pid,)).fetchone()
            require(verdict[0] == "contradicted", "diagnostic_verdict")
        expected = dict(object=target, actual="yes" if exists else "no", status=verdict[0])
        with subprocess.Popen(["thinkers", "step", "monolith"], env=n.env, cwd=n.home,
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as proc:
            try:
                until = time.monotonic()+25
                while not (d / "outgoing").exists():
                    require(proc.poll() is None and time.monotonic() < until, "missing_native_request")
                    time.sleep(.05)
                request = parse(private(d/"outgoing").read_bytes(), LIMIT+1024)
                block = request["block"]
                require(selected(attention.BEGIN+"\n"+block+"\n"+attention.END)[1] == expected,
                        "wrong_selection")
                reply = send(request)
                require(validate(reply["result"]) == expected, "diagnostic_mismatch")
                atomic(d, "incoming", reply)
                rc = proc.wait(timeout=25)
            finally:
                if proc.poll() is None:
                    proc.kill()
        with session(c) as r:
            r.drain()
            snapshot = state_digest(r.db)
            selection = attention.inspect(r.db)
        final = n.rows("final")
        receipt = bool(selection.get("receipt"))
        delivered = (len(final) == 1 and final[0].get("content") == literal(expected)
                     and final[0].get("run_id") == selection.get("run"))
        exits = [row.get("exit") for row in n.rows("shell-output")]
        calls = budget.snapshot(d)["calls_used"]
        same = snapshot == replay(c)["digest"]
        ledger = c.identity/"usage/llm.jsonl"
        usage_ok = None
        if reply["usage"]:
            entries = [parse(line) for line in ledger.read_bytes().splitlines()] if ledger.exists() else []
            usage_ok = any(all(e.get(k) == v for k, v in reply["usage"].items()) for e in entries)
        return dict(ok=rc == 0 and delivered and receipt and calls == 1 and same and exits == [0],
                    native_rc=rc, budget_reservations=calls, context_receipt=receipt,
                    final_matches=delivered, shell_exits=exits, replay_matches=same,
                    answer_sha256=digest(canonical(expected).encode()), ledger_matches=usage_ok,
                    dispatcher_started=(n.run/"dispatcher.pid").exists(),
                    sent_chat=bool(n.rows("message")))
