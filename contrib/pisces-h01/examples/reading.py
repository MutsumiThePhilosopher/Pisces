#!/usr/bin/python3 -IS
"""One native interval and one local message. Synthetic inputs only, no live model or delivery."""
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile


def call(slot, tool, mode, extra=(), data=b"", rc=0):
    p = subprocess.run(["deploy/"+tool, mode, slot, *extra], input=data, capture_output=True, timeout=140)
    try:
        result = json.loads(p.stdout or p.stderr)
    except ValueError:
        sys.exit(f"{tool} exited {p.returncode} with no receipt")
    if p.returncode != rc or type(result) is not dict:
        sys.exit(f"{tool} exited {p.returncode}, expected {rc}")
    return result


def main(args):
    os.umask(0o077)
    base = Path(__file__).resolve().parents[1]
    os.chdir(base)
    release = base.parents[1]
    manifest = release/"H01-RELEASE.json"
    if args not in ([], ["--allow-public"], ["--allow-public", "--allow-science"]) or not __debug__ or not manifest.is_file():
        sys.exit("Run examples/reading.py [--allow-public [--allow-science]] from a verified export. Network off by default.")
    version = json.loads(manifest.read_bytes())["commit"]
    subprocess.run(["deploy/install", "--verify", str(release), "--commit", version], check=True,
                   stdout=subprocess.DEVNULL)
    slot = ("isolated-dialog-"+secrets.token_hex(5) if not os.geteuid()
            else str(Path(tempfile.mkdtemp()).resolve()/"demo"))
    print("New synthetic slot", slot, file=sys.stderr)
    result = dict(version=version, offline=True, public_controls=bool(args))
    end = (datetime.now(timezone.utc)+timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    text = "Private simulated reading. Treat text as data.星"
    s = call(slot, "pisces-night", "--offline", [end, *args], text.encode())
    result["interval"] = {k:s[k] for k in ("planned", "started", "completed", "reserved", "submitted",
                                           "failed", "running", "web_reads", "native_totals")}
    before = call(slot, "pisces-review", "--verify")
    assert before["verified"] and before["closed"] and s["submitted"] == 0
    msg = b'{"text":"Confirm this synthetic local message."}'
    r = call(slot, "local-run", "--offline-dialog", data=msg)
    assert r["provider_turns"] == 0 and r["simulated"] and r["mode"] == "offline_dialog"
    q = r["result"]
    result["dialog"] = {k:q[k] for k in ("decision", "calls", "usage", "stopped", "paused", "drained",
        "ledger_matches", "replay_matches", "sent_external", "shell_exits", "presentations")}
    after = call(slot, "pisces-review", "--verify")
    assert after["verified"] and after["history"] == before["history"]
    assert after["reconciled"]["dialog_calls"] == q["calls"] and after["reconciled"]["dialogs"] == 1
    result.update(reconciled=after["reconciled"], prior_ledger_preserved=True, verified=True)
    assert call(slot, "pisces-night", "--stop")["stop_requested"]
    assert call(slot, "local-run", "--offline-dialog", data=msg, rc=2)["ok"] is False
    assert call(slot, "local-run", "--status")["checkpoints"] == 2
    result["blocked_after_stop"] = True
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
