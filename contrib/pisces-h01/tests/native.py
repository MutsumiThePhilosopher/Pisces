"""Controlled H00 event script, also used with the extension off."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sandbox.native import BASE, Native, UPSTREAM, until


def fixed_script(repo, home):
    with Native(home, repo) as n:
        n.start()
        start = time.monotonic()
        n.call("chat", "send", "--from", "visitor", "--to", n.name, data="Local test message.")
        until(lambda: len(n.rows("message")) == 2, label="responder reply")
        reply = time.monotonic() - start
        state = n.run / "monolith_backoff_state.json"
        until(lambda: state.exists() and json.loads(state.read_text())["level"] >= 1
              and (n.run / "monolith.wake_at").exists(), 75, "native idle backoff")
        elapsed = time.monotonic() - start
        n.stop()
        log = n.rows()
        assert len(n.rows("message")) == 2
        assert n.rows("message")[1].get("reply_to") == n.rows("message")[0]["step_id"]
        assert not n.rows("error") and not n.rows("delivery")
        assert n.rows("shell-output") and all(r["exit"] == 0 for r in n.rows("shell-output"))
        assert len(n.requests()) == len(n.rows("shellm-run")) == len(n.rows("idle"))
        assert all("pisces.h01" not in json.dumps(r) for r in log)
        return {
            "sha": n.call("git", "-C", str(repo), "rev-parse", "HEAD").stdout.strip(),
            "model": n.env["SHELLM_MODEL"], "reply_s": round(reply, 3),
            "elapsed_s": round(elapsed, 3), "steps": len(log),
            "types": dict(Counter(r["type"] for r in log)),
            "calls": dict(Counter(p.stem.split("-", 1)[1] for p in n.capture.glob("*.json"))),
            "wakes": [r["wake"] for r in n.rows("shellm-run")],
            "decision": [r.get("decision") for r in n.rows("observation")],
            "index": [{"id": r["step_id"], "type": r["type"]} for r in log]}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result = fixed_script(args.repo.resolve(), work)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "index"}))
