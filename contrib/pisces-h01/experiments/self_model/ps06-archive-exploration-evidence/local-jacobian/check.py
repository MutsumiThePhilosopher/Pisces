"""Stable state and action identities, excluding process timing."""
import hashlib
import json
from pathlib import Path
import sys

from ps06_particle_belief import canonical, digest, rows

STABLE = ("freeze.json", "profile.npz", "public-inputs.jsonl.gz", "predictions.jsonl.gz",
          "native-actions.jsonl.gz", "verified.json", "budget-audit.json")


def signatures(out):
    numeric = {}
    for row in rows(out / "sealed.jsonl.gz"):
        key = "/".join(str(row[k]) for k in ("family", "mode", "arm", "ticks", "wait_ms", "goal"))
        z, r = (row["trace"][k] for k in ("sealed", "result"))
        if key in numeric:
            raise ValueError("duplicate stable witness")
        numeric[key] = dict(before=z["idle_before_sha"], after=z["idle_after_sha"],
                            query=r["query_state_hashes"], actions=r["logits"], active=r["active_upper_bytes"])
    return {item: digest(out / item) for item in STABLE} | {
        "closed-numeric": hashlib.sha256(canonical(numeric).encode()).hexdigest()}


if __name__ == "__main__":
    observed, expected = map(Path, sys.argv[1:])
    stable = signatures(observed)
    wanted = json.loads(expected.read_text())
    if stable != wanted:
        changed = sorted(k for k in set(stable) | set(wanted) if stable.get(k) != wanted.get(k))
        raise SystemExit(f"changed stable evidence: {', '.join(changed)}")
    print(f"{len(stable)} stable artifacts match")
