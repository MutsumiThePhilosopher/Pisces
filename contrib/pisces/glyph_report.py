"""Keep the frozen score and audit identical GTK renderings separately."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from glyph_replay import score


def audit(records, forecasts):
    # First occurrence is fixed by the shuffled observation sequence.
    groups = {}
    for ref, result in zip(records, forecasts["results"], strict=True):
        if ref["digest"] != result["digest"]:
            raise ValueError("image mismatch")
        groups.setdefault(ref["digest"], []).append((ref, result))
    distinct = [pairs[0] for pairs in groups.values()]
    conflicts = sum(len({r["title"] for r, _ in pairs}) > 1 for pairs in groups.values())
    if conflicts:
        raise ValueError("same image with contradictory answers")
    data = dict(forecasts, results=[p for _, p in distinct])
    unique = score([r for r, _ in distinct], data)["totals"]
    labels = {r["title"] for r, _ in distinct}
    helped = {r["title"] for r, p in distinct if p["text"] == r["title"] != p["base"]}
    found = {r["title"] for r, p in distinct
             if p["text"] == r["title"] and p["text"] not in (p["base"], p["alternate"])}
    lost = {r["title"] for r, p in distinct if p["base"] == r["title"] != p["text"]}
    inconsistent = sum(len({p["text"] for _, p in pairs}) > 1 for pairs in groups.values())
    return dict(occurrences=dict(Counter(map(len, groups.values()))),
                divergent_answers=inconsistent, first_per_image=unique,
                different_labels=dict(total=len(labels), ever_repaired=len(helped),
                                      recovered_beyond_both=len(found), ever_lost=len(lost)))


def report(root, split, suffix):
    prefix = f"glyph-{split}{suffix}"
    labels = (root/f"gtk-{split}/reference.json").read_bytes()
    raw = (root/(prefix+"-raw.json")).read_bytes()
    results = json.loads((root/(prefix+".json")).read_bytes())
    if (sha256(raw).hexdigest(), sha256(labels).hexdigest()) != (
            results["predictions"], results["observations"]):
        raise ValueError("different trial")
    records, forecasts = json.loads(labels), json.loads(raw)
    metrics = score(records, forecasts)
    if not all(results[key] == value for key, value in metrics.items()):
        raise ValueError("changed scores")
    results["deduplication"] = audit(records, forecasts)
    return results


if __name__ == "__main__":
    print(json.dumps({split: {suffix or "all": report(Path(sys.argv[1]), split, suffix)
                             for suffix in ("", "-gated")}
                      for split in ("dev", "eval")}, indent=2))
