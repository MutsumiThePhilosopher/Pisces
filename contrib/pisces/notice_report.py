"""Join the pre-registered local desktop sessions after each policy has stopped."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from notice_capture import schedule


def report(root, repeat="frozen"):
    protocol = Path(__file__).with_name("notice_protocol.json").read_bytes()
    records = {}
    seconds = 0.
    motion_totals = Counter()
    extra_totals = Counter()
    content_totals = Counter()
    for server, seed, corner, period in json.loads(protocol)["evaluation"]:
        name = f"{server}-{seed}"
        raw = (root/name/"trace.json").read_bytes()
        trace = json.loads(raw)
        fingerprint = sha256(raw).hexdigest()
        motion = json.loads((root/f"{name}-{repeat}-motion.json").read_text())
        text = json.loads((root/f"{name}-{repeat}-text.json").read_text())
        if (fingerprint != motion["source"] or fingerprint != text["trace"]
                or motion["frames"] != len(trace["frames"])
                or [trace[k] for k in ("server", "seed", "corner", "period", "rounds")]
                != [server, seed, corner, period, 20]):
            raise ValueError(f"session mismatch in {name}")
        expected = list(schedule(seed, 20))
        for e, sample in zip(trace["events"], expected, strict=True):
            if (e["scheduled"], e["burst"], e["kind"]) != sample[:3]:
                raise ValueError("unexpected event sequence")
        frames = trace["frames"]
        span = frames[-1]["t"]-frames[0]["t"]
        seconds += span
        for key, r in motion["policies"].items():
            if (sum(r["hits"].values()) != r["all_hits"]
                    or r["all_hits"] + len(r["missed"]) != len(expected)):
                raise ValueError("inconsistent motion totals")
            motion_totals[key] += r["all_hits"]
            extra_totals[key] += sum(r["unmatched"].values())
        best = motion["policies"]["review"]
        budget = best["all_hits"]+sum(best["unmatched"].values())
        for key, r in text["arms"].items():
            if (r["reads"] != (0 if key == "muted" else budget)
                    or sum(r["by_kind"].values()) != r["exact"]
                    or r["exact"]+len(r["missed"]) != len(expected)):
                raise ValueError("inconsistent readout totals")
            content_totals[key] += r["exact"]
        records[name] = dict(motion=motion, content=text["arms"], seconds=round(span, 3),
                             first_bounds=next((f["rects"] for f in frames if f["rects"]), None),
                             largest_frame_gap=round(max(b["t"]-a["t"]
                                                         for a, b in zip(frames, frames[1:])), 4))
    return dict(protocol=sha256(protocol).hexdigest(), sessions=records, seconds=round(seconds, 3),
                requests=40*len(records), localized=dict(motion_totals), unmatched=dict(extra_totals),
                unmatched_per_minute={k: round(v*60/seconds, 2) for k, v in extra_totals.items()},
                exact_readings=dict(content_totals))


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]), *sys.argv[2:]), ensure_ascii=False, indent=2))
