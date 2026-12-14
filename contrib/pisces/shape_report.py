"""Aggregate fixed, English/Chinese desktop cohorts and inspect only test misses."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from notice_capture import stimuli


def aggregate(root):
    sessions = {}
    exact, pixels = Counter(), Counter()
    calls = requests = 0
    raw_plan = Path(__file__).with_name("shape_protocol.json").read_bytes()
    for host, lang, seed, period, placement in json.loads(raw_plan)["evaluation"]:
        key = f"{host}-{lang}-{seed}"
        trace = (root/key/"trace.json").read_bytes()
        meta = json.loads(trace)
        output = json.loads((root/f"{key}-shape.json").read_bytes())
        records = output["policies"]
        expected = list(stimuli(seed, 12, lang))
        if ([meta[k] for k in ("server","corpus","seed","period")] != [host,lang,seed,period]
                or meta.get("placement","default") != placement
                or output["source"] != sha256(trace).hexdigest()
                or len(meta["events"]) != len(expected)):
            raise ValueError("different screen recording")
        matched = records["center"]["reads"]
        calls += matched
        requests += len(expected)
        for policy in ("center", "tracked", "variable"):
            result = records[policy]
            if (result["reads"] != matched or result["requests"] != len(expected)
                    or result["peak"] > 290*84
                    or result["exact"]+len(result["missed"]) != len(expected)):
                raise ValueError("inconsistent read or pixel budget")
            exact[policy] += result["exact"]
            pixels[policy] += result["total_pixels"]
        sessions[key] = output
    return dict(protocol=sha256(raw_plan).hexdigest(), requests=requests, reads_per_policy=calls,
                exact=dict(exact), pixels=dict(pixels), sessions=sessions)


if __name__ == "__main__":
    print(json.dumps(aggregate(Path(sys.argv[1])), indent=2))
