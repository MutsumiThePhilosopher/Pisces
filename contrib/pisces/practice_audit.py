"""Rescore frozen browser trials using only the protocol, events and pixels."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from PIL import Image

PLAN = "d7415ed3a6ec297b43b08c03681babd848f00a06d4f2cf1d62142ecba79c60a4"


def require(ok):
    if not ok:
        raise ValueError("invalid or incomplete browser evidence")


def panel(image, i):
    return image.crop((0, i*86, 212, (i+1)*86))


def white(image):
    return sum(n for n, color in image.getcolors(212*86) if color == (255, 255, 255)) > 212*43


def classify(row, i, target, effect):
    points, pick, events = row["points"], row["pick"], row["events"]
    require(isinstance(points, list) and isinstance(events, list))
    for x, y in points:
        require(type(x) is type(y) is int and 0 <= x < 212 and 0 <= y < 86)
    for x, y in events:
        require(type(x) is type(y) is int)
    if pick is None:
        require(not events and not effect)
        return "quiet" if target is None else "abstained"
    require(type(pick) is int and 0 <= pick < len(points))
    x, y = points[pick]
    if events != [[x, y+i*86]]:
        return "delivery_error"
    if target is None:
        return "quiet_click"
    if int(x >= 106) != target:
        return "wrong_side"
    return "success" if effect else "missing_effect"


def audit(root):
    plan = Path(__file__).with_name("evidence").joinpath("practice-audit-plan.json").read_bytes()
    spec = json.loads(plan)
    raw = (root/"records.json").read_bytes()
    data = json.loads(raw)
    require(data["plan"] == sha256(plan).hexdigest() == PLAN)
    batches = {b["key"]: b["rows"] for b in data["batches"]}
    require(len(batches) == len(data["batches"]))
    paired, totals, failures = {}, {}, []
    digest = sha256(raw)
    for arm in spec["arms"]:
        counts = Counter(dict.fromkeys("success abstained quiet quiet_click wrong_side missing_effect delivery_error".split(), 0))
        for family in spec["families"]:
            for seed in spec["test"]:
                key = f"{arm}-{family}-{seed}"
                require(key in batches)
                rows = batches.pop(key)
                require(len(rows) == len(spec["pairs"]))
                images = []
                for phase in ("before", "after"):
                    path = root/f"{key}-{phase}.png"
                    digest.update(sha256(path.read_bytes()).digest())
                    with Image.open(path) as im:
                        require(im.size == (212, 86*len(rows)) and im.mode == "RGB")
                        images.append(im.copy())
                before, after = images
                pixels = before.tobytes()
                require(paired.setdefault((family, seed), pixels) == pixels)
                for i, (row, pair) in enumerate(zip(rows, spec["pairs"])):
                    require(not white(panel(before, i)))
                    target = next((j for j, k in enumerate(pair) if spec["useful"][k]), None)
                    effect = white(panel(after, i))
                    reason = classify(row, i, target, effect)
                    counts["opportunities"] += 1
                    counts["positive"] += target is not None
                    counts["proposals"] += len(row["points"])
                    counts["proposed_panels"] += bool(row["points"])
                    counts["selected"] += row["pick"] is not None
                    counts["effects"] += effect
                    counts[reason] += 1
                    if reason not in ("quiet", "success"):
                        failures.append([key, i, reason])
        totals[arm] = dict(counts)
    require(not batches)
    gain = totals["filtered"]["success"] - totals["original"]["success"]
    return dict(plan=PLAN, evidence=digest.hexdigest(), totals=totals, gain=gain, failures=failures)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
