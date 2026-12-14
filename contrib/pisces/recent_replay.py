"""Compare immediate and late reading feedback on controlled offline desktop recordings."""
from collections import deque
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys

from notice_readout_replay import grade, words
from notice_score import observations, reference, score
from recent_readout import RecentReadout
from resident_reader import Reader

MODES = {"masked": ("masked", 0), "area": ("area", 0), "shift": ("shift", 0),
         "read": ("read", 0), "delayed": ("read", .55)}


def allow():
    return True


def run(folder):
    raw = (folder/"trace.json").read_bytes()
    trace = json.loads(raw)
    language = "chi_sim" if trace.get("corpus") == "zh" else "eng"
    models = {name: RecentReadout(mode) for name, (mode, _) in MODES.items()}
    choices = {name: [] for name in models}
    reads = {name: [] for name in models}
    pending = {name: deque() for name in models}
    cache = {}
    with closing(Reader(language)) as reader:
        for stamp, image in observations(folder, trace):
            for name, model in models.items():
                queue = pending[name]
                while queue and queue[0][0] <= stamp:
                    _, old, text, confidence = queue.popleft()
                    model.accept(old, text, confidence, allow)
                result = model.select(stamp, image, allow)
                if not result:
                    choices[name].append(None)
                    continue
                ticket, pixels = result
                choices[name].append(list(ticket.tile))
                key = pixels.shape, sha256(pixels.tobytes()).digest()
                if key not in cache:
                    cache[key] = reader.read(pixels)
                text, confidence = cache[key]
                reads[name].append((stamp, words(text)))
                queue.append((stamp+MODES[name][1], ticket, text, confidence))
    truth = list(reference(folder, trace))
    metrics = {}
    for name, rows in reads.items():
        if [x[0] for x in rows] != [x[0] for x in reads["masked"]]:
            raise ValueError("read times changed")
        locations = score(trace["events"], truth, choices[name])
        exact = grade(trace, rows)
        changes = sum(x != y for x, y in zip(choices[name], choices["masked"], strict=True))
        metrics[name] = dict(changed=changes, located=locations["all_hits"],
                             other=locations["unmatched"], **exact)
    return dict(source=sha256(raw).hexdigest(), language=language, results=metrics)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
