"""Read fresh OS-rendered alerts, comparing how one fixed-area budget is spent."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from notice_readout_replay import words, grade
from notice_score import observations
from visual_attention import read_regions
from visual_readout import VisualReadout, aperture
from visual_shape import ShapedReadout, LIMIT


def run(folder):
    raw = (folder/"trace.json").read_bytes()
    trace = json.loads(raw)
    language = "chi_sim" if trace["corpus"] == "zh" else "eng"
    reader, shaped = VisualReadout(), ShapedReadout()
    readings = {key: [] for key in ("center", "tracked", "variable")}
    areas = {key: [] for key in readings}
    cache = {}

    def consume(key, patch):
        pixels = patch.shape[0]*patch.shape[1]
        if not 0 < pixels <= LIMIT:
            raise ValueError("invalid pixel budget")
        areas[key].append(pixels)
        fingerprint = (patch.shape, sha256(patch.tobytes()).digest())
        if fingerprint not in cache:
            result = next(read_regions([{"pixels": patch}], language=language))
            cache[fingerprint] = words(result["text"])
        readings[key].append((stamp, cache[fingerprint]))

    for stamp, image in observations(folder, trace):
        result = reader.select(stamp, image, permitted=True)
        if result is not None:
            consume("center", aperture(image, result[0]))
            consume("tracked", aperture(image, result[1]))
        shaped.read(stamp, image, lambda: True, lambda patch: consume("variable", patch))
        if len({len(v) for v in readings.values()}) != 1:
            raise ValueError("unmatched read budget")
    metrics = {k: dict(**grade(trace, v), total_pixels=sum(areas[k]), peak=max(areas[k], default=0))
               for k, v in readings.items()}
    return dict(source=sha256(raw).hexdigest(), reader=language, first_bounds=next(
        (r["rects"] for r in trace["frames"] if r["rects"]), None), policies=metrics)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
