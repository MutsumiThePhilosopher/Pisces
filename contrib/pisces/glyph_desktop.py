"""Revisit the original generated desktop failure using the same attention choices."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys

from glyph_review import Verify
from notice_readout_replay import grade, words
from notice_score import observations
from resident_reader import Reader
from visual_shape import ShapedReadout


def replay(folder, below):
    raw = (folder/"trace.json").read_bytes()
    trace = json.loads(raw)
    if trace["corpus"] != "zh":
        raise ValueError("use the Chinese diagnostic recordings")
    model = Verify()
    focus = ShapedReadout()
    rows = {name: [] for name in ("base", "alternate", "text")}
    checks = trials = uncertain = 0
    with closing(Reader("chi_sim")) as reader:
        for stamp, image in observations(folder, trace):
            result = focus.read(stamp, image, lambda: True,
                                lambda patch: model.read(patch, reader, below=below))
            if result is None:
                continue
            checks += result["reread"]
            trials += len(result["trials"])
            uncertain += "?" in result["text"]
            for key in rows:
                rows[key].append((stamp, words(result[key])))
    return dict(trace=sha256(raw).hexdigest(), below=below, checks=checks,
                trials=trials, uncertain=uncertain, banks=list(model.banks),
                arms={key: grade(trace, value) for key, value in rows.items()})


if __name__ == "__main__":
    print(json.dumps([replay(Path(path), threshold) for path in sys.argv[1:]
                      for threshold in (None, 90)], indent=2))
