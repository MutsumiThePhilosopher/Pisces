"""Collect predictions without the localization catalog, then score separately."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from glyph_review import Verify
from resident_reader import Reader


def infer(source, limit=2, *, below=None):
    model = Verify(limit=limit)
    predictions = []
    with closing(Reader("chi_sim")) as reader:
        for i, path in enumerate(sorted(source.glob("*.png"))):
            if path.name != f"{i:04}.png":
                raise ValueError("unexpected input sequence")
            with Image.open(path) as image:
                sample = np.asarray(image.convert("RGB"))
            result = model.read(sample, reader, below=below)
            predictions.append(dict(digest=sha256(path.read_bytes()).hexdigest(), **result))
    return dict(banks=list(model.banks), results=predictions, below=below)


def score(records, forecasts):
    totals, by_style = Counter(), {}
    failures = {}
    for i, (ref, prediction) in enumerate(zip(records, forecasts["results"], strict=True)):
        if ref["digest"] != prediction["digest"]:
            raise ValueError("image mismatch")
        expected = ref["title"]
        baseline, revised = prediction["base"], prediction["text"]
        before, after = baseline == expected, revised == expected
        unknown = "?" in revised or not revised
        row = dict(total=1, base_correct=before, base_empty=not baseline,
                   alternate_exact=prediction["alternate"] == expected,
                   new_exact=after and expected not in (baseline, prediction["alternate"]),
                   reread=prediction["reread"], trials=len(prediction["trials"]),
                   exact=after, unresolved=unknown, wrong=not after and not unknown,
                   repaired=after and not before, lost=before and not after,
                   corrupted=before and not after and not unknown,
                   newly_uncertain=before and unknown)
        totals.update(row)
        by_style.setdefault(ref["style"], Counter()).update(row)
        if before != after or baseline != revised:
            outcome = "held" if unknown else "corrected" if after else "overwritten" if before else "still_wrong"
            failures.setdefault(outcome, []).append(i)
    return dict(banks=forecasts["banks"], below=forecasts.get("below"), totals=dict(totals),
                by_style={k: dict(v) for k,v in by_style.items()}, changes=failures)


if __name__ == "__main__":
    mode, folder, filename = sys.argv[1:]
    if mode == "infer":
        with Path(filename).open("x") as stream:
            json.dump(infer(Path(folder)), stream, ensure_ascii=False)
    elif mode == "score":
        labels = json.loads((Path(folder)/"reference.json").read_bytes())
        report = score(labels, json.loads(Path(filename).read_bytes()))
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        raise ValueError("use infer or score")
