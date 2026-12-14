"""Use the same blind acoustic enrollment and recordings for each competing reader."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

from overlap_scene import A, B, RATE, SPEC, SoundMemory, assignment, build, existing, learn, score, speech

SEEDS = {"development": 201716, "holdout": 892173}


def compare(root, chapter, seed, methods):
    a, b, scenes, schedule = build(speech(root, chapter), seed)
    result = dict(digests={key: sha256(value).hexdigest() for key, value in scenes.items()})
    for name, (make, detect) in methods.items():
        bank = make()
        measurements = {}
        mapping = {}
        for stage, (pcm, truth), known in (("first", a, A), ("later", b, A+B)):
            learned = learn(bank, pcm)
            labels, votes = assignment(learned, truth)
            mapping.update(labels)
            record = dict(votes=votes, eligible=sum(n>=3 for n in bank.counts), observations=len(learned))
            for condition, raw in scenes.items():
                if stage == "first" and condition != "mixed":
                    continue
                rows = list(detect(deepcopy(bank), raw))
                record[condition] = score(rows, [] if condition == "speech" else schedule, mapping, known,
                                          len(raw)/(2*RATE*60))
            measurements[stage] = record
        result[name] = measurements
    return result


def trial(root, split, which):
    methods = {}
    if which in ("original", "all"):
        methods["original"] = (lambda: SoundMemory(.94), existing)
    if which in ("stream", "all"):
        from recurrent_audio import RecurrentMemory, stream
        methods["stream"] = (RecurrentMemory, stream)
    if which in ("signature", "all"):
        from acoustic_signature import SignatureMemory, recognize
        methods["signature"] = (SignatureMemory, recognize)
    if which in ("paired", "all"):
        from acoustic_signature import SignatureMemory
        from acoustic_pair import combined
        methods["paired"] = (SignatureMemory, combined)
    if not methods:
        raise ValueError("choose original, stream, signature, paired or all")
    return {key: compare(root, key, SEEDS[split]+i, methods) for i, key in enumerate(SPEC[split])}


if __name__ == "__main__":
    print(json.dumps(trial(Path(sys.argv[1]), *sys.argv[2:]), indent=2))
