"""Freeze the original PA-01 and SG-01 synthetic worlds for cross-line replay."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from . import activity, attention


def write(stream, row):
    stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n")


def export(directory):
    directory.mkdir(parents=True, exist_ok=True)
    names = ("pa-inputs.jsonl", "pa-evaluator.jsonl", "sg-environment.jsonl", "sg-evaluator.jsonl")
    counts = dict.fromkeys(names, 0)
    with ExitStack() as stack:
        pa, pa_key, sg, sg_key = [stack.enter_context((directory/name).open("x", encoding="utf-8")) for name in names]
        for kind in attention.CONTEXTS:
            for world, features, priors, noise, cards, random_scores in attention.scenarios(kind):
                write(pa, dict(world=world, context=kind, cards=cards, histories=priors,
                               unrelated_history=noise, random_scores=random_scores))
                write(pa_key, dict(world=world, relevant_features_by_life=features))
                counts[names[0]] += 1
                counts[names[1]] += 1
        for world in activity.scenarios():
            tape = asdict(world)
            truth = tape.pop("truth")
            future = tape.pop("future")
            write(sg, tape)
            write(sg_key, dict(id=world.id, truth=truth, future=future))
            counts[names[2]] += 1
            counts[names[3]] += 1
    manifest = dict(
        schema="pisces.cd.pa-sg-frozen/1",
        scope="CPU-only synthetic data, fixed original v1 worlds",
        inputs=dict(pa_seeds=attention.SEEDS, sg_seeds=activity.SEEDS),
        visibility=dict(pa="Give each policy only the ordered cards and its own selected history arm.",
                        sg="Harness only. Show the instrument reliabilities, the chosen reading at the current tick, and any authorized tick-8 revision. Keep condition and unchosen readings internal.",
                        evaluator="Do not provide evaluation keys to the policies."),
        files={name: dict(rows=counts[name], sha256=hashlib.sha256((directory/name).read_bytes()).hexdigest())
               for name in names})
    with (directory/"manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    export(parser.parse_args().out)


if __name__ == "__main__":
    main()
