"""Produce blind alternatives and collect choices. Grading runs after the last worker exits."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess

from chapter_blind import worker
from chapter_memory import BYTES, WIDTH, unpack
from chapter_source import SPEC

BASE = Path(__file__).resolve().parent
VARIANTS = ("adaptive", "recent", "reversed", "other", "empty")


def prepare(items, seed):
    rng = random.Random(seed)
    order = list(range(len(items)))
    rng.shuffle(order)
    prompts, keys = [], []
    for i in order:
        kind, question, choices, expected, sources = items[i]
        if (kind not in ("order", "cause", "fact") or len(choices) != (2 if kind == "order" else 3)
                or (expected is None) != (not sources) or len(set(choices)) != len(choices)):
            raise ValueError("invalid question")
        sequence = list(range(len(choices)))
        rng.shuffle(sequence)
        prompts.append(["order" if kind == "order" else "content", question, [choices[j] for j in sequence]])
        keys.append(dict(index=i, kind=kind, correct=sequence.index(expected) if expected is not None else None,
                         anchors=sources))
    return prompts, keys


def material(folder, key, mode, method, other):
    if method == "empty":
        return bytes(BYTES)
    chosen = other if method == "other" else key
    row = json.loads((folder/f"{chosen}-{mode}.json").read_bytes())
    data = base64.b64decode(row["states"]["recent" if method == "recent" else "adaptive"], validate=True)
    n = len(unpack(data))
    if method == "reversed":
        length = WIDTH//8
        segments = [data[1+i*length:1+(i+1)*length] for i in range(n)]
        data = (data[:1]+b"".join(reversed(segments))).ljust(BYTES, b"\0")
    return data


def ask(root, memory, prompts):
    wire = json.dumps(dict(state=base64.b64encode(memory).decode(), prompts=prompts)).encode()
    command = worker(root, "chapter_answer", "answer")
    proc = subprocess.run(command, input=wire, stdout=subprocess.PIPE, check=True, timeout=120)
    response = json.loads(proc.stdout)
    if (response["scope"] != ["lo"] or response["visible"] or response["state_bytes"] != BYTES
            or len(response["outputs"]) != len(prompts)):
        raise ValueError("answer scope changed")
    return dict(state_digest=sha256(memory).hexdigest(), **response)


def collect(root, folder, dest, development=False):
    subjects = SPEC["development" if development else "holdout"]
    source = BASE/("chapter_practice.json" if development else "chapter_examination.json")
    catalog = json.loads(source.read_bytes())
    if set(catalog) != set(subjects):
        raise ValueError("wrong question set")
    dest.mkdir(mode=0o700)
    for n, key in enumerate(subjects):
        prompts, _ = prepare(catalog[key], 66371+n)
        for mode in ("reference", "audio"):
            for variant in VARIANTS:
                if variant == "empty" and mode == "audio":
                    continue
                memory = material(folder, key, mode, variant, subjects[(n+1)%len(subjects)])
                response = ask(root, memory, prompts)
                response["catalog"] = sha256(source.read_bytes()).hexdigest()
                with (dest/f"{key}-{mode}-{variant}.json").open("x") as stream:
                    json.dump(response, stream, separators=(",", ":"))
                print(key, mode, variant, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "folder", "dest"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--development", action="store_true")
    collect(**vars(parser.parse_args()))
