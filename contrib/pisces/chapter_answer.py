"""Answer one anonymous set of questions from one feature-only state. No listening code."""
import base64
import json
import socket
import sys
from pathlib import Path

import numpy as np

from chapter_memory import Embeddings, unpack, words


def compare(vectors, topic, choices, order):
    if not len(vectors):
        return None
    if order:
        support = vectors @ choices.T
        positions = support.argmax(0)
        if positions[0] == positions[1]:
            return None
        return dict(index=int(positions.argmin()), strength=round(float(support.max(0).min()), 6),
                    separation=round(abs(int(positions[0])-int(positions[1]))/len(vectors), 6))
    by_subject = vectors @ topic
    joint = .45*by_subject[:, None]+.55*(vectors @ choices.T)
    scores = joint.max(0)
    runner, best = np.argsort(scores)[-2:]
    return dict(index=int(best), strength=round(float(scores[best]), 6),
                separation=round(float(scores[best]-scores[runner]), 6))


def answer(memory, prompts, encode):
    vectors = unpack(memory)
    results = []
    for form, query, alternatives in prompts:
        embedded = encode([" ".join(words(sentence)) for sentence in (query, *alternatives)])
        topic, choices = embedded[0], embedded[1:]
        order = form == "order"
        # An explicit question-only comparator. It guesses the first of the
        # shuffled alternatives if no ordering evidence is present.
        guess = 0 if order else int((choices @ topic).argmax())
        results.append(dict(question_only=guess, result=compare(vectors, topic, choices, order)))
    return results


def main(mode):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    interfaces = [name for _, name in socket.if_nameindex()]
    denied = ["/workspace", "/speech", "/audio", "/questions", "/answers", "/transcript",
              "/worker/chapter_listener.py"]
    if mode != "answer" or interfaces != ["lo"] or any(Path(p).exists() for p in denied):
        raise RuntimeError("unexpected scope")
    request = json.load(sys.stdin)
    memory = base64.b64decode(request["state"], validate=True)
    result = answer(memory, request["prompts"], Embeddings("/semantic"))
    print(json.dumps(dict(outputs=result, scope=interfaces, visible=[], state_bytes=len(memory)),
                     separators=(",", ":")))
