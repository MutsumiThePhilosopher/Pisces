"""Measure where a small text projection loses structured temporal distinctions."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from gru import GRU
from sequence_replay import EPOCHS, PAIRS, SEEDS, UNITS, WIDTH, dataset, measures

# Phrase rows correspond to the public event vocabulary in sequence_replay.
PHRASES = (
    ("a check is pending confirmation still", "the source awaits an independent check", "pending confirmation a check is still", "corroboration has yet to arrive"),
    ("an independent check verified the source", "the received result is confirmed today", "the source an independent check verified", "corroboration has already arrived"),
    ("alpha remains open unlike beta today", "the open activity is alpha today", "unlike beta alpha remains open today", "alpha still needs attention unlike beta"),
    ("alpha is done unlike beta today", "the completed activity is alpha today", "unlike beta alpha is done today", "alpha wrapped up unlike beta"),
    ("beta remains open unlike alpha today", "the open activity is beta today", "unlike alpha beta remains open today", "beta still needs attention unlike alpha"),
    ("beta is done unlike alpha today", "the completed activity is beta today", "unlike alpha beta is done today", "beta wrapped up unlike alpha"),
    ("the room clock displayed a number", "an unrelated bell sounded in the room", "a number the room clock displayed", "the lobby clock ticked"),
    ("the corridor light flashed once today", "an unrelated hallway marker blinked briefly", "once today the corridor light flashed", "a hallway lamp flickered"),
    ("outside a cart moved by today", "a trolley rolled past the window", "a cart outside moved by today", "a nearby vehicle passed"),
    ("no relevant signal changed this step", "nothing further was seen this moment", "this step no relevant signal changed", "there was no new activity"),
)


class LexicalProjection:
    def __init__(self, *, preserve_positions):
        words = sorted({word for row in PHRASES for text in row[:2] for word in text.split()})
        self.tokens = {word: index + 1 for index, word in enumerate(words)}
        self.slots = max(len(text.split()) for row in PHRASES for text in row)
        self.size = len(words) + 1
        self.preserve_positions = preserve_positions
        examples = np.array([self.encode(text) for row in PHRASES for text in row[:2]], dtype=np.float32)
        labels = np.repeat(np.eye(WIDTH, dtype=np.float32), 2, axis=0)
        self.weights = np.zeros((examples.shape[1], WIDTH), dtype=np.float32)
        for _ in range(300):
            values = examples @ self.weights
            predictions = np.exp(values - values.max(axis=1, keepdims=True))
            predictions /= predictions.sum(axis=1, keepdims=True)
            self.weights -= .4 * examples.T @ (predictions - labels) / len(labels)

    def encode(self, text):
        positions = np.zeros((self.slots, self.size), dtype=np.float32)
        for index, token in enumerate(text.split()):
            positions[index, self.tokens.get(token, 0)] = 1
        bag = positions.sum(axis=0)
        return np.concatenate((bag, positions.ravel())) if self.preserve_positions else bag

    def project(self, phrases):
        return np.argmax(np.array([self.encode(phrase) for phrase in phrases]) @ self.weights, axis=1)


def render(streams, variant):
    if variant == "new-names":
        phrases = [row[0].replace("alpha", "alder").replace("beta", "birch") for row in PHRASES]
    else:
        phrases = [row[variant] for row in PHRASES]
    rendered = [[phrases[token] for token in row] for row in streams]
    for left, right in zip(rendered[::2], rendered[1::2]):
        assert left[-1] == right[-1] and Counter(" ".join(left).split()) == Counter(" ".join(right).split())
    return rendered


def experiment():
    encoder = np.eye(WIDTH, dtype=np.float32)
    train = dataset(328, 64)
    streams, labels, families = dataset(339, PAIRS, excluded=set(map(tuple, train[0])))
    paths = {"structured": streams}
    projection = {"ordered": LexicalProjection(preserve_positions=True), "bag": LexicalProjection(preserve_positions=False)}
    for label, variant in (("familiar", 0), ("reordered", 2), ("unseen-paraphrase", 3), ("new-names", "new-names")):
        rendered = render(streams, variant)
        flat = [phrase for sequence in rendered for phrase in sequence]
        for path, adapter in projection.items():
            paths[f"{path}:{label}"] = adapter.project(flat).reshape(streams.shape)
    metrics = {}
    decision_frames = streams < 6
    for path, projected in paths.items():
        metrics[path] = {"event_correct": int((projected[decision_frames] == streams[decision_frames]).sum()),
                         "event_count": int(decision_frames.sum()), "seeds": {}}
    for seed in SEEDS:
        model = GRU(WIDTH, UNITS, seed)
        model.fit(encoder[train[0]], train[1], seed=seed, epochs=EPOCHS)
        for name, projected in paths.items():
            states, _ = model.forward(encoder[projected])
            metrics[name]["seeds"][str(seed)] = measures(model.probability(states) >= .5, labels, families)
    return {"protocol": "structured-to-phrases-v1", "development_only": True, "paths": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(experiment(), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
