#!/bin/bash
""":"
exec "${PISCES_PYTHON:?}" "$0" "$@"
":"""
"""Local class-conditional unigram language model with a constrained readout."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys


def tokens(text):
    return re.findall(r"[a-z]+", text.lower())


def choose(examples, text, available):
    counts = {}
    vocabulary = set()
    for action, example in examples:
        words = tokens(example)
        counts.setdefault(action, Counter()).update(words)
        vocabulary.update(words)
    words = [word for word in tokens(text) if word in vocabulary]
    if not words:
        return "rest"
    scores = {}
    for action in available:
        counts_for_action = counts[action]
        normalizer = sum(counts_for_action.values()) + len(vocabulary)
        scores[action] = sum(math.log((counts_for_action[word] + 1) / normalizer) for word in words)
    return max(scores, key=scores.get)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("pisces-token-model",))
    parser.add_argument("--max-tokens", required=True, type=int)
    parser.add_argument("--no-stream", action="store_true", required=True)
    parser.parse_args()
    messages = json.load(sys.stdin)
    snapshot = json.loads(messages[-1]["content"])
    examples = json.loads(Path(__file__).with_name("language_examples.json").read_text())
    broadcasts = snapshot["broadcasts"]
    # Calendar statements dominate journal opportunities only when a useful
    # workbench action is eligible. Otherwise a viable journal broadcast can win.
    if any(action in snapshot["available"] for action in ("check", "continue")):
        broadcasts = broadcasts[:1]
    text = " ".join(broadcast["text"] for broadcast in broadcasts)
    print(json.dumps({"action": choose(examples, text, snapshot["available"])}))


if __name__ == "__main__":
    main()
