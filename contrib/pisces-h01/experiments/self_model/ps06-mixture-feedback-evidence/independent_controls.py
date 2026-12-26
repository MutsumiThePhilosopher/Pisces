"""Audit held-out decisions and the number of complete assignment scores."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from math import fsum
from pathlib import Path
from unittest.mock import patch

import numpy as np

import ps06_mixture_feedback_core as core
from ps06_mixture_feedback import PREREG, question, rollout, rows, state_for, treatment, worlds
from verify_ps06_mixture_feedback import exact


def instrument(pairs):
    original = core.log_target
    counters = []
    expected = None

    def count(state, field, assignments):
        assert np.array_equal(field, expected)
        counters.append(assignments.shape[0])
        return original(state, field, assignments)

    results = {}
    for first, second in pairs:
        for idle in (False, True):
            state = state_for(first, 117)
            target = question(first, idle)
            expected = state['field'] if idle else state['field'] + target[1:13].astype(np.float64)
            counters.clear()
            with patch.object(core, 'log_target', count):
                estimates = rollout(state, target, idle)
            assert counters == [48] * 16 + [384] * 3
            peer = rollout(state_for(second, 117), question(second, idle), idle)
            counters.clear()
            with patch.object(core, 'log_target', count):
                treatment(state, estimates, peer)
            assert counters == [48] * 12
            results[f"{first['family']}/{'idle' if idle else 'ask'}"] = dict(
                initial_hint_during_sampling=not idle,
                adaptive=384, unfold=384, pair=384, tree=384, fixed_mixture=384,
                score_count_after_midpoint_per_treatment=192,
            )
    return results


def audit(root, seed_file):
    spec = json.loads(PREREG.read_text())
    inputs = {(row['family'], row['pair'], row['twin']): row
              for row in worlds(int(seed_file.read_text()), spec, spec['pairs_per_family'])}

    @lru_cache(maxsize=None)
    def oracle(key):
        return exact(inputs[key])

    panels = defaultdict(Counter)
    regrets = defaultdict(list)
    for row in rows(root / 'forecasts.jsonl.gz'):
        key = row['family'], row['pair'], row['twin']
        panel = f"{row['family']}/{row['mode']}"
        item, posterior = inputs[key], oracle(key)
        pool = item['pool']
        counts = panels[panel]
        counts['windows'] += 1
        for arm, predictions in row['forecast'].items():
            choice = max(pool, key=predictions.__getitem__)
            counts[arm] += item['truth'][choice] == 1
            if arm == 'four':
                regrets[panel].append(max(posterior[pool]) - posterior[choice])
    published = json.loads((root / 'verified.json').read_text())
    summaries = {}
    for panel, counts in sorted(panels.items()):
        sample_count = counts.pop('windows')
        assert sample_count == 768
        scores = {name: hits / sample_count for name, hits in sorted(counts.items())}
        for arm, rate in scores.items():
            assert abs(rate - published['panels'][panel]['results'][arm][0]) < 1e-12
        headroom = fsum(regrets[panel]) / sample_count
        assert abs(headroom + published['panels'][panel]['results']['four'][1]) < 1e-12
        summaries[panel] = dict(samples=sample_count, rates=scores, exact_remaining_after_four=headroom)
    assert len(inputs) == 512 and len(summaries) == 4
    witnesses = [(inputs[family, 0, 0], inputs[family, 0, 1]) for family in spec['families']]
    return dict(worlds=len(inputs), panels=summaries, instrumented_controls=instrument(witnesses))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('seed_file', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.output, args.seed_file), indent=2, sort_keys=True))
