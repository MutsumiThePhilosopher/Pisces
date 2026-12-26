"""Recompute publishable aggregate action statistics from local-only forecasts."""
from collections import defaultdict
import gzip
import json
from math import exp, isclose
from pathlib import Path
import sys

import numpy as np


ARMS = ('candidate', 'scalar', 'parent', 'user_swap', 'literal')


def jsonl(path):
    with gzip.open(path, 'rt') as stream:
        yield from (json.loads(line) for line in stream)


def audit(local, config):
    original = json.loads((local / 'verified.json').read_text())
    official_diagnostics = json.loads((local / 'diagnostic.json').read_text())
    roster = json.loads((local / 'roster.json').read_text())
    paired = defaultdict(lambda: defaultdict(list))
    distribution = defaultdict(list)
    changed = defaultdict(lambda: dict(scores=0, leaders=0))
    for forecast, outcome, entry in zip(jsonl(local / 'forecasts.jsonl.gz'),
                                        jsonl(local / 'outcomes.jsonl.gz'), roster, strict=True):
        assert forecast['index'] == outcome['index'] == entry['index']
        panel = entry['profile']
        scores = defaultdict(list)
        for example, truth in zip(forecast['outputs'], outcome['labels'], strict=True):
            baseline = example['candidate']['logits']
            modified = example['user_swap']['logits']
            changed[panel]['scores'] += baseline[-2] != modified[-2]
            changed[panel]['leaders'] += baseline[-1] != modified[-1]
            for arm in ARMS:
                logits = example[arm]['logits']
                field = int(logits[-1])
                prob = exp(logits[-2])
                if arm in ('scalar', 'parent'):
                    assert logits[:-2] == baseline[:-2] and field == int(baseline[-1])
                hit = field == truth
                reserve = prob > config['threshold']
                assert example[arm]['choice'] == (field if reserve else 0)
                utility = 0 if not reserve else config['reward'] if hit else config['penalty']
                scores[arm].append((utility, int(reserve), int(hit and reserve), (prob - hit) ** 2, int(hit)))
                if arm == 'candidate':
                    distribution[panel].append((prob, hit))
        for arm in ARMS:
            paired[panel][arm].append(np.mean(scores[arm], axis=0))
    assert changed == official_diagnostics['user_swap_changes']
    aggregate = {}
    for panel, records in paired.items():
        actual = {name: np.asarray(rows) for name, rows in records.items()}
        measured = original['panels'][panel]
        count = len(actual['candidate'])
        assert count == measured['pairs']
        for arm, values in actual.items():
            assert np.allclose(values.mean(0), measured['decisions'][arm], atol=1e-12, rtol=0)
        rng = np.random.default_rng(config['bootstrap_seed'])
        draws = rng.integers(count, size=(config['bootstrap_draws'], count))
        for arm in ('scalar', 'parent', 'literal', 'user_swap'):
            delta = actual[arm][:, 3] - actual['candidate'][:, 3]
            interval = [delta.mean(), *np.quantile(delta[draws].mean(1), [.025, .975])]
            assert np.allclose(interval, measured['effects'][arm][3], atol=1e-12, rtol=0)
        population = distribution[panel]
        levels = {prob for prob, _ in population}
        best = max(0, max(sum(config['reward'] if hit else config['penalty']
                              for prob, hit in population if prob >= level) for level in levels))
        diagnostic = official_diagnostics['panels'][panel]['candidate']
        max_probability = max(prob for prob, _ in population)
        hits = sum(hit for _, hit in population)
        assert best == diagnostic['retrospective_best_single_cut']['utility']
        assert hits == diagnostic['top1_hits']
        assert isclose(max_probability, diagnostic['max_action_probability'], abs_tol=1e-12)
        aggregate[panel] = dict(pairs=count, top_hits=hits, max_probability=diagnostic['max_action_probability'],
                                reservation_rate=measured['decisions']['candidate'][1],
                                utility=measured['decisions']['candidate'][0], retrospective_best=best,
                                user_swap=changed[panel], gates=measured['gates'],
                                brier_gain={arm: measured['effects'][arm][3] for arm in ('parent', 'scalar')})
    return dict(panels=aggregate, strict=original['strict'], original_pa=original['original_PA_noninferiority'])


if __name__ == '__main__':
    local, config = map(Path, sys.argv[1:])
    print(json.dumps(audit(local, json.loads(config.read_text())), indent=2, sort_keys=True))
