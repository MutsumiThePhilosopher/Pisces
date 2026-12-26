"""Check enrollment, label timing, and action tallies from a local PA01 cold run."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from closure import digest
from ni5_prospective_cohort import signature, transcripts
from ni5_request_obligations_data import anchor
from pa_sgd_field_lifecycle import PAIRED, PRIOR, REG, layouts
from pa_sgd_field_lifecycle_receiver import choose, match_key
from pa_sgd_held_recency_core import NOW, SLOTS, STRIDE
from pa_sgd_held_recency_data import EXCLUDE, options, panels, question, schemas, stratum
from pa_sgd_paired_residual_data import heldouts


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def rows(path):
    with gzip.open(path, 'rt') as stream:
        yield from map(json.loads, stream)


def first_request(dialogue, case, horizon):
    names = {slot[0]: index for index, slot in enumerate(case.slots)}
    remaining = horizon
    seen = False
    for turn in dialogue['turns'][case.turn + 1:]:
        if turn['speaker'] != 'USER':
            continue
        if remaining == 0:
            break
        remaining -= 1
        requested = set()
        for frame in turn.get('frames', ()):
            if frame['service'] == case.service:
                seen = True
                requested.update(action.get('slot') for action in frame.get('actions', ())
                                 if action['act'] == 'REQUEST')
        if requested:
            return [index for name, index in names.items() if name in requested]
    return [] if seen else None


def fresh_pool(source, previous, ancestry, dialogues):
    excluded = set(read(EXCLUDE)['sgd']) | ancestry
    seen = {signature(row) for _, row in transcripts(source, 'train')}
    seen.update(signature(row) for packets in dialogues.values() for shard, row in packets
                if anchor(shard, row['dialogue_id']) in excluded)
    result = {}
    for part, packets in dialogues.items():
        schema = schemas(source, part)
        fresh = {}
        for shard, row in packets:
            loc = anchor(shard, row['dialogue_id'])
            fingerprint = signature(row)
            if loc not in excluded and fingerprint not in seen:
                seen.add(fingerprint)
                if candidates := options(shard, row, schema, previous):
                    fresh[loc] = candidates
        result[part] = fresh
    return result


def count_fresh_pairs(handles):
    bins = defaultdict(list)
    for candidates in handles.values():
        for case in candidates:
            visible = case.service, case.stage, question(case, ())[:NOW].tobytes()
            bins[visible].append(case)
    opportunities = set()
    for cohort in bins.values():
        for left, right in combinations(cohort, 2):
            if left.locator == right.locator:
                continue
            overlap = sorted(set(left.unseen).intersection(right.unseen))
            if set(panels(left)[overlap]) == {0, 1} and np.array_equal(question(left, overlap), question(right, overlap)):
                opportunities.add(tuple(sorted((left.locator, right.locator))))
    return len(opportunities)


def tally(recorded, cohorts, label_lookup, prior):
    tallies = defaultdict(Counter)
    literal_pairs = defaultdict(lambda: defaultdict(dict))
    for row in recorded:
        group, i = row['cell'], row['index']
        pair = cohorts[group][i]
        labels = label_lookup[group, i]
        for key, output in row['forecasts'].items():
            replica, panel = map(int, key.split('/'))
            slate = [slot for slot in pair[2] if panels(pair[0])[slot] == panel]
            legal = np.flatnonzero(question(pair[0], slate)[NOW:].reshape(SLOTS, STRIDE)[:, 0])
            name = f'{group}/{panel}'
            count = tallies[name]
            comparisons = defaultdict(list)
            for arms, label in zip(output if isinstance(output, list) else [output], labels, strict=True):
                grades = {}
                for arm, values in arms.items():
                    assert all(values[slot] == 0 for slot in set(range(SLOTS)) - set(legal))
                    if label is None:
                        continue
                    chosen = max(legal, key=values.__getitem__)
                    reserved = values[chosen] > prior['threshold']
                    count[f'{arm}_reserved'] += reserved
                    count[f'{arm}_hit'] += reserved and chosen in label
                    if arm in ('bound', 'literal', 'literal-recent'):
                        grades[arm] = (sum((values[slot] - (slot in label)) ** 2 for slot in legal), int(chosen in label))
                for arm in ('literal', 'literal-recent'):
                    if grades:
                        comparisons[arm, 'brier'].append(grades[arm][0] - grades['bound'][0])
                        if any(slot in label for slot in legal):
                            comparisons[arm, 'top'].append(grades['bound'][1] - grades[arm][1])
            literal_pairs[name][i][replica] = {key: np.mean(values) for key, values in comparisons.items()}
    return {group: dict(counts) for group, counts in tallies.items()}, literal_pairs


def verify_literal(data, grades, prior, config):
    for group, cases in data.items():
        for metric in ('brier', 'top'):
            floor = prior[f'literal_{metric}_margin']
            reported = grades[group]['metrics'][metric]
            lowers = []
            for arm in ('literal', 'literal-recent'):
                by_world = [[cases[i][seed].get((arm, metric)) for seed in config['projection_seeds']] for i in sorted(cases)]
                values = np.array([world for world in by_world if None not in world], dtype=float)
                assert len(values) == reported['n']
                if not len(values):
                    continue
                difference = values.mean(axis=1)
                rng = np.random.default_rng(prior['bootstrap_seed'])
                samples = rng.integers(len(values), size=(prior['bootstrap_draws'], len(values)))
                low, high = np.quantile(difference[samples].mean(axis=1), (.025, .975))
                got = reported['effects'][arm]
                assert np.allclose([difference.mean(), low, high], [got['gain'], *got['bounds']], atol=1e-12, rtol=0)
                lowers.append(low)
            gate = 'NOT_RUN' if reported['n'] < config['minimum_worlds'] else ('PASS' if min(lowers) >= floor else 'FAIL')
            assert grades[group]['gates'][f'literal_{metric}'] == gate


def audit(source, target, receiver):
    prior, config, opened = read(PRIOR), read(REG), read(target / 'opening.json')
    references = read(target / 'freeze.json')['references']
    seed = int(opened['seed'])
    reference, _ = heldouts(source, prior, read(PAIRED), references['recency_seed'], references['paired_seed'])
    ancestry = {case.locator for pairs in reference.values() for pair in pairs for case in pair[:2]}
    replies = {part: list(transcripts(source, part)) for part in ('test', 'dev')}
    text = {(shard, row['dialogue_id']): row for records in replies.values() for shard, row in records}
    fresh = fresh_pool(source, prior, ancestry, replies)
    fresh_counts = {part: len(handles) for part, handles in fresh.items()}
    overlaps = {part: count_fresh_pairs(handles) for part, handles in fresh.items()}
    assert not any(overlaps.values())
    cohorts, inventory = layouts(source, prior, config, references, seed, False)
    assert inventory['fresh_pool_eligible'] == fresh_counts
    left_only, eligible = choose(source, prior, config, references, seed)
    train_schema = schemas(source, 'train')
    used, donors = set(), set()
    receiver_labels = {}
    for group, pairs in sorted(left_only.items()):
        part, method, band = group.split('/')
        for index, (left, donor, slate) in enumerate(pairs):
            assert left.locator in fresh[part] and donor.locator in ancestry
            assert left.locator not in used and donor.locator not in donors
            assert stratum(left.service, train_schema) == band
            assert match_key(left, method) == match_key(donor, method)
            assert set(panels(left)[list(slate)]) == {0, 1}
            assert np.array_equal(question(left, slate), question(donor, slate))
            used.add(left.locator)
            donors.add(donor.locator)
            receiver_labels[group, index] = [first_request(text[left.shard, left.identity], left, prior['horizon_user_turns'])]
    assert fresh_counts == eligible and used.isdisjoint(donors)
    primary_grades = read(target / 'verified.json')
    receptor_grades = read(receiver / 'receiver-verified.json')
    lock = read(target / 'forecast-lock.json')
    outcomes_lock = read(target / 'outcome-lock.json')
    assert opened['opened_ns'] < lock['locked_ns'] < outcomes_lock['closed_ns']
    assert outcomes_lock['forecast'] == sha(target / 'forecast-lock.json')
    assert outcomes_lock['outcomes'] == sha(target / 'outcomes.jsonl.gz')
    assert all(sha(target / name) == value for name, value in lock['files'].items())
    receiver_lock = read(receiver / 'receiver-forecast-lock.json')
    assert read(receiver / 'receiver-open.json')['opened_ns'] < receiver_lock['lock_ns']
    assert receiver_lock['forecasts'] == sha(receiver / 'receiver-forecasts.jsonl.gz')
    assert receptor_grades['fingerprint']['future_labels'] == digest(
        [(group, i, label[0]) for (group, i), label in receiver_labels.items()])
    labels = {}
    for row in rows(target / 'outcomes.jsonl.gz'):
        label_key = row['cell'], row['index']
        expected = [first_request(text[case.shard, case.identity], case, prior['horizon_user_turns'])
                    for case in cohorts[label_key[0]][label_key[1]][:2]]
        assert row['labels'] == expected
        labels[label_key] = expected
    for source_dir, file, groups, labels_by_world, verified in (
            (target, 'forecasts.jsonl.gz', cohorts, labels, primary_grades),
            (receiver, 'receiver-forecasts.jsonl.gz', left_only, receiver_labels, receptor_grades)):
        counts, literal = tally(rows(source_dir / file), groups, labels_by_world, prior)
        assert {key: count for key, count in counts.items() if count} == {
            key: row['actions'] for key, row in verified['groups'].items() if row['actions']}
        verify_literal(literal, verified['groups'], prior, config)
    max_receivers = max(row['metrics']['brier']['n'] for row in receptor_grades['groups'].values())
    assert max_receivers < config['minimum_worlds']
    return dict(old_pairs=len(labels), receiver_pairs=len(used), independent_donor_labels=0,
                fresh_pool=fresh_counts, exhaustive_two_sided_pairs=overlaps, max_qualified_receiver=max_receivers,
                minimum_worlds=config['minimum_worlds'], independent_action_tallies_match=True,
                literal_brier_and_top_intervals_match=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sgd', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('receiver', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.sgd, args.target, args.receiver), indent=2, sort_keys=True))
