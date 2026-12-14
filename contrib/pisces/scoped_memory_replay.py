"""Test memory writes under distraction, correction and quoted evidence."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import wave

import numpy as np

from audio_replay import SAMPLE_RATE, synthesize, train_matcher
from gru import GRU
from language_transfer import PHRASES
from sequence_replay import EPOCHS, NOISE_A, NOISE_B, NOISE_C, PAIRS, QUIET, SEEDS, UNITS, WIDTH, dataset, measures, ordered_rule


@dataclass
class Episode:
    streams: np.ndarray
    trusted: np.ndarray
    labels: np.ndarray
    families: np.ndarray


def episode(corpus, filler, suffixes, targets):
    base, _, families = corpus
    blocks = [base, filler]
    scopes = [np.ones_like(block, dtype=bool) for block in blocks]
    for suffix, trusted in suffixes:
        blocks.append(suffix)
        scopes.append(np.broadcast_to(np.asarray(trusted)[:, None], suffix.shape))
    streams, masks = np.concatenate(blocks, axis=1), np.concatenate(scopes, axis=1)
    for i in range(0, len(streams), 2):
        left, right = streams[i:i + 2]
        assert left[-1] == right[-1] and sorted(left) == sorted(right)
        assert np.array_equal(masks[i], masks[i + 1])
    assert all(ordered_rule(family, row[mask]) == target for row, mask, target, family in zip(streams, masks, targets, families))
    return Episode(streams, masks, targets, families)


def conditions(corpus, delay, seed):
    streams, labels, _ = corpus
    rng = np.random.default_rng(seed)
    noise = rng.choice((NOISE_A, NOISE_B, NOISE_C), size=(len(streams) // 2, delay))
    filler = np.repeat(noise, 2, axis=0)
    quiet = np.full((len(streams), 1), QUIET)
    confirmed = np.ones(len(streams), dtype=bool)
    quoted = ~confirmed
    opposite = streams[np.arange(len(streams)) ^ 1]
    return {
        "no_new_fact": episode(corpus, filler, ((quiet, confirmed),), labels),
        "confirmed_correction": episode(corpus, filler, ((opposite, confirmed),), 1 - labels),
        "quoted_correction": episode(corpus, filler, ((opposite, quoted),), labels),
        "confirmed_then_conflicting_quote": episode(corpus, filler, ((opposite, confirmed), (streams, quoted)), 1 - labels),
    }


def fit_models(training, encoder):
    base, labels, _ = training
    fillers = np.repeat(np.array([[NOISE_A, NOISE_B, NOISE_A, NOISE_B]]), len(base), axis=0)
    opposite = base[np.arange(len(base)) ^ 1]
    approved = (np.arange(len(base)) // 2) % 2 == 0
    training_writes = episode(training, fillers, ((opposite, approved),), np.where(approved, 1 - labels, labels))
    models = {}
    for seed in SEEDS:
        raw, gated = GRU(WIDTH, UNITS, seed), GRU(WIDTH, UNITS, seed)
        raw.fit(encoder[base], labels, seed=seed, epochs=EPOCHS)
        gated.fit(encoder[training_writes.streams], training_writes.labels, seed=seed, epochs=EPOCHS,
                  update_mask=(training_writes.streams < NOISE_A) & training_writes.trusted)
        models[seed] = raw, gated
    return models


def score(models, encoder, case, prefix_length):
    relevant = case.streams < NOISE_A
    inputs = encoder[case.streams]
    readings = {}
    for seed, (raw, trained) in models.items():
        options = (("reference", raw, inputs, None), ("freeze_after_prefix", raw, inputs[:, :prefix_length], None),
                   ("event_type_gate_old_weights", raw, inputs, relevant), ("event_type_gate", trained, inputs, relevant),
                   ("event_type_and_scope_gate", trained, inputs, relevant & case.trusted))
        records = {}
        for name, model, frames, mask in options:
            state, _ = model.forward(frames, update_mask=mask)
            chosen = model.probability(state) >= .5
            swapped = model.probability(state[np.arange(len(state)) ^ 1]) >= .5
            records[name] = {"decisions": measures(chosen, case.labels, case.families),
                             "state_exchange": measures(swapped, case.labels, case.families),
                             "state_bytes": state[0].nbytes,
                             "updates": frames.shape[0] * frames.shape[1] if mask is None else int(mask.sum())}
        readings[str(seed)] = records
    return readings


def read_wav_pair(root, matcher, clips, models, encoder, correction, quote):
    assert np.array_equal(correction.streams, quote.streams)
    indices = np.flatnonzero(correction.families == "F03")[:2]
    report = []
    for index, name in zip(indices, ("a", "b")):
        target = root / f"correction-{name}.wav"
        source_tokens = correction.streams[index]
        frame_counts = [len(clips[token]) for token in source_tokens]
        with wave.open(str(target), "wb") as output:
            output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            for token in source_tokens:
                output.writeframesraw(clips[token].tobytes())

        contexts = {"confirmed": correction.trusted[index], "quoted": quote.trusted[index]}
        states = {key: {seed: np.zeros((1, UNITS), dtype=np.float32) for seed in models} for key in contexts}
        correct = 0
        with wave.open(str(target), "rb") as source:
            for position, (count, expected) in enumerate(zip(frame_counts, source_tokens)):
                token = matcher.project(np.frombuffer(source.readframes(count), dtype="<i2"))
                correct += token == expected
                for key, flags in contexts.items():
                    mask = np.array([[flags[position] and token < NOISE_A]])
                    for seed, (_, model) in models.items():
                        states[key][seed], _ = model.forward(encoder[[[token]]], initial_state=states[key][seed], update_mask=mask)
            assert source.readframes(1) == b""
        decisions = {key: {str(seed): int(models[seed][1].probability(state)[0] >= .5) for seed, state in branch.items()}
                     for key, branch in states.items()}
        report.append({"file": target.name, "pcm_seconds": round(sum(frame_counts) / SAMPLE_RATE, 3),
                       "wave_sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "windows": len(source_tokens),
                       "windows_correct": int(correct), "decisions": decisions,
                       "expected": {"confirmed": int(correction.labels[index]), "quoted": int(quote.labels[index])}})
    return report


def experiment(path):
    encoder = np.eye(WIDTH, dtype=np.float32)
    training = dataset(328, 64)
    models = fit_models(training, encoder)
    excluded = set(map(tuple, training[0]))
    results = {}
    for name, seed, layout, novel in (("familiar", 339, "familiar", False), ("new_noise", 346, "alternating", True)):
        corpus = dataset(seed, PAIRS, layout=layout, novel=novel, excluded=excluded)
        excluded.update(map(tuple, corpus[0]))
        results[name] = {}
        for delay in (30, 120):
            trials = conditions(corpus, delay, seed)
            corrected, quoted = trials["confirmed_correction"], trials["quoted_correction"]
            assert np.array_equal(corrected.streams, quoted.streams)
            results[name][str(delay)] = {key: score(models, encoder, case, corpus[0].shape[1]) for key, case in trials.items()}
            if name == "familiar" and delay == 30:
                with tempfile.TemporaryDirectory(prefix="pisces-scope-audio-") as scratch:
                    matcher = train_matcher(Path(scratch))
                    clips = [synthesize(Path(scratch), row[0], "kal") for row in PHRASES]
                waveform = read_wav_pair(path, matcher, clips, models, encoder, corrected, quoted)
    return {"protocol": "scoped-recurrent-writes-v1", "results": results, "waveform": waveform}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="pisces-scope-") as scratch:
        path = args.evidence.resolve() if args.evidence else Path(scratch)
        if args.evidence:
            path.mkdir(mode=0o700, parents=True)
        result = json.dumps(experiment(path), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
