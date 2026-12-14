"""Measure bounded streaming segmentation on matched synthetic recordings."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import wave

import numpy as np

from audio_replay import SAMPLE_RATE, synthesize, train_matcher
from gru import GRU
from language_transfer import LexicalProjection, PHRASES
from sequence_replay import EPOCHS, NOISE_A, NOISE_B, NOISE_C, PAIRS, SEEDS, UNITS, WIDTH, dataset
from speech_reference import Speech, edit_distance, fingerprint_model

FRAME_MS = 10
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
CEILING_FRAMES = 300
PAUSE_FRAMES = 18
QUIET_RMS = 64
BOUNDARY_TOLERANCE = SAMPLE_RATE // 5


def chunks(path, *, use_pauses):
    frames, quiet_frames = [], 0
    heard_speech = False
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"expected {SAMPLE_RATE} Hz mono PCM16: {path}")
        while raw := source.readframes(FRAME_SAMPLES):
            frames.append(raw)
            if use_pauses:
                frame = np.frombuffer(raw, dtype="<i2").astype(np.float32)
                if np.mean(frame * frame) <= QUIET_RMS ** 2:
                    quiet_frames += 1
                else:
                    quiet_frames = 0
                    heard_speech = True
            pause = heard_speech and quiet_frames >= PAUSE_FRAMES
            if pause or len(frames) == CEILING_FRAMES:
                yield np.frombuffer(b"".join(frames), dtype="<i2"), "pause" if pause else "ceiling"
                frames.clear()
                quiet_frames = 0
                heard_speech = False
    if frames:
        yield np.frombuffer(b"".join(frames), dtype="<i2"), "end"


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def recurrent_models():
    train = dataset(328, 64)
    encoder = np.eye(WIDTH, dtype=np.float32)
    models = {}
    for seed in SEEDS:
        model = GRU(WIDTH, UNITS, seed)
        model.fit(encoder[train[0]], train[1], seed=seed, epochs=EPOCHS)
        models[seed] = model
    return train[0], encoder, models


def apply_tokens(models, encoder, tokens):
    states = {seed: np.zeros((1, UNITS), dtype=np.float32) for seed in models}
    for token in tokens:
        for seed, model in models.items():
            states[seed], _ = model.forward(encoder[[[token]]], initial_state=states[seed])
    return {str(seed): int(model.probability(states[seed])[0] >= .5) for seed, model in models.items()}


def measure_boundaries(ends, expected):
    matched = 0
    reference = iter(expected)
    target = next(reference, None)
    for boundary in ends:
        while target is not None and target < boundary - BOUNDARY_TOLERANCE:
            target = next(reference, None)
        if target is not None and abs(target - boundary) <= BOUNDARY_TOLERANCE:
            matched += 1
            target = next(reference, None)
    return matched


def replay(path, use_pauses, projector, expected, frame_counts, models, encoder):
    parts = chunks(path, use_pauses=use_pauses)
    return replay_chunks(parts, projector, expected, frame_counts, models, encoder)


def replay_chunks(parts, projector, expected, frame_counts, models, encoder):
    tokens, ends = [], []
    total = peak_samples = pauses = 0

    def stream_tokens():
        nonlocal total, peak_samples, pauses
        for pcm, reason in parts:
            total += len(pcm)
            peak_samples = max(peak_samples, len(pcm))
            pauses += reason == "pause"
            ends.append(total)
            token = projector.project(pcm)
            tokens.append(token)
            yield token

    decisions = apply_tokens(models, encoder, stream_tokens())
    expected_ends = np.cumsum(frame_counts)
    if total != expected_ends[-1]:
        raise ValueError(f"expected {expected_ends[-1]} samples, read {total}")
    return {"samples": total, "chunks": len(tokens), "pause_chunks": pauses,
            "peak_chunk_samples": peak_samples, "end_matches": measure_boundaries(ends[:-1], expected_ends[:-1]),
            "reference_internal_ends": len(expected_ends) - 1, "tokens": tokens,
            "event_edits": edit_distance(expected, tokens), "decisions": decisions,
            "ends_samples": ends}


def recordings(path, stories, utterances, *, write):
    for name, expected in zip(("a", "b"), stories, strict=True):
        target = path / f"story-{name}.wav"
        clips = [utterances[token] for token in expected]
        if write:
            with wave.open(str(target), "wb") as output:
                output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                for clip in clips:
                    output.writeframesraw(clip.tobytes())
        with wave.open(str(target), "rb") as source:
            for clip in clips:
                if source.readframes(len(clip)) != clip.tobytes():
                    raise ValueError(f"recording does not match synthesized reference: {target}")
            if source.readframes(1):
                raise ValueError(f"extra samples follow the reference: {target}")
        yield name, target, clips, expected


def compare(path, stories, utterances, projectors, encoder, models, *, write):
    result = {}
    for name, target, clips, expected in recordings(path, stories, utterances, write=write):
        frame_counts = [len(clip) for clip in clips]
        paths = {}
        for label, projector in projectors.items():
            if label == "waveform":
                tokens = [projector.project(clip) for clip in clips]
                paths["waveform_known"] = {"event_edits": edit_distance(expected, tokens), "tokens": tokens,
                                           "decisions": apply_tokens(models, encoder, tokens)}
            for condition in ("ceiling", "pause"):
                paths[f"{label}_{condition}"] = replay(target, condition == "pause", projector, expected,
                                                       frame_counts, models, encoder)
        result[name] = {"path": str(target.name), "sha256": file_digest(target), "seconds": sum(frame_counts) / SAMPLE_RATE,
                        "expected_action": int(name == "b"), "expected_tokens": expected, "paths": paths,
                        "structured_decisions": apply_tokens(models, encoder, expected)}
    return result


def make_story(rows, filler_cycles):
    filler = [NOISE_A, NOISE_B, NOISE_C] * filler_cycles
    left, right = [row[:-4].tolist() + filler + row[-4:].tolist() for row in rows]
    assert left[-1] == right[-1] and sorted(left) == sorted(right)
    return left, right


def fixture_specs(train):
    before = dataset(339, PAIRS, excluded=set(map(tuple, train)))
    yield "development", ("kal", 1., None), make_story(before[0][before[2] == "F03"][:2], 10)

    excluded = set(map(tuple, train)) | set(map(tuple, before[0]))
    fresh = dataset(347, 3, layout="alternating", novel=True, excluded=excluded)
    selected = fresh[0][fresh[2] == "F03"]
    configs = (("new_voice", ("rms", 1., None)), ("new_voice_fast", ("rms", 1.12, None)),
               ("new_voice_rate_noise", ("rms", 1.12, 18.)))
    for i, (name, synthesis) in enumerate(configs):
        yield name, synthesis, make_story(selected[2 * i:2 * i + 2], 40)


def fixture_audio(scratch, voice, tempo, snr):
    return [synthesize(scratch, row[0], voice, tempo, snr=snr, seed=121 + code) for code, row in enumerate(PHRASES)]


def experiment(reference, output, scratch, *, pretrained):
    train, encoder, models = recurrent_models()
    if pretrained:
        projectors = {"pretrained": Speech(LexicalProjection(preserve_positions=True))}
    else:
        projectors = {"waveform": train_matcher(scratch)}
    cases = {}
    for name, synthesis, stories in fixture_specs(train):
        write = name != "development"
        if write and pretrained:
            break
        folder = output / name if write else reference
        if write:
            folder.mkdir(mode=0o700)
        cases[name] = compare(folder, stories, fixture_audio(scratch, *synthesis), projectors, encoder, models, write=write)
    return {"protocol": "bounded-pause-segmentation-v1", "frame_ms": FRAME_MS,
            "pause_ms": PAUSE_FRAMES * FRAME_MS, "ceiling_ms": CEILING_FRAMES * FRAME_MS,
            "quiet_rms": QUIET_RMS, "boundary_tolerance_ms": BOUNDARY_TOLERANCE * 1000 // SAMPLE_RATE,
            "pretrained_assets_sha256": fingerprint_model() if pretrained else None, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    args.evidence.mkdir(mode=0o700, parents=True)
    with tempfile.TemporaryDirectory(prefix="pisces-boundaries-") as temp:
        result = experiment(args.reference, args.evidence, Path(temp), pretrained=args.pretrained)
    (args.evidence / "replay.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
