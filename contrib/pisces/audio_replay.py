"""Compare waveform, transcript and structural input to the same recurrent readout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np

from gru import GRU
from language_transfer import LexicalProjection, PHRASES, render
from sequence_replay import EPOCHS, NOISE_A, NOISE_B, NOISE_C, PAIRS, QUIET, SEEDS, UNITS, WIDTH, dataset, measures

SAMPLE_RATE = 8000
WINDOW = 200
HOP = 80
FFT = 256
BANDS = 22
TRAIN_VOICES = ("kal", "slt")
CONDITIONS = (("familiar", "kal", 0, 1., None),
              ("unseen_voice", "rms", 0, 1., None),
              ("unseen_voice_fast", "rms", 0, 1.12, None),
              ("unseen_voice_noise", "rms", 0, 1., 18.),
              ("unseen_voice_rate_noise", "rms", 0, 1.12, 18.),
              ("reordered", "kal", 2, 1., None),
              ("unseen_paraphrase", "kal", 3, 1., None))


def synthesize(scratch, text, voice, tempo=1., *, snr=None, seed=0):
    script = scratch / "utterance.txt"
    script.write_text(text, encoding="utf-8")
    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-filter_threads", "1", "-f", "lavfi", "-i",
                             f"flite=textfile={script}:voice={voice}", "-af", f"atempo={tempo}", "-ac", "1",
                             "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"], capture_output=True, check=True, timeout=15)
    pcm = np.frombuffer(result.stdout, dtype="<i2")
    if snr is not None:
        raw = pcm.astype(np.float32)
        level = np.sqrt(np.mean(raw ** 2)) * 10 ** (-snr / 20)
        raw += np.random.default_rng(seed).normal(0, level, len(raw))
        pcm = np.rint(raw).clip(-32768, 32767).astype("<i2")
    assert len(pcm) > WINDOW
    return pcm


class AcousticMatcher:
    """A small learned library of speech shapes with discrete event labels."""

    def __init__(self, clips, labels):
        endpoints = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + SAMPLE_RATE / 1400), BANDS + 2) / 2595) - 1)
        frequencies = np.fft.rfftfreq(FFT, 1 / SAMPLE_RATE)[:, None]
        lower, peak, upper = endpoints[:-2], endpoints[1:-1], endpoints[2:]
        self.filters = np.maximum(0, np.minimum((frequencies - lower) / (peak - lower), (upper - frequencies) / (upper - peak)))
        centered = np.arange(BANDS)[:, None] + .5
        self.cosines = np.cos(np.pi * centered / BANDS * np.arange(1, 13))
        self.window = np.hanning(WINDOW)
        examples = np.asarray([self.features(clip) for clip in clips])
        self.scale = np.maximum(examples.std(axis=0), .1)
        self.examples = examples / self.scale
        self.labels = np.asarray(labels)

    def features(self, pcm):
        waveforms = pcm.astype(np.float64) / 32768
        awake = np.flatnonzero(np.abs(waveforms) > np.max(np.abs(waveforms)) * .04)
        if not len(awake):
            return np.zeros(20 * 12 + 24)
        waveforms = waveforms[max(0, awake[0] - HOP):awake[-1] + HOP]
        waveforms = np.r_[waveforms[0], waveforms[1:] - .97 * waveforms[:-1]]
        waveforms = np.pad(waveforms, (0, max(0, WINDOW - len(waveforms))))
        frames = np.lib.stride_tricks.sliding_window_view(waveforms, WINDOW)[::HOP] * self.window
        power = np.abs(np.fft.rfft(frames, n=FFT)) ** 2
        coefficients = np.log(np.maximum(1e-10, power @ self.filters)) @ self.cosines
        units = np.linspace(0, len(coefficients) - 1, 20)
        trajectory = np.asarray([np.interp(units, np.arange(len(band)), band) for band in coefficients.T])
        return np.r_[trajectory.ravel(), coefficients.mean(axis=0), coefficients.std(axis=0)]

    def project(self, pcm):
        if not np.any(pcm):
            return QUIET
        observed = self.features(pcm) / self.scale
        distances = ((self.examples - observed) ** 2).mean(axis=1)
        return int(self.labels[np.argmin(distances)])


def train_matcher(scratch):
    clips, targets = [], []
    for voice in TRAIN_VOICES:
        for token, pair in enumerate(PHRASES):
            for phrase in pair[:2]:
                clips.append(synthesize(scratch, phrase, voice))
                targets.append(token)
    return AcousticMatcher(clips, targets)


def audio_paths(scratch, streams):
    matcher = train_matcher(scratch)
    lexical = LexicalProjection(preserve_positions=True)
    paths, stimuli = {}, {}
    long_audio = None
    for name, voice, variant, tempo, snr in CONDITIONS:
        phrasebook = [row[variant] for row in PHRASES]
        utterances = [synthesize(scratch, text, voice, tempo, snr=snr, seed=100 + token)
                      for token, text in enumerate(phrasebook)]
        projection = np.asarray([matcher.project(audio) for audio in utterances])
        shown_text = render(streams, variant)
        baseline = lexical.project([phrase for story in shown_text for phrase in story]).reshape(streams.shape)
        paths[name] = {"waveform": projection[streams], "transcript": baseline}
        stimuli[name] = {"voice": voice, "tempo": tempo, "snr_db": snr, "waveform_events": projection.tolist(),
                         "pcm_sha256": hashlib.sha256(b"".join(audio.tobytes() for audio in utterances)).hexdigest()}
        if name == "familiar":
            long_audio = utterances
    return matcher, paths, stimuli, long_audio


def memory_score(model, encoder, streams, labels, families):
    states, _ = model.forward(encoder[streams])
    return {"decisions": measures(model.probability(states) >= .5, labels, families),
            "state_reset": measures(model.probability(np.zeros_like(states)) >= .5, labels, families),
            "state_exchanged": measures(model.probability(states[np.arange(len(states)) ^ 1]) >= .5, labels, families),
            "state_bytes": states[0].nbytes}


def long_story(path, stories, utterances, matcher, models, encoder):
    previous = None
    results = []
    for name, story in zip(("a", "b"), stories):
        waveform = path / f"story-{name}.wav"
        windows = [utterances[token] for token in story]
        with wave.open(str(waveform), "wb") as output:
            output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            for clip in windows:
                output.writeframesraw(clip.tobytes())
        frame_counts = [len(clip) for clip in windows]
        if previous is not None:
            assert sum(frame_counts) == previous
        previous = sum(frame_counts)

        states = {seed: np.zeros((1, UNITS), dtype=np.float32) for seed in models}
        matched = 0
        with wave.open(str(waveform), "rb") as source:
            for frame_count, label in zip(frame_counts, story):
                audio = np.frombuffer(source.readframes(frame_count), dtype="<i2")
                token = matcher.project(audio)
                matched += token == label
                for seed, model in models.items():
                    states[seed], _ = model.forward(encoder[[[token]]], initial_state=states[seed])
            assert source.readframes(1) == b""
        decisions, readouts, structured = {}, {}, {}
        for seed, model in models.items():
            decisions[str(seed)] = int(model.probability(states[seed])[0] >= .5)
            readouts[str(seed)] = round(float(model.probability(states[seed])[0]), 6)
            control, _ = model.forward(encoder[[story]])
            structured[str(seed)] = int(model.probability(control)[0] >= .5)
        results.append({"wav": waveform.name, "seconds": round(previous / SAMPLE_RATE, 3), "windows": len(story),
                        "windows_encoded": matched, "decisions": decisions, "probability": readouts,
                        "structured_control_decisions": structured,
                        "sha256": hashlib.sha256(waveform.read_bytes()).hexdigest()})
    return results


def experiment(path):
    encoder = np.eye(WIDTH, dtype=np.float32)
    train = dataset(328, 64)
    streams, labels, families = dataset(339, PAIRS, excluded=set(map(tuple, train[0])))
    with tempfile.TemporaryDirectory(prefix="pisces-flite-") as temp:
        matcher, paths, stimuli, long_audio = audio_paths(Path(temp), streams)
    models = {}
    for seed in SEEDS:
        model = GRU(WIDTH, UNITS, seed)
        model.fit(encoder[train[0]], train[1], seed=seed, epochs=EPOCHS)
        models[seed] = model
    relevant = streams < NOISE_A
    scores = {}
    for name, alternatives in {"control": {"structured": streams}, **paths}.items():
        scores[name] = {}
        for source, decoded in alternatives.items():
            scores[name][source] = {"core_events_encoded": int((decoded[relevant] == streams[relevant]).sum()),
                                    "core_events": int(relevant.sum()), "seeds": {
                                        str(seed): memory_score(model, encoder, decoded, labels, families)
                                        for seed, model in models.items()}}

    candidates = streams[families == "F03"][:2]
    filler = [NOISE_A, NOISE_B, NOISE_C] * 10
    stories = [row[:-4].tolist() + filler + row[-4:].tolist() for row in candidates]
    assert stories[0][-1] == stories[1][-1] and sorted(stories[0]) == sorted(stories[1])
    snippets = long_story(path, stories, long_audio, matcher, models, encoder)
    for score, label in zip(snippets, labels[families == "F03"][:2]):
        score["correct_decision"] = int(label)
    version = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True, timeout=5)
    return {"protocol": "offline-waveform-to-memory-v1", "sample_rate_hz": SAMPLE_RATE, "training_voices": TRAIN_VOICES,
            "ffmpeg": version.stdout.splitlines()[0],
            "closed_vocabulary_events": WIDTH, "segmentation": "known_utterance_boundaries",
            "stimuli": stimuli, "scores": scores, "streamed_pair": snippets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="pisces-audio-") as temp:
        path = args.evidence.resolve() if args.evidence else Path(temp)
        if args.evidence:
            path.mkdir(mode=0o700, parents=True)
        report = json.dumps(experiment(path), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
