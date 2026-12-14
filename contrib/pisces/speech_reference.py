"""Use an offline pretrained recognizer as a text-mediated hearing reference."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import tempfile
import wave

import numpy as np
from pocketsphinx import Decoder, Endpointer, get_model_path

from audio_replay import CONDITIONS, SAMPLE_RATE, long_story, memory_score, synthesize, train_matcher
from gru import GRU
from language_transfer import LexicalProjection, PHRASES
from sequence_replay import EPOCHS, NOISE_A, NOISE_B, NOISE_C, PAIRS, QUIET, SEEDS, UNITS, WIDTH, dataset

RECOGNIZER_RATE = 16000


def upsample(pcm, previous=None):
    if not len(pcm):
        return b"", previous
    left = np.r_[pcm[0] if previous is None else previous, pcm[:-1]].astype(np.int32)
    samples = np.empty(len(pcm) * 2, dtype="<i2")
    samples[0::2] = (left + pcm) // 2
    samples[1::2] = pcm
    return samples.tobytes(), pcm[-1]


def words(text):
    return re.findall(r"[a-z']+", text.lower())


def edit_distance(expected, observed):
    row = list(range(len(observed) + 1))
    for i, reference in enumerate(expected, 1):
        next_row = [i]
        for j, prediction in enumerate(observed, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (reference != prediction)))
        row = next_row
    return row[-1]


class Speech:
    def __init__(self, lexical, *, grammar=None):
        config = {"jsgf": str(grammar)} if grammar else {}
        self.decoder = Decoder(samprate=RECOGNIZER_RATE, loglevel="ERROR", **config)
        self.lexical = lexical

    def text(self):
        hypothesis = self.decoder.hyp()
        return words(hypothesis.hypstr) if hypothesis is not None else []

    def decode(self, pcm):
        data, _ = upsample(pcm)
        self.decoder.start_utt()
        self.decoder.process_raw(data, full_utt=True)
        self.decoder.end_utt()
        return self.text()

    def classify(self, tokens):
        return int(self.lexical.project([" ".join(tokens[:self.lexical.slots])])[0]) if tokens else QUIET

    def project(self, pcm):
        return self.classify(self.decode(pcm))


def prompt_grammar(directory):
    path = directory / "training-phrases.jsgf"
    taught = [phrase for row in PHRASES for phrase in row[:2]]
    assert all(re.fullmatch(r"[a-z ]+", phrase) for phrase in taught)
    path.write_text("#JSGF V1.0;\ngrammar pisces;\npublic <observation> = " + " | ".join(taught) + ";\n", encoding="utf-8")
    return path


def unsegmented(path, recognizer, models, encoder):
    endpoint = Endpointer(sample_rate=RECOGNIZER_RATE)
    states = {seed: np.zeros((1, UNITS), dtype=np.float32) for seed in models}
    previous = None
    active = False
    segments = words_read = 0
    with wave.open(str(path), "rb") as source:
        assert source.getframerate() == SAMPLE_RATE and source.getnchannels() == 1 and source.getsampwidth() == 2
        while True:
            raw = source.readframes(endpoint.frame_bytes // 4)
            pcm = np.frombuffer(raw, dtype="<i2")
            block, previous = upsample(pcm, previous)
            final = len(block) != endpoint.frame_bytes
            if final:
                speech = endpoint.end_stream(block) if endpoint.in_speech else None
            else:
                speech = endpoint.process(block)
            if speech is not None:
                if not active:
                    recognizer.decoder.start_utt()
                    active = True
                recognizer.decoder.process_raw(speech)
            if active and (final or not endpoint.in_speech):
                recognizer.decoder.end_utt()
                heard = recognizer.text()
                token = recognizer.classify(heard)
                for seed, model in models.items():
                    states[seed], _ = model.forward(encoder[[[token]]], initial_state=states[seed])
                segments += 1
                words_read += len(heard)
                active = False
            if final:
                break
    return {"detected_segments": segments, "words": words_read,
            "decisions": {str(seed): int(model.probability(states[seed])[0] >= .5) for seed, model in models.items()}}


def score_paths(utterances, reference, acoustic, recognizers):
    predictions = {"direct_waveform": [acoustic.project(clip) for clip in utterances],
                   "oracle_transcript": [recognizers["pretrained"].classify(words(text)) for text in reference]}
    diagnostics = {}
    for name, model in recognizers.items():
        strings = [model.decode(clip) for clip in utterances]
        predictions[name] = [model.classify(tokens) for tokens in strings]
        diagnostics[name] = {"recognized": [" ".join(tokens) for tokens in strings],
                             "edit_errors": sum(edit_distance(words(gold), heard) for gold, heard in zip(reference, strings)),
                             "reference_words": sum(len(words(text)) for text in reference),
                             "truncated_for_projection": sum(len(tokens) > model.lexical.slots for tokens in strings)}
    return predictions, diagnostics


def fingerprint_model():
    assets = Path(get_model_path()) / "en-us"
    digest = hashlib.sha256()
    for path in sorted(assets.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(assets)).encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def experiment(directory, scratch):
    training = dataset(328, 64)
    streams, labels, families = dataset(339, PAIRS, excluded=set(map(tuple, training[0])))
    encoder = np.eye(WIDTH, dtype=np.float32)
    models = {}
    for seed in SEEDS:
        model = GRU(WIDTH, UNITS, seed)
        model.fit(encoder[training[0]], training[1], seed=seed, epochs=EPOCHS)
        models[seed] = model

    acoustic = train_matcher(scratch)
    lexical = LexicalProjection(preserve_positions=True)
    recognizers = {"pretrained": Speech(lexical), "pretrained_training_grammar": Speech(lexical, grammar=prompt_grammar(scratch))}
    relevant = streams < NOISE_A
    cases = {}
    for key, voice, variant, rate, snr in CONDITIONS:
        reference = [row[variant] for row in PHRASES]
        utterances = [synthesize(scratch, text, voice, rate, snr=snr, seed=100 + token) for token, text in enumerate(reference)]
        codes, diagnostics = score_paths(utterances, reference, acoustic, recognizers)
        scores = {}
        for name, tokens in codes.items():
            decoded = np.asarray(tokens)[streams]
            scores[name] = {"core_events_encoded": int((decoded[relevant] == streams[relevant]).sum()),
                            "core_events": int(relevant.sum()), "seeds": {
                                str(seed): memory_score(model, encoder, decoded, labels, families) for seed, model in models.items()}}
        cases[key] = {"scores": scores, "recognition": diagnostics, "transcripts": reference,
                      "pcm_sha256": hashlib.sha256(b"".join(clip.tobytes() for clip in utterances)).hexdigest()}
        if key == "familiar":
            long_audio = utterances

    candidates = streams[families == "F03"][:2]
    filler = [NOISE_A, NOISE_B, NOISE_C] * 10
    stories = [row[:-4].tolist() + filler + row[-4:].tolist() for row in candidates]
    primary = recognizers["pretrained"]
    long = long_story(directory, stories, long_audio, primary, models, encoder)
    for item, truth in zip(long, labels[families == "F03"][:2]):
        item["expected_decision"] = int(truth)
        item["automatic_boundaries"] = unsegmented(directory / item["wav"], primary, models, encoder)
    return {"protocol": "pretrained-speech-decode-reference-v1", "pocketsphinx_version": version("pocketsphinx"),
            "en_us_assets_sha256": fingerprint_model(), "short": cases, "long": long}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="pisces-speech-") as temporary:
        scratch = Path(temporary)
        directory = args.evidence.resolve() if args.evidence else scratch
        if args.evidence:
            directory.mkdir(mode=0o700, parents=True)
        report = json.dumps(experiment(directory, scratch), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
