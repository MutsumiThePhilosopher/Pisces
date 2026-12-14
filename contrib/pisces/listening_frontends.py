"""Compare offline speech encoders on the same sealed listening questions."""

import argparse
from collections import Counter
import hashlib
import json
from math import log, sqrt
from pathlib import Path
import tempfile

from audio_replay import SAMPLE_RATE, synthesize
from listening_readout import EVENTS
from listening_replay import (
    CHANNELS, DURATIONS, Listener, acoustic_matcher, answer_sealed,
    decode, hidden_questions, measures, scenario, wave_table,
)
from speech_reference import Speech, edit_distance, fingerprint_model, words

VOICES = ("awb", "rms")
FRONTENDS = ("waveform", "general", "training_grammar", "agreement")
HELD_OUT = (
    ("the board has granted approval for the proposal", "the panel agreed to proceed with the proposal"),
    ("the board voted to turn the request down", "the panel has decided against the request"),
    ("the board will make its decision on monday", "a decision will have to wait until monday"),
    ("a lamp on the control panel flashed amber", "the light on the panel became amber"),
    ("the violet bell was heard from the hallway", "a bell in the hall gave the violet signal"),
    ("a broken pump was the reason the machine stopped", "the machine quit working because its pump failed"),
    ("an empty battery was why the machine stopped", "because the battery had no power the machine stopped"),
    ("the machine shut down because the temperature was too high", "the heat was the reason that the machine stopped"),
    ("the cleaner left a dry floor", "someone cleaned the floor and dried it"),
    ("the curtain in the office should be replaced", "the window in the office is waiting for a curtain"),
    ("there will be no cafeteria service after lunch", "the cafeteria shuts for the day when lunch is over"),
)


class LexicalEvidence:
    def __init__(self, captions):
        documents = [set(words(text)) for text in captions]
        counts = Counter(term for document in documents for term in document)
        self.weights = {term: 1 + log((1 + len(documents)) / (1 + count)) for term, count in counts.items()}
        self.prototypes = [self.embed(text) for text in captions]

    def embed(self, text):
        vector = {word: self.weights[word] for word in set(words(text)) if word in self.weights}
        norm = sqrt(sum(vector[word] ** 2 for word in sorted(vector))) or 1
        return {word: vector[word] / norm for word in sorted(vector)}

    def classify(self, text):
        observed = self.embed(text)
        candidates = [sum(value * prototype.get(word, 0) for word, value in observed.items())
                      for prototype in self.prototypes]
        strongest = [max(candidates[i:i + 2]) for i in range(0, len(candidates), 2)]
        best, second = sorted(range(len(strongest)), key=lambda i: strongest[i], reverse=True)[:2]
        gap = strongest[best] - strongest[second]
        if gap <= 1e-9:
            return None, 0
        return best, max(1, round(255 * gap))


class DecoderPaths:
    def __init__(self, temp, acoustic):
        captions = [text for row in EVENTS for text in row[2:]]
        self.training_classes = {text: i // 2 for i, text in enumerate(captions)}
        grammar = temp / "listening-training.jsgf"
        grammar.write_text("#JSGF V1.0;\ngrammar listening;\npublic <statement> = " + " | ".join(captions) + ";\n",
                           encoding="utf-8")
        self.acoustic = acoustic
        self.lexical = LexicalEvidence(captions)
        self.general = Speech(None)
        self.grammar = Speech(None, grammar=grammar)

    def project(self, pcm):
        general = " ".join(self.general.decode(pcm))
        constrained = " ".join(self.grammar.decode(pcm))
        generic = self.lexical.classify(general)
        allowed = self.training_classes.get(constrained)
        agreement = generic if allowed is not None and generic[0] == allowed else (None, 0)
        return {"waveform": decode(self.acoustic, pcm), "general": generic,
                "training_grammar": (allowed, 255 if allowed is not None else 0), "agreement": agreement}, {
                    "general": general, "training_grammar": constrained}


def projection_table(clips, captions, decoders):
    predictions, diagnostics = [], []
    for index, alternatives in enumerate(clips):
        results = []
        for variant, pcm in enumerate(alternatives):
            caption = captions[index][variant]
            guesses, text = decoders.project(pcm)
            results.append(guesses)
            diagnostics.append({"label": index, "variant": variant, "caption": caption, "asr": text,
                                "edits": {kind: edit_distance(words(caption), words(value)) for kind, value in text.items()},
                                "reference_words": len(words(caption)),
                                "predictions": {kind: result[0] for kind, result in guesses.items()}})
        predictions.append(results)
    return predictions, diagnostics


def record_case(voice, channel, vocabulary, duration, seed, clips, predictions):
    episodes, truth = scenario(seed, DURATIONS[duration])
    listeners = {kind: Listener() for kind in (*FRONTENDS, "structured")}
    matches, core_matches, false_writes, rejected = (Counter() for _ in range(4))
    digest = hashlib.sha256()
    total = core_total = 0
    ends = {}

    for incident, observations in episodes:
        for index, variant in observations:
            pcm = clips[index][variant]
            digest.update(pcm.tobytes())
            total += len(pcm)
            core = EVENTS[index][0] != "filler"
            core_total += core
            for kind, (label, confidence) in predictions[index][variant].items():
                matches[kind] += label == index
                core_matches[kind] += core and label == index
                rejected[kind] += label is None
                if label is not None:
                    false_writes[kind] += not core and EVENTS[label][0] != "filler"
                    listeners[kind].hear(incident, label, 0, confidence)
            listeners["structured"].hear(incident, index, variant, 255)
        ends[incident] = total

    sealed = {kind: listener.sealed()["state"] for kind, listener in listeners.items()}
    questions = hidden_questions(seed + 3701, truth, ends)
    queries = [row["query"] for row in questions]
    arms = {}
    for kind, (payload, size) in sealed.items():
        answers = answer_sealed(queries, "state", payload)
        arms[kind] = {"state_bytes": size, **measures(questions, answers), "answers": answers}
        if kind != "structured":
            arms[kind].update(correct_clips=matches[kind], correct_core_clips=core_matches[kind],
                              false_core_from_filler=false_writes[kind], rejected_clips=rejected[kind])
        elif any(proposal["answer"] != q["answer"] for q, proposal in zip(questions, answers, strict=True)):
            raise RuntimeError("structured positive control disagreed with the grader")

    return {"voice": voice, "channel": channel, "vocabulary": vocabulary, "length": duration,
            "seconds": round(total / SAMPLE_RATE, 3), "audio_pcm_sha256": digest.hexdigest(), "clips": 6 * len(episodes),
            "core_clips": core_total, "questions": questions, "arms": arms}


def experiment(temp, voice):
    captions = tuple(row[2:] for row in EVENTS)
    if set(text for row in captions for text in row) & set(text for row in HELD_OUT for text in row):
        raise ValueError("the held-out sentences overlap training")
    paths = DecoderPaths(temp, acoustic_matcher(temp))
    cases, diagnostics = [], []
    for channel, snr in CHANNELS.items():
        for vocabulary in ("original", "held_out"):
            if vocabulary == "original":
                clips, reference = wave_table(temp, voice, snr), captions
            else:
                reference = HELD_OUT
                clips = [[synthesize(temp, text, voice, snr=snr, seed=15 + 2 * i + variant)
                          for variant, text in enumerate(row)] for i, row in enumerate(reference)]
            # The replay repeats identical isolated waveforms. Decode each once without incident context.
            predictions, entries = projection_table(clips, reference, paths)
            diagnostics.append({"channel": channel, "vocabulary": vocabulary, "clips": entries})
            for i, duration in enumerate(DURATIONS):
                seed = 1319 + VOICES.index(voice) * len(DURATIONS) + i
                cases.append(record_case(voice, channel, vocabulary, duration, seed, clips, predictions))
    return {"protocol": "sealed-listening-frontend-comparison-v1", "voice": voice,
            "en_us_assets_sha256": fingerprint_model(), "diagnostics": diagnostics, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", required=True, choices=VOICES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="pisces-listening-frontends-") as directory:
        result = experiment(Path(directory), args.voice)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
