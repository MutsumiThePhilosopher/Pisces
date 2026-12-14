"""Grade sealed listening states on source-held-out synthetic speech."""

import argparse
import base64
from collections import deque
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np

from audio_replay import AcousticMatcher, SAMPLE_RATE, TRAIN_VOICES, synthesize
from listening_readout import BUDGET, EVENTS, WORDS, observe

KINDS = ("fact", "signal", "cause")
CHANNELS = {"clean": None, "noise_18db": 18.0}
DURATIONS = {"short": 8, "long": 80}
THRESHOLDS = (0, 0.10, 0.25, 0.50, 0.75)
ACTION_INDEX = {(role, value): i for i, (role, value, *_) in enumerate(EVENTS) if role != "filler"}
FILLERS = tuple(i for i, (role, *_) in enumerate(EVENTS) if role == "filler")


def scenario(seed, count):
    rng = random.Random(seed)
    episodes, truth = [], {}
    for incident in range(1, count + 1):
        first, last = rng.sample((1, 2, 3), 2)
        order = rng.sample((1, 2), 2)
        cause = rng.randrange(4)
        utterances = [ACTION_INDEX["fact", first], rng.choice(FILLERS), ACTION_INDEX["signal", order[0]],
                      ACTION_INDEX["fact", last], ACTION_INDEX["signal", order[1]],
                      ACTION_INDEX["cause", cause] if cause else rng.choice(FILLERS)]
        episodes.append((incident, [(label, rng.randrange(2)) for label in utterances]))
        truth[incident] = {"fact": WORDS["fact"][last - 1], "signal": WORDS["signal"][order[0] - 1],
                           "cause": WORDS["cause"][cause - 1] if cause else None}
    return episodes, truth


def wave_table(temp, voice, snr=None):
    return [[synthesize(temp, text, voice, snr=snr, seed=15 + 2 * index + variant)
             for variant, text in enumerate(row[2:])] for index, row in enumerate(EVENTS)]


def acoustic_matcher(temp):
    examples = [wave_table(temp, actor) for actor in TRAIN_VOICES]
    clips, labels = [], []
    for index in range(len(EVENTS)):
        for source in examples:
            clips.extend(source[index])
            labels.extend([index] * len(source[index]))
    return AcousticMatcher(clips, labels)


def decode(matcher, pcm):
    features = matcher.features(pcm) / matcher.scale
    distances = ((matcher.examples - features) ** 2).mean(axis=1)
    by_label = distances.reshape(len(EVENTS), -1).min(axis=1)
    best, next_best = np.argsort(by_label, stable=True)[:2]
    margin = 1 - float(by_label[best]) / max(1e-12, float(by_label[next_best]))
    return int(best), max(1, round(255 * margin))


class Listener:
    def __init__(self):
        self.state = bytearray(BUDGET)
        self.summary = deque()
        self.summary_bytes = 0
        self.full = []

    def hear(self, incident, index, variant, confidence):
        role, value, *variants = EVENTS[index]
        self.full.append(f"{incident} {confidence} {variants[variant]}\n")
        if role != "filler":
            observe(self.state, incident, role, value, confidence)
            entry = f"{incident} {role} {value} {confidence}\n"
            self.summary.append(entry)
            self.summary_bytes += len(entry)
            while self.summary_bytes > BUDGET:
                self.summary_bytes -= len(self.summary.popleft())

    def sealed(self):
        full_text = "".join(self.full)
        self.full.clear()
        return {"state": (base64.b64encode(self.state).decode(), len(self.state)),
                "summary": ("".join(self.summary), self.summary_bytes), "zero": ("", 0),
                "full": (full_text, len(full_text.encode()))}


def ingest(episodes, clips, matcher):
    audio = Listener()
    structured = Listener()
    digest = hashlib.sha256()
    sample_count = matched = 0
    episode_ends = {}
    for incident, observations in episodes:
        for index, variant in observations:
            pcm = clips[index][variant]
            digest.update(pcm.tobytes())
            sample_count += len(pcm)
            guess, confidence = decode(matcher, pcm)
            matched += guess == index
            audio.hear(incident, guess, 0, confidence)
            structured.hear(incident, index, variant, 255)
        episode_ends[incident] = sample_count
    return {"waveform": audio.sealed(), "structured": structured.sealed()}, episode_ends, digest.hexdigest(), matched


def hidden_questions(seed, truth, episode_ends):
    rng = random.Random(seed)
    count = len(truth)
    questions = []
    for span, domain in (("early", range(1, count // 2 + 1)), ("late", range(count // 2 + 1, count + 1))):
        anchor = 1 if span == "early" else count
        incidents = [anchor, *rng.sample([incident for incident in domain if incident != anchor], 2)]
        for incident in incidents:
            delay = (episode_ends[count] - episode_ends[incident]) / SAMPLE_RATE
            questions.extend({"query": [incident, kind], "answer": truth[incident][kind],
                              "delay_group": span, "delay_seconds": round(delay, 3)} for kind in KINDS)
    questions.extend({"query": [count + 1, kind], "answer": None,
                      "delay_group": "unheard", "delay_seconds": None} for kind in KINDS)
    rng.shuffle(questions)
    return questions


def answer_sealed(queries, mode, payload):
    worker = Path(__file__).with_name("listening_readout.py").resolve()
    python = Path("/usr/bin/python3").resolve()
    stdlib = Path("/usr/lib") / python.name
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", str(python), "/usr/bin/python3", "--ro-bind", str(stdlib), str(stdlib),
            "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--ro-bind", str(worker), "/readout.py", "--chdir", "/tmp",
            "--", "/usr/bin/python3", "-I", "-B", "/readout.py"]
    request = {"representation": mode, "payload": payload, "questions": queries}
    execution = subprocess.run(args, input=json.dumps(request), capture_output=True, text=True, timeout=10, check=True)
    result = json.loads(execution.stdout)
    if result["sandbox"] != {"workspace_visible": False, "media_tool_visible": False, "interfaces": ["lo"]}:
        raise RuntimeError(f"listening worker scope changed: {result['sandbox']}")
    if len(result["answers"]) != len(queries):
        raise RuntimeError("listening worker did not answer each question")
    return result["answers"]


def measures(questions, proposed):
    def counts(threshold, selected):
        answered = correct = correct_abstention = 0
        for question, result in selected:
            expected = question["answer"]
            actual = result["answer"] if result["confidence"] >= threshold else None
            answered += actual is not None
            correct += actual is not None and actual == expected
            correct_abstention += actual is None and expected is None
        return {"questions": len(selected), "answered": answered, "correct": correct,
                "correct_abstentions": correct_abstention}

    all_items = list(zip(questions, proposed, strict=True))
    return {"curve": {str(t): counts(t, all_items) for t in THRESHOLDS},
            "by_type": {kind: counts(0, [(q, a) for q, a in all_items if q["query"][1] == kind]) for kind in KINDS},
            "by_delay": {span: counts(0, [(q, a) for q, a in all_items if q["delay_group"] == span])
                         for span in ("early", "late", "unheard")}}


def evaluate(matcher, voice, channel, duration, template, seed):
    count = DURATIONS[duration]
    episodes, truth = scenario(seed, count)
    sealed, ending, digest, matches = ingest(episodes, template, matcher)
    questions = hidden_questions(seed + 3701, truth, ending)
    queries = [row["query"] for row in questions]
    result = {}
    for kind, options in sealed.items():
        arms = {}
        for name, (data, size) in options.items():
            answers = answer_sealed(queries, name, data)
            arms[name] = {"bytes": size, **measures(questions, answers), "answers": answers}
        result[kind] = arms
    for mode in ("state", "full"):
        oracle = result["structured"][mode]["answers"]
        if any(proposal["answer"] != row["answer"] for row, proposal in zip(questions, oracle, strict=True)):
            raise RuntimeError("structured positive control disagreed with the grader")
    return {"voice": voice, "channel": channel, "length": duration, "episodes": count,
            "seconds": round(ending[count] / SAMPLE_RATE, 3), "audio_pcm_sha256": digest,
            "correctly_decoded_clips": matches, "clips": 6 * count, "questions": questions, "arms": result}


def experiment(temp):
    actor_voices = ("awb", "rms")
    matcher = acoustic_matcher(temp)
    cases = []
    for index, (voice, duration) in enumerate(product(actor_voices, DURATIONS)):
        for channel, snr in CHANNELS.items():
            clips = wave_table(temp, voice, snr)
            cases.append(evaluate(matcher, voice, channel, duration, clips, 1319 + index))
    return {"protocol": "sealed-listening-readout-v1", "memory_bytes": BUDGET,
            "training_voices": TRAIN_VOICES, "test_voices": actor_voices,
            "answer_worker_scope": {"workspace_visible": False, "media_tool_visible": False, "interfaces": ["lo"]},
            "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="pisces-listening-") as directory:
        result = experiment(Path(directory))
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
