"""Check streaming segmentation on the LibriVox excerpts packaged by PocketSphinx."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import wave

import numpy as np

from audio_replay import SAMPLE_RATE
from speech_boundaries import chunks, file_digest, measure_boundaries
from speech_reference import Speech, edit_distance, fingerprint_model, words
from speech_vad import VoiceActivity, activity_chunks

ARCHIVE_ROOT = "pocketsphinx-5.0.4/test/data/librivox"


def data(archive, name):
    with archive.extractfile(f"{ARCHIVE_ROOT}/{name}") as source:
        return source.read()


def downsample(wav):
    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-ac", "1",
                             "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"], input=wav,
                            capture_output=True, check=True, timeout=15)
    return np.frombuffer(result.stdout, dtype="<i2")


def excerpts(source):
    with tarfile.open(source) as archive:
        names = data(archive, "fileids").decode().split()
        return [(name, data(archive, name + ".txt").decode().strip(),
                 downsample(data(archive, name + ".wav"))) for name in names]


def score(parts, recognizer, transcript, gold_ends, expected_pcm):
    heard, ends = [], []
    total = pauses = 0
    pcm_digest = hashlib.sha256()
    for pcm, reason in parts:
        total += len(pcm)
        pauses += reason == "pause"
        ends.append(total)
        pcm_digest.update(pcm.tobytes())
        heard.extend(recognizer.decode(pcm))
    if pcm_digest.hexdigest() != expected_pcm or total != gold_ends[-1]:
        raise ValueError("segmentation changed the narrated recording")
    return {"chunks": len(ends), "pause_chunks": pauses, "ends_samples": ends,
            "matched_file_joins": measure_boundaries(ends[:-1], gold_ends[:-1]),
            "word_edits": edit_distance(transcript, heard), "reference_words": len(transcript), "recognized": heard}


def experiment(source, model, folder):
    leaves = excerpts(source)
    if len(leaves) != 5:
        raise ValueError("expected the five published LibriVox excerpts")
    recording = folder / "librivox-excerpts.wav"
    with wave.open(str(recording), "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        for _, _, pcm in leaves:
            output.writeframesraw(pcm.tobytes())

    transcript = [token for _, text, _ in leaves for token in words(text)]
    ends = np.cumsum([len(pcm) for _, _, pcm in leaves])
    raw_pcm = hashlib.sha256(b"".join(pcm.tobytes() for _, _, pcm in leaves)).hexdigest()
    recognizer = Speech(None)
    paths = {"known_file_joins": ((pcm, "reference") for _, _, pcm in leaves),
             "fixed_three_seconds": chunks(recording, use_pauses=False),
             "energy_pause": chunks(recording, use_pauses=True),
             "pretrained_activity": activity_chunks(recording, VoiceActivity(model))}
    result = {name: score(parts, recognizer, transcript, ends, raw_pcm) for name, parts in paths.items()}
    return {"protocol": "librivox-voice-activity-and-asr-v1", "source_sha256": file_digest(source),
            "vad_model_sha256": file_digest(model), "asr_model_sha256": fingerprint_model(),
            "wav": recording.name, "wav_sha256": file_digest(recording), "seconds": int(ends[-1]) / SAMPLE_RATE,
            "source_excerpts": [name for name, _, _ in leaves], "source_file_joins": ends[:-1].tolist(),
            "reference": [text for _, text, _ in leaves], "scores": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.evidence.mkdir(mode=0o700, parents=True)
    result = experiment(args.source, args.model, args.evidence)
    with (args.evidence / "replay.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
