"""Try a pretrained streaming voice detector on matched listening recordings."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import wave

import numpy as np
import onnxruntime as ort

from audio_replay import SAMPLE_RATE, train_matcher
from language_transfer import LexicalProjection
from speech_boundaries import (
    CEILING_FRAMES, FRAME_SAMPLES, file_digest, fixture_audio, fixture_specs, recordings, recurrent_models, replay_chunks,
)
from speech_reference import Speech, fingerprint_model

BLOCK_SAMPLES = 256
CONTEXT_SAMPLES = 32
MAX_BLOCKS = CEILING_FRAMES * FRAME_SAMPLES // BLOCK_SAMPLES
START_PROBABILITY = 0.5
END_PROBABILITY = 0.35
END_BLOCKS = 4


class VoiceActivity:
    def __init__(self, model):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        self.rate = np.asarray(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.window = np.zeros((1, CONTEXT_SAMPLES + BLOCK_SAMPLES), dtype=np.float32)

    def probability(self, pcm):
        frame = self.window[0, CONTEXT_SAMPLES:]
        frame[:len(pcm)] = pcm / np.float32(32768)
        frame[len(pcm):] = 0
        output, self.state = self.session.run(["output", "stateN"],
                                              {"input": self.window, "state": self.state, "sr": self.rate})
        self.window[0, :CONTEXT_SAMPLES] = frame[-CONTEXT_SAMPLES:]
        return float(output[0, 0])


def activity_chunks(path, detector):
    detector.reset()
    frames, quiet_blocks = [], 0
    active = False
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"expected {SAMPLE_RATE} Hz mono PCM16: {path}")
        while raw := source.readframes(BLOCK_SAMPLES):
            pcm = np.frombuffer(raw, dtype="<i2")
            frames.append(raw)
            probability = detector.probability(pcm)
            active = active or probability >= START_PROBABILITY
            quiet_blocks = quiet_blocks + 1 if probability < END_PROBABILITY else 0
            pause = active and quiet_blocks >= END_BLOCKS
            if pause or len(frames) == MAX_BLOCKS:
                yield np.frombuffer(b"".join(frames), dtype="<i2"), "pause" if pause else "ceiling"
                frames.clear()
                quiet_blocks = 0
                active = False
    if frames:
        yield np.frombuffer(b"".join(frames), dtype="<i2"), "end"


def experiment(model, reference, fixtures, scratch, *, pretrained):
    detector = VoiceActivity(model)
    train, encoder, models = recurrent_models()
    projector = Speech(LexicalProjection(preserve_positions=True)) if pretrained else train_matcher(scratch)
    cases = {}
    for name, synthesis, stories in fixture_specs(train):
        if pretrained and name != "development":
            break
        source = reference if name == "development" else fixtures / name
        clips = fixture_audio(scratch, *synthesis)
        results = {}
        for side, path, original, expected in recordings(source, stories, clips, write=False):
            parts = activity_chunks(path, detector)
            counts = [len(clip) for clip in original]
            result = replay_chunks(parts, projector, expected, counts, models, encoder)
            results[side] = {"path": path.name, "sha256": file_digest(path), "seconds": sum(counts) / SAMPLE_RATE,
                             "expected_action": int(side == "b"), "path_scores": result}
        cases[name] = results
    return {"protocol": "pretrained-voice-activity-segmentation-v1", "model_sha256": file_digest(model),
            "onnxruntime_version": ort.__version__, "providers": detector.session.get_providers(),
            "block_samples": BLOCK_SAMPLES, "context_samples": CONTEXT_SAMPLES,
            "state_bytes": detector.state.nbytes, "max_chunk_samples": MAX_BLOCKS * BLOCK_SAMPLES,
            "start_probability": START_PROBABILITY, "end_probability": END_PROBABILITY, "end_blocks": END_BLOCKS,
            "pretrained_asr_assets_sha256": fingerprint_model() if pretrained else None, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--long-fixtures", required=True, type=Path)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="pisces-vad-") as temp:
        report = experiment(args.model, args.reference, args.long_fixtures, Path(temp), pretrained=args.pretrained)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
