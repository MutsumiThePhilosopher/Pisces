import io
import unittest

import numpy as np

from chapter_answer import compare
from chapter_grade import grade
from chapter_listener import RATE, pieces
from chapter_memory import BYTES, CAPACITY, Listener, Memory, unpack, WIDTH
from chapter_questions import prepare


class Chapters(unittest.TestCase):
    def test_cut_stream_no_dropped_or_repeated_audio(self):
        # Continuous speech-like energy with a quiet pause around 22s.
        wave = np.random.default_rng(86).integers(-4000, 4001, 62*RATE, dtype=np.int16)
        wave[22*RATE:23*RATE] = 0
        chunks = list(pieces(io.BytesIO(wave.astype("<i2").tobytes())))
        self.assertTrue(all(len(c) <= 28*RATE for c in chunks))
        self.assertTrue(22*RATE < len(chunks[0]) < 23*RATE)
        np.testing.assert_array_equal(np.concatenate(chunks)*32768, wave)

    def test_bounded_memory_and_earlier_evidence(self):
        adaptive, recent = Memory(), Memory(True)
        rng = np.random.default_rng(152)
        x = rng.normal(size=(CAPACITY, WIDTH))
        for v in [*x, x[-1]]:
            for bank in (adaptive, recent):
                bank.add(v)
        self.assertLessEqual(BYTES, 4096)
        self.assertEqual(len(adaptive.export()), BYTES)
        np.testing.assert_array_equal(unpack(adaptive.export()) > 0, x > 0)
        np.testing.assert_array_equal(unpack(recent.export())[0] > 0, x[1] > 0)

    def test_text_grouping_does_not_expose_utterance_boundaries(self):
        def encode(lines):
            return [np.full(WIDTH, 1. if s.endswith("3") else -1.) for s in lines]
        stream = [str(i) for i in range(101)]
        a, b = Listener(encode), Listener(encode)
        a.push(" ".join(stream))
        for word in stream:
            b.push(word)
        self.assertEqual(a.finish(), b.finish())
        self.assertFalse(a.buffer or b.buffer)

    def test_which_was_first_requires_order(self):
        v = np.eye(3, dtype=np.float32)
        q = v[0]
        opts = v[[0, 2]]
        self.assertEqual(compare(v, q, opts, True)["index"], 0)
        self.assertEqual(compare(v[::-1], q, opts, True)["index"], 1)
        self.assertIsNone(compare(v[:0], q, opts, True))

    def test_hold_or_answer_and_blind_question_order(self):
        questions = [["fact", "Who?", ["one", "two", "three"], 2, [3]],
                     ["cause", "Why?", ["a", "b", "c"], None, []]]
        prompts, keys = prepare(questions, 791)
        for prompt, key in zip(prompts, keys, strict=True):
            self.assertEqual(prompt[0], "content")
            self.assertEqual(len(prompt), 3)
            if key["correct"] is not None:
                self.assertEqual(prompt[2][key["correct"]], "three")
            probe = dict(variant="adaptive", response={"result": None}, **key)
            self.assertEqual(grade(probe, 0., 0.), "held" if key["correct"] is not None else "declined")
