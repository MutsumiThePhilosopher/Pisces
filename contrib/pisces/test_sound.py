"""No device required. Exercise the same continuous PCM path as an output monitor."""

from io import BytesIO
import unittest

import numpy as np

from sound_attention import evaluate
from sound_memory import RATE, SoundMemory
from sound_replay import KNOWN, load
from sound_stream import events, monitor_command


class SoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sounds = {name: load(name) for name in KNOWN}

    def test_stream(self):
        silence = np.zeros(RATE)
        sequence = ["message-new-instant", "bell", "complete"] * 2
        wave = [silence]
        for i, name in enumerate(sequence):
            wave.extend([self.sounds[name] * (1 if i < 3 else .7), silence])
        pcm = (np.clip(np.concatenate(wave), -1, 1) * 32767).astype("<i2").tobytes()
        heard = list(events(BytesIO(pcm), SoundMemory(.94)))
        self.assertEqual([e["cluster"] for e in heard], [0, 1, 2, 0, 1, 2])

    def test_swapped_history(self):
        for swap in (False, True):
            scores = evaluate(self.sounds, swap)
            self.assertEqual(scores["incoming"]["right" if swap else "left"], 20)
            self.assertEqual(scores["finished"]["left" if swap else "right"], 20)
            self.assertEqual(scores["orphan_sound"]["visual_change"], 0)
            self.assertEqual(scores["silent_change"]["fallback_detected"], 20)
            self.assertEqual(scores["conflict"]["fallback_detected"], 20)
            self.assertEqual(scores["unrelated"]["left"] + scores["unrelated"]["right"], 0)

    def test_output_only(self):
        for name in ("default", "mic", "", "-input.monitor"):
            with self.assertRaises(ValueError):
                monitor_command(name, 5)
        self.assertIn("speaker.monitor", monitor_command("speaker.monitor", 5))


if __name__ == "__main__":
    unittest.main()
