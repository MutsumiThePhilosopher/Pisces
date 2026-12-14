from archive_fixture import needs_fixture
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
import wave

from ambient_replay import fixture, study
from sound_memory import RATE, SoundMemory
from sound_stream import events
from sound_transfer import unpack
from vm_senses import GuestAudio


class Fragmented(BytesIO):
    def read(self, size):
        return super().read(min(size, 213))


class AmbientTests(unittest.TestCase):
    @needs_fixture("ambient-validation.json")
    def test_validation(self):
        result = study(8213)
        saved = Path(__file__).with_name("evidence")/"ambient-validation.json"
        self.assertEqual(result, json.loads(saved.read_text()))
        self.assertEqual(result["0.0"]["fixed"], result["0.0"]["adaptive"])
        for level in ("0.006", "0.015"):
            trial = result[level]
            self.assertGreater(trial["adaptive"]["counts"]["correct"],
                               trial["fixed"]["counts"]["correct"])
            self.assertEqual(trial["adaptive"]["outside"], [])
            self.assertEqual(trial["adaptive"]["counts"]["quiet"], 8)

    def test_poll_boundaries(self):
        bank, pcm, _ = fixture(3101, .006)
        refs = unpack(bank, sha256(bank).hexdigest())
        expected = list(events(BytesIO(pcm), SoundMemory(.94), refs, adaptive=True))
        self.assertGreater(len(expected), 20)
        self.assertEqual(expected, list(events(Fragmented(pcm), SoundMemory(.94), refs, adaptive=True)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"guest.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, RATE, 0, "NONE", ""))
            reader = GuestAudio(refs)
            rows = []
            with path.open("ab", buffering=0) as out:
                for start in range(0, len(pcm), 3751):
                    out.write(pcm[start:start+3751])
                    rows.extend(reader.poll(path))
                    self.assertLess(len(reader.detector.clip), 120)
            self.assertEqual(reader.poll(path), [])
            self.assertEqual(rows, expected)
            self.assertEqual(refs.counts, [0, 0, 0])

    def test_incomplete_sample(self):
        with self.assertRaises(ValueError):
            list(events(Fragmented(bytes(641)), SoundMemory(), adaptive=True))
