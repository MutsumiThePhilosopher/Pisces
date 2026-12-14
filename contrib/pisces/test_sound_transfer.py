"""Cross-desktop audio transfer using real sound files and a simulated guest WAV."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from sound_memory import RATE, SoundMemory
from sound_replay import load
from sound_transfer import MAGIC, MAX_BYTES, WIDTH, pack, unpack
from vm_senses import GuestAudio
from windows_vm import run


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sounds = [load(n) for n in ("message-new-instant", "bell", "complete", "camera-shutter")]
        memory = SoundMemory(.94)
        for sound in cls.sounds[:3]:
            for gain in (.5, .7, .9):
                memory.hear(np.pad(sound * gain, (4800, 4800)), learn=True)
        cls.data = pack(memory, [2, 0])
        cls.digest = sha256(cls.data).hexdigest()
        cls.source = memory

    def test_fresh_context(self):
        src = self.source
        src.outcomes[0] = [(.1, .1)] * 5
        src.last[0] = 80
        self.assertEqual(pack(src, [2, 0]), self.data)
        self.assertEqual(len(self.data), len(MAGIC) + 4 * WIDTH)
        refs = unpack(self.data, self.digest)
        self.assertEqual(refs.counts, [0, 0])
        self.assertFalse(refs.outcomes or refs.last)
        self.assertIsNone(refs.orient(1, 100))

    def test_wav(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.wav"
            samples = [np.zeros(RATE)]
            for i in (0, 1, 2, 3, 0):
                samples.extend([self.sounds[i] * .6, np.zeros(RATE)])
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", ""))
                wav.writeframes((np.concatenate(samples).clip(-1, 1)*32767).astype("<i2").tobytes())
            refs = unpack(self.data, self.digest)
            cold, warm = GuestAudio(), GuestAudio(refs)
            rows = warm.poll(path) + warm.poll(path)
            baseline = cold.poll(path) + cold.poll(path)
            report = {"reference": [r.pop("reference") for r in rows],
                      "local_cluster": [r["cluster"] for r in rows],
                      "local_count": [r["observations"] for r in rows],
                      "same_local_learning": rows == baseline}
            print(json.dumps(report))
            self.assertEqual(report["reference"], [1, None, 0, None, 1])
            self.assertEqual(report["local_count"], [1, 1, 1, 1, 2])
            self.assertEqual(rows, baseline)
            self.assertEqual(refs.counts, [0, 0])

    def test_invalid(self):
        for selection in ([], [0, 0], [-1], [True], [3]):
            with self.assertRaises(ValueError):
                pack(self.source, selection)
        for data in (self.data[:-1], self.data + b'{"allowed":true}', MAGIC + bytes(WIDTH*2),
                     MAGIC + bytes(MAX_BYTES), b"invalid!" + self.data[len(MAGIC):]):
            with self.assertRaises(ValueError):
                unpack(data, sha256(data).hexdigest())
        with self.assertRaises(ValueError):
            unpack(self.data, "0"*64)

    def test_resume_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            bank = path / "bank"
            bank.write_bytes(self.data)
            for resume, digest in ((False, self.digest), (True, None), (True, "bad")):
                with self.assertRaisesRegex(ValueError, "sound references|acoustic references"):
                    run(path, path/"guest", None, 1, resume=resume, sound_bank=bank, sound_digest=digest)
            self.assertFalse((path/"guest").exists())


if __name__ == "__main__":
    unittest.main()
