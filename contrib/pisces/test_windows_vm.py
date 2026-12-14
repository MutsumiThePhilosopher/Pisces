"""Verify guest sensor formats and the fresh-disk installation boundary."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from vm_senses import GuestAudio, GuestView, listen
from windows_setup import answer
from windows_vm import check_kvm, run, validate_resume


class GuestTests(unittest.TestCase):
    def test_enabled_kvm_can_fail_entry(self):
        from unittest.mock import Mock
        stream = Mock()
        stream.readline.side_effect = [b'{"return":{"enabled":true}}', b'{"event":"RESET"}',
                                       b'{"return":{"status":"internal-error"}}']
        events = []
        with self.assertRaisesRegex(RuntimeError, "internal-error"):
            check_kvm(stream, events)
        self.assertEqual(events, ["RESET"])

    def test_capture_only(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"new"
            with self.assertRaisesRegex(ValueError, "capture-only"):
                run(path, path, None, 1, sound_bank=path, capture_only=True)
            self.assertFalse(path.exists())

    def test_reuse_is_refused(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            (path/"disk.qcow2").write_bytes(b"old")
            with self.assertRaises(FileExistsError):
                run(path, path, None, 1)
            self.assertEqual((path/"disk.qcow2").read_bytes(), b"old")
            with self.assertRaises(ValueError):
                run(path, path/"new", None, 1, install=True)
            self.assertFalse((path/"new").exists())

    def test_resume_guards(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            with self.assertRaises(ValueError):
                run(path, path, path/"setup.iso", 1, resume=True)
            with self.assertRaises(ValueError):
                validate_resume(path)
            for name in ("disk.qcow2", "vars.fd", "tpm2-00.permall"):
                (path/name).write_bytes(b"fixture")
            validate_resume(path)
            (path/"control.sock").touch()
            with self.assertRaises(ValueError):
                validate_resume(path)

    def test_account_boundary(self):
        doc = ElementTree.fromstring(answer("standard", "separate"))
        users = {u.findtext("{*}Name"): u.findtext("{*}Group") for u in doc.findall(".//{*}LocalAccount")}
        self.assertEqual(users, {"Pisces": "Users", "LabOwner": "Administrators"})
        self.assertEqual(doc.findtext(".//{*}AutoLogon/{*}Username"), "Pisces")
        self.assertEqual(doc.findtext(".//{*}InstallTo/{*}DiskID"), "0")

    def test_resolution_change(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"frame.ppm"
            view = GuestView()
            for i in range(6):
                frame = np.zeros((120, 200, 3), dtype=np.uint8)
                frame[60:70, 80:90] = (i % 2)*250
                Image.fromarray(frame).save(path)
                row = view.see(path)
            self.assertEqual(len(row["changes"]), 1)
            Image.new("RGB", (400, 300)).save(path)
            self.assertEqual(view.see(path)["frames"], 1)

    def test_guest_output(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"output.wav"
            samples = np.zeros(32000, dtype="<i2")
            samples[8000:12000] = 15000*np.sin(.3*np.arange(4000))
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", ""))
                audio.writeframes(samples.tobytes())
            live = GuestAudio()
            self.assertEqual(len(live.poll(path)), 1)
            self.assertEqual(live.poll(path), [])
            result = listen(path)
            self.assertEqual(result["samples"], 32000)
            self.assertEqual(len(result["events"]), 1)


if __name__ == "__main__":
    unittest.main()
