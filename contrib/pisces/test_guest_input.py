"""Intervene between observation and dispatch without touching a live desktop."""

import unittest

from guest_input import GuestInput


class InputTests(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.t = 1
        self.frame = b"frame"
        self.gate = GuestInput("lab", self.sent.append, lambda: self.frame, lambda: self.t)
        self.gate.grant("pisces", ["tab"], 4)
        self.ticket = self.gate.propose("pisces", "tab", self.frame)

    def test_identity_and_scope(self):
        self.assertEqual(self.gate.describe("lab")["keys"], [])
        self.assertEqual(self.gate.describe("pisces")["owner"], "lab")
        self.assertIsNone(self.gate.propose("pisces", "ret", self.frame))
        self.assertEqual(self.gate.apply("lab", self.ticket), "not_pending")
        self.assertEqual(self.gate.apply("pisces", self.ticket), "acknowledged")
        self.assertIsNone(self.gate.propose("pisces", "tab", self.frame))
        self.assertEqual(self.sent, ["tab"])

    def test_same_frame_new_session(self):
        original = self.gate.session
        self.gate.attach(self.sent.append, lambda: self.frame)
        self.assertNotEqual(original, self.gate.session)
        self.assertEqual(self.gate.describe("pisces")["keys"], [])
        self.gate.grant("pisces", ["tab"], 4)
        self.assertEqual(self.gate.apply("pisces", self.ticket), "not_pending")
        self.assertFalse(self.sent)

    def test_changed_frame(self):
        self.frame = b"dialog"
        self.assertEqual(self.gate.apply("pisces", self.ticket), "frame_changed")
        self.frame = b"frame"
        self.assertEqual(self.gate.apply("pisces", self.ticket), "not_pending")
        self.assertFalse(self.sent)

    def test_revoke_during_capture(self):
        def capture():
            self.gate.revoke()
            return self.frame
        self.gate.capture = capture
        self.assertEqual(self.gate.apply("pisces", self.ticket), "superseded")
        self.assertFalse(self.sent)

    def test_expiry_during_capture(self):
        def capture():
            self.t += 4
            return self.frame
        self.gate.capture = capture
        self.assertEqual(self.gate.apply("pisces", self.ticket), "expired")
        self.assertFalse(self.sent)

    def test_disconnected(self):
        def capture():
            raise ConnectionResetError()
        self.gate.capture = capture
        self.assertEqual(self.gate.apply("pisces", self.ticket), "capture_failed")
        self.assertEqual(self.gate.describe("pisces")["keys"], [])
        self.assertFalse(self.sent)

    def test_lost_ack(self):
        def send(key):
            self.sent.append(key)
            raise TimeoutError()
        self.gate.send = send
        self.assertEqual(self.gate.apply("pisces", self.ticket), "outcome_unknown")
        self.assertEqual(self.gate.apply("pisces", self.ticket), "not_pending")
        self.assertEqual(self.sent, ["tab"])


if __name__ == "__main__":
    unittest.main()
