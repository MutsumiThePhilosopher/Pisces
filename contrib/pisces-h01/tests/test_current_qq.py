"""Synthetic UI. Do not persist, decode or print a real login symbol."""
import json
import subprocess
import unittest
from unittest.mock import patch

from native import BASE
from pisces_h01 import current_qq as c, qr
from test_qr import design


class Current(unittest.TestCase):
    def test_tty_profile_after_switch(self):
        import runpy
        cli = runpy.run_path(str(BASE/"deploy/qq-current"))
        with patch.object(c, "environment", side_effect=lambda: {"LANG":"C.UTF-8"}):
            for op in ("--show", "--tty-check"):
                self.assertEqual(cli["child_environment"](op)["TERM"], "xterm-256color")
            self.assertNotIn("TERM", cli["child_environment"]("--status"))
        result = subprocess.run([BASE/"deploy/qq-current", "--tty-check"],
                                stdin=subprocess.DEVNULL, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stderr)["category"], "private_interactive_terminal_required")

    def test_private_console(self):
        result = subprocess.run([BASE/"deploy/qq-current", "--show"], stdin=subprocess.DEVNULL,
                                capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, b"")
        self.assertEqual(json.loads(result.stderr)["category"], "private_interactive_terminal_required")

    def test_shaded_image(self):
        class Image:
            def get_width(self): return 164
            def get_height(self): return 164
            def get_rowstride(self): return 164*3 + 4
            def get_n_channels(self): return 3

            def get_pixels(self):
                return b"".join(b"".join(bytes((23,213,250) if x else (255,255,255))*4 for x in row)
                                + b"    " for row in qr.margin(design(33)) for _ in range(4))

        def sample(gray, w, h, _):
            self.assertEqual(w, h)
            return qr.square(gray, w, (16,16,w-16,h-16))
        with patch.object(qr, "sample", sample):
            self.assertEqual(c.scan_grid(Image()), design(33))

    def test_no_ambiguous_or_wrong_owner(self):
        win = object.__new__(c.Window)
        win.rules = dict(owner="10001")
        win.active = lambda: 1
        win.visible = lambda n: True
        win.rect = lambda n: (0,0,160,160)
        class Text:
            def get_text(n, i, j): return n
        class API:
            pass
        API.Text = Text
        win.A = API
        class N:
            def get_name(self): return "二维码"
        login = ("login-container", "account-input")
        area = ("login-container", "login-right", "qrcode-stage")
        marker = (N(), "image", ("qr-code-img",), area)
        items = [("10001", "entry", (), login), marker]
        win.walk = lambda frame: items
        self.assertEqual(win.login()[2], [])
        items.append(marker)
        with self.assertRaises(qr.Unavailable):
            win.login()
        items.pop()
        items[0] = ("10002", "entry", (), login)
        with self.assertRaises(qr.Unavailable):
            win.login()
        items[0] = ("10001", "entry", (), login)
        items[1] = marker[:3] + (("not-a-login",),)
        with self.assertRaises(qr.Unavailable):
            win.login()
