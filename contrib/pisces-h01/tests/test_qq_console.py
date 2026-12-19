"""Use a synthetic window identifier, never a real visible desktop."""
import json
import runpy
import subprocess
import unittest

from native import BASE
from pisces_h01.qr import Unavailable


class Console(unittest.TestCase):
    def test_reject_non_tty_and_non_window_input(self):
        path = BASE/"deploy/qq-console"
        p = subprocess.run([path,"--show"], capture_output=True, stdin=subprocess.DEVNULL, timeout=5)
        self.assertEqual(p.returncode, 2)
        self.assertFalse(p.stdout)
        self.assertEqual(json.loads(p.stderr)["category"], "private_interactive_terminal_required")
        app = runpy.run_path(str(path))
        for bad in (0, -1, "root", True, 2**32):
            with self.assertRaises(Unavailable):
                app["serve"](bad, True)

    def test_display_contract(self):
        app = runpy.run_path(str(BASE/"deploy/qq-console"))
        for test in (True, False):
            argv = app["serve"](4555,test)
            self.assertEqual(argv[argv.index("-id")+1],"4555")
            self.assertEqual("-viewonly" in argv,test)
            for option in ("-nosel","-noprimary","-noclipboard","-once","-localhost","-noipv6",
                           "-noremote","-noxrecord","--no-new-privs","--clear-groups"):
                self.assertIn(option,argv)
            for option in ("-forever","-allow","-passwd","-shared","-storepasswd","-usepw"):
                self.assertNotIn(option,argv)
        self.assertIn("vt-num=7", app["flags"]())
        self.assertIn("no-linux-input-grab", app["flags"]())
