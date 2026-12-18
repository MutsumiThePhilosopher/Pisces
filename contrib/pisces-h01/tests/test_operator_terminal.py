"""A real tty, detached from any personal session. Only synthetic messages."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import pty
import select
import signal
import subprocess
import tempfile
import termios
import time
import unittest

from native import BASE

PROGRAM = str(BASE/"deploy/local-run")


def invoke(slot, line):
    pid, fd = pty.fork()
    if not pid:
        try:
            os.execve(PROGRAM, [PROGRAM, "--offline-dialog", str(slot), "--terminal"],
                      dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", TZ="UTC", TERM="xterm"))
        finally:
            os._exit(3)
    sent = False
    output = bytearray()
    try:
        until = time.monotonic()+120
        while len(output) < 8000:
            available = select.select([fd], [], [], max(0, until-time.monotonic()))[0]
            if not available:
                raise TimeoutError("terminal")
            try:
                data = os.read(fd, 4096)
            except OSError:
                break
            if not data:
                break
            output.extend(data)
            if not sent and b"operator> " in output:
                assert not termios.tcgetattr(fd)[3] & termios.ECHO
                os.write(fd, line)
                sent = True
        assert termios.tcgetattr(fd)[3] & termios.ECHO
        rc = os.waitpid(pid,0)[1]
        pid = None
        return os.waitstatus_to_exitcode(rc), sent, bytes(output)
    finally:
        if pid:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            os.waitpid(pid,0)
        os.close(fd)


class OperatorTerminal(unittest.TestCase):
    def test_T02_T11_T12_private_input_cancel_and_revocation(self):
        with tempfile.TemporaryDirectory() as home:
            slot = Path(home)/"reading"
            end = (datetime.now(timezone.utc)+timedelta(seconds=590)).strftime("%Y-%m-%dT%H:%M:%SZ")
            p = subprocess.run([BASE/"deploy/pisces-night","--offline",slot,end], input=b"Synthetic shelf.",
                               capture_output=True,timeout=140)
            self.assertEqual(p.returncode,0)
            def seq():
                return len(list((slot/"checkpoints").iterdir()))
            q = subprocess.run([PROGRAM, "--offline-dialog", slot, "--terminal"],
                               input=b"no redirect\n", capture_output=True, timeout=16)
            self.assertEqual(q.returncode,2)
            self.assertEqual(json.loads(q.stdout)["failure"],"private_terminal_required")
            rc, sent, body = invoke(slot,b"\n")
            self.assertEqual((rc,sent,seq()),(0,True,1))
            self.assertIn("已取消".encode(),body)
            rc, sent, body = invoke(slot,b"\x03")
            self.assertEqual((rc,sent,seq()),(4,True,1))
            self.assertFalse((slot/"incomplete").exists())
            line = "合成消息 $(touch injected)\n".encode()
            rc, sent, body = invoke(slot,line)
            self.assertEqual((rc,sent,seq()), (0,True,2))
            self.assertNotIn(line.rstrip(),body)
            self.assertTrue(b"Pisces Local receipt." in body)
            self.assertNotIn(b"Synthetic shelf",body)
            self.assertFalse(list(Path(home).rglob("injected")))
            p = subprocess.run([BASE/"deploy/pisces-night","--stop",slot],capture_output=True,timeout=6)
            self.assertEqual(p.returncode,0)
            rc, sent, _ = invoke(slot,line)
            self.assertEqual((rc,sent,seq()), (2,False,2))
