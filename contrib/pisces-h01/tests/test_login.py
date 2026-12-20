"""No OAuth request, token or account needed for these operator-boundary checks."""
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import subprocess
import unittest
import tempfile
from unittest.mock import patch
import uuid

from native import BASE

FILE = BASE / "admin/headlong-h01-chatgpt"
loader = importlib.machinery.SourceFileLoader("logincli", str(FILE))
spec = importlib.util.spec_from_loader(loader.name, loader)
login = importlib.util.module_from_spec(spec)
loader.exec_module(login)


class Login(unittest.TestCase):
    def test_error_categories_do_not_echo_oauth_details(self):
        private_detail = str(uuid.uuid4()).encode()
        for expected, line in ((6, b"timed out after 15 minutes"), (7, b"error sending request"),
                               (8, b"code exchange failed"), (9, b"failed to save"),
                               (10, b"403"), (11, b"failure")):
            result = login.classify(line + b" " + private_detail)
            self.assertEqual(result, expected)
            self.assertNotIn(private_detail.decode(), login.OUTCOMES[result])

    def test_status_numbers_inside_identifiers_are_not_http_responses(self):
        for status in (b"403", b"429"):
            self.assertEqual(login.classify(b"failure ref 18c"+status+b"bf-4444"),11)
            self.assertEqual(login.classify(b"failure code 91"+status+b"2"),11)
            self.assertEqual(login.classify(b"HTTP/2 "+status+b" from provider"),10)
            self.assertEqual(login.classify(b"status="+status),10)
            self.assertEqual(login.classify(b"network failure "+status),7)

    def test_login_lock_reports_only_pending_or_a_fixed_result(self):
        with tempfile.TemporaryDirectory() as d, patch.object(login, "ATTEMPT", Path(d)/"state"), \
                patch.object(login, "root_owned"):
            self.assertEqual(login.last_attempt(), "no_record")
            with login.attempting() as state:
                self.assertEqual(login.last_attempt(), "waiting")
                with self.assertRaises(BlockingIOError), login.attempting():
                    self.fail("concurrent attempts")
                state[0] = 9
            self.assertEqual(login.last_attempt(), "storage_failed")
            self.assertEqual(login.ATTEMPT.read_bytes(), b"9")
            with self.assertRaises(KeyboardInterrupt), login.attempting():
                raise KeyboardInterrupt
            self.assertEqual(login.last_attempt(), "interrupted")

    def test_device_login_refuses_a_log_or_pipe(self):
        p = subprocess.run([FILE, "login"], capture_output=True, stdin=subprocess.DEVNULL)
        self.assertEqual(p.returncode, 2)
        self.assertNotIn(b"/codex/device", p.stdout + p.stderr)
        self.assertNotIn(b"login-node", p.stdout + p.stderr)

    def test_route_schema_keeps_only_the_one_public_dialer(self):
        user = str(uuid.uuid4())
        node = {"server": "1.1.1.1", "port": 443, "type": "vmess", "cipher": "auto",
                "network": "ws", "alterId": 0, "uuid": user, "name": "untrusted",
                "ws-opts": {"path": "/x", "headers": {"Host": "node.invalid", "X": "untrusted"}},
                "external-controller": "untrusted", "dialer-proxy": "untrusted",
                "tun": {"enable": True}, "script": "untrusted"}
        out = login.node_config(node)
        self.assertEqual(out["uuid"], user)
        self.assertNotIn("untrusted", json.dumps(out))
        self.assertNotIn("tun", out)
        for changes in ({"server": "127.0.0.1"}, {"server": "10.1.1.1"},
                        {"server": "node.invalid"}, {"server": "239.1.1.1"}, {"port": 0},
                        {"port": True}, {"network": "tcp"}, {"tls": True}, {"type": "direct"},
                        {"ws-opts": {"headers": {"Host": "abc\r\nOther: header"}, "path": "/"}}):
            with self.assertRaises(ValueError):
                login.node_config({**node, **changes})

    def test_no_login_agent_or_credential_in_arguments(self):
        path = Path("/run/example/endpoint")
        route = login.service("ph01-net", "route", "route", endpoint_file=path)
        client = login.service("ph01-codex", "device", "login", endpoint_file=path)
        test = login.service("ph01-ctest", "device", "test", endpoint_file=path)
        native = login.service("ph01-codex", "provider", "native", endpoint_file=path)
        self.assertIn("CapabilityBoundingSet=", native)
        self.assertIn("RuntimeMaxSec=100", native)
        self.assertIn("ProtectProc=invisible", native)
        self.assertNotIn("--pty", native)
        self.assertEqual(native[-2:], ["--provider", "native"])
        self.assertIn("LoadCredential=node:" + str(login.NODE), route)
        self.assertNotIn("--pty", route)
        self.assertNotIn("--pty", test)
        self.assertNotIn("StateDirectory=" + login.STATE.name, route + test)
        for args in (client, test, native):
            self.assertIn("IPAddressDeny=any", args)
            self.assertIn("IPAddressAllow=localhost", args)
            self.assertNotIn(str(login.NODE), str(args))
            self.assertNotIn("PROXY=", str(args))
            self.assertNotIn("exec", args)
        self.assertIn("--pty", client)
        self.assertIn("StateDirectoryMode=0700", client)
        self.assertIn("StateDirectory=" + login.STATE.name, client)
