"""No OAuth request, token or account needed for these operator-boundary checks."""
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import subprocess
import unittest
import uuid

from native import BASE

FILE = BASE / "admin/headlong-h01-chatgpt"
loader = importlib.machinery.SourceFileLoader("logincli", str(FILE))
spec = importlib.util.spec_from_loader(loader.name, loader)
login = importlib.util.module_from_spec(spec)
loader.exec_module(login)


class Login(unittest.TestCase):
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
        self.assertIn("LoadCredential=node:" + str(login.NODE), route)
        self.assertNotIn("--pty", route)
        self.assertNotIn("--pty", test)
        self.assertNotIn("StateDirectory=" + login.STATE.name, route + test)
        for args in (client, test):
            self.assertIn("IPAddressDeny=any", args)
            self.assertIn("IPAddressAllow=localhost", args)
            self.assertNotIn(str(login.NODE), str(args))
            self.assertNotIn("PROXY=", str(args))
            self.assertNotIn("exec", args)
        self.assertIn("--pty", client)
        self.assertIn("StateDirectoryMode=0700", client)
        self.assertIn("StateDirectory=" + login.STATE.name, client)
