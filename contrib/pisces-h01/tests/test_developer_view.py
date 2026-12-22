"""Synthetic fixtures only. No live slot, HTTP service or device is needed."""

import json
import os
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import MIXED, Backend, Grant
from pisces_h01.continuity.providers.tariff import companion
from sandbox import developer_view as view
from sandbox import managed_period as owner
from sandbox import period_observer, period_pair


class Reader(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name).resolve()
        self.base = home / "slot"
        self.base.mkdir(mode=0o700)
        self.guard = {"instance": uuid4()}
        self.root = uuid4()
        self.target = hashed(uuid4())
        self.slot = "pisces-test"
        self.conf = home / "approval"
        self.file = self.conf / (self.slot + ".json")
        self.vault = self.enterContext(
            patch.object(view.vault, "layout", return_value=(self.base, self.guard))
        )
        self.enterContext(patch.object(view, "CONFIG", self.conf))
        self.os = self.enterContext(patch.object(view, "os", wraps=os))
        self.os.getuid.return_value = self.os.geteuid.return_value = 0
        self.os.path = os.path
        self.os.O_DIRECTORY = os.O_DIRECTORY
        self.os.O_NOFOLLOW = os.O_NOFOLLOW
        self.os.O_RDONLY = os.O_RDONLY
        self.device = self.enterContext(patch.object(period_observer, "audience", return_value=self.target))
        b = companion(10, "private", money=True)
        c = Backend("codex", "gpt-6.1-terra", "codex_ephemeral", 10, b.domains, max_output=15000)
        self.g = Grant(
            uuid4(),
            12345,
            60000,
            10,
            "codex",
            (c, b),
            mode="active",
            purpose="private",
            policy_version=MIXED,
            paired_dm=True,
            flash_paid_micro=23,
            receive=15000,
        )
        m = {"schema": owner.HANDOVER, "guard": hashed(self.guard), "root": self.root}
        for f in ("incomplete", "continuity.owner"):
            owner.save(self.base, f, m)
        self.path = self.add_period(self.g, 75)
        self.exact = "   关键词、网址 https://example.invalid/a?b=1\n\n演示 API token | 中文，🙂\r\nend\t "
        self.add_message(self.path, self.g, self.exact)

    def add_period(self, g, previous):
        path = self.base / ("v2-" + g.id)
        path.mkdir(mode=0o700)
        owner.save(
            path,
            "grant",
            {
                "schema": owner.HANDOVER,
                "previous": previous,
                "original_guard": hashed(self.guard),
                "root": self.root,
                "authority": asdict(g),
                "carry": {"material": period_pair.ORIGINAL, "target": self.target},
            },
        )
        return path

    def add_message(self, path, g, text, n=1, *, partial=False):
        rid = uuid4()
        owner.save(
            path,
            f"reservation-{n:03}",
            {
                "ordinal": n,
                "role": "monolith",
                "request": rid,
                "provider": "deepseek",
                "grant": g.id,
                "policy": g.fingerprint,
            },
        )
        r = {
            "grant": g.id,
            "request": rid,
            "state": "completed",
            "provider": "deepseek",
            "remote_end": True,
            "harness_end": True,
            "protocol": {"counts": {"reasoning": len(text.encode())}},
        }
        if not partial:
            owner.save(path, f"receipt-{n:03}", r)
        row = {
            "schema": period_observer.VERBATIM,
            "target": self.target,
            "grant": g.id,
            "request": rid,
            "n": n,
            "state": "partial" if partial else ("complete" if text else "empty"),
            "text": text,
            "receipt": None if partial else hashed(r),
        }
        owner.save(path, f"owner-{n:03}", dict(row, proof=hashed(row)))

    def call(self, mode, **kw):
        return view.execute(self.slot, mode, **kw)

    def edit(self, filename, patches, proof=False):
        f = self.path / filename
        obj = owner.read(f, view.LIMIT)
        obj.update(patches)
        if proof:
            obj.pop("proof")
            obj["proof"] = hashed(obj)
        f.write_bytes(canonical(obj).encode())

    def test_explicit_and_no_expiration_or_payload_copy(self):
        self.assertFalse(json.loads(self.call("status"))["enabled"])
        self.assertFalse(self.conf.exists())
        with self.assertRaises((Rejected, OSError)):
            self.call("read", n=1)
        snapshot = {p: p.read_bytes() for p in self.path.iterdir()}
        grant = json.loads(self.call("enable"))
        self.assertIsNone(grant["expires"])
        self.assertEqual(self.file.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.conf.stat().st_mode & 0o777, 0o700)
        self.assertNotIn(self.exact.encode(), self.file.read_bytes())
        self.assertEqual(json.loads(self.call("status")), grant)
        self.assertEqual(self.call("read", n=1), self.exact.encode())
        self.assertEqual({p: p.read_bytes() for p in self.path.iterdir()}, snapshot)
        self.assertEqual(list(self.conf.iterdir()), [self.file])

    def test_disabled_without_device_or_slot_and_idempotent(self):
        self.call("enable")
        self.vault.side_effect = RuntimeError
        self.device.side_effect = RuntimeError
        for _ in range(2):
            self.assertEqual(json.loads(self.call("disable")), {"enabled": False})
        self.assertFalse(self.file.exists())
        with self.assertRaises(Rejected):
            self.call("read", n=1)
        self.assertTrue((self.path / "owner-001").exists())

    def test_original_only_no_private_dialog_provider_or_projection_fallback(self):
        self.call("enable")
        b = self.path / "reservation-001"
        data = b.read_bytes()
        for bad in (
            {"role": "responder"},
            {"role": "notes"},
            {"provider": "codex"},
            {"request": uuid4()},
            {"policy": "mismatch"},
            {"ordinal": True},
            {"grant": uuid4()},
        ):
            with self.subTest(bad=bad), self.assertRaises(Rejected):
                self.edit("reservation-001", bad)
                self.call("read", n=1)
            b.write_bytes(data)
        self.edit("owner-001", {"schema": period_observer.FORMAT}, proof=True)
        with self.assertRaises(Rejected):
            self.call("read", n=1)

    def test_stream_and_completion_are_distinct(self):
        self.call("enable")
        self.add_message(self.path, self.g, "abc", 2, partial=True)
        with patch.object(view.period_status, "locked", return_value=True):
            self.assertEqual(self.call("partial", n=2), b"abc")
            with self.assertRaises(Rejected):
                self.call("read", n=2)
            with self.assertRaises(Rejected):
                self.call("partial", n=1)
        with patch.object(view.period_status, "locked", return_value=False), self.assertRaises(Rejected):
            self.call("partial", n=2)

    def test_empty_and_oversize_never_claim_complete(self):
        self.call("enable")
        self.add_message(self.path, self.g, "", 2)
        self.add_message(self.path, self.g, "a" * (256 * 1024), 3)
        self.add_message(self.path, self.g, "b" * (256 * 1024 + 1), 4)
        self.assertEqual(len(self.call("read", n=3)), 256 * 1024)
        for n in (2, 4):
            with self.assertRaises(Rejected):
                self.call("read", n=n)
        idx = json.loads(self.call("list"))
        self.assertEqual(
            [x["state"] for x in idx["entries"]], ["complete", "empty", "complete", "unavailable"]
        )
        for x in idx["entries"]:
            self.assertLessEqual(set(x), {"state", "bytes", "n"})

    def test_read_revocation_even_during_selected_record(self):
        self.call("enable")
        read = view._field

        def recall(*args):
            result = read(*args)
            owner.save(self.path, "owner-revoked", {})
            return result

        with patch.object(view, "_field", side_effect=recall), self.assertRaises(Rejected):
            self.call("read", n=1)

    def test_same_identity_and_history_after_period_end(self):
        self.call("enable")
        owner.save(
            self.path,
            "sealed",
            {"root": self.root, "generation": 76, "replay_matches": True, "stopped": True},
        )
        nxt = replace(self.g, id=uuid4())
        p = self.add_period(nxt, 76)
        self.add_message(p, nxt, "next")
        self.assertEqual(self.call("read", n=1), b"next")

        self.assertEqual(self.call("read", n=1, generation=76), self.exact.encode())
        self.assertEqual(json.loads(self.call("list", generation=76))["generation"], 76)
        with self.assertRaises(Rejected):
            self.call("read", n=1, generation=78)
        owner.save(self.path, "owner-revoked", {})
        with self.assertRaises(Rejected):
            self.call("read", n=1, generation=76)
        self.assertEqual(self.call("read", n=1), b"next")

    def test_receipt_must_be_final_and_byte_exact_even_when_rehashed(self):
        self.call("enable")
        f = self.path / "receipt-001"
        pristine = f.read_bytes()
        for bad in (
            {"provider": "codex"},
            {"request": uuid4()},
            {"grant": uuid4()},
            {"remote_end": False},
            {"harness_end": False},
            {"state": "unknown"},
            {"protocol": {"counts": {"reasoning": len(self.exact)}}},
        ):
            self.edit("receipt-001", bad)
            self.edit("owner-001", {"receipt": hashed(owner.read(f))}, proof=True)
            with self.subTest(bad=bad), self.assertRaises(Rejected):
                self.call("read", n=1)
            f.write_bytes(pristine)

    def test_invalid_attachment_is_never_an_alternate_source(self):
        self.call("enable")
        f = self.path / "owner-001"
        pristine = f.read_bytes()
        for bad in (
            {"receipt": None},
            {"receipt": hashed("")},
            {"schema": period_observer.FORMAT},
            {"target": hashed("other")},
            {"state": "interrupted"},
            {"state": "withheld"},
            {"request": uuid4()},
            {"grant": uuid4()},
            {"n": 2},
            {"mask": "legacy"},
            {"raw": "bad"},
        ):
            self.edit("owner-001", bad, proof=True)
            with self.subTest(bad=bad), self.assertRaises(Rejected):
                self.call("read", n=1)
            f.write_bytes(pristine)
        self.edit("owner-001", {"text": "x" * len(self.exact.encode())})
        with self.assertRaises(Rejected):
            self.call("read", n=1)

    def test_permissions_are_not_global(self):
        with self.assertRaises(Rejected):
            view.execute("../bad", "enable")
        for who in ((0, 1), (1, 0), (1, 1)):
            self.os.getuid.return_value, self.os.geteuid.return_value = who
            with self.assertRaises(Rejected):
                self.call("enable")
        self.os.getuid.return_value = self.os.geteuid.return_value = 0
        self.call("enable")
        with self.assertRaises(Rejected):
            view.execute("other", "read", n=1)
        self.device.return_value = hashed("new")
        with self.assertRaises(Rejected):
            self.call("read", n=1)
        self.device.return_value = self.target
        self.edit("grant", {"carry": {"target": self.target, "material": period_pair.DISPLAY}})
        with self.assertRaises(Rejected):
            self.call("read", n=1)

    def test_stale_approval_does_not_rebind_itself(self):
        self.call("enable")
        obj = owner.read(self.file)
        obj["root"] = uuid4()
        self.file.write_bytes(canonical(obj).encode())
        for mode in ("status", "enable", "list"):
            with self.assertRaises(Rejected):
                self.call(mode)
        self.assertEqual(owner.read(self.file), obj)
        self.call("disable")
        self.call("enable")
        self.assertEqual(self.call("read", n=1), self.exact.encode())

    def test_no_following_symlinks_or_loose_permissions(self):
        self.call("enable")
        self.file.chmod(0o644)
        with self.assertRaises(RuntimeError):
            self.call("read", n=1)
        self.file.chmod(0o600)
        old = self.path / "owner-001"
        dest = self.path / "elsewhere"
        old.rename(dest)
        old.symlink_to(dest)
        with self.assertRaises(RuntimeError):
            self.call("read", n=1)
        self.assertNotIn(self.exact.encode(), self.call("list"))

    def test_no_implicit_or_negative_selector(self):
        self.call("enable")
        for mode, n in (
            ("read", None),
            ("read", 0),
            ("read", False),
            ("read", 11),
            ("partial", -1),
            ("status", 1),
            ("list", 2),
            ("full", 1),
        ):
            with self.subTest(mode=mode, n=n), self.assertRaises(Rejected):
                self.call(mode, n=n)
