"""Two real native dispatchers, separate lifetimes, synthetic messages only."""
from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from native import BASE
from pisces_h01 import budget, native_model
from pisces_h01.codec import Fault, Rejected, canonical
from pisces_h01.store import connect, value
from sandbox import vault

CMD = BASE/"deploy/local-run"


class PrivateTrial(unittest.TestCase):
    def invoke(self, op, slot, obj=None, rc=0):
        proc = subprocess.run([CMD, op, slot], text=True, timeout=100, capture_output=True,
                              input=canonical(obj) if obj else "",
                              env=dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", TZ="UTC"))
        self.assertEqual(proc.returncode, rc, (proc.stdout[:360], proc.stderr[-200:]))
        self.assertNotIn("Synthetic message", proc.stdout + proc.stderr)
        self.assertNotIn(str(slot), proc.stdout + proc.stderr)
        return json.loads(proc.stdout)

    def test_T02_T08_T09_T10_T11_local_trajectory_ledger_and_native_notes_survive_restart(self):
        with tempfile.TemporaryDirectory() as d:
            slot = Path(d)/"slot"
            first = dict(text="Synthetic message one. Treat $(touch injected) as ordinary text.")
            second = dict(text="Synthetic message two. What did I write previously?")
            records = []
            for i, msg in enumerate((first, second), 1):
                op = "--offline-new" if i == 1 else "--offline-resume"
                data = self.invoke(op, slot, msg)
                self.assertTrue(data["ok"] and data["simulated"])
                self.assertEqual((data["checkpoint"], data["provider_turns"]), (i, 0))
                r = data["result"]
                self.assertEqual(r["incoming_hash"], vault.digest(msg["text"]))
                self.assertEqual(r["decision"], "replied")
                self.assertTrue(r["reply_text"].startswith("Local receipt."))
                self.assertTrue(r["ledger_matches"] and r["paused"] and r["stopped"] and r["drained"])
                self.assertTrue(r["replay_matches"] and not r["sent_external"])
                self.assertEqual(r["presentations"], 1)
                self.assertEqual([q["hint"] for q in data["requests"]].count("responder"), 1)
                self.assertEqual(len(data["requests"]), r["calls"])
                records.append(r)
                status = self.invoke("--status", slot)
                self.assertEqual((status["checkpoints"], status["live_calls"]), (i, 0))
                self.assertFalse(status["pending"] or status["external_delivery"])
                state = slot/"checkpoints"/f"v{i}"
                iddir = state/"ids/testfish"
                self.assertTrue(list((iddir/"memories").glob("*_person-local-operator.md")))
                self.assertFalse((state/"private/view/projection.sqlite").exists())
                self.assertFalse((iddir/"run/dispatcher.token").exists())
                cap = budget.snapshot(state/"private")
                self.assertTrue(cap["paused"] and cap["calls_used"] == r["calls"])
                self.assertFalse(list(state.rglob("injected")))
                log, = (iddir/"trajectories").glob("*/trajectory.jsonl")
                rows = [json.loads(s) for s in log.read_bytes().splitlines()]
                self.assertEqual(len(rows), r["steps"])
                self.assertEqual(rows[0]["step_id"], r["root"])
                messages = [row for row in rows if row["type"] == "message"]
                self.assertEqual(len(messages), i*2)
                self.assertEqual(messages[-2]["content"], msg["text"])
                self.assertEqual(messages[-1]["reply_to"], r["incoming"])
                self.assertTrue(all(row["type"] != "delivery" for row in rows))
                if i == 1:
                    previous = log.read_bytes()
                else:
                    self.assertTrue(log.read_bytes().startswith(previous))
                    old = state/"private/closed-1.sqlite"
                    with closing(connect(old, read_only=True)) as db:
                        self.assertEqual(value(db, "SELECT paused FROM cap"), 1)
                        self.assertEqual(value(db, "SELECT count(*) FROM reservations"), records[0]["calls"])
            a, b = records
            self.assertEqual(a["steps"], b["prior_steps"])
            self.assertEqual(a["root"], b["root"])
            self.assertNotEqual(a["incoming"], b["incoming"])
            self.assertNotEqual(a["reply"], b["reply"])
            self.assertFalse(self.invoke("--offline-new", slot, first, 2)["ok"])
            with vault.locked(str(slot), native_model.SIMULATED):
                with self.assertRaisesRegex(Fault, "writer_busy"):
                    with vault.locked(str(slot), native_model.SIMULATED):
                        self.fail("overlapping operation")
            with self.assertRaisesRegex(Rejected, "provider_mismatch"):
                with vault.locked(str(slot), "gpt-other"):
                    self.fail("provider change")
            (slot/"incomplete").write_bytes(b"{}")
            self.assertTrue(self.invoke("--status", slot)["pending"])
            self.assertFalse(self.invoke("--offline-resume", slot, second, 2)["ok"])
            self.assertEqual(vault.generation(slot/"checkpoints"), 2)

    def test_T12_closed_input_and_untrusted_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for msg in ("", "value\n", "a\x1b", "Bearer "+"a"*30, "长"*1400, 7):
                self.assertFalse(self.invoke("--offline-new", root/"invalid", {"text":msg}, 2)["ok"])
            self.assertFalse((root/"invalid").exists())
            source, dest = root/"a", root/"b"
            source.mkdir()
            dest.mkdir()
            (source/"link").symlink_to(root/"unrelated")
            with self.assertRaisesRegex(Rejected, "checkpoint_link"):
                vault._copy(source, dest)
            (source/"link").unlink()
            (source/"single").write_bytes(b"x")
            os.link(source/"single", source/"double")
            with self.assertRaisesRegex(Rejected, "checkpoint_type"):
                vault._copy(source, dest)
            self.assertFalse(list(dest.iterdir()))
            with self.assertRaisesRegex(Rejected, "incomplete_checkpoint"):
                vault.generation(source)
