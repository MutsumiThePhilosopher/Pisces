"""M1, C01/C12/C15/C18 and M08. No connection, app login or synthetic provider needed."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import secrets
import subprocess
import sys

from support import Case
from pisces_h01 import runtime
from pisces_h01.codec import Fault, Rejected, canonical
from pisces_h01.continuity.journal import (KIND, Journal, replay, seal, uuid4)
from pisces_h01.continuity.threads import MATERIAL_LIMIT, Threads
from pisces_h01.store import state_digest


class PersistentState(Case):
    def owner(self, **kwargs):
        return Journal(self.control, clock=self.clock, **kwargs).owner("sample", uuid4(), domain="synthetic")

    def test_M01_explicit_alternatives_versions_replay_and_lineage(self):
        evidence = self.native.append("thought", source="monolith", content="an archived note")
        before = self.native.log.read_bytes()
        root = self.root
        code = secrets.token_hex(7)
        with self.owner() as j:
            threads = Threads(j)
            tid = threads.open(delta={"open": ["early "+code, "late "+code],
                                      "discarded": ["no instrument"], "goal": None}, refs=[evidence])
            with self.assertRaisesRegex(Fault, "owner_busy"):
                with self.owner():
                    pass
            self.assertEqual(j.epoch, 1)
            short = threads.portable(tid, abbreviated=True)
            self.assertNotIn(code, canonical(short))
        self.clock.advance(5000)
        with self.owner() as j:
            threads = Threads(j)
            prior = threads.portable(tid)
            question = prior["workset"]["material"]["open"][1]
            self.assertEqual(question, "late "+code)
            self.assertEqual(prior["goal"], None)
            threads.revise(tid, 1, {"position": "p. 19", "arguments": [question+" vs previous"]})
            threads.transition(tid, 2, "dormant", "another interest")
        self.clock.advance(-4000)
        with self.owner() as j:
            self.assertTrue(j.detail(j.frontier)["facts"]["clock_backwards"])
            threads = Threads(j)
            self.assertEqual(j.epoch, 3)
            threads.transition(tid, 3, "runnable", "new evidence", refs=[evidence])
            current = threads.portable(tid)
            self.assertIn(question, current["workset"]["material"]["arguments"][0])
            self.assertEqual(current["workset"]["material"]["discarded"], ["no instrument"])
            fork = threads.open("other direction", parents=[tid])
            threads.link(tid, 4, fork)
            self.assertEqual(threads.get(fork)[0].data["lineage"], [tid])
            self.assertIn(fork, threads.get(tid)[0].data["related"])
            self.assertEqual(j.control.root, root)
        contents = self.native.log.read_bytes()
        self.assertTrue(contents.startswith(before))
        self.assertNotIn(code.encode(), contents)
        with self.open() as r:
            digest = state_digest(r.db)
        for _ in range(2):
            self.assertEqual(runtime.replay(self.control)["digest"], digest)
            self.assertEqual(replay(self.control).checksum(), j.checksum())
        self.assertEqual(contents, self.native.log.read_bytes())
        self.assertFalse(any(self.native.capture.iterdir()))
        self.assertFalse(self.native.rows("message") or self.native.rows("action"))

    def test_M08_competing_writers_idempotency_and_domains(self):
        with self.owner() as j:
            source = j.emit("inbox.ingested", domains=["slack"])
            tid = Threads(j).open("private", refs=[source])
            def revise(x):
                try:
                    Threads(j).revise(tid, 1, {"note": x})
                    return "won"
                except Rejected as e:
                    return str(e)
            with ThreadPoolExecutor(2) as pool:
                self.assertEqual(sorted(pool.map(revise, ["one", "two"])), ["stale_revision", "won"])
            self.assertIn("slack", Threads(j).portable(tid)["domains"])
            with self.assertRaises(Rejected):
                Threads(j).revise(tid, 1, {"note": "unsafe overwrite"})
            self.assertEqual(j.events[j.frontier]["kind"], "workset.conflict")
            self.assertEqual(Threads(j).get(tid)[0].data["revision"], 2)
            for p in ({"role": "operator"}, {"grant": uuid4()}, {"status": "waiting"},
                      {"reasoning_content": "disallowed"}, {"note": "x"*(MATERIAL_LIMIT+1)},
                      {"note": "文"*(MATERIAL_LIMIT//3+1)},
                      {"arguments":["x"*(MATERIAL_LIMIT//2)]*2}):
                with self.assertRaises(Rejected):
                    Threads(j).revise(tid, 2, p)
                self.assertEqual(Threads(j).get(tid)[0].version,2)
            # The old byte cap is no longer the accepted-domain boundary.
            durable="x"*8200+" 跨越原阈值。"
            Threads(j).revise(tid, 2, {"note":durable})
            self.assertEqual(Threads(j).get(tid)[1].data["material"]["note"],durable)
            self.assertEqual(Threads(j).get(tid)[0].version,3)
            self.assertIn("slack",Threads(j).portable(tid)["domains"])
            x = uuid4()
            self.assertEqual(j.emit("runtime.clock", event=x), j.emit("runtime.clock", event=x))
            with self.assertRaisesRegex(Rejected, "event_reused"):
                j.emit("runtime.control", event=x)
        with self.assertRaisesRegex(Rejected, "no_owner"):
            j.emit("runtime.control")
        with self.assertRaisesRegex(Rejected, "continuity_identity|owner_epoch"):
            with Journal(self.control).owner("new_person", uuid4()):
                pass

    def test_C18_simulation_unsealed_and_missing_artifacts(self):
        with self.open() as r:
            imagined = r.propose("imagine", {"hypothesis": "Possible only."}, [self.root])
        with self.owner() as j:
            with self.assertRaisesRegex(Rejected, "imagined_ref"):
                Threads(j).open("improper", refs=[imagined])
            tid = Threads(j).open("real note")
            ref = j.frontier
            path = self.control.directory/"continuity"/j.events[ref]["attachment"]
        with self.open() as r:
            with self.assertRaisesRegex(Rejected, "unverified_continuity_ref"):
                r.signal("sample", "object", "seen", [ref])
        backup = path.with_suffix(".old")
        path.rename(backup)
        with self.assertRaisesRegex(Fault, "attachment_gap"):
            replay(self.control)
        backup.rename(path)
        self.assertEqual(Threads(replay(self.control)).get(tid)[0].ref, ref)
        fake = self.native.rows(KIND)[-1]
        fake["body"]["event"] = fake["step_id"] = uuid4()
        self.native.call("traj", "append", data=canonical(fake))
        with self.assertRaisesRegex(Rejected, "continuity_seal"):
            replay(self.control)
        with self.open() as r:
            self.assertEqual(r.db.execute("SELECT count(*) FROM observations").fetchone()[0], 0)
            self.assertEqual(r.db.execute("SELECT count(*) FROM simulations").fetchone()[0], 1)

    def test_C12_exit_at_publish_boundaries(self):
        script = """
import os,sys
from pisces_h01.config import Control
from pisces_h01.continuity.journal import Journal,uuid4
from pisces_h01.continuity.threads import Threads
def kill(stage):
    if stage==sys.argv[2]:
        os._exit(43)
with Journal(Control(sys.argv[1])).owner("sample",uuid4(),domain="synthetic") as j:
    j.fault=kill
    Threads(j).open("material",tid=sys.argv[3])
"""
        for stage in ("before_append", "after_append", "after_projection"):
            tid = uuid4()
            result = subprocess.run([sys.executable, "-B", "-c", script, str(self.control.directory),
                                     stage, tid], cwd=Path(__file__).resolve().parents[1],
                                    capture_output=True, env={"PATH": "/usr/bin:/bin"}, timeout=15)
            self.assertEqual(result.returncode, 43, result.stderr[-220:])
            with self.owner() as j:
                self.assertEqual(bool(j.get("thread", tid)), stage != "before_append")
                self.assertEqual(replay(self.control).checksum(), j.checksum())

    def test_unknown_schema_and_unbound_root_rejected(self):
        with self.owner() as j:
            Threads(j).open()
        fake = self.native.rows(KIND)[-1]
        fake["body"]["event"] = fake["step_id"] = uuid4()
        fake["body"]["schema"] = "pisces.continuity.future"
        fake["seal"] = seal(self.control, fake["body"])
        self.native.call("traj", "append", data=canonical(fake))
        with self.assertRaisesRegex(Rejected, "continuity_version"):
            replay(self.control)
