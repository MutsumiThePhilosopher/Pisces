import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from support import Case
from pisces_h01 import events
from pisces_h01.codec import Fault, Rejected, canonical
from pisces_h01.runtime import describe, replay, session
from pisces_h01.store import rows, state_digest, value


class Persistence(Case):
    def test_T02_roundtrip_pending_duplicate_and_replay(self):
        future = str(uuid.uuid4())
        proposal = events.request("imagine", {"hypothesis": "An unobserved alternative."},
                                  self.root, [future])
        self.native.call("traj", "append", data=canonical(proposal))
        with self.open() as r:
            self.assertEqual(describe(r.db)["waiting"], 1)
            self.assertEqual(describe(r.db)["events"], 0)
        self.native.append("thought", step_id=future, source="monolith", content="A premise.")
        self.native.call("traj", "append", data=canonical(proposal))
        with self.open() as r:
            self.assertEqual(describe(r.db)["waiting"], 0)
            self.assertEqual(describe(r.db)["events"], 1)
            eid = r.propose("imagine", proposal["data"], [future], proposal["step_id"])
            self.assertEqual(eid, self.native.rows("h01")[0]["event_id"])
            with self.assertRaises(Rejected):
                r.propose("imagine", {"hypothesis": "changed"}, [future], proposal["step_id"])
            digest = state_digest(r.db)
        source = self.native.log.read_bytes()
        dest = self.control.directory / "independent.sqlite"
        self.assertEqual(replay(self.control, dest)["digest"], digest)
        self.assertEqual(source, self.native.log.read_bytes())
        self.assertFalse(any(self.native.capture.iterdir()))
        with self.assertRaises(FileExistsError):
            replay(self.control, dest)
        self.assertEqual(len(self.native.rows("h01")), 1)

    def test_T02_kill_at_each_boundary_recovers_once(self):
        script = """
import os,sys
from pisces_h01.config import Control
from pisces_h01.runtime import session
def stop(stage):
    if stage == sys.argv[2]:
        os._exit(47)
with session(Control(sys.argv[1]),checkpoint=stop) as r:
    r.drain()
"""
        for point in ["before_commit", "after_commit", "before_append", "after_append"]:
            proposal = events.request("imagine", {"hypothesis": point}, self.root, [self.root])
            self.native.call("traj", "append", data=canonical(proposal))
            proc = subprocess.run([sys.executable, "-c", script, str(self.control.directory), point],
                                  cwd=Path(__file__).resolve().parents[1], env={"PATH": os.defpath})
            self.assertEqual(proc.returncode, 47)
            with self.open() as r:
                self.assertEqual(describe(r.db)["pending"], 0)
                self.assertEqual(state_digest(r.db), replay(self.control)["digest"])
        self.assertEqual(len(self.native.rows("h01")), 4)
        self.assertFalse(self.native.rows("message") or self.native.rows("action"))

    def test_T02_concurrent_native_appends_and_consumers(self):
        def write(i):
            data = events.request("imagine", {"hypothesis": f"Alternative {i}"}, self.root,
                                  [self.root])
            self.native.call("traj", "append", data=canonical(data))
            with self.open() as r:
                return describe(r.db)["cursor"]
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            marks = list(pool.map(write, range(10)))
        with self.open() as r:
            self.assertEqual(max(marks), len(self.native.rows()))
            self.assertEqual(value(r.db, "SELECT count(*) FROM simulations"), 10)
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])
        self.assertEqual(len(self.native.rows("h01")), 10)

    def test_T02_torn_tail_and_swap_fail_closed(self):
        with self.open() as r:
            initial = state_digest(r.db)
        # Faults only injected into this test's throwaway native file.
        with self.native.log.open("ab") as f:
            f.write(b'{"type":')
        with self.assertRaises(Fault):
            with self.open():
                pass
        with self.assertRaises(Fault):
            replay(self.control)
        with session(self.control) as r:
            self.assertEqual(state_digest(r.db), initial)
        old = self.native.log.with_suffix(".damaged")
        self.native.log.rename(old)
        self.native.log.write_bytes(old.read_bytes().rsplit(b"\n", 1)[0] + b"\n")
        with self.assertRaisesRegex(Fault, "replaced"):
            with self.open():
                pass

    def test_T07_real_child_merge_and_simulation(self):
        child, fork = self.fork("measured")
        actual = self.child_step(child, "An actual child result")
        self.native.call("traj", "merge", child)
        virtual, other = self.fork("imagined")
        imagined = self.child_step(virtual, "A counterfactual")
        self.native.call("traj", "merge", virtual)
        with self.open() as r:
            self.assertEqual({row["mode"] for row in rows(r.db, "SELECT * FROM lineage")},
                             {"unbound"})
            r.bind(fork, "actual")
            r.bind(other, "simulation")
            self.assertEqual({row["mode"] for row in rows(r.db, "SELECT * FROM lineage")},
                             {"actual", "simulation"})
            r.propose("imagine", {"hypothesis": "Perhaps it succeeded.", "branch": virtual},
                      [imagined])
            with self.assertRaises(Rejected):
                r.signal("done", "obj", "yes", [imagined], branch=virtual)
            with self.assertRaises(Rejected):
                r.bind(other, "actual")
            with self.assertRaises(Rejected):
                r.propose("imagine", {"hypothesis": "maybe", "branch": child}, [actual])
            r.signal("feedback", "obj", "seen", [actual], branch=child)
            self.assertEqual(value(r.db, "SELECT count(*) FROM observations"), 1)
            self.assertEqual(value(r.db, "SELECT count(*) FROM simulations"), 1)
            self.assertEqual(r.store.adapter.original(r.db, actual)["type"], "observation")
            nxt = self.child_step(child, "further sample")
            with self.assertRaises(Rejected):
                r.store.ref(nxt)
            r.bind(fork, "actual")
            self.assertEqual(r.store.ref(nxt)["branch"], child)
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T12_forged_observer_and_wrong_identity(self):
        with self.open() as r:
            real = r.signal("received", "thing", "yes")
        forged = self.native.rows("h01")[0]
        forged["payload"]["detail"]["value"] = "no"
        forged["step_id"] = forged["event_id"] = str(uuid.uuid4())
        self.native.call("traj", "append", data=canonical(forged))
        bad = events.request("imagine", {"hypothesis": "abc"}, self.root, [self.root])
        bad["producer"] = "observer"
        self.native.call("traj", "append", data=canonical(bad))
        self.native.append("observation", source="observer", value="yes")
        with self.open() as r:
            self.assertEqual(describe(r.db)["faults"], 2)
            self.assertEqual([x["id"] for x in rows(r.db, "SELECT * FROM observations")], [real])
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])
            with self.assertRaises(Rejected):
                r.propose("imagine", {"hypothesis": "x", "mode": "actual"})
            with self.assertRaises(Rejected):
                r.propose("imagine", {"hypothesis": "x"}, [str(uuid.uuid4())])
        self.assertFalse(self.native.rows("message"))


    def test_T02_derived_outbox_kill_before_after_publish_and_duplicate(self):
        # A real process dies at each side of the append/commit gap.
        script = """
import os,sys
from pisces_h01.config import Control
from pisces_h01.runtime import session
def stop(stage):
    if stage == sys.argv[2]:
        os._exit(47)
with session(Control(sys.argv[1]),checkpoint=stop) as r:
    r.drain()
"""
        for point in ["before_append", "after_append"]:
            b = events.make(self.control, "observation.recorded", "observer",
                            {"matcher": "event/v1", "object": point, "covered": True,
                             "detail": {"topic": "fault", "value": "recorded"}},
                            [self.root], self.clock())
            self.native.call("traj", "append", data=canonical(b))
            crash = subprocess.run([sys.executable, "-c", script, str(self.control.directory), point],
                                   cwd=Path(__file__).resolve().parents[1], env={"PATH": os.defpath})
            self.assertEqual(crash.returncode, 47)
            with self.open() as r:
                self.assertEqual(state_digest(r.db), replay(self.control)["digest"])
                self.assertEqual(describe(r.db)["unpublished"], 0)
                changes = [s for s in self.native.rows("h01")
                           if s["kind"] == "h01.belief.revised" and b["step_id"] in s["causal_refs"]]
                self.assertEqual(len(changes), 1)
                self.native.call("traj", "append", data=canonical(changes[0]))
                r.drain()
                self.assertEqual(value(r.db, "SELECT count(*) FROM revisions WHERE cause=?",
                                       (b["step_id"],)), 1)
                self.assertEqual(state_digest(r.db), replay(self.control)["digest"])
        self.assertFalse(any(self.native.capture.iterdir()))
        self.assertFalse(self.native.rows("message") or self.native.rows("action"))

    def test_T02_reject_version_and_io_fault_without_success(self):
        from unittest.mock import patch
        from pisces_h01 import adapter
        with self.open() as r:
            with patch.object(adapter.Adapter, "publish", side_effect=OSError("test I/O failure")):
                with self.assertRaises(OSError):
                    r.signal("sample", "object", "actual")
            self.assertEqual(value(r.db, "SELECT count(*) FROM events"), 0)
            with self.assertRaises(Rejected):
                r.propose("imagine", {"hypothesis": "conflict"}, request_id=self.root)
            self.assertFalse(self.native.rows("h01"))
            with patch.object(events, "EVENT", "pisces.h01.event/999"):
                versioned = events.make(self.control, "clock.advanced", "observer", {},
                                        [self.root], self.clock())
            self.native.call("traj", "append", data=canonical(versioned))
            with self.assertRaisesRegex(Fault, "source_version"):
                r.sync()
            self.assertEqual(value(r.db, "SELECT count(*) FROM events"), 0)
            with self.assertRaisesRegex(Fault, "source_version"):
                replay(self.control)
