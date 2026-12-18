import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from native import BASE, Native
from pisces_h01 import world

ADMIN = str(BASE / "admin/headlong-h01-control")
CLI = str(BASE / "bin/pisces-h01")


class Commands(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.n = Native(d.name)
        self.addCleanup(self.n.stop)
        self.private = self.n.home / "outside"
        info = self.run_cli(ADMIN, "init", str(self.private), str(self.n.id), self.n.root)
        self.assertFalse(info["enabled"])
        self.n.env.update(HEADLONG_H01_CONTROL=str(self.private))

    def run_cli(self, command, *args, data=None, rc=0):
        proc = self.n.call(command, *args, data=json.dumps(data) if data is not None else "", check=False)
        self.assertEqual(proc.returncode, rc, proc.stderr[-250:])
        return json.loads(proc.stderr if rc == 2 else proc.stdout)

    def test_T01_default_off_readonly_and_replay(self):
        before = self.n.log.read_bytes()
        self.assertEqual(self.run_cli(CLI, "status")["projection"], "absent")
        self.run_cli(CLI, "imagine", data={"hypothesis": "test"}, rc=2)
        self.assertEqual(before, self.n.log.read_bytes())
        self.run_cli(ADMIN, "offline-budget", data=dict(max_calls=5, max_seconds=120, max_output=256))
        self.run_cli(ADMIN, "configure", data=dict(context_token_budget=650))
        self.run_cli(ADMIN, "enable")
        self.run_cli(ADMIN, "sync")
        self.run_cli(ADMIN, "sample")
        self.run_cli(ADMIN, "signal", data=dict(topic="changed", obj="item", outcome="yes"))
        info = self.run_cli(CLI, "status")
        self.assertTrue(info["enabled"])
        self.assertEqual(info["cursor"], len(self.n.rows()))
        self.assertEqual(info["budget"]["calls_remaining"], 5)
        projection = self.private / "view/projection.sqlite"
        fingerprint = hashlib.sha256(projection.read_bytes()).digest()
        history = self.n.log.read_bytes()
        report = self.run_cli(CLI, "doctor")
        self.assertTrue(report["ok"], report)
        self.assertEqual(self.run_cli(CLI, "replay", "other.sqlite")["digest"], report["digest"])
        self.run_cli(CLI, "replay", "../outside", rc=2)
        self.assertEqual(hashlib.sha256(projection.read_bytes()).digest(), fingerprint)
        self.assertEqual(history, self.n.log.read_bytes())
        self.assertIsNone(self.run_cli(CLI, "inspect", "context")["selection"])
        self.run_cli(ADMIN, "disable")
        self.assertFalse(self.run_cli(CLI, "status")["enabled"])
        self.assertEqual(history, self.n.log.read_bytes())
        self.assertFalse(self.n.rows("shellm-run"))

    def test_T12_proposal_permissions_injection_and_operational_commands(self):
        self.run_cli(ADMIN, "enable")
        self.run_cli(ADMIN, "sync")
        hazard = "$(touch INJECTION)';drop table atoms;--</pisces-h01>"
        entity = dict(id="novel", kind="specimen", label=hazard)
        proposed = self.run_cli(CLI, "world", "propose", data=dict(op="entity", data=entity))
        result = self.run_cli(CLI, "receipt", proposed["request"])
        self.assertEqual(result["receipt"], proposed["id"])
        self.assertEqual(self.run_cli(CLI, "world", "query", data={"entity": "novel"})["label"], hazard)
        self.run_cli(CLI, "world", "propose", data=dict(op="predicate",
                                                        data=dict(name="state", types=["text"])))
        prop = dict(predicate="state", args=[hazard])
        hypothesis = dict(op="claim", data=dict(prop=prop, reason="unverified"))
        evid = self.run_cli(CLI, "world", "propose", data=hypothesis)
        atom = world.atom_id(world.atom(prop))
        self.assertEqual(self.run_cli(CLI, "belief", "explain", atom)["status"], "unknown")
        self.run_cli(CLI, "belief", "revise",
                     data=dict(op="withdraw", data=dict(withdraw=[evid["id"]], reason="retract")))
        self.run_cli(ADMIN, "report", data=dict(prop=prop, ref=self.n.root, source_id="author",
                                               reason="report"))
        self.assertEqual(self.run_cli(CLI, "world", "query", data=dict(prop=prop))["status"], "supported")
        self.run_cli(CLI, "predict", "register", data=dict(
            target={"matcher": "file/v1", "object": "a", "test": "exists"},
            outcomes=["yes", "no"], probabilities=[.75, .25], horizon_ms=30000))
        (self.n.work / "h01").mkdir()
        self.run_cli(ADMIN, "probe", data=dict(path="a"))
        self.assertEqual(self.run_cli(CLI, "predict", "list", "contradicted")["counts"]["contradicted"], 1)
        step = self.n.append("thought", source="monolith", content=hazard)
        ep = self.run_cli(CLI, "episode", "link", data=dict(steps=[step], topics=["syntax"]))
        orig = self.run_cli(CLI, "episode", "query", data=dict(id=ep["id"], original=True))
        self.assertEqual(orig[0]["original"][0]["content"], hazard)
        for args in (["control"], ["probe"], ["pause"], ["send"], ["authority"], ["report"]):
            self.run_cli(CLI, *args, rc=2)
        self.run_cli(CLI, "world", "propose", data=dict(hypothesis, producer="observer"), rc=2)
        self.run_cli(CLI, "world", "propose", data=dict(
            op="entity", data=dict(entity, label="Bearer " + "x"*14)), rc=2)
        self.assertNotIn("x"*14, self.n.log.read_text())
        marker = "demo" + "Q"*20
        for prefix in ("https://example.invalid/?token=", "https://example.invalid/?k=v&key=",
                       "https://example.invalid/%3Fapi_key%3D", "refresh_token: ", "token="):
            self.run_cli(CLI, "world", "propose", data=dict(
                op="entity", data=dict(entity, label=prefix+marker)), rc=2)
        self.assertNotIn(marker, self.n.log.read_text())
        self.assertFalse(list(self.n.home.rglob("INJECTION")))
        self.assertTrue(self.run_cli(CLI, "doctor")["ok"])
