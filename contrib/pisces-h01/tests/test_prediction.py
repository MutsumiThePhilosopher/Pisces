import hashlib
import json
import math
import os
import uuid

from support import Case
from test_world import aid, atom, define, status
from pisces_h01 import predict
from pisces_h01.codec import Rejected, canonical
from pisces_h01.runtime import replay
from pisces_h01.store import rows, state_digest, value


def file(path, test="exists", **kw):
    return dict(matcher="file/v1", object=path, test=test, **kw)


def event(obj="job", **kw):
    return dict(matcher="event/v1", object=obj, topic="result", **kw)


def spec(target, prob=.8, horizon=1000, **kw):
    return dict(target=target, outcomes=["yes", "no"], probabilities=[prob, round(1-prob, 9)],
                horizon_ms=horizon, **kw)


def forecast(r, target, prob=.8, horizon=1000, **kw):
    return r.propose("register", spec(target, prob, horizon, **kw))


def item(r, pid):
    return next(x for x in predict.report(r.db)["predictions"] if x["id"] == pid)


def result(r, pid):
    return item(r, pid)["history"][-1]


class Predict(Case):
    def test_T05_T06_late_disproof_of_precommit_and_unique_opposite_result(self):
        with self.open() as r:
            start = self.clock()
            name, other = (str(uuid.uuid4()) for _ in range(2))
            target = event(value="yes", instance=name)
            invalid = forecast(r, target, .05)
            failed = forecast(r, event(value="yes", instance=other))
            general = forecast(r, event(value="yes"))
            self.clock.advance(80)
            opposite = r.signal("result", "job", "not_delivered", instance=other)
            self.assertEqual(result(r, failed)["actual"], "no")
            self.assertEqual(result(r, failed)["evidence"], [opposite])
            self.assertEqual(item(r, general)["status"], "pending")
            self.clock.advance(930)
            ref = self.native.append("observation", source="collector", content="coverage")
            r.coverage("result", "job", start+1, start+1000, [ref])
            self.assertEqual(result(r, invalid)["status"], "verified")
            self.clock.advance(34000)
            before = r.signal("result", "job", "other", occurred_at=start-1, instance=name)
            self.assertEqual([x["status"] for x in item(r, invalid)["history"]], ["verified", "invalid"])
            self.assertEqual(result(r, invalid)["evidence"], [before])
            self.assertIsNone(result(r, invalid)["brier"])
            self.assertEqual(predict.report(r.db)["metrics"]["event/v1/binary"]["n"], 2)
            prior = value(r.db, "SELECT count(*) FROM excluded")
            for i in range(4):
                r.signal("result", "job", "yes")
            self.assertEqual(value(r.db, "SELECT count(*) FROM excluded"), prior)
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def setUp(self):
        super().setUp()
        self.area = self.native.work / self.control.cfg["probe_dir"]
        self.area.mkdir()

    def test_T05_real_file_change_and_versioned_derived_path(self):
        path, old, new = [uuid.uuid4().hex[:12] + ".json" for _ in range(3)]
        config = self.area / path
        config.write_text(json.dumps({"dest": old}))
        with self.open() as r:
            define(r, "expected_path")
            x = {"var": "x"}
            r.rule(dict(id="use.field", version=1, reason="configured output",
                        body=[atom("file.field", path, "dest", x)],
                        head=atom("expected_path", x)))
            first_sample = r.probe(path, "dest")
            first_time = self.clock()
            current = atom("expected_path", old, scope="latest:world")
            replacement = dict(current, args=[new])
            self.assertEqual(status(r, current), "supported")
            pid = forecast(r, file(path, "field", field="dest", equals=old), .9,
                           belief_refs=[aid(current)])
            expected_hash = hashlib.sha256(config.read_bytes()).hexdigest()
            digest = forecast(r, file(path, "sha256", equals=expected_hash), .75)
            created = forecast(r, file(new), .85)
            self.clock.advance(30)
            config.write_text(json.dumps({"dest": new}))
            # Execute a real writer whose output is determined by the new file.
            self.native.call("bash", "-ec",
                             'cd "$IDENTITY_DIR/workdir/h01"; out=$(jq -er .dest "$1"); '
                             'printf "ok" > "$out"', "--", path)
            observed = r.probe(path, "dest")
            self.assertEqual(status(r, current), "unknown")
            self.assertEqual(status(r, replacement), "supported")
            self.assertEqual(status(r, atom("expected_path", old), at=first_time), "supported")
            self.assertEqual(status(r, atom("expected_path", new), at=self.clock()), "supported")
            r.probe(new)
            for prediction, brier, probability in [(pid, .81, .1), (digest, .5625, .25)]:
                outcome = result(r, prediction)
                self.assertEqual(outcome["status"], "contradicted")
                self.assertEqual(outcome["evidence"], [observed])
                self.assertAlmostEqual(outcome["brier"], brier)
                self.assertAlmostEqual(outcome["surprise"], -math.log(probability))
            self.assertEqual(result(r, created)["status"], "verified")
            issue = r.db.execute("SELECT * FROM issues WHERE kind='prediction_error' AND subject=?",
                                 (pid,)).fetchone()
            self.assertTrue({pid, observed, result(r, pid)["id"]}.issubset(json.loads(issue["refs"])))
            basis = json.loads(issue["detail"])["basis"][0]
            self.assertEqual(basis["atom"], aid(current))
            self.assertIn(first_sample, json.loads(value(r.db, "SELECT refs FROM events WHERE id=?",
                                                         (basis["revision"],))))
            self.clock.advance(5)
            config.unlink()
            r.probe(path)
            self.assertEqual(status(r, replacement), "unknown")
            self.assertEqual(status(r, atom("file.exists", path, scope="latest:world")), "refuted")
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T05_real_resource_unknown_and_unscored_qualitative(self):
        with self.open() as r:
            disk = dict(matcher="resource/v1", object="free_bytes", op="gt", threshold=0)
            pid = forecast(r, disk, 1)
            queue = forecast(r, dict(disk, object="queue_depth"))
            qual = r.propose("register", dict(target=dict(matcher="qualitative",
                                                         hypothesis="a possible explanation")))
            self.clock.advance(101)
            obs = r.resource("free_bytes")
            self.assertGreater(json.loads(value(r.db, "SELECT detail FROM observations WHERE id=?",
                                                (obs,)))["value"], 0)
            self.assertEqual(result(r, pid)["brier"], 0)
            self.assertEqual(result(r, pid)["status"], "verified")
            r.resource("queue_depth")
            self.clock.advance(1000)
            self.assertTrue(r.tick())
            self.assertFalse(r.tick())
            self.assertEqual(result(r, queue)["status"], "expired_unobserved")
            self.assertEqual(item(r, qual)["status"], "qualitative")
            summary = predict.report(r.db)
            self.assertEqual(summary["metrics"]["resource/v1/binary"]["coverage"], .5)
            self.assertEqual(summary["metrics"]["resource/v1/binary"]["n"], 1)
            self.assertTrue(summary["metrics"]["resource/v1/binary"]["calibration"])
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T05_precommit_lock_scope_cancellation_and_forgery(self):
        with self.open() as r:
            now = self.clock()
            single = str(uuid.uuid4())
            r.signal("result", "job", "done", instance=single)
            target = event(value="done")
            original = spec(target)
            for p in (dict(original, probabilities=[.7, .4]),
                      dict(original, probabilities=[True, False]),
                      dict(original, target=dict(target, matcher="shell/v1")),
                      dict(original, target=dict(target, instance=single)),
                      dict(original, observed_at=now), dict(original, producer="observer"),
                      dict(original, mode="actual"), dict(original, coverage_required="assume"),
                      dict(original, target=dict(target, cmd="false"))):
                with self.assertRaises(Rejected):
                    r.propose("register", p)
            retro = dict(original, horizon=dict(start=now-20, deadline=now+200))
            del retro["horizon_ms"]
            with self.assertRaisesRegex(Rejected, "not_prospective"):
                r.propose("register", retro)
            request_id = str(uuid.uuid4())
            pid = r.propose("register", original, request_id=request_id)
            with self.assertRaisesRegex(Rejected, "key_reused"):
                r.propose("register", dict(original, probabilities=[.2, .8]), request_id=request_id)
            self.assertEqual(item(r, pid)["probabilities"], [.8, .2])
            r.propose("cancel", dict(prediction=pid, reason="new information"))
            self.assertEqual(result(r, pid)["status"], "cancelled")
            late = str(uuid.uuid4())
            after = forecast(r, dict(target, instance=late))
            self.clock.advance(500)
            r.signal("result", "job", "done", occurred_at=now-5, instance=late)
            self.assertEqual(result(r, after)["status"], "invalid")
            self.assertFalse(predict.report(r.db)["metrics"])
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T06_coverage_fragments_late_revision_duplicate_and_after_grace(self):
        with self.open() as r:
            now = self.clock()
            pid = forecast(r, event(value="done"))
            missed = forecast(r, event("remote", value="yes"))
            self.clock.advance(1001)
            r.tick()
            self.assertEqual(result(r, pid)["status"], "expired_unobserved")
            self.assertIsNone(result(r, pid)["brier"])
            self.assertEqual(predict.report(r.db)["metrics"]["event/v1/binary"]["coverage"], 0)
            proof = self.native.append("observation", source="collector", content="interval checked")
            first = r.coverage("result", "job", now+1, now+490, [proof])
            last = r.coverage("result", "job", now+492, now+1000, [proof])
            self.assertEqual(len(item(r, pid)["history"]), 1)
            middle = r.coverage("result", "job", now+491, now+491, [proof])
            negative = result(r, pid)
            self.assertEqual(negative["status"], "contradicted")
            self.assertEqual(negative["reason"], "confirmed_absence")
            self.assertEqual(negative["evidence"], [first, middle, last])
            self.assertAlmostEqual(negative["brier"], .64)
            occurrence = str(uuid.uuid4())
            self.clock.advance(54)
            seen = r.signal("result", "job", "done", occurred_at=now+120, instance=occurrence)
            again = r.signal("result", "job", "done", occurred_at=now+120, instance=occurrence)
            self.assertEqual(seen, again)
            with self.assertRaisesRegex(Rejected, "instance_reused"):
                r.signal("result", "job", "different", instance=occurrence)
            self.assertEqual(result(r, pid)["previous"], negative["id"])
            self.assertEqual(result(r, pid)["evidence"], [seen])
            self.assertEqual([x["status"] for x in item(r, pid)["history"]],
                             ["expired_unobserved", "contradicted", "verified"])
            self.assertAlmostEqual(result(r, pid)["brier"], .04)
            self.assertEqual(value(r.db, "SELECT count(*) FROM issues WHERE subject=? AND status='open'",
                                   (pid,)), 0)
            self.clock.advance(31000)
            r.signal("result", "remote", "yes", occurred_at=now+750)
            self.assertEqual(result(r, missed)["status"], "expired_unobserved")
            self.assertEqual(item(r, missed)["excluded"][-1]["reason"], "after_grace")
            metrics = predict.report(r.db)["metrics"]["event/v1/binary"]
            self.assertEqual((metrics["coverage"], metrics["n"]), (.5, 1))
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T06_observation_order_conditions_and_multi_category(self):
        with self.open() as r:
            now = self.clock()
            action = self.native.append("action", source="monolith", content="start")
            define(r, "on")
            switch = atom("on", "chamber")
            yes = r.report(switch, self.root, "source", "present")
            pid = r.propose("register", dict(target=event(), horizon_ms=1000,
                                             outcomes=["cold", "warm", "hot"], probabilities=[.1, .9, 0],
                                             condition_refs=[aid(switch), action]))
            missing = forecast(r, event("other", value="ok"), condition_refs=[aid(switch)])
            self.clock.advance(20)
            r.signal("result", "job", "hot")
            self.assertEqual(result(r, pid)["status"], "contradicted")
            self.assertAlmostEqual(result(r, pid)["brier"], 1.82)
            self.assertAlmostEqual(result(r, pid)["surprise"], -math.log(1e-6))
            self.clock.advance(300)
            r.report(switch, self.root, "source", "turned off", polarity=False, withdraw=[yes])
            r.signal("result", "other", "ok")
            r.signal("result", "job", "warm", occurred_at=now + 5)
            self.assertEqual(result(r, pid)["status"], "verified")
            self.assertAlmostEqual(result(r, pid)["brier"], .02)
            self.clock.advance(1000)
            r.tick()
            self.assertEqual(result(r, missing)["status"], "inapplicable")
            self.assertEqual(result(r, missing)["conditions"][0]["state"], "refuted")
            self.assertEqual(len(item(r, pid)["history"]), 2)
            self.assertEqual(list(predict.report(r.db)["metrics"]), ["event/v1/multiclass"])
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T07_hypothesis_and_actual_child_not_root_measurements(self):
        child, fork = self.fork("real")
        step = self.child_step(child, "event")
        with self.open() as r:
            r.bind(fork, "actual")
            pred = forecast(r, event(value="found"))
            self.clock.advance(10)
            hypothetical = r.propose("imagine", {"hypothesis": "Would have found it."}, [pred])
            r.signal("result", "job", "found", [step], branch=child)
            with self.assertRaises(Rejected):
                r.signal("result", "job", "found", [hypothetical])
            self.clock.advance(2000)
            r.tick()
            self.assertEqual(result(r, pred)["status"], "expired_unobserved")
            found = atom("event.occurred", "result", "job", "found")
            self.assertEqual(status(r, found, at=self.clock()-2000), "unknown")
            self.assertEqual(status(r, dict(found, scope="child:" + child), at=self.clock()-2000),
                             "supported")
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T12_sandbox_exclusions_and_unknown_coverage(self):
        unrelated = self.native.work / "other.json"
        unrelated.write_text('{"visible":"unrelated-synthetic-data"}')
        (self.area / "sym").symlink_to(unrelated)
        (self.area / "parent").symlink_to(self.native.work)
        os.link(unrelated, self.area / "hardlink")
        os.mkfifo(self.area / "fifo")
        with self.open() as r:
            for path in ("/etc/passwd", ".", "..", "../other.json", ".private", "a/../b", "/",
                         "file:thing", "item;false", "a//b", "id_ed25519", "auth.json", "file.pem"):
                with self.assertRaises(Rejected):
                    r.probe(path)
                with self.assertRaises(Rejected):
                    forecast(r, file(path))
            for path in ("sym", "parent/other.json", "hardlink", "fifo"):
                sample = r.probe(path, "visible")
                self.assertEqual(value(r.db, "SELECT covered FROM observations WHERE id=?", (sample,)), 0)
            self.assertNotIn("unrelated-synthetic-data", self.native.log.read_text())
            p = forecast(r, file("sym"), prob=0)
            self.clock.advance(100)
            r.probe("sym")
            self.clock.advance(1200)
            r.tick()
            self.assertEqual(result(r, p)["status"], "expired_unobserved")
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])
