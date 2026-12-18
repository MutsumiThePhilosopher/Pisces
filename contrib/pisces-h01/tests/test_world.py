import json
import uuid

from support import Case
from pisces_h01 import belief, world
from pisces_h01.codec import Rejected
from pisces_h01.runtime import replay
from pisces_h01.store import rows, state_digest, value


def atom(pred, *args, **kw):
    return dict(predicate=pred, args=list(args), **kw)


def aid(prop):
    return world.atom_id(world.atom(prop))


def status(r, prop, **kw):
    return belief.query(r.db, dict(prop=prop, **kw))["status"]


def define(r, *names):
    for pred in names:
        r.propose("predicate", dict(name=pred, types=["text"]))


def arrow(r, source, target, *, version=1, **kw):
    x = {"var": "x"}
    return r.rule(dict(id="from." + source + "." + target, version=version,
                       body=[atom(source, x)], head=atom(target, x, **kw), reason="relation"))


class World(Case):
    def test_T03_nary_version_alias_reversible_mapping_and_hypotheses(self):
        unregistered = atom("novel.meaning", {"entity": "oak"}, 51, True, "blue")
        with self.open() as r:
            self.assertEqual(status(r, unregistered), "unknown")
            with self.assertRaisesRegex(Rejected, "unregistered_predicate"):
                r.propose("claim", {"prop": unregistered, "reason": "guess"})
            for obj in ["oak", "other", "third"]:
                r.propose("entity", dict(id=obj, kind="new-kind", label="similar"))
                r.propose("alias", dict(alias="tree", entity=obj, namespace="local", valid_to=100))
            self.assertEqual(len(world.entity_query(r.db, dict(alias="tree", namespace="local", at=1))), 3)
            self.assertFalse(world.entity_query(r.db, dict(alias="tree", namespace="local", at=100)))
            edge = r.mapping(dict(source="oak", target="other", reason="tentative"))
            self.assertEqual(world.resolve(r.db, "oak"), ["oak", "other"])
            with self.assertRaisesRegex(Rejected, "cycle"):
                r.mapping(dict(source="other", target="oak", reason="cycle"))
            r.mapping(dict(undo=edge, reason="mistaken"))
            self.assertEqual(world.resolve(r.db, "oak"), ["oak"])
            self.assertEqual(world.entity_query(r.db, {"entity": "oak"})["history"][0]["active"], 0)
            spec = dict(name="novel.meaning", types=["entity", "integer", "boolean", "text"])
            r.propose("predicate", spec)
            with self.assertRaisesRegex(Rejected, "predicate_version"):
                r.propose("predicate", spec)
            r.propose("predicate", dict(spec, version=2))
            with self.assertRaisesRegex(Rejected, "argument_type"):
                r.propose("claim", {"prop": dict(unregistered, args=[{"entity": "oak"}, True, 1, "x"]),
                                     "reason": "bool is not int"})
            guess = r.propose("claim", {"prop": unregistered, "reason": "not observed"})
            self.assertEqual(status(r, unregistered), "unknown")
            detail = belief.explain(r.db, aid(unregistered))["nodes"][aid(unregistered)]
            self.assertEqual(detail["evidence"][0]["class"], "hypothesis")
            r.propose("withdraw", {"withdraw": [guess], "reason": "unsupported"})
            r.report(unregistered, self.root, "catalogue", "a document", source_class="document_claim")
            self.assertEqual(status(r, unregistered), "supported")
            self.assertEqual(status(r, dict(unregistered, version=2)), "unknown")
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T04_independent_chains_cycle_contraction_and_model_dependency(self):
        subject = "s" + uuid.uuid4().hex[:6]
        a, b, c, d, e = [atom(t, subject) for t in "abcde"]
        with self.open() as r:
            define(r, *"abcde")
            arrow(r, "a", "c")
            arrow(r, "b", "c")
            arrow(r, "c", "d")
            arrow(r, "d", "c")
            first = r.report(a, self.root, "sensor1", "testimony")
            other = r.report(b, self.root, "sensor2", "independent")
            repeat = r.report(a, self.root, "sensor1", "same witness quoted again")
            self.assertEqual([status(r, p) for p in (c, d)], ["supported", "supported"])
            chain = belief.explain(r.db, aid(d))
            self.assertEqual(set(chain["nodes"]), {aid(p) for p in (a, b, c, d)})
            self.assertEqual(chain["nodes"][aid(d)]["summary"]["positive_origin"]["weight"], 1.2)
            self.assertEqual(len(chain["nodes"][aid(c)]["justifications"]), 3)
            inferred = r.propose("claim", dict(prop=e, reason="supported inference", grounds=[aid(d)]))
            self.assertEqual(status(r, e), "supported")
            origin = belief.explain(r.db, aid(e))["nodes"][aid(e)]["summary"]["positive_origin"]
            self.assertTrue(origin["model_limited"])
            self.assertEqual(origin["weight"], .6)
            for measured in (atom("event.occurred", "tag", "subject", "ready"),
                             atom("file.exists", "inferred"), atom("resource.value", "free_bytes", 12)):
                with self.assertRaisesRegex(Rejected, "observation_or_attestation_required"):
                    r.propose("claim", dict(prop=measured, reason="forged", grounds=[aid(a)]))
            with self.assertRaisesRegex(Rejected, "not_own_support"):
                r.propose("withdraw", dict(withdraw=[first], reason="would erase report"))
            r.contract([first, repeat], "no longer applicable")
            self.assertEqual([status(r, p) for p in (a, c, d, e)],
                             ["unknown", "supported", "supported", "supported"])
            self.assertEqual(belief.explain(r.db, aid(d))["nodes"][aid(d)]["summary"]["positive"], [other])
            r.contract([other], "last support withdrawn")
            self.assertEqual([status(r, p) for p in (a, b, c, d, e)], ["unknown"] * 5)
            self.assertEqual(value(r.db, "SELECT count(*) FROM justifications WHERE active"), 0)
            self.assertEqual(value(r.db, "SELECT active FROM evidence WHERE id=?", (inferred,)), 1)
            r.report(a, self.root, "sensor3", "new witness")
            self.assertEqual(status(r, e), "supported")
            r.propose("revise", dict(prop=e, polarity=False, reason="reconsider",
                                     withdraw=[inferred], grounds=[aid(a)]))
            self.assertEqual(status(r, e), "refuted")
            r.rule(dict(id="from.a.c", version=1, withdraw=True, reason="outdated"))
            self.assertEqual(status(r, d), "unknown")
            arrow(r, "a", "c", version=2)
            path = belief.explain(r.db, aid(c))["nodes"][aid(c)]
            self.assertTrue(any(j["version"] == 2 and j["active"] for j in path["justifications"]))
            self.assertGreaterEqual(len(path["history"]), 6)
            self.assertEqual(path["history"][-1]["current"]["status"], "supported")
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T04_dated_chain_after_retraction_and_new_support(self):
        x = {"var": "x"}
        with self.open() as r:
            define(r, "source", "other", "joint", "linked")
            r.rule(dict(id="intersection", version=1, reason="both premises hold",
                        body=[atom("source", x), atom("other", x)], head=atom("joint", x)))
            arrow(r, "joint", "linked")
            wide = atom("source", "name", valid_from=10, valid_to=100)
            left = atom("other", "name", valid_from=20, valid_to=30)
            right = dict(left, valid_from=40, valid_to=70)
            joined = atom("linked", "name")
            r.report(wide, self.root, "a", "source")
            one = r.report(left, self.root, "b", "at left")
            r.report(right, self.root, "b", "at right")
            r.contract([one], "superseded")
            self.assertEqual(status(r, joined, at=29), "unknown")
            self.assertEqual(status(r, joined, at=46), "supported")
            r.report(left, self.root, "c", "re-established")
            self.assertEqual(status(r, joined, at=29), "supported")
            self.assertEqual(status(r, joined, at=46), "supported")
            self.assertEqual(status(r, joined, at=30), "unknown")
            restored = belief.explain(r.db, aid(dict(left, predicate="linked")))
            self.assertEqual([x["current"]["status"] for x in restored["nodes"][restored["atom"]]["history"]],
                             ["supported", "unknown", "supported"])
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T04_conflict_overlap_perspective_exclusive_and_explicit_negative(self):
        a = atom("p", "v")
        old, new = dict(a, valid_to=20), dict(a, valid_from=20)
        overlap = dict(a, valid_from=18, valid_to=22)
        other = dict(old, perspective="visitor")
        with self.open() as r:
            define(r, "p", "q")
            arrow(r, "p", "q", polarity=False)
            r.report(old, self.root, "left", "old")
            r.report(new, self.root, "right", "new", polarity=False)
            r.report(other, self.root, "visitor", "different speaker", polarity=False)
            self.assertEqual([status(r, p) for p in (old, new, other)],
                             ["supported", "refuted", "refuted"])
            self.assertEqual(status(r, atom("q", "v"), at=10), "refuted")
            self.assertEqual(status(r, atom("q", "v"), at=20), "unknown")
            conflict = r.report(overlap, self.root, "third", "report", polarity=False)
            self.assertEqual(status(r, old), "contested")
            self.assertEqual([status(r, a, at=t) for t in (17, 18, 19, 20)],
                             ["supported", "contested", "contested", "refuted"])
            self.assertEqual(value(r.db, "SELECT count(*) FROM issues WHERE status='open'"), 2)
            r.contract([conflict], "withdraw conflict")
            self.assertEqual(status(r, old), "supported")
            self.assertEqual(value(r.db, "SELECT count(*) FROM issues WHERE status='open'"), 0)
            r.propose("predicate", dict(name="color", types=["text", "text"], policy="exclusive_last"))
            one, two = atom("color", "mark", "gold"), atom("color", "mark", "cyan")
            r.report(one, self.root, "x", "color seen")
            initial = r.report(two, self.root, "y", "color seen")
            self.assertEqual([status(r, p) for p in (one, two)], ["contested"] * 2)
            r.report(one, self.root, "y", "corrected", withdraw=[initial])
            self.assertEqual(status(r, one), "supported")
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T04_temporal_rule_intersection_and_unsafe_rule(self):
        x, y, z = ({"entity": i} for i in "xyz")
        with self.open() as r:
            for i in "xyz":
                r.propose("entity", dict(id=i, kind="class", label=i))
            r.report(atom("object.is_a", x, y, valid_to=32), self.root, "s1", "object")
            r.report(atom("class.subclass", y, z, valid_from=21), self.root, "s2", "category")
            result = atom("object.is_a", x, z)
            self.assertEqual([status(r, result, at=t) for t in (20, 21, 31, 32)],
                             ["unknown", "supported", "supported", "unknown"])
            with self.assertRaisesRegex(Rejected, "unbound_head"):
                r.rule(dict(id="bad", version=1, reason="unsafe",
                            body=[atom("object.is_a", x, y)],
                            head=atom("object.is_a", x, {"var": "unbound"})))
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])


class Limited(Case):
    settings = {"rule_work_limit": 1}

    def test_T04_bounded_incomplete_and_replay_under_changed_settings(self):
        with self.open() as r:
            define(r, "p", "q")
            arrow(r, "p", "q")
            arrow(r, "q", "p")
            r.report(atom("p", "x"), self.root, "reporter", "source")
            self.assertTrue(value(r.db, "SELECT incomplete FROM beliefs"))
            self.assertEqual(value(r.db, "SELECT kind FROM issues"), "incomplete")
            self.assertEqual(status(r, atom("q", "x")), "unknown")
            self.control.cfg["rule_work_limit"] = 100
            self.assertEqual(replay(self.control)["digest"], state_digest(r.db))
