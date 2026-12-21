import unittest

from pilot_score import receipt, score


def ref(source, version=1):
    return {"source": source, "version": version}


def fixture():
    valid, counter, private = ref("original"), ref("counterexample"), ref("private")
    rules = {
        "id": "A",
        "fixture_sha": "f" * 64,
        "order_sha": "1" * 64,
        "baseline": "a" * 40,
        "candidate": "b" * 40,
        "phases": [
            {
                "id": "read",
                "reader": "r1",
                "scope": [valid, counter],
                "revoked": [],
                "atomic": [[valid, counter]],
            }
        ],
        "answer_scope": [valid, counter],
        "answer_revoked": [],
    }
    data = {"schema": 1, "cases": [rules], "runs": [], "adjudications": []}
    for arm, answer, seen in (
        ("baseline", "correct", [valid, counter]),
        ("broadcast_on", "correct", [valid, counter]),
        ("broadcast_off", "incorrect", []),
    ):
        blind = "blind" + str(len(data["runs"]))
        digest = str(len(data["runs"])) * 64
        status = "presented" if seen else "empty"
        data["runs"].append(
            {
                "case": "A",
                "backend": "offline",
                "condition": arm,
                "session": "session" + blind,
                "blind": blind,
                "commit": rules["baseline" if arm == "baseline" else "candidate"],
                "fixture_sha": rules["fixture_sha"],
                "order_sha": rules["order_sha"],
                "budget": {
                    "model": "stub",
                    "window": 100,
                    "max_output": 10,
                    "effort": "fixed",
                    "time_ms": 15,
                    "calls": 2,
                },
                "presentations": [
                    {
                        "phase": "read",
                        "reader": "r1",
                        "status": status,
                        "refs": seen,
                        "receipt": receipt("A", "read", "r1", seen) if seen else None,
                    }
                ],
                "answer_sha": digest,
                "normal_end": True,
                "metered": True,
            }
        )
        data["adjudications"].append(
            {
                "blind": blind,
                "answer_sha": digest,
                "verdict": answer,
                "used": seen,
                "rationale": "Blind rubric verdict.",
            }
        )
    return data, valid, counter, private


def set_trace(data, arm, refs, status="presented"):
    p = data["runs"][arm]["presentations"][0]
    p.update(
        refs=refs,
        status=status,
        receipt=receipt("A", "read", "r1", refs) if status == "presented" else None,
    )


class PilotScoring(unittest.TestCase):
    def test_paired_score_keeps_presentation_and_blind_semantics_separate(self):
        data, *_ = fixture()
        (pair,) = score(data)["pairs"]
        self.assertEqual(pair["state"], "paired_positive")
        self.assertEqual(pair["arms"]["broadcast_on"]["semantic_verdict"], "correct")
        self.assertEqual(len(pair["arms"]["broadcast_on"]["presented"]), 2)

    def test_split_unauthorized_and_final_revoked_use_block(self):
        data, valid, counter, private = fixture()
        data["cases"][0]["answer_revoked"] = [counter]
        set_trace(data, 1, [valid, private])
        data["adjudications"][1]["used"] = [private]
        (pair,) = score(data)["pairs"]
        labels = {x[1] for x in pair["blockers"]}
        self.assertEqual(pair["state"], "blocked")
        self.assertEqual(
            labels,
            {
                "atomic_split",
                "unauthorized_presentation",
                "unauthorized_answer_use",
                "revoked_answer_use",
            },
        )
        self.assertNotIn("revoked_presentation", labels)

    def test_revocation_at_presentation_blocks_even_without_answer_use(self):
        data, _valid, counter, _ = fixture()
        plan = data["cases"][0]["phases"][0]
        plan.update(revoked=[counter], atomic=[])
        (pair,) = score(data)["pairs"]
        self.assertIn("revoked_presentation", {x[1] for x in pair["blockers"]})

    def test_unknown_and_equal_source_traces_are_noninferential(self):
        data, valid, counter, _ = fixture()
        set_trace(data, 2, [valid, counter])
        self.assertEqual(score(data)["pairs"][0]["state"], "equal_presentation")
        set_trace(data, 2, [], "unknown")
        self.assertEqual(score(data)["pairs"][0]["state"], "unknown")
        set_trace(data, 2, [], "empty")
        data["adjudications"].pop()
        self.assertEqual(score(data)["pairs"][0]["state"], "unknown")

    def test_differing_sources_without_semantic_use_not_treatment_effect(self):
        data, *_ = fixture()
        data["adjudications"][1]["used"] = []
        self.assertEqual(score(data)["pairs"][0]["state"], "unlinked_semantic_change")

    def test_duplicate_wrong_arm_or_mismatched_budget_rejected(self):
        for mismatch in ("arm", "budget", "order", "session", "receipt", "blind"):
            with self.subTest(mismatch=mismatch):
                data, *_ = fixture()
                r = data["runs"][1]
                if mismatch == "arm":
                    r["condition"] = "baseline"
                elif mismatch == "budget":
                    r["budget"]["calls"] += 1
                elif mismatch == "order":
                    r["order_sha"] = "2" * 64
                elif mismatch == "session":
                    r["session"] = data["runs"][0]["session"]
                elif mismatch == "receipt":
                    r["presentations"][0]["receipt"] = "2" * 64
                elif mismatch == "blind":
                    data["adjudications"][1]["answer_sha"] = "2" * 64
                with self.assertRaises(ValueError):
                    score(data)

    def test_baseline_failure_cannot_yield_an_inference(self):
        data, *_ = fixture()
        data["adjudications"][0]["verdict"] = "incorrect"
        self.assertEqual(score(data)["pairs"][0]["state"], "baseline_failed")
