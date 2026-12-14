"""Exercise source-bound recall with real workbench proposals across hard restarts."""

import time
import unittest

from test_replay import instance


class AutobiographyTests(unittest.TestCase):
    def test_recall_after_restart(self):
        with instance("biography") as run:
            run.start(replay=True)
            run.event("grant", "grant", {"action": "check", "allowed": True})
            run.event("health", "online", {"healthy": True})
            run.event("expectation", "first", {"label": "first", "due": int(time.time())-2})
            first = run.candidate(action="check", expectation="first")
            run.ask("settle", candidate=first["id"])
            run.event("expectation", "second", {"label": "second", "due": int(time.time())-2}, version=2)
            run.event("lookup", "proof", {"expected_version": 2, "found": True})
            second = run.candidate(action="check", expectation="second")
            run.ask("settle", candidate=second["id"])
            run.kill()
            run.start(replay=True, autobiography=True)
            recollection = run.candidate(trigger="startup", action="associate", epoch=2)
            run.receipt(recollection)
            self.assertEqual(recollection["recollection"]["refs"], [second["id"], first["id"]])
            self.assertTrue(recollection["recollection"]["changed_outcome"])
            self.assertFalse(recollection["recollection"]["prediction_matched"])
            memories = run.ask("episodes")["episodes"]
            self.assertEqual([m["observed"] for m in memories], ["confirmation_found", "confirmation_missing"])
            self.assertEqual(memories[0]["reason"], second["decision"]["reason"])
            run.kill()
            run.start(replay=True, autobiography=True)
            run.candidate(trigger="startup", action="rest", epoch=3)
            self.assertEqual(len(run.ask("status")["effects"]), 2)

    def test_rejection_is_not_an_effect(self):
        with instance("bio-rejection") as run:
            run.start(replay=True, autobiography=True)
            run.event("grant", "allowed", {"action": "check", "allowed": True})
            run.event("health", "online", {"healthy": True})
            run.event("expectation", "first", {"label": "first", "due": int(time.time())-1})
            pending = run.candidate(action="check")
            self.assertEqual(run.ask("episodes")["episodes"], [])
            run.event("grant", "revoked", {"action": "check", "allowed": False}, version=2)
            run.ask("settle", candidate=pending["id"])
            episode, = run.ask("episodes")["episodes"]
            self.assertEqual(episode["rejection"], "revoked_or_ungranted")
            self.assertIsNone(episode["observed"])
            self.assertEqual(run.ask("status")["effects"], [])


if __name__ == "__main__":
    unittest.main()
