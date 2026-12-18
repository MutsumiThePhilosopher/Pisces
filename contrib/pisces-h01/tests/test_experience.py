import json
from support import Case
from test_world import atom, status, aid, define
from pisces_h01 import experience
from pisces_h01.codec import Rejected
from pisces_h01.runtime import replay
from pisces_h01.store import rows, value, state_digest


class Experience(Case):
    def inbound(self, account, message):
        self.native.call("chat", "send", "--from", account, "--to", self.native.name, data=message)
        return self.native.rows("message")[-1]["step_id"]

    def test_T03_account_message_person_and_report_are_distinct(self):
        story = self.inbound("sam", "I live near the coast.")
        with self.open() as r:
            with self.assertRaisesRegex(Rejected, "unattested"):
                r.propose("episode", dict(steps=[story], topics=["coast"]))
            with self.assertRaisesRegex(Rejected, "message_origin"):
                r.attest(story, "local", "else")
            r.attest(story, "local", "sam")
            sam = experience.account_id("local", "sam")
            msg = "msg:" + story
            who = "hypothesis.1"
            r.propose("entity", dict(id=who, kind="person_hypothesis", label="sam"))
            with self.assertRaises(Rejected):
                r.propose("entity", dict(id="substitute", kind="account", label="sam"))
            with self.assertRaisesRegex(Rejected, "mapping_kind"):
                r.mapping(dict(source=sam, target=who, reason="similar label"))
            r.propose("relation", dict(message=story, kind="referent", value=who))
            link = atom("possibly_refers_to", {"entity": sam}, {"entity": who})
            self.assertEqual(status(r, link), "unknown")
            received = value(r.db, "SELECT received FROM messages WHERE step=?", (story,))
            sent = atom("account.sent", {"entity": sam}, {"entity": msg})
            self.assertEqual(status(r, sent, at=received), "supported")
            r.propose("predicate", dict(name="lives.near", types=["entity", "text"]))
            location = atom("lives.near", {"entity": who}, "coast")
            self.assertEqual(status(r, location), "unknown")
            report = dict(message=story, kind="report", prop=location)
            with self.assertRaises(Rejected):
                r.propose("relation", report)
            r.statement(report)
            self.assertEqual(status(r, location), "supported")
            evidence = rows(r.db, "SELECT ref_step,class FROM evidence WHERE atom=?", (aid(location),))
            self.assertEqual(evidence, [dict(ref_step=story, **{"class": "external_report"})])
            claims = atom("message.claims", {"entity": msg}, aid(location))
            self.assertEqual(status(r, claims), "supported")
            self.assertEqual(set(x["kind"] for x in rows(r.db, "SELECT kind FROM entities")),
                             {"person_hypothesis", "message", "account"})
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T10_original_links_belief_then_and_later(self):
        msg = self.inbound("guest", "Remember the violet inlet.")
        thought = self.native.append("thought", source="monolith", content="Compare the inlet levels.")
        with self.open() as r:
            r.attest(msg, "test", "guest")
            define(r, "tide")
            a = atom("tide", "high")
            old = r.report(a, msg, "observer", "uncertain report")
            with self.assertRaisesRegex(Rejected, "future_belief"):
                r.propose("episode", dict(steps=[msg], topics=["inlet"], belief_refs=[aid(a)]))
            action = self.native.append("action", source="monolith", content="inspect tide")
            first = r.propose("episode", dict(steps=[action, msg, thought], goals=[thought],
                                              topics=["inlet", "tides"], belief_refs=[aid(a)]))
            self.clock.advance(500)
            r.report(a, self.root, "observer", "correction", polarity=False, withdraw=[old])
            later = self.native.append("thought", source="monolith", content="Maybe the tide receded.")
            other = r.propose("episode", dict(steps=[later], topics=["water"], links=[first]))
            lookup = dict(step=msg, original=True)
            data, = experience.episodes(r.db, lookup, original=r.store.adapter.original)
            self.assertEqual(data["original"][0]["content"], "Remember the violet inlet.")
            self.assertEqual(data["steps"], [msg, thought, action])
            self.assertGreaterEqual(data["ended"], data["started"])
            self.assertEqual(data["goals"], [thought])
            self.assertEqual(data["later_links"], [other])
            self.assertEqual(data["basis"][0]["then"], "supported")
            self.assertEqual(data["basis"][0]["later"][-1]["status"], "refuted")
            self.assertEqual(data["source"], "model_proposal")
            account = experience.account_id("test", "guest")
            self.assertEqual(data["participants"], [account])
            self.assertEqual(experience.relations(r.db, account)["shared_episodes"], [first])
            self.assertEqual(experience.episodes(r.db, dict(topic="water"))[0]["linked"], [first])
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])

    def test_T10_withdrawal_contact_and_revocation(self):
        one = self.inbound("guest", "Prefer short answers. I will check it.")
        two = self.inbound("guest", "I withdraw that preference. No contact.")
        other = self.inbound("another", "Different account.")
        with self.open() as r:
            for sid in (one, two):
                r.attest(sid, "local", "guest")
            r.attest(other, "local", "another")
            account = experience.account_id("local", "guest")
            pref = dict(message=one, kind="preference", value="short answers")
            with self.assertRaisesRegex(Rejected, "not_explicit"):
                r.statement(dict(pref, value="frequent questions"))
            conjecture = r.propose("relation", dict(pref, value="frequent questions"))
            explicit = r.statement(pref)
            r.statement(dict(message=one, kind="commitment", value="I will check it."))
            r.propose("relation", dict(message=one, kind="unknown", value="time zone"))
            r.propose("episode", dict(steps=[one, two], topics=["the exchange"]))
            revoke = dict(message=two, kind="withdraw", withdraw=explicit)
            with self.assertRaisesRegex(Rejected, "withdraw_denied"):
                r.propose("relation", revoke)
            with self.assertRaisesRegex(Rejected, "withdraw_denied"):
                r.statement(dict(revoke, message=other))
            r.statement(revoke)
            entries = {e["id"]: e for e in experience.relations(r.db, account)["entries"]}
            self.assertEqual(entries[conjecture]["source"], "hypothesis")
            self.assertEqual(entries[explicit]["active"], 0)
            self.assertEqual(entries[explicit]["source"], "explicit_statement")
            rights = dict(account=account, visible=True, contact=False, reason="no contact")
            with self.assertRaises(Rejected):
                r.propose("relation", rights)
            r.authority(rights)
            self.assertFalse(experience.relations(r.db, account)["contact"])
            self.assertFalse(experience.relations(r.db, account)["external_delivery"])
            r.authority(dict(rights, visible=False, reason="revoke"))
            self.assertTrue(experience.quarantined(r.db))
            with self.assertRaisesRegex(Rejected, "quarantined"):
                experience.episodes(r.db, dict(step=one, original=True), original=r.store.adapter.original)
            with self.assertRaisesRegex(Rejected, "account_access"):
                experience.relations(r.db, account)
            with self.assertRaisesRegex(Rejected, "quarantined"):
                r.propose("imagine", {"hypothesis": "continue"})
            self.assertFalse(value(r.db, "SELECT 1 FROM evidence WHERE access_scope=? AND active", (account,)))
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])
        self.assertEqual(len(self.native.rows("message")), 3)
        self.assertFalse(self.native.rows("delivery"))
