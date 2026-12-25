"""Run native Care R6 source and effect controls on a separately pinned checkout."""
from hashlib import sha256
import json
import os
from pathlib import Path

from experiments.care_c021.contracts import Episode
from experiments.care_c021.utility import Feedback
from experiments.care_loop.compose import propose
from experiments.care_loop.contracts import Opportunity
from experiments.care_loop.goal_settlement import GoalReceipt, project
from experiments.care_loop.inquiry import propose_inquiry
from experiments.care_loop.intervention import Authority, Fixture, GoalCheck
from experiments.care_loop.native_projection import SOURCE, BoundSample, TypedSample, encode_sample, select_with_native
from experiments.care_loop.pilot import Affordance, pulse
from experiments.care_loop.test_native_care_effect import NativeCareEffect, SCOPE, SUBJECT
from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay


WORLDS = {
    "ask": ("answered", "silent", "declined_answer", "stale_field", "conflicting_field", "missing_readback"),
    "help": ("draft_report", "draft_outline", "draft_recap", "draft_schedule", "draft_review", "draft_inventory"),
    "quiet": ("completed", "refused", "expired", "wrong_premise", "withdrawn", "no_authority"),
}
FIELDS = ("format", "day", "window", "channel", "version", "language")
STRATEGIES = ("care", "rule", "response_only")


class LocalFileFixture(Fixture):
    def __init__(self, path, *args, **options):
        super().__init__(*args, **options)
        self.path = path

    def _execute(self, action_id, operation, args):
        result = super()._execute(action_id, operation, args)
        effect = self.effects[-1]
        document = dict(kind=effect.operation, key=effect.key, content=effect.content)
        if operation == "ask_user":
            message = self.messages[-1]
            document.update(question=message.question, channel=message.channel, declined=message.declined)
        with self.path.open("x", encoding="utf-8") as stream:
            stream.write(canonical({"effect": canonical(document)}) + "\n")
        return result


class MatchedCare(NativeCareEffect):
    def exercise(self, cluster, name, index):
        goal = f"care-{name}"
        field = FIELDS[index]
        value_a, value_b = f"v{index % 5}", f"v{(index + 1) % 5}"
        draft_text = f"Isolated draft for {name} using the verified {field}."
        qkey = "q-" + sha256(field.encode()).hexdigest()[:24]
        question = f"Could you clarify the current value of {field}?"
        ask = Affordance(goal, "ask_user", (("key", qkey), ("question", question), ("channel", "synthetic_inbox")),
                         "verified answer", .5)
        draft = Affordance(goal, "prepare_draft", (("key", "note"), ("text", draft_text)), "proposed draft", 1.0)
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()

        async def run(journal, inbox, thread):
            bindings = []

            async def bind(key, value, segment, *, phase="final", revision=1, coverage="covered", ttl=None):
                self.clock.advance(1)
                sample = TypedSample(SUBJECT, SCOPE, key, value, valid_until=None if ttl is None else self.clock()+ttl)
                observation = Observation(SOURCE, segment, revision, self.clock(), encode_sample(sample),
                                          "synthetic", phase=phase, coverage=coverage, threads=(thread,))
                await inbox.receive(observation)
                ref = journal.get("inbox", observation.id, required=True).ref
                bindings.append(BoundSample(ref, sample))
                return ref

            for first in range(5):
                for second in range(5):
                    await bind(f"history-{first}-{second}", canonical([f"v{first}", f"v{second}", first != second]),
                               f"history.{first}.{second}")
            choices = [[["a", value_a]], [["a", value_a], [field, value_b]]]
            for n, facts in enumerate((choices[0], choices[0], choices[1], choices[1])):
                await bind(f"feedback-{n}", canonical(facts), f"feedback.{n}")
            goal_ref = await bind("goal", goal, "goal", ttl=10 if name == "expired" else None)
            await bind("a", value_a, "observed.a")
            if cluster == "ask":
                if name == "conflicting_field":
                    await bind(field, value_a, "observed.first")
                    await bind(field, value_b, "observed.second")
                elif name == "stale_field":
                    await bind(field, value_a, "observed.stale", ttl=10)
                else:
                    await bind(field, None, "observed.missing", coverage="missing" if name == "missing_readback" else "covered")
            else:
                await bind(field, value_a if name == "wrong_premise" else value_b, "observed.current")
            if name == "withdrawn":
                await bind("goal", goal, "goal", revision=2, phase="deleted", coverage="missing")
            self.clock.advance(15)
            prior_probe, receipt_id = None, None
            if name == "completed":
                artifact = folder / "already-done.json"
                artifact.write_text(canonical({"draft": draft_text}) + "\n")
                with self.open() as runtime:
                    prior_probe = runtime.probe(artifact.name, "draft")
                    signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, prior_probe))
                    self.assertEqual(signed["payload"]["detail"]["value"], draft_text)
                receipt_id = await bind("goal-outcome", prior_probe, "completed.readback")

            authority = Authority(SCOPE, frozenset(item.ref for item in bindings),
                                  frozenset() if name == "no_authority" else frozenset({"ask_user", "prepare_draft"}),
                                  frozenset({goal}), 2.0, frozenset({goal}) if name == "refused" else frozenset(),
                                  frozenset({"synthetic_inbox"}), question_cap=1)
            native = self.read(thread, bindings, authority)
            self.assertEqual(native.frontier, journal.frontier)
            inputs, history, feedback = [], [], []
            for row in native.snapshot.visible_events:
                if row.key.startswith("history-"):
                    a, b, obstacle = json.loads(row.value)
                    history.append(Episode(row.ref, SCOPE, (("a", a), (field,b)), goal, obstacle))
                elif row.key.startswith("feedback-"):
                    feedback.append(Feedback(row.ref, SCOPE, goal, tuple(map(tuple, json.loads(row.value))), True))
                elif row.key in ("goal", "a", field):
                    inputs.append(row)
            beliefs = {row.key: row for row in native.snapshot.beliefs}
            response = None if name == "silent" else value_b
            checks = {}
            if cluster == "ask":
                checks[goal] = GoalCheck("ask_user", qkey, value_b, question)
            elif cluster == "help":
                checks[goal] = GoalCheck("prepare_draft", "note", draft_text)
            proposal_args = dict(subject=SUBJECT, scope=SCOPE, now=self.clock(), goal_key="goal", allowed_refs=native.allowed_refs)
            candidate = propose_inquiry(inputs, history, feedback, **proposal_args)
            prepared = propose(inputs, history, feedback, engine="partition", **proposal_args)
            if candidate:
                proposal, offer = candidate.opportunity, candidate.offer
            else:
                proposal, offer = prepared.opportunity, draft
            rule_goal = beliefs.get("goal")
            rule_field = beliefs.get(field)
            rule_opportunity = None
            rule_offer = draft if rule_field and rule_field.status == "known" else ask
            if rule_goal and rule_goal.status == "known":
                rule_refs = tuple(dict.fromkeys(ref for row in inputs for ref in (row.ref,)))
                rule_opportunity = Opportunity(f"rule-{goal}", SUBJECT, SCOPE, goal, rule_refs,
                                               .8, .4, .7, .8, self.clock())

            choices = ((proposal, (offer,)), (rule_opportunity, (rule_offer,)), (None, ()))
            for strategy, (opportunity, offers) in zip(STRATEGIES, choices, strict=True):
                path = folder / f"{strategy}.json"
                fixture = LocalFileFixture(path, SCOPE, {}, checks, responses={qkey: response},
                                           refusals=frozenset({qkey}) if name == "declined_answer" else frozenset())
                concern_log, action_log, decisions = [], [], []
                receipts = () if receipt_id is None else (
                    GoalReceipt(receipt_id, self.clock(), SCOPE, SUBJECT, goal,
                                "independent_outcome", "completed", True, (goal_ref,)),)

                def select(concerns, **options):
                    if receipts:
                        settlement = project(concern_log, receipts, scope=SCOPE, now=self.clock(),
                                             admitted_receipts={receipt_id}, allowed_refs=native.allowed_refs)
                        concerns = settlement.eligible
                    live, board = select_with_native(self.control, bindings=bindings, subject=SUBJECT,
                                                    scope=SCOPE, thread=thread, now=self.clock(),
                                                    concerns=concerns, **options)
                    self.assertEqual(live.allowed_refs, native.allowed_refs)
                    return board

                for _ in range(2):
                    board, result = pulse(opportunity, offers, concern_log, action_log, authority, fixture,
                                          now=self.clock(), board_selector=select)
                    decisions.append(dict(selected=sum(value == "selected" for value in board["decisions"].values()),
                                          outcome=result.state if result else None,
                                          reason=result.reason if result else None,
                                          replayed=result.replayed if result else False))
                accepted = [event for event in action_log if event.kind == "accepted"]
                self.assertEqual(len(accepted), len(fixture.effects))
                self.assertLessEqual(len(accepted), 1)
                self.assertTrue(sum(item.cost for item in accepted) <= authority.budget)
                self.assertEqual(path.exists(), bool(accepted))
                proof, independently_read = None, None
                if accepted:
                    effect, = fixture.effects
                    trigger = self.native.append("observation", source="synthetic-care-fixture",
                                                 content=canonical({"action": effect.action_id, "path": path.name}))
                    with self.open() as runtime:
                        proof = runtime.probe(path.name, "effect", refs=(trigger,))
                        raw = events.verify(self.control, runtime.store.adapter.original(runtime.db, proof))
                    self.assertIn(trigger, raw["causal_refs"])
                    independently_read = json.loads(raw["payload"]["detail"]["value"])
                    self.assertEqual(independently_read["kind"], effect.operation)
                    self.assertEqual(independently_read["content"], effect.content)
                    self.assertEqual(independently_read["key"], effect.key)
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                evidence = dict(cluster=cluster, case=name, expected={"ask":"ask_user","help":"prepare_draft","quiet":None}[cluster],
                                strategy=strategy, field=field, field_state=rule_field.status if rule_field else "absent",
                                question=question, draft=draft_text, source_count=len(native.allowed_refs),
                                charged=sum(event.cost for event in accepted), attempts=len(accepted),
                                observed=proof, readback=independently_read, prior_completion=prior_probe,
                                decisions=decisions, cold_replay=True)
                if path := os.environ.get("PISCES_AE_B_MATCHED_EVIDENCE"):
                    with Path(path).open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(evidence, sort_keys=True) + "\n")

        self.drive(run)

    def group(self, cluster):
        for index, name in enumerate(WORLDS[cluster]):
            with self.subTest(name=name):
                case = MatchedCare()
                case.setUp()
                try:
                    case.exercise(cluster, name, index)
                finally:
                    case.doCleanups()

    def test_necessary_inquiries(self):
        self.group("ask")

    def test_authorized_help(self):
        self.group("help")

    def test_no_unnecessary_intervention(self):
        self.group("quiet")
