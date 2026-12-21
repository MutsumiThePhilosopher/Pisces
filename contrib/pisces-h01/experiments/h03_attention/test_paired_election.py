"""Join the alpha.3 election to a synthetic native paired first reply."""
import json
from dataclasses import replace

import test_managed_direct as direct_fixture
from pisces_h01.continuity.communication import literal
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.outer_reply_proof import slot

from compiler_bindings import CompilerBindings
from compiler_trial import install_trial
from native_sources import shown_groups, snapshot
from nominations import EvidenceHead, Nominations, Proposal
from shadow import project
from test_native_sources import (
    MIXED,
    AsyncCase,
    Provider,
    Scheduling,
    companion,
    invoke,
    message,
)


class PairedElection(AsyncCase):
    setUp = direct_fixture.Direct.setUp
    post = direct_fixture.Direct.post
    count = direct_fixture.Direct.count

    def test_current_election_with_single_synthetic_first_reply(self):
        self.exercise(False)

    def test_revised_evidence_cannot_credit_the_old_election(self):
        self.exercise(True)

    def exercise(self, revise):
        async def run(j, tid, gate, provider):
            seed = await gate.submit(invoke(tid, body="Work in progress: compare gauge readings."))
            self.assertTrue(seed.usable)
            claim = message(tid, 1, "East gauge measured three.")
            counter = message(tid, 2, "An independent gauge measured seven.")
            support = await gate.inbox.receive(claim)
            rebuttal = await gate.inbox.receive(counter)
            async with Host(gate, self.native) as host:
                paired = Paired(host, self.store, self.start,
                                route=lambda _: ((tid,), ()), synthetic_unified=True)
                ticket = self.post("What did you find while checking the gauges?")
                self.assertEqual(await paired.poll(), ticket)
                job = j.get("reply", ticket, required=True).data
                source = snapshot(j, (support, rebuttal, job["source"]))
                roots = {entry.input_id: root for root, entry in source.items()}
                heads = {root: EvidenceHead(entry.revision, entry.domains)
                         for root, entry in source.items()}

                def proposal(name, ids, score):
                    return Proposal(name, tuple((roots[i], source[roots[i]].revision,
                                                {"input": i}) for i in ids), score)

                board = Nominations({"readings": "perception", "incoming": "recall"})
                board.update("readings", 1, (proposal("gauge-pair", (support, rebuttal), .8),))
                board.update("incoming", 1, (proposal("current-question", (job["source"],), .7),))
                election = board.elect(1, heads, slots=3, byte_cap=4096)
                binding = CompilerBindings(j, election, source)
                expected = {frozenset((support, rebuttal)), frozenset((job["source"],))}
                self.assertEqual({frozenset(group) for group in binding(invoke(tid))}, expected)
                revised = None
                if revise:
                    revised = await gate.inbox.receive(replace(
                        claim, revision=2, phase="edited", content="Calibration now agrees at seven."
                    ))
                    expected.remove(frozenset((support, rebuttal)))

                observed = []

                def groups(inv):
                    selected = binding(inv)
                    observed.append((inv.role, inv.thread, {frozenset(group) for group in selected}))
                    return selected

                body = "I still need to reconcile the two readings."

                async def model(packet, activity, wire):
                    self.assertEqual((packet.envelope["role"], packet.envelope["thread"]),
                                     ("monolith", tid))
                    payload = json.loads(wire["messages"][-1]["content"].split("\n", 1)[1])
                    ids = [delta["id"] for delta in payload["deltas"]]
                    self.assertEqual(ids.count(job["source"]), 1)
                    self.assertIn(rebuttal, ids)
                    if revise:
                        self.assertNotIn(support, ids)
                        self.assertIn(revised, ids)
                    else:
                        self.assertIn(support, ids)
                    return "```bash\n" + literal("reply", body) + "\n```"

                provider.respond = model
                with install_trial(gate.compiler, groups):
                    self.assertEqual(await paired.respond(), "simulated")
                    self.assertIsNone(await paired.respond())
                self.assertEqual(observed, [("monolith", tid, expected)])
                self.assertEqual(len(provider.calls), 2)  # work request + first reply
                row = j.get("reply", ticket, required=True).data
                self.assertEqual(row["state"], "simulated")
                cold = replay(self.control)
                projected = project(election.decision, ("synthetic",),
                                    {root: entry.revision for root, entry in source.items()})
                credited = shown_groups(cold, row["unit"], projected, source)
                self.assertEqual(len(credited), 1 if revise else 2)
                outer = cold.get("cursor", slot(j, job["segment"]), required=True)
                self.assertEqual(outer.data["states"], ["confirmed"])
                self.assertEqual(self.count(), 1)
                self.assertFalse(j.items("action"))
                self.assertFalse(any(method == "chat.postMessage" for method, _ in self.web.calls))

        self.drive(run, calls=12, paired_dm=True, policy_version=MIXED,
                   scheduling=Scheduling(shared_mind=True, image_cognition=True),
                   extra=(Provider(companion(6, "synthetic")),),
                   options={"workspace": True})
