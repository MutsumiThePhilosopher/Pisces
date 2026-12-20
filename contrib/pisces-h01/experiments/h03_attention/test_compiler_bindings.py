from dataclasses import replace

from compiler_bindings import CompilerBindings
from compiler_trial import install_trial
from nominations import EvidenceHead, Nominations, Proposal
from test_native_sources import AsyncCase, Threads, invoke, message, snapshot


class BindingTest(AsyncCase):
    def test_stale_and_foreign_groups_disappear_without_replacing_the_election(self):
        async def run(j, first, g, terra):
            second = Threads(j).open("second")
            stable = replace(message(first, 1, "independent"), threads=(first, second))
            a = message(first, 2, "report")
            b = message(first, 3, "counterevidence")
            inputs = [await g.inbox.receive(x) for x in (stable, a, b)]
            src = snapshot(j, inputs)
            by_id = {x.input_id: k for k, x in src.items()}
            heads = {k: EvidenceHead(x.revision, x.domains) for k, x in src.items()}
            board = Nominations({"vision": "perception", "trace": "continuation"})
            board.update("vision", 1, (
                Proposal("joint", tuple((by_id[i], 1, {"id": i}) for i in inputs[1:]), .9),
            ))
            board.update("trace", 1, (
                Proposal("pending", ((by_id[inputs[0]], 1, {"pending": "test"}),), .5),
            ))
            election = board.elect(1, heads, slots=3, byte_cap=4096)
            bind = CompilerBindings(j, election, src)
            self.assertEqual({frozenset(x) for x in bind(invoke(first))},
                             {frozenset(inputs[1:]), frozenset(inputs[:1])})
            self.assertEqual(bind(invoke(second)), (tuple(inputs[:1]),))

            election.decision["selected"].clear()
            with self.assertRaisesRegex(ValueError, "digest"):
                CompilerBindings(j, election, src)
            self.assertEqual(len(bind(invoke(first))), 2)
            new = await g.inbox.receive(replace(b, revision=2, phase="edited", content="new evidence"))
            self.assertEqual(bind(invoke(first)), (tuple(inputs[:1]),))
            self.assertEqual(bind(invoke(second)), (tuple(inputs[:1]),))
            with install_trial(g.compiler, bind):
                result = await g.submit(invoke(first))
            self.assertTrue(result.usable, result.receipt.reason)
            pending = terra.calls[-1][0].manifest["shown"]
            self.assertIn(inputs[0], pending)
            self.assertIn(new, pending)
            self.assertNotIn(inputs[2], pending)
        self.drive(run)
