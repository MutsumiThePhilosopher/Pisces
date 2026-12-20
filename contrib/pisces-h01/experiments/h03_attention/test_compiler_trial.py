import json
from dataclasses import replace

from compiler_bindings import CompilerBindings
from compiler_trial import install_trial
from nominations import EvidenceHead, Nominations, Proposal
from test_native_sources import (
    MIXED,
    AsyncCase,
    Provider,
    Scheduling,
    Threads,
    companion,
    invoke,
    message,
    snapshot,
)


class CompilerTrial(AsyncCase):
    def test_group_atomicity_in_final_native_payload_and_manifest(self):
        flash = Provider(companion(6, "synthetic"))

        async def run(j, tid, g, terra):
            threads = (tid, *(Threads(j).open("independent view") for _ in range(4)))
            recipients = iter(threads)

            async def add(number, body):
                return await g.inbox.receive(
                    replace(message(tid, number, body), threads=threads)
                )

            stable = await add(1, "independent prior condition")
            claim = await add(2, "claim: " + "hello " * 414)
            counter = await add(3, "rebuttal: " + "world " * 414)

            async def check(provider, preferred, history, expected):
                call = await g.submit(invoke(next(recipients),
                                             body=history, preferred_backend=preferred))
                if preferred == "codex":
                    self.assertTrue(call.usable, call.receipt.reason)
                packet = provider.calls[-1][0]
                decoded = packet.validate(provider.profile)
                self.assertEqual(packet.manifest["shown"], expected)
                payload = json.loads(decoded["messages"][-1]["content"].split("\n", 1)[1])
                self.assertEqual([delta["id"] for delta in payload["deltas"]], expected)
                persisted = j.get("unit", call.id, required=True).data
                self.assertEqual(persisted["manifest"]["shown"], expected)
                self.assertIsNotNone(persisted["presented"])
                return [x["id"] for x in packet.manifest["omitted"] if x["kind"] == "delta"]

            wide = "Assess both observations."
            tight = "Assess available observations. " + "history " * 840
            await check(terra, "codex", wide, [stable, claim, counter])
            await check(flash, "deepseek", tight, [stable, claim])
            source = snapshot(j, (stable, claim, counter))
            roots = {v.input_id: k for k, v in source.items()}
            heads = {k: EvidenceHead(v.revision, v.domains) for k, v in source.items()}
            board = Nominations({"evidence": "perception", "condition": "recall"})
            board.update("evidence", 1, (Proposal("pair", tuple(
                (roots[i], 1, {"selected": i}) for i in (claim, counter)
            ), .8),))
            board.update("condition", 1, (Proposal("pinned", (
                (roots[stable], 1, {"selected": stable}),
            ), .4),))
            chosen = board.elect(1, heads, slots=3, byte_cap=4096)
            bound = CompilerBindings(j, chosen, source)
            self.assertEqual({frozenset(g) for g in bound(invoke(tid))},
                             {frozenset((claim, counter)), frozenset((stable,))})
            with install_trial(g.compiler, bound):
                self.assertEqual(await check(terra, "codex", wide, [stable, claim, counter]), [])
                self.assertEqual(await check(flash, "deepseek", tight, [stable]), [claim, counter])
            await check(flash, "deepseek", tight, [stable, claim])

        self.drive(run, paired_dm=True, policy_version=MIXED,
                   scheduling=Scheduling(image_cognition=True, context_bytes=12000),
                   options={"workspace": True}, extra=(flash,))
