import json
from dataclasses import replace

from compiler_trial import install_trial
from test_native_sources import (
    MIXED,
    AsyncCase,
    Provider,
    Scheduling,
    Threads,
    companion,
    invoke,
    message,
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
            with install_trial(g.compiler, lambda _: ((claim, counter),)):
                self.assertEqual(await check(terra, "codex", wide, [stable, claim, counter]), [])
                self.assertEqual(await check(flash, "deepseek", tight, [stable]), [claim, counter])
            await check(flash, "deepseek", tight, [stable, claim])

        self.drive(run, paired_dm=True, policy_version=MIXED,
                   scheduling=Scheduling(image_cognition=True, context_bytes=12000),
                   options={"workspace": True}, extra=(flash,))
