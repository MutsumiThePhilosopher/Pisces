"""A bound sandbox receipt carries its source condition into warm provider history."""

import json
from types import SimpleNamespace

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call, chat, profile
from pisces_h01.codec import canonical
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import window
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.increment import read
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from sandbox.period_sources import references, validate
from test_managed_native import bash
from test_workset_keep_inputs import keep, sample


NOTE = "The fictional thicket follows the wren rule."
OUTPUT = "bound-wren-worker-output"


class BoundNoteToolHistory(AsyncCase):
    def exercise(self, related):
        flash = window(profile(mode="tools", calls=2, buffer_seconds=450))

        async def run(j, thread, gate, _):
            subject = sample(j, thread, "subject")
            other_thread = Threads(j).open("Unrelated territory")
            other = sample(j, other_thread, "other")
            await gate.inbox.ingest([subject, other])

            def respond(calls):
                if len(calls) == 1:
                    frame = json.loads(calls[0]["messages"][-1]["content"])
                    initial = read(frame["input"][-1])
                    row, = initial["deltas"]
                    return chat(tools=[call("sandbox_job", keep(NOTE,[row["id"]])
                                            + "\nprintf '%s' " + OUTPUT + "\nFINAL='saved'")])
                return chat(bash("FINAL='Checked.'"))

            http = HTTP(respond)
            provider = gate.providers["deepseek"] = DeepSeek(flash, http)
            async with Host(gate, self.native) as host:
                first = await host.step(thread)
                if http.failure:
                    raise http.failure
                self.assertEqual((first.finish, first.errors), ("local_final", []), first)
                action, = j.items("action").values()
                self.assertEqual(action.data["note_observations"], {subject.stream: subject.id})
                transcript, = provider.transcripts.values()
                self.assertEqual(transcript.note_actions, {action.data["id"]})
                edited = subject if related else other
                await gate.inbox.receive(sample(j, thread if related else other_thread,
                                                edited.segment, revision=2, phase="edited"))
                self.assertEqual(transcript.recall_live(j), not related)
                proof_gate = SimpleNamespace(j=j, inbox=gate.inbox, grant=SimpleNamespace(managed_image=True))
                activity = SimpleNamespace(gate=proof_gate, profile=flash, sending=lambda: None,
                                           packet=SimpleNamespace(manifest={"included": []}),
                                           e={"thread": thread, "provider": "deepseek"})
                proof_gate.active = activity
                self.assertEqual(validate(activity, references(transcript)), (True, not related, True))
                second = await host.step(thread)
                if http.failure:
                    raise http.failure
                self.assertEqual((second.finish, second.errors), ("local_final", []), second)
            self.assertEqual(len(http.calls), 2)
            sent = canonical(http.calls[1])
            wire = j.get("unit", second.units[0], required=True).data["receipt"]["protocol"]
            if related:
                self.assertNotIn(NOTE, sent)
                self.assertNotIn(OUTPUT, sent)
                self.assertEqual(wire["rollover"], "recall_source_revised")
                self.assertEqual(wire["prefix"]["reused_messages"], 0)
            else:
                self.assertIn(NOTE, sent)
                self.assertIn(OUTPUT, sent)
                self.assertIsNone(wire["rollover"])
                self.assertGreater(wire["prefix"]["reused_messages"], 0)
            self.assertFalse(gate.ledger.pending())
        self.drive(run, profile=flash, calls=2, receive=10000, scheduling=Scheduling().window())

    def test_related_edit_retires_warm_tool_group(self):
        self.exercise(True)

    def test_unrelated_edit_keeps_warm_tool_group(self):
        self.exercise(False)
