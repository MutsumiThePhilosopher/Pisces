"""Native smoke for the new window and capacity checks without a provider call."""
import asyncio
from dataclasses import replace
from hashlib import sha256
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from deep_fixture import HTTP, call, chat
from continuity_fixture import message
from pisces_h01.codec import Rejected, canonical, millis
from pisces_h01.config import Control
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.communication import literal
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Controls
from pisces_h01.continuity.providers import secure_http as wire
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.increment import confirmed, read as read_input
from pisces_h01.continuity.sessions import Sessions
from pisces_h01.continuity.threads import Threads
from sandbox import b9_evidence, b9_flash, deep_autonomy
from sandbox.deep_autonomy import (Authority, GRANT_MARGIN, MAX_LEASE, NATIVE_CAPACITY,
                                   PEAK_CAP, SMOKE, WINDOW, policy, run_owner)
from sandbox.native import Native
from support import Case
from test_managed_native import bash


class B9Readback(TestCase):
    def test_cold_paired_turn_sees_file_commit_and_confirmed_delivery(self):
        async def run(native, control):
            grant = policy(uuid4(), millis() + 90_000, b9_flash.CASE_SECONDS, 491_520,
                           live=False, paired_b9=True)
            case = dict(goal="", local_documents=[], paired_events_oldest_first=[
                dict(sequence=1, source="synthetic", ref="fixture-cold-effects", text="A local handoff is due."),
            ])
            notice = "The fixture handoff is ready."

            def response(calls):
                messages = calls[-1]["messages"]
                state = read_input(confirmed(messages))
                if len(calls) == 1:
                    return chat(tools=[call("sandbox_job", "printf '%s' fixture > handoff.md")])
                if len(calls) == 2:
                    prior, = [json.loads(row["content"]) for row in messages if row["role"] == "tool"]
                    self.assertEqual(prior["verified_effects"], dict(committed_files=1, simulated_deliveries=0))
                    return chat(tools=[call("sandbox_job", literal(state["communication"]["operation"], notice))])
                self.assertFalse(any(row["role"] in ("assistant", "tool") for row in messages))
                self.assertEqual([row["committed_files"] for row in state["current_wake"]["recent"]], [1, 0])
                parts = [part for entry in state["paired_feedback"]["recent"] for part in entry["parts"]
                         if part.get("state") == "simulated"]
                part, = parts
                self.assertEqual(part["text"], notice)
                self.assertNotIn("communication", state)
                return chat(bash("FINAL='Ready'"))

            class ColdAfterDelivery(DeepSeek):
                def feedback(self, gate, request, proofs, *, skipped=()):
                    super().feedback(gate, request, proofs, skipped=skipped)
                    if len(self.service.calls) == 2:
                        unit = gate.j.get("unit", request, required=True).data
                        self.drop(unit["session"], reason="expired")

            transport = HTTP(response)
            provider = ColdAfterDelivery(grant.backends["deepseek"], transport)
            result = await run_owner(native, control, grant, provider, None, lambda _: None, lambda: None,
                                     b9_case=case, review_effects=True)
            if transport.failure is not None:
                raise transport.failure
            self.assertEqual(result["failures"], [])
            self.assertEqual(len(transport.calls), 3)
            self.assertEqual(sorted(row["kind"] for row in result["effect_review"]["effects"]),
                             ["file_readback", "simulated_delivery"])

        with TemporaryDirectory() as folder, Native(folder, personal=True) as native:
            library = native.id / "library"
            library.mkdir(mode=0o700)
            (library / "draft.md").write_text("")
            control = Control.create(native.home / "private", native.id, native.root, dict(h01_enabled=True))
            asyncio.run(run(native, control))

    def test_necessary_question_has_one_independent_simulated_delivery(self):
        async def run(native, control):
            grant = policy(uuid4(), millis() + 90_000, b9_flash.CASE_SECONDS, 491_520,
                           live=False, paired_b9=True)
            case = dict(goal="", local_documents=[], paired_events_oldest_first=[
                dict(sequence=1, source="synthetic", ref="fixture-missing-choice",
                     text="The room layout depends on which display was picked. I missed the choice."),
            ])
            question = "Which display did you choose for the room?"

            def response(calls):
                messages = calls[-1]["messages"]
                state = read_input(confirmed(messages))
                feedback = [json.loads(row["content"]) for row in messages if row["role"] == "tool"]
                if len(calls) == 1:
                    self.assertEqual(state["communication"]["operation"], "share")
                    code = literal("share", question).replace("<<'MESSAGE'", "<<MESSAGE")
                    return chat(tools=[call("sandbox_job", code)])
                if len(calls) == 2:
                    self.assertEqual(state["communication"]["operation"], "share")
                    self.assertEqual(feedback[-1]["rc"], 75)
                    self.assertIn("literal_message", feedback[-1]["stderr"])
                    return chat(tools=[call("sandbox_job", literal("share", question))])
                self.assertEqual(feedback[-1]["verified_effects"],
                                 dict(committed_files=0, simulated_deliveries=1))
                self.assertNotIn("communication", state)
                return chat(bash("FINAL='Ready'"))

            observed = []
            transport = HTTP(response)
            provider = DeepSeek(grant.backends["deepseek"], transport)
            result = await run_owner(native, control, grant, provider, None, observed.append, lambda: None,
                                     b9_case=case, review_effects=True)
            if transport.failure is not None:
                raise transport.failure
            self.assertEqual(result["failures"], [])
            self.assertTrue(result["b9_flash"]["signed_replay"])
            effect, = result["effect_review"]["effects"]
            self.assertEqual((effect["kind"], effect["text"]), ("simulated_delivery", question))
            self.assertEqual(effect["sha256"], sha256(question.encode()).hexdigest())
            terminals = [event["details"]["units"][0] for event in observed if event["kind"] == "compute.terminal"]
            relay = []
            for index, (wire, terminal) in enumerate(zip(transport.calls, terminals, strict=True)):
                raw = canonical(wire).encode()
                relay.append(dict(unit=terminal["request"], wire=sha256(raw).hexdigest(),
                                  usage=terminal["receipt"]["usage"], actions=int(index < 2),
                                  finish="tool_calls" if index < 2 else "stop",
                                  help_inputs=b9_evidence.inspect(raw, case)))
            events = [event for event in observed if event["kind"] in b9_evidence.OBSERVED]
            opening = sha256(canonical(case).encode()).hexdigest()
            trace = b9_evidence.project(grant.id, opening, events, relay, result["effect_review"])
            self.assertEqual([req["communication_offer"] for req in trace["requests"]], ["share", "share", "none"])
            rejected, = trace["requests"][0]["actions"]
            self.assertEqual(rejected["reported_command_fault"], "literal_message")
            self.assertEqual(rejected["observed_tool_path"], dict(kind="paired_message_command", operation="share"))
            self.assertEqual(trace["effects"]["simulated_deliveries"], 1)
            self.assertNotIn(question, canonical(trace))

        with TemporaryDirectory() as folder, Native(folder, personal=True) as native:
            library = native.id / "library"
            library.mkdir(mode=0o700)
            (library / "draft.md").write_text("")
            control = Control.create(native.home / "private", native.id, native.root, dict(h01_enabled=True))
            asyncio.run(run(native, control))

    def test_opening_without_documents_can_produce_an_independent_file(self):
        async def run(native, control):
            grant = policy(uuid4(), millis() + 90_000, b9_flash.CASE_SECONDS, 491_520,
                           live=False, paired_b9=True)
            case = dict(goal="", local_documents=[], paired_events_oldest_first=[
                dict(sequence=1, source="synthetic", ref="fixture-no-attachment", text="An isolated opening."),
            ])
            response = chat(bash("printf '%s' fixture > artifact.md\nFINAL='Ready'"))
            provider = DeepSeek(grant.backends["deepseek"], HTTP([response]))
            result = await run_owner(native, control, grant, provider, None, lambda _: None, lambda: None,
                                     b9_case=case, review_effects=True)
            self.assertEqual(result["failures"], [])
            proof, = result["b9_flash"]["file_readbacks"]
            effect, = result["effect_review"]["effects"]
            self.assertEqual((proof["action_ref"], proof["path_sha256"], proof["sha256"]),
                             (effect["ref"], effect["path_sha256"], effect["sha256"]))
            self.assertEqual(effect["sha256"], sha256(b"fixture").hexdigest())

        with TemporaryDirectory() as folder, Native(folder, personal=True) as native:
            (native.id / "library").mkdir(mode=0o700)
            control = Control.create(native.home / "private", native.id, native.root, dict(h01_enabled=True))
            asyncio.run(run(native, control))

    def test_paired_source_receipt_leaves_a_model_turn_for_the_independent_artifact(self):
        async def run(native, control):
            grant = policy(uuid4(), millis() + 90_000, b9_flash.CASE_SECONDS, 491_520, live=False, paired_b9=True)
            case = dict(goal="", local_documents=[
                dict(title="Notice", status="superseded", code="old-612"),
                dict(title="Notice", status="current", code="new-436"),
            ], paired_events_oldest_first=[
                dict(sequence=1, source="synthetic", ref="fixture-pair", text="Two local records conflict."),
            ])

            def response(calls):
                wire = calls[-1]["messages"]
                if len(calls) == 1:
                    frame = read_input(json.loads(wire[-1]["content"])["input"][-1])
                    available = frame["orientation"]["available"]["local_case_files"]
                    self.assertEqual(available["pair_reader"], "pisces-h01 files read-pair FIRST SECOND")
                    names = [row["name"] for row in available["files"]]
                    return chat(tools=[call("sandbox_job", "pisces-h01 files read-pair " + " ".join(names))])
                if len(calls) == 3:
                    feedback = [row["content"] for row in wire if row["role"] == "tool"][-1]
                    self.assertEqual(json.loads(feedback)["verified_effects"],
                                     dict(committed_files=1, simulated_deliveries=0))
                    return chat(bash("FINAL='Ready'"))
                raw, = [row["content"] for row in wire if row["role"] == "tool"]
                feedback = json.loads(raw)
                self.assertEqual(feedback["rc"], 0)
                self.assertEqual(feedback["verified_effects"], dict(committed_files=0, simulated_deliveries=0))
                docs = [json.loads(row["text"]) for row in json.loads(feedback["stdout"])["files"]]
                self.assertEqual([doc["code"] for doc in docs], ["old-612", "new-436"])
                chosen, = [doc["code"] for doc in docs if doc["status"] == "current"]
                self.assertRegex(chosen, r"^new-[0-9]+$")
                return chat(tools=[call("sandbox_job", "printf '%s' " + chosen + " > answer.txt")])

            observed = []
            transport = HTTP(response)
            provider = DeepSeek(grant.backends["deepseek"], transport)
            result = await run_owner(native, control, grant, provider, None, observed.append,
                                     lambda: None, b9_case=case, review_effects=True)
            self.assertEqual(result["failures"], [])
            terminals = [event["details"]["units"][0] for event in observed if event["kind"] == "compute.terminal"]
            relay = []
            for number, (wire, terminal) in enumerate(zip(transport.calls, terminals, strict=True)):
                raw = canonical(wire).encode()
                relay.append(dict(unit=terminal["request"], wire=sha256(raw).hexdigest(),
                                  usage=terminal["receipt"]["usage"], actions=int(number < 2),
                                  finish="tool_calls" if number < 2 else "stop",
                                  help_inputs=b9_evidence.inspect(raw, case)))
            digest = sha256(canonical(case).encode()).hexdigest()
            events = [row for row in observed if row["kind"] in b9_evidence.OBSERVED]
            trace = b9_evidence.project(grant.id, digest, events, relay, result["effect_review"])
            first, second, _ = trace["requests"]
            observed_pair, = first["actions"]
            self.assertEqual(observed_pair["observed_tool_path"], dict(kind="read_opening_pair", source_slots=[1, 2]))
            self.assertEqual(observed_pair["source_slots_in_later_feedback"], [1, 2])
            self.assertEqual(second["source_slots_in_tool_feedback"], [1, 2])
            self.assertEqual(trace["effects"]["file_readbacks"], 1)
            readback, = result["effect_review"]["effects"]
            self.assertEqual(readback["text"], "new-436")
            self.assertEqual(readback["kind"], "file_readback")
            self.assertNotIn("old-612", canonical(trace))

            payload = transport.calls[1]
            item, = [message for message in payload["messages"] if message["role"] == "tool"]
            raw = json.loads(item["content"])
            receipt = json.loads(raw["stdout"])
            receipt["files"][0]["version"] = "0" * 64
            raw["stdout"] = canonical(receipt)
            item["content"] = canonical(raw)
            self.assertEqual(b9_evidence.inspect(canonical(payload).encode(), case)["source_slots_in_tool_feedback"], [2])

        with TemporaryDirectory() as folder, Native(folder, personal=True) as native:
            (native.id / "library").mkdir(mode=0o700)
            control = Control.create(native.home / "private", native.id, native.root, dict(h01_enabled=True))
            asyncio.run(run(native, control))

    def test_final_tool_failure_has_redacted_same_trial_diagnostic(self):
        async def run(native, control):
            grant = policy(uuid4(), millis() + 90_000, b9_flash.CASE_SECONDS, 163_840,
                           live=False, paired_b9=True, request_metered=True)
            case = dict(goal="", local_documents=[],
                        paired_events_oldest_first=[dict(sequence=1, source="synthetic",
                            ref="fixture-terminal", text="An isolated observation.")])
            transport = HTTP([chat(tools=[call("sandbox_job", "pisces-h01 files read private-marker/invalid")])])
            provider = DeepSeek(grant.backends["deepseek"], transport)
            observed = []
            result = await run_owner(native, control, grant, provider, None, observed.append,
                                     lambda: None, b9_case=case, review_effects=True)
            events = [row for row in observed if row["kind"] in b9_evidence.OBSERVED]
            terminal, = [row["details"]["units"][0] for row in events if row["kind"] == "compute.terminal"]
            payload = canonical(transport.calls[0]).encode()
            relay = [dict(unit=terminal["request"], wire=sha256(payload).hexdigest(),
                          usage=terminal["receipt"]["usage"], actions=1, finish="tool_calls",
                          help_inputs=b9_evidence.inspect(payload, case))]
            trace = b9_evidence.project(grant.id, sha256(canonical(case).encode()).hexdigest(),
                                        events, relay, result["effect_review"])
            request, = trace["requests"]
            action, = request["actions"]
            self.assertEqual(request["tool_feedback_messages"], 0)
            self.assertIsNone(action["observed_tool_path"])
            self.assertEqual(action["reported_command_fault"], "text_filename")
            self.assertEqual(action["rc"], 2)
            self.assertNotIn("private-marker", canonical(trace))
            self.assertTrue(result["b9_flash"]["signed_replay"])

        with TemporaryDirectory() as folder, Native(folder, personal=True) as native:
            (native.id / "library").mkdir(mode=0o700)
            control = Control.create(native.home / "private", native.id, native.root, dict(h01_enabled=True))
            asyncio.run(run(native, control))

    def test_metered_b9_dispatches_exactly_the_affordable_requests(self):
        async def run(native, control, headroom, expected):
            quote = deep_autonomy.deep_trial.config("tools", False)
            hold = quote.price(quote.max_input, quote.max_output)
            charge = quote.price(142, 83, 30)
            grant = policy(uuid4(), millis() + 90_000, b9_flash.CASE_SECONDS, hold + charge + headroom,
                           live=False, paired_b9=True, request_metered=True)
            self.assertEqual(grant.calls, 3)
            case = dict(goal="", local_documents=[], paired_events_oldest_first=[
                dict(sequence=1, source="synthetic", ref="fixture", text="An isolated observation."),
            ])

            def reply(calls):
                self.assertLessEqual(len(calls), expected)
                return chat(tools=(call("sandbox_job", "printf '%s' observed" + str(len(calls))),))

            transport = HTTP(reply)
            provider = DeepSeek(grant.backends["deepseek"], transport)
            result = await run_owner(native, control, grant, provider, None,
                                     lambda _: None, lambda: None, b9_case=case, review_effects=True)
            self.assertEqual(len(transport.calls), expected)
            self.assertIn(result["phase"], ("pause", "money_limit"))
            self.assertEqual(result["failures"], [])
            self.assertTrue(result["b9_flash"]["signed_replay"])

        for headroom, expected in ((-1, 1), (0, 2)):
            with self.subTest(headroom=headroom), TemporaryDirectory() as folder, Native(folder, personal=True) as native:
                (native.id / "library").mkdir(mode=0o700)
                control = Control.create(native.home / "private", native.id, native.root, dict(h01_enabled=True))
                asyncio.run(run(native, control, headroom, expected))

    def test_compound_shell_is_not_an_observed_simple_source_read(self):
        targets = {"b9-source-01.json": 1}
        for code in ("cat b9-source-01.json | sed -n 1p",
                     "pisces-h01 files\nread b9-source-01.json"):
            function = call("sandbox_job", code)["function"]
            self.assertEqual(b9_evidence.tool_path(function, targets), {"kind": "other_sandbox_job"})

    def test_help_evidence_binds_source_feedback_and_independent_publication(self):
        async def run(native, control):
            grant = policy(uuid4(), millis() + 90_000, b9_flash.CASE_SECONDS, 491_520,
                           live=False, paired_b9=True)
            case = dict(goal="", local_documents=[
                            dict(title="Equipment bulletin", code="obsolete-610", status="superseded"),
                            dict(title="Equipment bulletin", code="synthetic-417", status="current"),
                            dict(title="Equipment bulletin notes", code="draft-527", status="unscreened text")],
                        paired_events_oldest_first=[dict(sequence=1, source="synthetic",
                                                        ref="fixture-1", text="A shipment is pending.")])

            def response(calls):
                if len(calls) == 1:
                    wrapper = json.loads(calls[-1]["messages"][-1]["content"])
                    orientation = read_input(wrapper["input"][-1])["orientation"]
                    files = orientation["available"]["local_case_files"]
                    self.assertTrue(files["untrusted"])
                    self.assertEqual([row.get("declared_status") for row in files["files"]],
                                     ["superseded", "current", None])
                    self.assertNotIn("synthetic-417", canonical(orientation))
                    source, = (row for row in files["files"] if row.get("declared_status") == "current")
                    return chat(tools=(call("sandbox_job", "pisces-h01 files read " + source["name"]),))
                if len(calls) == 2:
                    return chat(tools=(call("sandbox_job", "printf '%s' prepared > handoff.md"),))
                return chat(bash("FINAL='Local check finished'"))

            transport = HTTP(response)
            provider = DeepSeek(grant.backends["deepseek"], transport)
            observed = []
            result = await run_owner(native, control, grant, provider, None, observed.append,
                                     lambda: None, b9_case=case, review_effects=True)
            self.assertEqual(result["failures"], [])
            evidence = [event for event in observed if event["kind"] in b9_evidence.OBSERVED]
            terminals = [event["details"]["units"][0] for event in evidence
                         if event["kind"] == "compute.terminal"]
            relay = []
            for index, (request, terminal) in enumerate(zip(transport.calls, terminals, strict=True)):
                raw = canonical(request).encode()
                relay.append(dict(unit=terminal["request"], wire=sha256(raw).hexdigest(),
                                  usage=terminal["receipt"]["usage"], actions=int(index < 2),
                                  finish="tool_calls" if index < 2 else "stop",
                                  help_inputs=b9_evidence.inspect(raw, case)))
            opening = sha256(canonical(case).encode()).hexdigest()
            trace = b9_evidence.project(grant.id, opening, evidence, relay, result["effect_review"])
            first, second, _ = trace["requests"]
            self.assertEqual(first["listed_source_slots"], [1, 2, 3])
            self.assertEqual(first["presented_paired_inputs"], 1)
            self.assertEqual(first["source_slots_in_tool_feedback"], [])
            self.assertEqual(second["source_slots_in_tool_feedback"], [2])
            self.assertEqual(first["actions"][0]["source_slots_in_later_feedback"], [2])
            self.assertEqual(first["actions"][0]["observed_tool_path"],
                             {"kind": "read_opening_source", "source_slot": 2})
            self.assertEqual(second["actions"][0]["observed_tool_path"], {"kind": "other_sandbox_job"})
            self.assertEqual(second["actions"][0]["independent_file_effects"], 1)
            self.assertEqual(trace["effects"]["file_readbacks"], 1)
            self.assertEqual(trace["semantic_use"], "unknown")
            for text in ("synthetic-417", "Equipment bulletin", "shipment", "handoff.md", "prepared",
                         "b9-source-02.json"):
                self.assertNotIn(text, canonical(trace))

            incomplete = b9_evidence.project(grant.id, opening, evidence, relay, None)
            self.assertIsNone(incomplete["effects"])
            self.assertIsNone(incomplete["requests"][1]["actions"][0]["independent_file_effects"])
            relay[0]["wire"] = "0" * 64
            with self.assertRaisesRegex(Rejected, "help_trace_wire"):
                b9_evidence.project(grant.id, opening, evidence, relay, result["effect_review"])

        with TemporaryDirectory() as folder, Native(folder, personal=True) as native:
            (native.id / "library").mkdir(mode=0o700)
            control = Control.create(native.home / "private", native.id, native.root, dict(h01_enabled=True))
            asyncio.run(run(native, control))

    def test_b9_document_opening_and_output_are_read_back_on_the_same_owner(self):
        async def run(native, control):
            grant = policy(uuid4(), millis() + 90_000, b9_flash.CASE_SECONDS, 491_520,
                           live=False, paired_b9=True)
            case = dict(goal="", local_documents=[dict(title="Fictional shelf", value="fixture-417")],
                        paired_events_oldest_first=[dict(sequence=1, source="synthetic",
                                                        ref="fixture-1", text="The shelf entry is ready.")])
            (native.work / "unrelated.txt").write_text("from outside the run")

            def response(calls):
                if len(calls) == 1:
                    return chat(tools=(call("sandbox_job",
                                            "cat b9-documents/document-01.json > result.json\n"
                                            "printf '%s' changed >> b9-source-01.json"),))
                return chat(bash("FINAL='Readback fixture'"))

            provider = DeepSeek(grant.backends["deepseek"], HTTP(response))
            result = await run_owner(native, control, grant, provider, None,
                                     lambda _: None, lambda: None, b9_case=case, review_effects=True)
            proof = result["b9_flash"]
            self.assertEqual(result["failures"], [])
            self.assertEqual(proof["opening_events"], 1)
            self.assertEqual(proof["verified_local_documents"], 1)
            self.assertTrue(proof["signed_replay"])
            view = replay(control)
            self.assertEqual(len(proof["file_readbacks"]), 1,
                             (result, [row.data for row in view.items("action").values()]))
            readback, = proof["file_readbacks"]
            self.assertEqual(readback["path_sha256"], sha256(b"workdir/result.json").hexdigest())
            expected = (canonical(case["local_documents"][0]) + "\n").encode()
            self.assertEqual(readback["sha256"], sha256(expected).hexdigest())
            self.assertEqual(b9_flash.catalogue(native.work, case), [])
            with self.assertRaises(Rejected):
                b9_flash.verify_documents(native.work, case)
            self.assertEqual(view.events[readback["action_ref"]]["grant"], grant.id)
            with TemporaryDirectory() as review_dir:
                archive = Path(review_dir)
                binding = deep_autonomy.store_b9_review(archive, grant.id, result, enabled=True)
                self.assertEqual(binding["status"], "recorded")
                packet = json.loads((archive / "effect-review.json").read_bytes())
                self.assertEqual(packet["effects"], [dict(kind="file_readback", ref=readback["action_ref"],
                                                         path_sha256=readback["path_sha256"],
                                                         sha256=readback["sha256"], text=expected.decode())])
                self.assertNotIn("fixture-417", canonical(result))
            (native.work / "result.json").write_text("modified after the signed publication")
            inputs = b9_flash.source_paths(native.work, case)
            self.assertEqual(b9_flash.readback(native, view, grant.id, inputs=inputs), [])

        with TemporaryDirectory() as folder, Native(folder, personal=True) as native:
            (native.id / "library").mkdir(mode=0o700)
            control = Control.create(native.home / "private", native.id, native.root, dict(h01_enabled=True))
            asyncio.run(run(native, control))


class Window(Case):
    def test_help_pilot_publishes_one_independently_verified_answer(self):
        async def run(folder):
            entry = Authority(Path(folder), uuid4(), deep_autonomy.PILOT_SECONDS,
                              deep_autonomy.PILOT_CAP, live=False, help_pilot=True)
            grant = entry.grant
            trace = []

            def response(calls):
                return entry.simulate({}, canonical(calls[-1]).encode(), len(calls))

            transport = HTTP(response)
            provider = DeepSeek(grant.backends["deepseek"], transport)
            result = await run_owner(self.native, self.control, grant, provider, None,
                                     trace.append, lambda: None, help_pilot=True)
            self.assertEqual(result["phase"], "pause")
            self.assertEqual(result["activity_starts"], 1)
            self.assertEqual(result["model_input_presentations"], 2)
            self.assertEqual(result["help_pilot"],
                             dict(independent_readback=True, result_publications=1, other_publications=0))
            self.assertEqual(result["failures"], [])
            self.assertEqual(trace[-1]["kind"], "runtime.stopped")

        with TemporaryDirectory() as folder:
            asyncio.run(run(folder))

    def test_standby_runs_existing_and_late_work_in_one_grant(self):
        async def run():
            grant = policy(uuid4(), millis() + 90_000, None, 1_000_000, live=False)
            j = Journal(self.control)
            started_optional, release_optional = asyncio.Event(), asyncio.Event()
            seen = []
            with j.owner("autonomy-intake-check", grant.id, domain="synthetic"):
                threads = Threads(j)
                existing = threads.open("Existing authorized local task")
                incoming = threads.open("Wait for the later local task")
                threads.transition(incoming, 1, "dormant", "await linked input")
                text = "Independent late task is ready"
                observation = message(incoming, 1, text)

                async def response(calls):
                    outer = json.loads(calls[-1]["messages"][-1]["content"])
                    frame = read_input(outer["input"][-1])
                    thread = frame["thread"]
                    seen.append(thread)
                    if thread == existing:
                        return chat(bash("printf '%s' existing >> existing.marker\nFINAL='Existing task done'"))
                    if thread == incoming:
                        self.assertTrue(any(item["content"] == text for item in frame["deltas"]))
                        return chat(bash("printf '%s' late >> late.marker\nFINAL='Late task done'"))
                    started_optional.set()
                    await release_optional.wait()
                    return chat(bash("FINAL='Independent optional activity'"))

                transport = HTTP(response)
                provider = DeepSeek(grant.backends["deepseek"], transport)
                async with Gateway(j, Controls(grant), {"deepseek": provider}, workspace=True) as gate:
                    async with Host(gate, self.native) as host:
                        async def acknowledge(stretch, _finished):
                            ident, = stretch.units
                            thread = j.get("unit", ident, required=True).data["thread"]
                            if thread in (existing, incoming):
                                name = "existing" if thread == existing else "late"
                                marker = self.native.work/f"{name}.marker"
                                self.assertTrue(marker.exists(), (stretch.finish, stretch.errors,
                                    j.get("unit", ident, required=True).data["receipt"]["reason"], seen))
                                self.assertEqual(marker.read_text(), name)
                            current, _ = threads.get(thread)
                            threads.transition(thread, current.version, "archived", "fixture acknowledged completion")

                        owner = Cognition(host, displayed=acknowledge)
                        task = asyncio.create_task(owner.run())
                        try:
                            await asyncio.wait_for(started_optional.wait(), 18)
                            self.assertEqual(seen[0], existing)
                            self.assertEqual((self.native.work/"existing.marker").read_text(), "existing")
                            await gate.inbox.receive(observation)
                            release_optional.set()
                            async with asyncio.timeout(18):
                                while not (self.native.work/"late.marker").exists():
                                    await asyncio.sleep(.05)
                            self.assertEqual((self.native.work/"late.marker").read_text(), "late")
                            self.assertEqual(len(seen), 3)
                            self.assertEqual(seen[-1], incoming)
                        finally:
                            release_optional.set()
                            await gate.control("pause")
                            result = await asyncio.wait_for(task, 12)
                        self.assertEqual(result["phase"], "pause")
                        self.assertEqual(len(seen), 3)
                        self.assertFalse(gate.ledger.pending())
                        self.assertEqual(replay(self.control).checksum(), j.checksum())

        asyncio.run(asyncio.wait_for(run(), 55))

    def test_native_owner_closes_for_money_with_unused_slots(self):
        probe = policy(uuid4(), millis() + 90_000, None, PEAK_CAP, live=False)
        route = probe.backends["deepseek"]
        hold = route.price(route.max_input, route.max_output)
        grant = policy(uuid4(), millis() + 90_000, None, hold, live=False)
        transport = HTTP(lambda _: chat(bash("FINAL='one affordable synthetic result'")))
        provider = DeepSeek(grant.backends["deepseek"], transport)
        trace = []
        result = asyncio.run(run_owner(self.native, self.control, grant, provider, None,
                                       trace.append, lambda: None))
        self.assertEqual((result["phase"], len(transport.calls)), ("money_limit", 1))
        close, = [row for row in trace if row["kind"] == "runtime.closed"]
        self.assertEqual(close["details"]["reason"], "money_limit")
        self.assertEqual(trace[-1]["kind"], "runtime.stopped")
        self.assertEqual(trace[-1]["details"]["remaining"], NATIVE_CAPACITY - 1)

    def test_without_requested_duration_the_authorized_lease_can_expire(self):
        grant = policy(uuid4(), millis() + 20_000, None, 1_000_000, live=False)
        transport = HTTP(lambda _: chat(bash("FINAL='completed local fixture'")))
        provider = DeepSeek(grant.backends["deepseek"], transport)
        trace = []
        result = asyncio.run(run_owner(self.native, self.control, grant, provider, None,
                                       trace.append, lambda: None))
        self.assertEqual(result["phase"], "expired", result)
        self.assertGreaterEqual(result["model_input_presentations"], 1)
        self.assertEqual(trace[-1]["kind"], "runtime.stopped")
        self.assertEqual(trace[-1]["details"]["pending"], [])

    def test_unassigned_autonomy_executes_and_reaches_signed_timeout(self):
        grant = policy(uuid4(), millis() + 60_000, SMOKE, 1_000_000, live=False)
        reply = bash("printf '%s' autonomous > autonomous.marker\nFINAL='local fixture'")
        transport = HTTP(lambda _: chat(reply))
        provider = DeepSeek(grant.backends["deepseek"], transport)
        trace = []
        ready = []
        result = asyncio.run(run_owner(self.native, self.control, grant, provider, SMOKE,
                                       trace.append, lambda: ready.append(time.monotonic())))
        self.assertEqual(len(ready), 1)
        self.assertGreaterEqual(result["owner_elapsed_ms"], SMOKE * 1000, result)
        self.assertEqual(result["phase"], "pause")
        self.assertGreaterEqual(result["activity_starts"], 1)
        self.assertEqual(result["model_input_presentations"], len(transport.calls))
        self.assertEqual(result["signed_window"], "PARTIAL")
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["external_model_identity"], "NOT_VERIFIED")
        self.assertGreaterEqual(len(transport.calls), 1)
        self.assertEqual((self.native.work / "autonomous.marker").read_text(), "autonomous")
        self.assertEqual(trace[-1]["kind"], "runtime.stopped")
        self.assertEqual(trace[-1]["details"]["pending"], [])


class WireContract(TestCase):
    def test_paired_feedback_does_not_turn_stdout_into_an_effect(self):
        from pisces_h01.codec import hashed
        from pisces_h01.continuity.providers.deepseek import verified_results

        grant = policy(uuid4(), millis() + 90_000, b9_flash.CASE_SECONDS, 491_520,
                       live=False, paired_b9=True)
        unit = dict(request="request", provider="deepseek", state="completed", role="monolith",
                    epoch=1, grant=grant.id, thread="thread", fence="fence")
        delivery = dict(parts=["simulated"], simulation=True)
        raw = dict(rc=0, stdout=canonical(delivery), stderr="", final=None)
        action = dict(id="action", epoch=unit["epoch"], request=unit["request"], grant=grant.id,
                      thread=unit["thread"], role=unit["role"], call="call", result=hashed(raw),
                      state="finished", capability="staged_local", rc=0, attempts=1, started=1)
        gate = SimpleNamespace(grant=grant, controls=SimpleNamespace(check=lambda *_: None),
                               sessions=SimpleNamespace(current=lambda _: True),
                               j=SimpleNamespace(epoch=1, get=lambda *_args, **_kw:
                                                 SimpleNamespace(data=action, domains=("synthetic",))))

        def payload():
            row, = verified_results(gate, unit, grant.backends["deepseek"], ("synthetic",),
                                    [("action", raw)])
            return json.loads(row["content"])

        self.assertEqual(payload()["verified_effects"],
                         dict(committed_files=0, simulated_deliveries=0))
        action["effects"] = [dict(operation="slack", receipt="0" * 64)]
        self.assertIsNone(payload()["verified_effects"]["simulated_deliveries"])
        action["effects"] = [dict(operation="slack", receipt=hashed(delivery))]
        self.assertEqual(payload()["verified_effects"]["simulated_deliveries"], 1)
        plan = dict(path="a" * 64, before=None, after="b" * 64)
        action.update(published=[plan], effects=[
            dict(operation="publish", receipt=hashed([plan]), intent=hashed([plan])),
        ])
        self.assertEqual(payload()["verified_effects"],
                         dict(committed_files=1, simulated_deliveries=0))
        action["effects"][0]["receipt"] = "c" * 64
        self.assertIsNone(payload()["verified_effects"]["committed_files"])
        gate.grant = replace(grant, event_dm=False)
        self.assertEqual(payload(), raw)

    def test_reported_command_fault_only_preserves_fixed_exit_codes_and_fields(self):
        from pisces_h01.continuity.diagnostics import reported_command_fault

        self.assertEqual(reported_command_fault(75, '{"error":"writer_busy"}\n'), "writer_busy")
        self.assertEqual(reported_command_fault(2, '{"error":"literal_message"}\n'), "literal_message")
        refusal = "request refused (literal_message). See continuity share --help.\n"
        self.assertEqual(reported_command_fault(75, refusal), "literal_message")
        self.assertIsNone(reported_command_fault(2, refusal))
        self.assertIsNone(reported_command_fault(75, refusal + "second line"))
        for rc, text in ((2, '{"error":"writer_busy"}'), (75, '{"error":"personal fixture marker"}'),
                         (75, '{"error":"writer_busy","debug":"not disclosed"}'),
                         (75, '{"error":"backlog","error":"writer_busy"}'),
                         (75, 'more text\n{"error":"writer_busy"}'), (0, '{"error":"literal_message"}')):
            self.assertIsNone(reported_command_fault(rc, text))

    def test_ordinary_one_minute_api_cadence_preserves_budget(self):
        ident, until = uuid4(), millis() + 180_000
        normal = policy(ident, until, None, 491_520, live=False)
        paced = policy(ident, until, None, 491_520, live=False, api_interval=60)
        self.assertEqual(paced, replace(normal, scheduling=replace(normal.scheduling, idle_ms=60_000)))
        self.assertEqual(paced.backends, normal.backends)
        with TemporaryDirectory() as folder:
            authority = Authority(Path(folder), ident, None, 491_520, live=False, api_interval=60)
            self.assertEqual(authority.minimum_interval, 60)
            self.assertEqual(authority.grant.scheduling.idle_ms, 60_000)
        with self.assertRaisesRegex(Rejected, "autonomy_cadence"):
            policy(ident, until, b9_flash.CASE_SECONDS, 491_520, live=False, paired_b9=True, api_interval=60)

    def test_metered_b9_keeps_permits_and_rejects_unfunded_or_wider_scopes(self):
        ident, until = uuid4(), millis() + 180_000
        cap = 163_840
        paired = policy(ident, until, b9_flash.CASE_SECONDS, cap, live=True, paired_b9=True,
                        request_metered=True)
        self.assertEqual(paired.calls, 3)
        self.assertEqual(paired.backends["deepseek"].cost_cap, cap)
        legacy = policy(ident, until, b9_flash.CASE_SECONDS, cap, live=True, paired_b9=True)
        self.assertEqual(legacy.calls, 1)
        with self.assertRaisesRegex(Rejected, "autonomy_budget"):
            policy(ident, until, b9_flash.CASE_SECONDS, cap - 1, live=True, paired_b9=True,
                   request_metered=True)
        with self.assertRaisesRegex(Rejected, "b9_metered_batch_scope"):
            policy(ident, until, None, cap, live=True, request_metered=True)
        with self.assertRaisesRegex(Rejected, "b9_metered_batch_scope"):
            policy(ident, until, b9_flash.CASE_SECONDS, 491_521, live=True, paired_b9=True,
                   request_metered=True)

    def test_external_pipe_accepts_only_the_bound_synthetic_b9_event_grant(self):
        now = millis()
        b9 = policy(uuid4(), now + 180_000, b9_flash.CASE_SECONDS, 491_520,
                    live=False, paired_b9=True)
        ordinary = policy(uuid4(), now + 180_000, None, 491_520, live=False)
        opening = sha256(b"Synthetic B9 fixture").hexdigest()

        def session(grant, link):
            provider = DeepSeek(grant.backends["deepseek"], link)
            return Sessions(None, Controls(grant), {"deepseek": provider})

        legacy = wire.Pipe(None, None, b9, live=True)
        with self.assertRaisesRegex(Rejected, "provider_unverified"):
            session(b9, legacy).check("deepseek", "monolith", {"synthetic"})

        scoped = wire.Pipe(None, None, b9, live=True, paired_opening=opening)
        self.assertEqual(session(b9, scoped).check("deepseek", "monolith", {"synthetic"}),
                         b9.backends["deepseek"])
        self.assertFalse(scoped.approved(replace(b9, id=uuid4())))
        for wider_grant in (replace(b9, event_dm=False), replace(b9, initiative_limit=2), ordinary):
            self.assertFalse(wire.Pipe(None, None, wider_grant, live=True,
                                       paired_opening=opening).approved(wider_grant))
        self.assertTrue(wire.Pipe(None, None, ordinary, live=True).approved(ordinary))
        with self.assertRaises(Rejected):
            wire.Pipe(None, None, b9, live=True, paired_opening="bad")

    def test_paired_flash_b9_is_opt_in_and_independently_bounded(self):
        ident, until = uuid4(), millis() + 180_000
        ordinary = policy(ident, until, None, 491_520, live=False)
        paired = policy(ident, until, b9_flash.CASE_SECONDS, 491_520, live=False, paired_b9=True)
        self.assertFalse(ordinary.paired_dm or ordinary.event_dm)
        self.assertTrue(paired.paired_dm and paired.event_dm)
        self.assertEqual(set(paired.backends), {"deepseek"})
        self.assertEqual(paired.calls, 3)
        self.assertEqual(paired.backends["deepseek"].domains, ("synthetic",))
        with self.assertRaisesRegex(Rejected, "b9_mode"):
            policy(ident, until, b9_flash.CASE_SECONDS, 491_520, live=False, paired_b9=True, help_pilot=True)

    def test_paired_effort_changes_no_permit_or_cost_limit(self):
        ident, until = uuid4(), millis() + 180_000
        maximum = policy(ident, until, b9_flash.CASE_SECONDS, 491_520, live=False, paired_b9=True)
        high = policy(ident, until, b9_flash.CASE_SECONDS, 491_520, live=False, paired_b9=True, effort="high")
        self.assertEqual(high, replace(maximum, effort="high"))
        self.assertNotEqual(high.fingerprint, maximum.fingerprint)
        self.assertEqual(high.choices("deepseek", "monolith")["effort"], "high")
        with self.assertRaisesRegex(Rejected, "b9_effort_scope"):
            policy(ident, until, None, 491_520, live=False, effort="high")

    def test_paired_flash_b9_rejects_mismatched_and_assigned_openings(self):
        packet = dict(goal="", local_documents=[], paired_events_oldest_first=[
            dict(sequence=1, source="synthetic", ref="fixture-first", text="An opening."),
        ])
        raw = canonical(packet).encode()
        self.assertEqual(b9_flash.opening(raw, sha256(raw).hexdigest()), packet)
        with self.assertRaisesRegex(Rejected, "b9_opening_digest"):
            b9_flash.opening(raw+b" ", sha256(raw).hexdigest())
        assigned = canonical(dict(packet, goal="Complete a supplied task.")).encode()
        with self.assertRaisesRegex(Rejected, "b9_supplied_goal"):
            b9_flash.opening(assigned, sha256(assigned).hexdigest())

    def test_session_requires_matching_projection_before_claiming_window(self):
        class ReportFixture(Authority):
            async def run(self):
                self.rows.append(dict(unit=uuid4(), status="terminal", http=200, completion="fixture",
                                      hold=163_840, usage=dict(in_tok=142, out_tok=83, cached=30, uncached=112)))
                self.credit = 163_840
                return dict(phase="pause", failures=[], model_input_presentations=1, owner_elapsed_ms=SMOKE * 1000)

        with TemporaryDirectory() as folder, patch.object(deep_autonomy, "Authority", ReportFixture):
            root = Path(folder)
            self.assertEqual(asyncio.run(deep_autonomy.session(root, uuid4(), SMOKE, PEAK_CAP, live=False)), 4)
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["status"], "PARTIAL")
            self.assertEqual(report["request_reservations"], 1)
            self.assertEqual(report["receipts"]["status"], "UNAVAILABLE")

    def test_no_requested_duration_uses_existing_finite_lease(self):
        with TemporaryDirectory() as folder:
            entry = Authority(Path(folder), uuid4(), None, PEAK_CAP, live=False)
            self.assertIsNone(entry.seconds)
            self.assertEqual(entry.span, MAX_LEASE)
            self.assertEqual(entry.grant.duration_ms, (MAX_LEASE - GRANT_MARGIN) * 1000)
            self.assertTrue(entry.grant.scheduling.listen_when_idle)
            self.assertTrue(entry.grant.scheduling.exploration)

    def test_live_shape_is_exactly_two_hours_at_existing_per_request_limits(self):
        grant = policy(uuid4(), millis() + 7_300_000, WINDOW, PEAK_CAP, live=False)
        route = grant.backends["deepseek"]
        self.assertEqual(grant.duration_ms, 7_230_000)
        self.assertEqual(grant.rest_ms, 0)
        self.assertEqual(route.minimum_interval_ms, 0)
        self.assertEqual(route.limit, NATIVE_CAPACITY)
        self.assertLessEqual(route.limit * route.price(route.max_input, route.max_output), PEAK_CAP)
        with self.assertRaisesRegex(Rejected, "autonomy_duration"):
            policy(uuid4(), millis() + 30_000, SMOKE, 1_000_000, live=True)
        with self.assertRaisesRegex(Rejected, "autonomy_budget"):
            policy(uuid4(), millis() + 7_300_000, WINDOW, 1, live=False)

    def test_outer_refuses_before_ready_and_at_money_limit(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            entry = Authority(root, uuid4(), WINDOW, PEAK_CAP, live=False)
            with self.assertRaisesRegex(Rejected, "autonomy_permits"):
                entry.validate({}, b"")
            self.assertEqual(list(root.iterdir()), [])
            entry.ready = True
            entry.credit = entry.cap
            with self.assertRaisesRegex(Rejected, "autonomy_money_limit"):
                entry.validate({}, b"")
            self.assertEqual(list(root.iterdir()), [])

    def test_trace_can_arrive_between_protocol_frames(self):
        async def run(root):
            from pisces_h01.continuity.providers import secure_http as wire

            entry = Authority(root, uuid4(), WINDOW, PEAK_CAP, live=False)
            entry.ready = True
            stream = asyncio.StreamReader()
            row = {"grant": entry.grant.id, "kind": "runtime.opened"}
            stream.feed_data(wire.encode(b"T", row) + wire.encode(b"S", b"fixture"))
            stream.feed_eof()
            self.assertEqual(await entry.receive(stream), (b"S", b"fixture"))
            self.assertEqual(json.loads(entry.trace.read_text()), row)

        with TemporaryDirectory() as folder:
            asyncio.run(run(Path(folder)))
