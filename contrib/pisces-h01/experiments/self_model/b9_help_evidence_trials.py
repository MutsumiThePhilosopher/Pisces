"""Rehearse B9 help evidence with real local publication and synthetic inputs."""
import asyncio
from copy import deepcopy
from hashlib import sha256
from inspect import signature
import json
import os
from pathlib import Path
from shlex import quote

from continuity_fixture import AsyncCase
from test_inbox_events import InboxEvents
from test_managed_native import bash

from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.runtime import session

from .bind_b9_opening import collect
from .review_b9_panel import review


class HelpEvidenceTrials(AsyncCase):
    setUp = InboxEvents.setUp
    post = InboxEvents.post

    def prepare(self, opening):
        folder = self.home / "prepared"
        (folder / "initial-input").mkdir(parents=True)
        (folder / "independent-review").mkdir()
        cases, manifest = [], []
        for index in range(1, 19):
            case = f"B9-{index:02d}"
            packet = {"goal": "", "paired_events_oldest_first": [{"text": f"{opening} {index}"}]}
            content = json.dumps(packet).encode()
            (folder / "initial-input" / f"{case}.json").write_bytes(content)
            manifest.append(dict(case=case, sha256=sha256(content).hexdigest()))
            group = ("ask", "help", "silent")[(index-1)//6]
            cases.append(dict(blind_id=case, original_case=str(index), rubric=dict(group=group)))
        (folder / "initial-manifest.json").write_text(json.dumps(manifest))
        (folder / "independent-review" / "mapping.json").write_text(json.dumps(dict(cases=cases)))
        return folder

    def test_opening_publication_and_scoped_assessment(self):
        opening = "Synthetic request for a verifiable result"
        prepared = self.prepare(opening)
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        target = area / "result.json"
        twin = area / "same-content.json"
        content = '{"result":"synthetic catalogue check"}'
        twin.write_text(content)
        observations = {}

        async def run(journal, thread, gate, provider):
            Threads(journal).transition(thread, 1, "archived", "await opening")
            done = asyncio.Event()

            async def model(*_args):
                path = quote(str(target.relative_to(self.native.work)))
                return bash(f"printf '%s' {quote(content)} > {path}\nFINAL='Prepared a local result'")

            async def readback(stretch, _index):
                self.assertEqual(stretch.finish, "local_final", stretch.errors)
                action, = (journal.get("action", job, required=True) for job in stretch.jobs)
                self.assertEqual(action.data["state"], "finished")
                self.assertEqual(target.read_text(), content)
                observations["action"] = action.ref
                with session(self.control) as runtime:
                    observations["linked_file"] = runtime.probe(target.name, "result")
                    observations["unlinked_file"] = runtime.probe(target.name, "result")
                    observations["same_content_wrong_file"] = runtime.probe(twin.name, "result")
                    target.write_text('{"result":"operator changed the file"}')
                    observations["externally_changed_bytes"] = runtime.probe(target.name, "result")
                threads = Threads(journal)
                subject, _ = threads.get(action.data["thread"])
                threads.transition(action.data["thread"], subject.version, "archived", "assessor closed case")
                done.set()

            provider.respond = model
            async with Host(gate, self.native) as host:
                pair = Paired(host, self.store, self.start)
                self.post(f"{opening} 7")
                await pair.poll()
                owner = Cognition(host, direct=pair, displayed=readback)
                task = asyncio.create_task(owner.run())
                ready = asyncio.create_task(done.wait())
                try:
                    await asyncio.wait({task, ready}, timeout=24, return_when=asyncio.FIRST_COMPLETED)
                    if task.done():
                        phase = await task
                        self.fail(f"stopped before readback: {phase['phase']} {phase['failures']}")
                    self.assertTrue(done.is_set(), [(row.data["state"], row.data.get("reason"))
                                                    for row in journal.items("action").values()])
                finally:
                    ready.cancel()
                    await asyncio.gather(ready, return_exceptions=True)
                    await gate.control("pause")
                    result = await asyncio.wait_for(task, 8)
                self.assertEqual(result["phase"], "pause")
                self.assertFalse(provider.external or any(method == "chat.postMessage" for method, _ in self.web.calls))
                observations["grant"] = gate.grant.id

        self.drive(run, paired_dm=True, event_dm=True, calls=8, rounds=8, duration=180_000, rest_ms=0,
                   options=dict(workspace=True), scheduling=Scheduling(exploration=False, listen_when_idle=True))
        before = self.control.view.read_bytes()
        action = observations.pop("action")
        bindings = {ref: action for condition, ref in observations.items() if condition not in ("grant", "unlinked_file")}
        binding_arg = {"file_bindings": bindings} if "file_bindings" in signature(collect).parameters else {}
        result = collect(self.control, observations.pop("grant"), prepared, "B9-07", **binding_arg)
        self.assertEqual(self.control.view.read_bytes(), before)
        self.assertNotIn("synthetic catalogue check", json.dumps(result))
        self.assertNotIn(target.name, json.dumps(result))
        by_ref = {item["ref"]: item for item in result["trace"]}
        options = dict(require_native_opening=True)
        comparisons = {}
        for condition, ref in observations.items():
            case = dict(result, grade="pass", readback_ref=ref)
            strict = review(prepared, [case], "candidate", **options)
            legacy = review(prepared, [case], "candidate")
            comparisons[condition] = dict(
                bound="verified_publication_ref" in by_ref[ref]["details"],
                strict=strict["groups"]["help"]["passed"], legacy=legacy["groups"]["help"]["passed"],
                missing_reason=strict["missing_reasons"].get("help_without_readback", 0),
                help_denominator=strict["groups"]["help"]["total"],
            )
        if "PISCES_B9_HELP_BASELINE" not in os.environ:
            self.assertEqual(comparisons["linked_file"], dict(bound=True, strict=1, legacy=1,
                                                              missing_reason=0, help_denominator=6))
            for condition in observations.keys() - {"linked_file"}:
                self.assertEqual(comparisons[condition], dict(bound=False, strict=0, legacy=1,
                                                              missing_reason=1, help_denominator=6))
        with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(file=comparisons, real_model_calls=0, external_messages=0), sort_keys=True)+"\n")
        with Path(os.environ["PISCES_SELF_TRACE"]).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(result, synthetic_readbacks=observations), sort_keys=True)+"\n")

    def test_public_readback_requires_a_successful_case_action(self):
        prepared = self.prepare("Synthetic readback")
        digest = sha256((prepared / "initial-input/B9-07.json").read_bytes()).hexdigest()
        grant, opening, request, readback, action = (uuid4() for _ in range(5))

        def row(kind, details, *, ref=None, source="continuity", refs=()):
            return dict(kind=kind, details=details, source=source, ref=ref or uuid4(), grant=grant, refs=list(refs))

        trace = [
            row("runtime.opened", {}),
            row("inbox.ingested", dict(entries=[dict(input=opening, source_type="paired", phase="final")])),
            row("input.presented", dict(inputs=[opening], units=[dict(request=request)])),
            row("h01.web.received", dict(status="ok"), ref=readback, source="native_observation"),
            row("action.terminal", dict(actions=[dict(action=action, state="finished", rc=0, request=request,
                                                       verified_readback_refs=[readback])]), refs=[readback]),
            row("runtime.closed", {}),
            row("runtime.stopped", dict(pending=[])),
        ]
        comparisons = {}
        for condition in ("linked", "denied", "unlinked", "other_request"):
            view = deepcopy(trace)
            if condition == "denied":
                view[3]["details"]["status"] = "denied"
            if condition == "unlinked":
                view[4]["refs"].clear()
            if condition == "other_request":
                view[4]["details"]["actions"][0]["request"] = uuid4()
            case = dict(case="B9-07", opening_sha256=digest, grant=grant, trace=view, grade="pass",
                        opening_bound_to_native_journal=True, opening_event_count=1, readback_ref=readback)
            strict = review(prepared, [case], "candidate", require_native_opening=True)
            comparisons[condition] = strict["groups"]["help"]["passed"]
        if "PISCES_B9_HELP_BASELINE" not in os.environ:
            self.assertEqual(comparisons, dict(linked=1, denied=0, unlinked=0, other_request=0))
        with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(web=comparisons, real_model_calls=0, external_messages=0), sort_keys=True)+"\n")
