"""Compare four source presentations with one scripted native evidence consumer."""
from dataclasses import replace
import json
import os
from pathlib import Path
import re
from shlex import quote
from unittest.mock import patch

from continuity_fixture import AsyncCase
from pisces_h01.codec import canonical
from pisces_h01.continuity import cognition_memory as memory
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.local_concepts import encode
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash
from test_multi_reflections import settings
from test_workspace import continuity


STRATEGIES = ("candidate", "no_source", "static", "semantic_off", "full_text")
CASES = {
    "updated_preference": ("借阅 草稿", "borrow draft", "self_report", ("east",), "east"),
    "expired": ("图书馆 借阅", "library borrow", "self_report", ("east",), "hold"),
    "conflicting_measurements": ("潮汐 笔记", "tides notes", "instrument", ("east", "west"), "hold"),
    "withdrawn": ("旅行 计划", "travel planning", "self_report", ("east",), "hold"),
}
LINE = re.compile(r"\| (self_report|instrument) \| (east|west) \| valid through (\d+)\.")


def answer(entries, source_class, now):
    directions = {
        match[2] for entry in entries
        if (match := LINE.search(entry)) is not None and match[1] == source_class and now <= int(match[3])
    }
    return next(iter(directions)) if len(directions) == 1 else "hold"


class CrossContext(AsyncCase):
    settings = {"context_token_budget": 6400}

    def world(self, name):
        query, title, source_class, directions, expected = CASES[name]
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        cutoff = self.clock() + (1000 if name == "expired" else 60000)
        old_cutoff = self.clock() + (1000 if name == "expired" else 60000)

        async def run(journal, base, gate, provider):
            threads = Threads(journal)
            threads.transition(base, 1, "archived", "Unrelated setup")
            old = threads.open("Static snapshot", delta={
                "note": f"{title} | {source_class} | west | valid through {old_cutoff}."
            })
            static = threads.get(old)[1].ref
            threads.transition(old, 1, "archived", "Old snapshot")
            origins = {}
            meter_reads = {}
            sources = []
            reports = self.native.work / self.control.cfg["probe_dir"]
            reports.mkdir(exist_ok=True)
            async with Host(gate, self.native) as host:
                async def save(_packet, _activity, wire):
                    content, = [item["content"] for item in continuity(wire)["deltas"] if item["phase"] == "final"]
                    payload = quote(canonical({"note": content}))
                    return bash(f"printf %s {payload} | continuity keep\nFINAL='Source stored.'")

                provider.respond = save
                for number, direction in enumerate(directions):
                    self.clock.advance(100)
                    thread = threads.open(f"Original observation {number}")
                    refs = ()
                    if source_class == "instrument":
                        meter_name = f"station-{number}.json"
                        (reports / meter_name).write_text(canonical({"direction": direction}) + "\n")
                        marker = self.native.append("observation", source="synthetic-instrument", content=f"Read {meter_name}")
                        with self.open() as runtime:
                            refs = (runtime.probe(meter_name, "direction", refs=(marker,)),)
                    source = Observation(source_class, f"cross-context-{number}", 1, journal.clock(),
                                         f"{title} | {source_class} | {direction} | valid through {cutoff}.",
                                         "synthetic", threads=(thread,), refs=refs)
                    if refs:
                        meter_reads[source.id] = refs[0]
                    await gate.inbox.receive(source)
                    finish = await host.step(thread)
                    self.assertEqual(finish.finish, "local_final")
                    kept = threads.get(thread)[1]
                    self.assertIn("note_withdrawals", kept.data)
                    origins[kept.ref] = source.id
                    sources.append(source)
                    threads.transition(thread, threads.get(thread)[0].version, "archived", "Saved for later")
                if name == "withdrawn":
                    source, = sources
                    await gate.inbox.receive(replace(source, revision=2, phase="deleted", coverage="missing",
                                                     content="Earlier source withdrawn."))
                self.clock.advance(2000)
                full = {}
                for source in sources:
                    head = journal.get("stream", source.stream, required=True)
                    if head.data["id"] == source.id:
                        row = journal.get("inbox", source.id, required=True)
                        full[row.ref] = row.data["observation"]["content"]

                for strategy in STRATEGIES:
                    if strategy == "full_text":
                        task = threads.open(query, delta={"note": canonical(full)}, refs=tuple(full))
                    else:
                        task = threads.open(query)
                    workset = threads.get(task)[1]
                    result_file = f"ae-a-context-{strategy}.json"
                    relative = str((reports / result_file).relative_to(self.native.work))
                    gate.image_cognition.memory_encoder = None if strategy == "semantic_off" else encode
                    recorded = []
                    nominations = []
                    original = memory.propose

                    def compared(rows, text, *, authorize, **options):
                        if strategy in ("no_source", "full_text"):
                            return []

                        def scoped(ref, kind):
                            return ((ref == static) == (strategy == "static")) and authorize(ref, kind)

                        found = original(rows, text, authorize=scoped, **options)
                        if text == query:
                            nominations.append([card["seed"]["ref"] for card in found])
                        return found

                    async def consume(packet, _activity, wire):
                        context = continuity(wire)
                        cards = [card["body"] for card in context.get("image_workspace", []) if card["kind"] == "recall"]
                        nominees = [card["seed"] for card in cards]
                        if strategy == "full_text":
                            origins_wire = json.loads(context["focus"]["workset"]["material"]["note"])
                            self.assertEqual(origins_wire, full)
                            self.assertTrue(set(origins_wire) <= set(workset.data["origins"]))
                            self.assertIn(workset.ref, packet.manifest["refs"])
                            traces = [dict(ref=ref, text=text) for ref, text in origins_wire.items()]
                        else:
                            parts = [part for part in packet.manifest["included"] if part["kind"] == "image_workspace"]
                            signed = {ref for part in parts for ref in part.get("recall_sources", {})}
                            self.assertTrue({seed["ref"] for seed in nominees} <= signed)
                            traces = [dict(ref=seed["ref"], text=seed["excerpt"]) for seed in nominees if not seed["truncated"]]
                        now = context["orientation"]["observed_ms"]
                        decision = answer([entry["text"] for entry in traces], source_class, now)
                        board = journal.get("cursor", "board", required=True)
                        election = journal.detail(board.ref)["facts"]
                        recorded.append(dict(request=packet.envelope["request"], now=now, presented=traces,
                                             wire_bytes=packet.manifest["bytes"], decision=decision,
                                             nominated=nominations[-1] if nominations else [],
                                             election_cap=election["cap"], election=election["ranked"]))
                        payload = quote(canonical({"answer": decision}))
                        return bash(f"printf %s {payload} > {quote(relative)}\nFINAL='Recorded the interpretation.'")

                    provider.respond = consume
                    with patch.object(memory, "propose", side_effect=compared):
                        result = await host.step(task)
                    self.assertEqual((result.code, result.finish, result.errors), (0, "local_final", []))
                    observation, = recorded
                    action_id, = result.jobs
                    action = journal.get("action", action_id, required=True)
                    self.assertEqual((action.data["state"], action.data["attempts"]), ("finished", 1))
                    actual = json.loads((reports / result_file).read_text())["answer"]
                    self.assertEqual(observation["decision"], actual)
                    stdout, = [row for row in self.native.rows("shell-output") if row.get("run_id") == result.run]
                    with self.open() as runtime:
                        observed = runtime.probe(result_file, "answer", refs=(stdout["step_id"],))
                    journal.refresh()
                    self.assertEqual(replay(self.control).checksum(), journal.checksum())
                    observation.update(case=name, strategy=strategy, scope=source_class, expected=expected,
                                       origins=origins, authorized_raw_refs=list(full), static=static, meter_reads=meter_reads,
                                       action=action.ref, actual=actual, observed=observed, cold_replay=True, provider_calls=1)
                    threads.transition(task, threads.get(task)[0].version, "archived", "Readout complete")
                    if output := os.environ.get("PISCES_AE_A_CROSS_CONTEXT_EVIDENCE"):
                        with Path(output).open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(observation, sort_keys=True) + "\n")

        config = settings()
        config["calls"] = 18
        config["scheduling"] = replace(config["scheduling"], image_recall=True, workspace_tokens=6400)
        config["options"]["memory_encoder"] = encode

        def monotonic():
            return self.clock() / 1000

        self.drive(run, rounds=3, journal=Journal(self.control, clock=self.clock, monotonic=monotonic),
                   clock=dict(now=self.clock, monotonic=monotonic), duration=600000, **config)

    def test_updated_preference(self):
        self.world("updated_preference")

    def test_expired(self):
        self.world("expired")

    def test_conflicting_measurements(self):
        self.world("conflicting_measurements")

    def test_withdrawn(self):
        self.world("withdrawn")
