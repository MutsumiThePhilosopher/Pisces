"""D DEV: vary a signed archive edge before reflection and measure a later task."""
from dataclasses import replace
import json
import os
from pathlib import Path
import re
from shlex import quote

from continuity_fixture import AsyncCase, message
from test_managed_native import bash
from test_multi_reflections import settings
from test_workspace import continuity

from pisces_h01.codec import canonical
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads


ALIAS = re.compile(r"\bAlias ([A-Z0-9]+)\b")
READING = re.compile(r"\bReading ([A-Z0-9]+) destination (east|west)\b")
DECISION = re.compile(r"Verified route for ([A-Z0-9]+) is (east|west)\.")
QUESTION = "Verify destination using the joined routing records."


def claim(cue, statement, supports, challenges=()):
    return dict(cue=cue, statement=statement, supports=list(supports), challenges=list(challenges),
                assessment="revised" if challenges else "tentative")


def reflect(context):
    cited = set(context.get("image_recall_citations", {}).get("refs", ()))
    prior = context["focus"]["workset"]["material"]["impression"]
    recall = [card["body"] for card in context.get("image_workspace", ()) if card["kind"] == "recall"]
    entries = {entry["ref"]: entry["excerpt"] for card in recall
               for entry in [card["seed"], *card["linked"]] if entry["ref"] in cited}
    dispute = next((ref for ref, text in entries.items() if "Unverified previous route" in text), None)
    for card in recall:
        seed = card["seed"]
        alias = ALIAS.search(seed["excerpt"])
        if seed["ref"] not in prior["supports"] or seed["truncated"] or not alias or not dispute:
            continue
        for linked in card["linked"]:
            sample = READING.search(linked["excerpt"])
            if linked["ref"] in cited and sample and sample[1] == alias[1]:
                return claim(prior["cue"], f"Verified route for {alias[1]} is {sample[2]}.",
                             [seed["ref"], linked["ref"]], [dispute])
    return None


class ReflectionUse(AsyncCase):
    settings = {"context_token_budget": 6400}

    def arm(self, cue, alias, expected, connected):
        evidence = {"cue": cue, "connected": connected}
        probe_dir = self.control.cfg["probe_dir"]
        area = self.native.work / probe_dir
        area.mkdir()
        result = area / "dispatch.json"
        opposite = "east" if expected == "west" else "west"

        async def run(journal, base, gate, provider):
            threads = Threads(journal)
            threads.transition(base, 1, "archived", "Unrelated fixture")

            def archive(topic, note):
                tid = threads.open(topic, delta={"note": note})
                threads.transition(tid, 1, "archived", "Prior episode")
                return threads.get(tid)[1].ref

            measurement = archive("Station log", f"Reading {alias} destination {expected}.")
            decoy = archive("Other station", f"Reading M91 destination {opposite}.")
            dispute = archive("Prior suggestion", f"{cue} Unverified previous route from an unsigned label.")
            index = threads.open("Registry record")
            source = measurement if connected else decoy
            index_ref = threads.revise(index, 1, {"impression": claim(cue, f"Alias {alias}.", [source])},
                                       impression_refs=[source])
            threads.transition(index, 2, "archived", "Prior episode")
            task = threads.open(cue, delta={"open": [QUESTION]})
            preliminary = claim("Pending route review", "The routing records are still being compared.", [index_ref])
            before = threads.revise(task, 1, {"impression": preliminary, "status": "dormant",
                                             "reason": "Awaiting review"}, impression_refs=[index_ref])
            recalled = gate.image_cognition._memory({"synthetic"}, cue, include_intentions=True)
            self.assertTrue(any(hit["seed"]["ref"] == index_ref and any(row["ref"] == source for row in hit["linked"])
                                for hit in recalled), recalled)
            evidence.update(sources={"index": index_ref, "measurement": measurement, "decoy": decoy,
                                     "dispute": dispute, "linked": source}, before=before)
            calls = []

            async def respond(packet, _activity, wire):
                self.assertEqual(packet.envelope["thread"], task)
                context = continuity(wire)
                self.assertEqual(context["focus"]["topic"], cue)
                material = context["focus"]["workset"]["material"]
                calls.append(packet.envelope["request"])
                if packet.manifest.get("background_plan"):
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(material["impression"], preliminary)
                    self.assertFalse(result.exists())
                    self.assertTrue(any(card["kind"] == "reflect" for card in context["image_workspace"]))
                    present = context.get("image_recall_citations", {}).get("refs", [])
                    board = journal.get("cursor", "board")
                    self.assertIn(source, present,
                                  (context["image_workspace"], journal.detail(board.ref)["facts"]["ranked"]))
                    evidence["presented_refs"] = present
                    proposal = reflect(context)
                    if not proposal:
                        return bash("FINAL='The independent records do not identify the same subject.'")
                    payload = quote(canonical({"impression": proposal, "open": [QUESTION]}))
                    return bash(f"printf %s {payload} | continuity keep\nFINAL='Retained the joined observation.'")

                self.assertEqual(len(calls), 2)
                self.assertTrue(any("Perform a dispatch" in card["body"].get("content", "")
                                    for card in context["image_workspace"] if card["kind"] == "observation"))
                match = DECISION.fullmatch(material["impression"]["statement"])
                data = quote(canonical({"destination": match[2] if match else "hold"}))
                path = quote(f"{probe_dir}/dispatch.json")
                return bash(f"printf %s {data} > {path}\nFINAL='Recorded dispatch decision.'")

            provider_errors = []

            async def fixture_response(packet, activity, wire):
                try:
                    return await respond(packet, activity, wire)
                except Exception as error:
                    provider_errors.append(error)
                    raise

            provider.respond = fixture_response
            async with Host(gate, self.native) as host:
                cognition = Cognition(host)
                host.authorize = cognition.authorize
                await cognition.opportunity()
                self.assertIsNotNone(cognition.foreground)
                reflection = await cognition.foreground
                await cognition.finish()
                if provider_errors:
                    raise provider_errors[0]
                self.assertEqual((reflection.code, reflection.finish, reflection.errors), (0, "local_final", []))
                self.assertFalse(gate.image_cognition._idle_state()[1].get("active"))
                self.assertFalse(result.exists())
                recovered = threads.get(task)[1]
                actual = recovered.data["material"]["impression"]
                expected_claim = claim(preliminary["cue"], f"Verified route for {alias} is {expected}.",
                                       [index_ref, measurement], [dispute]) if connected else preliminary
                self.assertEqual(actual, expected_claim)
                self.assertEqual(recovered.data["material"]["open"], [QUESTION])
                self.assertIn(source, evidence["presented_refs"])
                self.assertNotIn(decoy if connected else measurement, evidence["presented_refs"])
                if connected:
                    self.assertNotEqual(recovered.ref, before)
                    record = journal.detail(recovered.ref)
                    self.assertEqual(set(record["facts"]["workspace_citations"]), {dispute, measurement})
                    action_id, = reflection.jobs
                    receipt = journal.get("action", action_id, required=True)
                    self.assertEqual(receipt.data["state"], "finished")
                    self.assertIn(receipt.ref, journal.events[recovered.ref]["refs"])
                    self.assertIn(calls[0], reflection.units)
                fresh = message(task, 12, "Perform a dispatch using the current verified route.")
                await gate.inbox.receive(fresh)
                inbound = journal.get("inbox", fresh.id, required=True)
                await cognition.route(fresh.id, inbound)
                cognition.until_rest = cognition.controls.monotonic()
                await cognition.opportunity()
                self.assertIsNotNone(cognition.foreground)
                dispatch = await cognition.foreground
                await cognition.finish()
                if provider_errors:
                    raise provider_errors[0]

            self.assertEqual((dispatch.code, dispatch.finish, dispatch.errors), (0, "local_final", []))
            self.assertEqual(len(calls), 2)
            self.assertFalse(gate.ledger.pending())
            action_id, = dispatch.jobs
            action = journal.get("action", action_id, required=True)
            self.assertEqual(action.data["state"], "finished")
            self.assertEqual(action.data["request"], calls[1])
            output, = [row for row in self.native.rows("shell-output") if row.get("run_id") == dispatch.run]
            actual_route = json.loads(result.read_text())["destination"]
            self.assertEqual(actual_route, expected if connected else "hold")
            with self.open() as runtime:
                observation = runtime.probe("dispatch.json", "destination", refs=(output["step_id"],))
                record = runtime.db.execute("SELECT refs FROM events WHERE id = ?", (observation,)).fetchone()
                self.assertIn(output["step_id"], json.loads(record["refs"]))
            journal.refresh()
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            evidence.update(claim=actual, after=recovered.ref, inbox=inbound.ref, unit_ids=calls,
                            action=action.ref, shell_output=output["step_id"], observed=observation,
                            route=actual_route, expected=expected, cold_replay=True)

        config = settings()
        config["scheduling"] = replace(config["scheduling"], image_recall=True, workspace_tokens=6400)
        self.drive(run, rounds=3, **config)
        if path := os.environ.get("PISCES_AE_D_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_basalt_linked(self):
        self.arm("qzbasalt", "B81", "west", True)

    def test_basalt_other_subject(self):
        self.arm("qzbasalt", "B81", "west", False)

    def test_pearl_linked(self):
        self.arm("qzpearl", "P27", "east", True)

    def test_pearl_other_subject(self):
        self.arm("qzpearl", "P27", "east", False)
