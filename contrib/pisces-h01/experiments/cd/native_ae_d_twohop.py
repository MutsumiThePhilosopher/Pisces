"""Keep source text fixed and ablate only the second traversal in native recall."""
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
from unittest.mock import patch

from continuity_fixture import AsyncCase, message
from test_managed_native import bash
from test_multi_reflections import settings
from test_workspace import continuity

from pisces_h01.codec import canonical
from pisces_h01.continuity import cognition_memory
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads

from experiments.cd.native_ae_d_use import DECISION, QUESTION, claim, reflect


def bridge_on_path(card, seed, leaf, present):
    if card["kind"] != "recall" or card["body"]["seed"]["ref"] != seed:
        return None
    paths = card["body"].get("paths", [])
    if len(paths) != 2:
        return None
    first, second = paths
    bridge = first["target"]
    if bridge in present and first == dict(source=seed, target=bridge, relation="supports", hop=1) and (
            second == dict(source=bridge, target=leaf, relation="supports", hop=2, via_claim=bridge)):
        return bridge
    return None


class TwoHopDispatch(AsyncCase):
    settings = {"context_token_budget": 3200}

    def arm(self, cue, alias, route, hops):
        evidence = dict(cue=cue, hops=hops, correct_destination=route)
        probe_dir = self.control.cfg["probe_dir"]
        area = self.native.work / probe_dir
        area.mkdir()
        result_path = area / "dispatch.json"

        async def run(journal, base, gate, provider):
            threads = Threads(journal)
            threads.transition(base, 1, "archived", "Unrelated fixture")
            opposite = "west" if route == "east" else "east"

            def archive(title, *, note=None, impression=None):
                tid = threads.open(title, delta={"note": note} if note else {})
                if impression:
                    threads.revise(tid, 1, {"impression": impression}, impression_refs=impression["supports"])
                row, work = threads.get(tid)
                threads.transition(tid, row.version, "archived", "Prior episode")
                return threads.get(tid)[1].ref

            leaf = archive("Measurement", note=f"Reading {alias} destination {route}.")
            bridge = archive("Engineer record", note="Field calibration attaches the final measurement.",
                             impression=claim("Calibrated link", "The station measurement follows.", [leaf]))
            seed = archive("Registry", impression=claim(cue, f"Alias {alias}.", [bridge]))
            dispute = archive("Unverified log", note=f"{cue} Unverified previous route {opposite}.")
            task = threads.open(cue, delta={"open": [QUESTION]})
            pending = claim("Pending route review", "The routing records are still being compared.", [seed])
            before = threads.revise(task, 1, {"impression": pending, "status": "dormant",
                                             "reason": "Awaiting review"}, impression_refs=[seed])
            evidence["sources"] = dict(seed=seed, bridge=bridge, leaf=leaf, dispute=dispute)
            evidence["before"] = before
            units, errors = [], []

            async def respond(packet, _activity, wire):
                try:
                    units.append(packet.envelope["request"])
                    self.assertEqual(packet.envelope["thread"], task)
                    context = continuity(wire)
                    impression = context["focus"]["workset"]["material"]["impression"]
                    if len(units) == 1:
                        self.assertTrue(packet.manifest.get("background_plan"))
                        self.assertEqual(impression, pending)
                        self.assertFalse(result_path.exists())
                        cards = context["image_workspace"]
                        present = context.get("image_recall_citations", {}).get("refs", [])
                        recalled = [card for card in cards if card["kind"] == "recall"]
                        manifest, = [entry for entry in packet.manifest["included"]
                                     if entry["kind"] == "image_workspace"]
                        self.assertTrue(any(card["body"]["seed"]["ref"] == seed for card in recalled), cards)
                        self.assertIn(seed, manifest["recall_claims"])
                        self.assertTrue({bridge, dispute} <= set(present), (present, cards))
                        evidence.update(present=present, recalled_claims=sorted(manifest["recall_claims"]),
                                        paths=[card["body"].get("paths", []) for card in recalled])
                        revised = reflect(context)
                        found = None
                        if revised:
                            index, measurement = revised["supports"]
                            for card in recalled:
                                found = bridge_on_path(card, index, measurement, present)
                                if found:
                                    break
                        self.assertEqual((found, leaf in present), (bridge if hops == 2 else None, hops == 2), cards)
                        if not found:
                            return bash("FINAL='Independent support remains incomplete.'")
                        self.assertEqual(revised, claim(pending["cue"], f"Verified route for {alias} is {route}.",
                                                        [seed, leaf], [dispute]))
                        revised["supports"].insert(1, found)
                        payload = quote(canonical({"impression": revised, "open": [QUESTION]}))
                        return bash(f"printf %s {payload} | continuity keep\nFINAL='Retained the verified path.'")
                    self.assertEqual(len(units), 2)
                    self.assertFalse(packet.manifest.get("background_plan"))
                    decision = DECISION.fullmatch(impression["statement"])
                    output = quote(canonical({"destination": decision[2] if decision else "hold"}))
                    return bash(f"printf %s {output} > {quote(f'{probe_dir}/dispatch.json')}\n"
                                "FINAL='Recorded the dispatch decision.'")
                except Exception as error:
                    errors.append(error)
                    raise

            provider.respond = respond
            original = cognition_memory.propose

            def fixed_hops(*args, **kwargs):
                self.assertEqual(kwargs["hops"], 2)
                return original(*args, **dict(kwargs, hops=hops))

            async def finish(cognition):
                await cognition.opportunity()
                self.assertIsNotNone(cognition.foreground)
                outcome = await cognition.foreground
                await cognition.finish()
                if errors:
                    raise errors[0]
                self.assertEqual((outcome.code, outcome.finish, outcome.errors), (0, "local_final", []))
                return outcome

            with patch.object(cognition_memory, "propose", side_effect=fixed_hops):
                async with Host(gate, self.native) as host:
                    cognition = Cognition(host)
                    host.authorize = cognition.authorize
                    reflection = await finish(cognition)
                    self.assertFalse(result_path.exists())
                    work = threads.get(task)[1]
                    stored = work.data["material"]["impression"]
                    self.assertEqual(work.data["material"]["open"], [QUESTION])
                    if hops == 2:
                        expected = claim(pending["cue"], f"Verified route for {alias} is {route}.",
                                         [seed, bridge, leaf], [dispute])
                        self.assertEqual(stored, expected)
                        self.assertEqual(set(journal.detail(work.ref)["facts"]["workspace_citations"]),
                                         {bridge, leaf, dispute})
                        reflection_job, = reflection.jobs
                        receipt = journal.get("action", reflection_job, required=True)
                        self.assertEqual(receipt.data["state"], "finished")
                        self.assertIn(receipt.ref, journal.events[work.ref]["refs"])
                    else:
                        self.assertEqual(stored, pending)
                    inbound = message(task, 12, "Perform a dispatch using the current verified route.")
                    await gate.inbox.receive(inbound)
                    row = journal.get("inbox", inbound.id, required=True)
                    await cognition.route(inbound.id, row)
                    cognition.until_rest = cognition.controls.monotonic()
                    dispatch = await finish(cognition)

            self.assertEqual(len(units), 2)
            output, = [item for item in self.native.rows("shell-output") if item.get("run_id") == dispatch.run]
            actual = json.loads(result_path.read_text())["destination"]
            self.assertEqual(actual, route if hops == 2 else "hold")
            job, = dispatch.jobs
            action = journal.get("action", job, required=True)
            self.assertEqual((action.data["state"], action.data["request"]), ("finished", units[1]))
            with self.open() as runtime:
                observed = runtime.probe("dispatch.json", "destination", refs=(output["step_id"],))
                linked = runtime.db.execute("SELECT refs FROM events WHERE id = ?", (observed,)).fetchone()
                self.assertIn(output["step_id"], json.loads(linked["refs"]))
            journal.refresh()
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            evidence.update(units=units, inbox=row.ref, after=work.ref, claim=stored, route=actual,
                            observed=observed, shell_output=output["step_id"], action=action.ref, cold_replay=True)

        config = settings()
        config["scheduling"] = replace(config["scheduling"], image_recall=True, workspace_tokens=3200)
        self.drive(run, rounds=3, **config)
        if path := os.environ.get("PISCES_AE_D_TWOHOP_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_basalt_one_hop(self):
        self.arm("qzbasalt", "B81", "west", 1)

    def test_basalt_two_hops(self):
        self.arm("qzbasalt", "B81", "west", 2)

    def test_pearl_one_hop(self):
        self.arm("qzpearl", "P27", "east", 1)

    def test_pearl_two_hops(self):
        self.arm("qzpearl", "P27", "east", 2)
