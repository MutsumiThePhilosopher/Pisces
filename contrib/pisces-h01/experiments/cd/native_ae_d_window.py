"""Compare D's ranked board and presented evidence under bounded local windows."""
from dataclasses import replace
from itertools import combinations
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase
from test_managed_native import bash
from test_multi_reflections import settings
from test_workspace import continuity

from pisces_h01.codec import canonical
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.common_workspace import carrier, publication
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.workspace import display

from experiments.cd.native_ae_d_use import QUESTION, claim, reflect


def coverage(card, sources):
    if card["kind"] == "reflect":
        return {"reflect"}
    if card["kind"] != "recall":
        return set()
    body = card["body"]
    refs = {entry["ref"] for entry in [body["seed"], *body["linked"]] if not entry["truncated"]}
    roles = set()
    if {sources["index"], sources["measurement"]} <= refs:
        roles.add("join")
    if sources["dispute"] in refs:
        roles.add("dispute")
    return roles


class ReflectionWindow(AsyncCase):
    budget = 1200

    @property
    def settings(self):
        return {"context_token_budget": self.budget}

    def arm(self, compact):
        budget = self.budget
        evidence = {"budget": budget, "compact": compact}
        cue = "qzbasalt"

        async def run(journal, base, gate, provider):
            threads = Threads(journal)
            threads.transition(base, 1, "archived", "Unrelated fixture")

            def archive(topic, note):
                tid = threads.open(topic, delta={"note": note})
                threads.transition(tid, 1, "archived", "Prior episode")
                return threads.get(tid)[1].ref

            measurement = archive("Station log", "Reading B81 destination west.")
            decoy = archive("Other station", "Reading M91 destination east.")
            suggestion = f"{cue} Unverified previous route"
            suggestion += "." if compact else " from an unsigned label."
            dispute = archive("Prior suggestion", suggestion)
            index = threads.open("Registry record")
            index_ref = threads.revise(index, 1, {"impression": claim(cue, "Alias B81.", [measurement])},
                                       impression_refs=[measurement])
            threads.transition(index, 2, "archived", "Prior episode")
            task = threads.open(cue, delta={"open": [QUESTION]})
            statement = "Comparison pending." if compact else "The routing records are still being compared."
            preliminary = claim("Pending route review", statement, [index_ref])
            before = threads.revise(task, 1, {"impression": preliminary, "status": "dormant",
                                             "reason": "Awaiting review"}, impression_refs=[index_ref])
            sources = dict(index=index_ref, measurement=measurement, dispute=dispute, decoy=decoy)
            evidence.update(sources=sources, author_text_bytes=len((suggestion + statement).encode()))
            errors = []

            async def respond(packet, _activity, wire):
                try:
                    self.assertEqual(packet.envelope["thread"], task)
                    self.assertTrue(packet.manifest.get("background_plan"))
                    context = continuity(wire)
                    cursor = journal.get("cursor", "board", required=True)
                    self.assertEqual(cursor.data["budget"], budget)
                    board = gate.compiler.workspace
                    facts = journal.detail(cursor.ref)["facts"]
                    selected = {}
                    wire_ids = {}
                    for ident in cursor.data["selected"]:
                        row = journal.get("workspace", ident, required=True)
                        selected[ident] = display(ident, row.data, row.ref)
                        if row.data["content"]["kind"] not in ("common_reflection", "common_recall"):
                            continue
                        proof = publication(board, ident, row, task) if gate.cfg.common_projection else None
                        if not gate.cfg.common_projection or proof:
                            card, _ = carrier(ident, row, task, proof)
                            wire_ids[ident] = card["id"]
                    self.assertEqual(board._charge(list(selected.values())), cursor.data["charged"])
                    cards = context["image_workspace"]
                    roles = {card["id"]: coverage(card, sources) for card in cards}
                    candidates = [ident for ident, wire_id in wire_ids.items() if roles.get(wire_id)]
                    required = {"reflect", "join", "dispute"}
                    charges = [board._charge([selected[ident] for ident in group])
                               for size in range(1, len(candidates) + 1)
                               for group in combinations(candidates, size)
                               if set().union(*(roles[wire_ids[ident]] for ident in group)) == required]
                    proposal = reflect(context)
                    if proposal or budget == 6400:
                        self.assertEqual(proposal, claim(preliminary["cue"], "Verified route for B81 is west.",
                                                          [index_ref, measurement], [dispute]))
                        self.assertTrue(charges)
                    evidence.update(board_ref=cursor.ref, charge_unit=facts["charge"],
                                    charged=cursor.data["charged"], ranked=facts["ranked"],
                                    selected=[dict(id=ident, charge=board._charge([entry]))
                                              for ident, entry in selected.items()],
                                    wire_cards=[dict(id=card["id"], kind=card["kind"],
                                                     roles=sorted(roles[card["id"]])) for card in cards],
                                    wire_card_bytes=len(canonical(cards).encode()),
                                    present=context.get("image_recall_citations", {}).get("refs", []),
                                    minimum_cover_charge=min(charges) if charges else None, proposal=proposal)
                    return bash("FINAL='Synthetic review finished.'")
                except Exception as error:
                    errors.append(error)
                    raise

            provider.respond = respond
            async with Host(gate, self.native) as host:
                cognition = Cognition(host)
                host.authorize = cognition.authorize
                await cognition.opportunity()
                self.assertIsNotNone(cognition.foreground)
                result = await cognition.foreground
                await cognition.finish()
            if errors:
                raise errors[0]
            self.assertEqual((result.code, result.finish, result.errors), (0, "local_final", []))
            self.assertEqual(len(provider.calls), 1)
            recovered = threads.get(task)[1]
            self.assertEqual(recovered.data["material"]["impression"], preliminary)
            self.assertEqual(recovered.data["material"]["open"], [QUESTION])
            journal.refresh()
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            evidence.update(before=before, after=recovered.ref, cold_replay=True)

        config = settings()
        config["scheduling"] = replace(config["scheduling"], image_recall=True, workspace_tokens=budget)
        self.drive(run, rounds=3, **config)
        if path := os.environ.get("PISCES_AE_D_WINDOW_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_standard(self):
        self.arm(False)

    def test_compact(self):
        self.arm(True)


class MiddleWindow(ReflectionWindow):
    budget = 2400


class WideWindow(ReflectionWindow):
    budget = 6400
