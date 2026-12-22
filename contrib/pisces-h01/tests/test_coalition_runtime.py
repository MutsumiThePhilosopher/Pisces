"""An opt-in coalition changes the material actually presented by the gateway."""
from dataclasses import asdict, replace
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import hashed
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.workspace import optional, seen
from test_workspace import continuity


class CoalitionRuntime(AsyncCase):
    def arm(self, enabled, aliases=False):
        async def scenario(j, t, g, provider):
            w = g.compiler.workspace
            ref = j.emit("workspace.proposed", facts=dict(changed=0))
            alone = optional("goal", {"text":"baseline only"}, [j.control.root], j.clock(), .80)
            group = optional("memory", {"text":"joined evidence"}, [ref], j.clock(), .70)
            partner = optional("recap", {"text":"related evidence"}, [ref], j.clock(), .60)
            expected = (group if enabled else alone)["id"]
            presentations = []

            async def model(pkt, _activity, out):
                bits = continuity(out)["broadcast"]
                self.assertEqual([b["id"] for b in bits], [expected])
                presentations.append(bits[0]["value"]["data"]["text"])
                return "I received " + presentations[-1]

            provider.respond = model
            candidates = [alone, group, partner]
            if aliases:
                candidates.extend(optional("recap", {"text":"alias "+str(i)}, [ref], j.clock(),
                                           .57-i/100) for i in range(6))
            with patch.object(w, "_collect",
                              return_value=(candidates, "normal", 1, 1200, [], 0)):
                result = await g.submit(invoke(t))
            self.assertTrue(result.usable, result)
            self.assertEqual(presentations, ["joined evidence" if enabled else "baseline only"])
            board = j.get("cursor", "board")
            self.assertEqual(board.data["selected"], [expected])
            self.assertLessEqual(board.data["charged"], 1200)
            self.assertEqual(j.get("access", seen(t, expected)).data["state"], "presented")
            ranked = j.detail(board.ref)["facts"]["ranked"]
            self.assertEqual("coalition_bonus" in ranked[0], enabled)
            # Ranking opt-in must not grant a consumer a new authority.
            self.assertEqual(j.get("thread", t).version, 1)

            old = replace(g.grant, scheduling=Scheduling())
            before = asdict(old)
            self.assertIs(before.pop("event_dm"), False)
            for field in ("terra_spent", "flash_paid_micro", "initiative_limit",
                          "followups", "reply_parts", "coalesce_ms"):
                before.pop(field)
            # The a8affa0 format predates all three optional settings. Pin
            # its complete scheduling value independently of current defaults.
            self.assertFalse(old.scheduling.coalition_rank)
            self.assertFalse(old.scheduling.image_cognition)
            self.assertTrue(old.scheduling.image_recall)
            before["scheduling"]=dict(admitted=8,ready_gap=16,lease=2,urgent=4,
                retain_focus=True,background=3,broadcast=True,worksets=True,batch=128,
                batch_ms=25,queue=32,idle_ms=300000,context_bytes=98304,workspace_tokens=1200,
                broadcast_ms=300000,fresh_ms=120000,projection_ms=5000,repeat_limit=2,
                exploration=True)
            self.assertEqual(old.fingerprint, hashed(before))
            experiment=replace(old,scheduling=Scheduling(image_cognition=True))
            without=replace(old,scheduling=Scheduling(image_cognition=True,image_recall=False))
            self.assertEqual(len({old.fingerprint,experiment.fingerprint,without.fingerprint}),3)
            self.assertNotEqual(old.fingerprint,
                                replace(old, scheduling=Scheduling(coalition_rank=True)).fingerprint)
        self.drive(scenario, options=dict(workspace=True),
                   scheduling=Scheduling(coalition_rank=enabled))

    def test_baseline(self):
        self.arm(False)

    def test_enabled(self):
        self.arm(True)

    def test_source_multiplicity_does_not_change_winner(self):
        self.arm(True, aliases=True)

    def test_compiled_impression_switches_on_revision_and_stale_row_is_hidden(self):
        from pisces_h01.continuity.threads import Threads

        async def scenario(j, t, g, provider):
            threads = Threads(j)
            source = threads.open("Older reading", delta={"note":"The first spring survey."})
            counter = threads.open("New survey", delta={"note":"The correction to the spring survey."})
            impression = threads.open("Prior impression")
            ref = threads.get(source)[1].ref
            new_ref = threads.get(counter)[1].ref
            first = dict(cue="spring survey", statement="Initial reading.",
                         assessment="tentative", supports=[ref], challenges=[])
            threads.revise(impression,1,{"impression":first},impression_refs=[ref])
            first_result = await g.submit(invoke(t))
            self.assertTrue(first_result.usable)
            old_unit = j.get("unit",first_result.id).data
            initial = next(row for row in continuity(provider.calls[-1][1])["broadcast"]
                           if row["value"]["kind"]=="impression")
            self.assertEqual(initial["value"]["data"]["statement"],"Initial reading.")
            second = dict(first, statement="Reading corrected by the newer survey.",
                          assessment="revised",challenges=[new_ref])
            threads.revise(impression,2,{"impression":second},impression_refs=[new_ref])
            w = g.compiler.workspace
            self.assertFalse(w.alive(j.get("workspace",initial["id"]),initial["id"]))
            self.assertFalse(g.valid(old_unit))
            self.assertTrue((await g.submit(invoke(t))).usable)
            revised = next(row for row in continuity(provider.calls[-1][1])["broadcast"]
                           if row["value"]["kind"]=="impression")
            self.assertEqual(revised["value"]["data"]["statement"],second["statement"])
            self.assertIn(new_ref,revised["value"]["refs"])
            # A separate topic retained its original version; the source text was not rewritten.
            self.assertEqual(threads.get(source)[1].ref,ref)

        self.drive(scenario,options=dict(workspace=True),
                   scheduling=Scheduling(coalition_rank=True))
