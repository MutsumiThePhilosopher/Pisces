"""Full old private profile -> operator window -> immutable archive with mock Slack/Codex only."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from native import BASE
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.communication import literal
from sandbox import managed_period as managed, sealed, vault
from sandbox.period_mail import literal_parts
from test_dual_vault import old_checkout, run
from test_managed_native import bash
from test_period_vault import changes


def private_log(slot,seq):
    return next((slot/f"checkpoints/v{seq}/ids/pisces/trajectories").glob("*/trajectory.jsonl")).read_bytes()


class PairedPeriod(unittest.TestCase):
    def test_M05_C10_C11_M13_explicit_product_only(self):
        body="Good morning.\n[[next]]\nI found another book."
        code=bash(literal("share",body))
        self.assertEqual(literal_parts(code,"share",2),("Good morning.","I found another book."))
        for altered in [code+" later",code+code,bash(literal("answer",body)),body,
                        bash("cat memo | continuity share"),'draft only',code[:-2],
                        code.replace("<<'MESSAGE'","<<MESSAGE")]:
            with self.assertRaises(Rejected):
                literal_parts(altered,"share",2)

    def test_M05_M06_M10_C17_sealed_first_two_followups_and_initiative(self):
        self.exercise("offline-paired",12)

    def test_M13_M14_maximum_slot_count_same_effects(self):
        self.exercise("offline-scale",180)

    def test_M05_M09_M11_M13_D02_D04_sealed_dual_provider_one_ledger(self):
        self.exercise("offline-dual",12)

    def test_D06_D07_M11_metered_no_provider_subquota(self):
        self.exercise("offline-amount",180)

    def test_D06_M11_sealed_combined_limits(self):
        self.exercise("offline-budget",180)

    def test_D06_M11_sealed_long_tools_and_ordinary_reply(self):
        self.exercise("offline-long",180)

    def test_sealed_owl_two_providers_one_inbox_source_fences_and_archive_replay(self):
        self.exercise("offline-owl",180)

    def exercise(self,action,count):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            slot=base/"slot"
            old=old_checkout(base)/"deploy/pisces-night"
            initial=subprocess.run([old,"--offline",slot,"--once"],env=sealed.BASE_ENV,
                input=b"On the two shores.",capture_output=True,timeout=125)
            self.assertEqual(initial.returncode,0,initial.stdout[-240:])
            source=private_log(slot,1)
            guard=(slot/"guard").read_bytes()
            def launch(action):
                return run([BASE/"deploy/pisces-continuity","--"+action,slot],None,sealed.BASE_ENV)
            prior=launch("shadow")
            self.assertEqual(prior["shadow"]["compute"],0)
            self.assertFalse(prior["shadow"]["may_start"])
            if action in ("offline-long","offline-owl"):
                self.assertEqual(launch("extend-archive")["limit"],96)
                self.assertFalse(launch("extend-image")["started"])
            one=launch(action)
            self.assertEqual(one["channels"],count)
            if action=="offline-owl":
                from pisces_h01.continuity.policy import Grant
                path,=slot.glob("v2-*")
                auth=Grant.load(managed.read(path/"grant")["authority"])
                self.assertTrue(auth.managed_image and auth.scheduling.image_recall)
                self.assertEqual(auth.scheduling.background,3)
                self.assertEqual(auth.purpose,"synthetic")
                from types import SimpleNamespace
                from pisces_h01.continuity.journal import attachment
                ctl=SimpleNamespace(directory=slot/"checkpoints/v2/private")
                shown=set()
                for raw in private_log(slot,2).splitlines():
                    row=json.loads(raw)
                    if row["type"]!="continuity.event":
                        continue
                    item=row["body"]
                    if item["kind"]!="workspace.consumed" or item["grant"]!=auth.id:
                        continue
                    payload=attachment(ctl,item["attachment"])
                    f=payload["facts"]
                    if f.get("cognition_image"):
                        self.assertEqual((f["stage"],f["consumer"],f["result"]),
                                         ("presented","monolith","completed"))
                        shown.add(payload["changes"][0]["data"]["request"])
                sent=[managed.read(p) for p in path.glob("reservation-*")]
                self.assertEqual(shown,{r["request"] for r in sent if r["role"]=="monolith"})
                self.assertEqual({r["provider"] for r in sent if r["request"] in shown},
                                 {"codex","deepseek"})
            self.assertFalse(one["external"])
            self.assertEqual(one["provider_turns"],0)
            self.assertEqual(one["charged"],0)
            self.assertEqual(one["new_checkpoints"],1)
            self.assertEqual(one["mail"]["simulated"],4)
            self.assertFalse(one["mail"]["sent"] or one["mail"]["unknown"])
            self.assertGreaterEqual(one["simulated"],7)
            self.assertLessEqual(one["simulated"],12)
            self.assertTrue(one["replay_matches"])
            from monitor.readout import Readout
            stats=launch("status")
            self.assertFalse(stats["active"] or stats["unresolved"])
            self.assertEqual(stats["reserved"],one["simulated"])
            self.assertEqual(stats["metered"],stats["reserved"])
            self.assertTrue(stats["archived"])
            self.assertEqual(stats["completed"],1)
            self.assertEqual([stats["messages"][k] for k in ("reply","answer","share")],[1,2,1])
            self.assertEqual(stats["messages"]["simulated"],4)
            self.assertEqual(stats["messages"]["visible_posts"],4)
            self.assertEqual(stats["messages"]["delivered"],0)
            self.assertNotIn("rows",stats)
            raw=Readout(str(slot)).snapshot()
            view=json.loads(raw)
            self.assertTrue(view["checked"] and view["v2"])
            self.assertNotIn("call_incomplete",view)
            self.assertEqual(len(view["calls"]),stats["reserved"])
            self.assertEqual([x["n"] for x in view["calls"]],list(range(1,stats["reserved"]+1)))
            if action=="offline-owl":
                self.assertTrue(view["owl"])
                self.assertEqual(view["background_slots"],3)
                self.assertEqual({x["provider"] for x in view["calls"] if x.get("owl_workspace")},
                                 {"deepseek","codex"})
                self.assertTrue(all(("owl_workspace" in x)==(x["role"]=="monolith") for x in view["calls"]))
            else:
                self.assertTrue(all("owl_workspace" not in x for x in view["calls"]))
            self.assertEqual(sum(len(x["posts"]) for x in view["calls"]),4)
            seen_posts=[x for x in view["calls"] if x.get("reply_texts")]
            self.assertGreaterEqual(sum(x["reply_texts"] for x in seen_posts),4)
            self.assertTrue(all(x["role"]=="monolith" for x in seen_posts))
            if action in ("offline-dual","offline-amount","offline-budget","offline-long","offline-owl"):
                self.assertTrue(any(x["provider"]=="deepseek" for x in seen_posts))
            self.assertTrue(all("request" not in x and "protocol" not in x and
                                "response" not in x and "result_hash" not in x for x in view["calls"]))
            if action in ("offline-dual","offline-amount","offline-budget","offline-long","offline-owl"):
                self.assertTrue(any(x["provider"]=="deepseek" and x["proposed"]==1 for x in view["calls"]))
                self.assertTrue(any(x["carried_tools"] for x in view["calls"]))
                self.assertTrue(any(x["provider"]=="deepseek" and
                    ["sandbox_job",0] in x.get("actions",[]) for x in view["calls"]))
            self.assertEqual(sum(len(x["samples"]) for x in view["rows"]),stats["reserved"])
            self.assertEqual(sum(x["out_tok"] for x in view["rows"]),stats["usage"]["out_tok"])
            self.assertEqual(sum(x["think_tok"] for x in view["rows"]),stats["usage"]["think_tok"])
            self.assertTrue(all("notes" not in r for r in view["rows"] if r["kind"]!="wake"))
            wakes=[r for r in view["rows"] if r["kind"]=="wake"]
            self.assertEqual(len(wakes),1)
            self.assertTrue(any(n["kind"]=="final" for n in wakes[0]["notes"]))
            self.assertEqual(sum(len(r["posts"]) for r in view["rows"]),4)
            for sensitive in (b"endings",b"On the two shores",b"thinking about the map",
                              b"Compare",b"T0100DEMO",b"feedback",one["root"].encode()):
                self.assertNotIn(sensitive,raw)
                self.assertNotIn(sensitive,json.dumps(stats).encode())
            more=launch("preflight")
            self.assertTrue(more["ready"])
            self.assertEqual(one["root"],prior["root"])
            self.assertEqual(one["root"],more["root"])
            self.assertEqual(one["digest"],more["continuity_digest"])
            self.assertEqual(more["conversation_version"],1)
            if action in ("offline-long","offline-owl"):
                self.assertTrue(more["wide_archive"])
                self.assertEqual(more["remaining_snapshots"],94)
            else:
                self.assertEqual(more["remaining_snapshots"],vault.WAKE_CHECKPOINTS-2)
            self.assertEqual(guard,(slot/"guard").read_bytes())
            self.assertEqual(private_log(slot,1),source)
            self.assertTrue(private_log(slot,2).startswith(source))
            rows=[json.loads(line) for line in private_log(slot,2)[len(source):].splitlines()]
            self.assertEqual(len([x for x in rows if x["type"]=="delivery"]),4)
            self.assertTrue(all(x["status"]=="skipped" for x in rows if x["type"]=="delivery"))
            self.assertEqual(len([x for x in rows if x["type"]=="message"]),5)
            last={v["id"]:v["data"] for v in changes(slot,2,"part") if v["expected"]}
            self.assertEqual(sorted(x["purpose"] for x in last.values()),["answer","answer","share"])
            self.assertTrue(all(x["state"]=="simulated" for x in last.values()))
            path,=slot.glob("v2-*")
            plan,frame=managed.receipts(path)
            if action in ("offline-long","offline-owl"):
                from pisces_h01.meter import TARGET,INPUT_FRAME
                self.assertEqual(plan["authority"]["profiles"][1]["max_input"],TARGET)
                self.assertEqual(plan["authority"]["scheduling"]["context_bytes"],INPUT_FRAME)
            if action in ("offline-budget","offline-long","offline-owl"):
                requested=[managed.read(p) for p in path.glob("reservation-*")]
                flash=[x for x in requested if x["provider"]=="deepseek"]
                self.assertEqual(len(flash),4)
                self.assertEqual({x["receive"] for x in flash},{15000 if action in ("offline-long","offline-owl") else 4096})
                self.assertEqual({x["effort"] for x in flash},{"max"})
                self.assertEqual({x["receive"] for x in requested if x["role"]=="responder"},{2048})
                lanes=frame["report"]["providers"]
                self.assertEqual(lanes["deepseek"]["prior"],500)
                self.assertEqual(stats["providers"]["deepseek"]["cap_micro"],50000000)
                self.assertEqual(stats["providers"]["deepseek"]["committed_micro"],lanes["deepseek"]["committed"])
                self.assertEqual(lanes["codex"]["prior"],12000)
                from sandbox.period_status import usage_rows
                from pisces_h01.continuity.policy import Grant
                rows=list(usage_rows(path,Grant.load(plan["authority"])))
                measured=sum(r["sample"]["in_tok"]+r["sample"]["out_tok"] for r in rows if r["provider"]=="codex")
                self.assertEqual(lanes["codex"]["tokens"],12000+measured)
                self.assertEqual(lanes["codex"]["max_tokens"],100000000)
                self.assertEqual(stats["providers"]["codex"]["total_tokens"],12000+measured)
                self.assertEqual(stats["providers"]["codex"]["pending_tokens"],0)
                self.assertFalse(list(path.glob("owner-???")))
            if action=="offline-amount":
                lane=stats["providers"]["deepseek"]
                self.assertTrue(lane["only_amount"])
                self.assertEqual(lane["limit"],stats["requests"])
                self.assertEqual(lane["committed_micro"],lane["estimated_micro"])
                self.assertLess(lane["committed_micro"],lane["reserved_micro"])
                self.assertEqual(lane["committed_micro"],frame["report"]["providers"]["deepseek"]["committed"])
                self.assertFalse(list(path.glob("owner-???")))
            if action in ("offline-dual","offline-amount","offline-budget","offline-long","offline-owl"):
                providers=frame["report"]["providers"]
                self.assertEqual(set(providers),{"codex","deepseek"})
                self.assertEqual(providers["deepseek"]["units"],4)
                self.assertGreater(providers["codex"]["units"],1)
                self.assertEqual(sum(x["units"] for x in providers.values()),stats["reserved"])
                self.assertLessEqual(providers["deepseek"]["committed"],10_000_000)
                self.assertGreater(providers["deepseek"]["committed"],0)
                self.assertFalse(any(y["unsettled"] for y in providers.values()))
                archive=slot/"checkpoints/v2"
                check=(archive/"ids/pisces/workdir/linked-flash").read_bytes()
                self.assertRegex(check,rb"^[a-f0-9]{28}$")
                for file in archive.rglob("*"):
                    if file.is_file() and not file.is_symlink():
                        self.assertNotIn(b"volatile-protocol-test",file.read_bytes())
                both=launch("check-return")
                self.assertTrue(both["ready"])
            proof=frame["confirmed_hash"]
            self.assertEqual(proof,more["confirmed_hash"])
            self.assertEqual(plan["original_guard"],hashed(json.loads(guard)))
            self.assertFalse((path/"stage").exists())
            for record in path.glob("mail-*"):
                self.assertNotIn(b"endings",record.read_bytes())
                self.assertNotIn(b"slot/",record.read_bytes())
            lost=next(path.glob("mail-receipt-*"))
            missing=path/"missing"
            lost.rename(missing)
            with self.assertRaisesRegex(Rejected,"mail_unsettled"):
                managed.receipts(path)
            missing.rename(lost)
            managed.receipts(path)
            with self.assertRaisesRegex(Rejected,"continuity_handover"):
                with vault.locked(str(slot),None):
                    self.fail("duplicate owner")
            if os.getenv("H01_EVIDENCE"):
                dest=Path(os.environ["H01_EVIDENCE"])/("sealed-owl.json" if action=="offline-owl" else "sealed-long.json" if action=="offline-long" else
                       "sealed-budget.json" if action=="offline-budget" else
                       "sealed-amount.json" if action=="offline-amount" else
                       "sealed-dual.json" if action=="offline-dual" else
                       "sealed-capacity.json" if count>12 else "sealed-conversation.json")
                result=dict(operator=one,prior_bytes=prior["bytes"],new_bytes=more["bytes"],
                    prior_generation=prior["generation"],last_generation=more["generation"],
                    unchanged_guard=True,unchanged_prefix=True,prior_epoch=prior["epoch"],
                    current_epoch=more["epoch"],actions=frame["actions"],posts=proof,
                    message_ledger_verified=True,rejected_missing_receipt=True,
                    posts_in_later_wire=stats["messages"]["visible_posts"],
                    model="simulated",transport="simulated",provider_proofs=len(frame["proof"]))
                dest.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
