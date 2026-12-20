"""A real outer permit, managed slots and sealed replay. Only remote peers are synthetic."""
import json
import os
from pathlib import Path
import secrets
import string
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from deep_fixture import call,chat
from monitor.readout import Readout,publication_refusals
from pisces_h01.codec import hashed
from sandbox import managed_period as owner,period_flash,sealed
from test_dual_vault import old_checkout
from test_period_mail import private_log
from test_period_vault import changes


class ClosedRefusal(unittest.TestCase):
    def test_D02_M11_direct_final_in_sealed_worker_and_cancelled_suffix(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d).resolve()
            slot=folder/"slot"
            legacy=old_checkout(folder)/"deploy/pisces-night"
            first=subprocess.run([legacy,"--offline",slot,"--once"],env=sealed.BASE_ENV,
                input=b"A walk past the estuary.",capture_output=True,timeout=140)
            self.assertEqual(first.returncode,0,first.stderr[-240:])
            prefix=private_log(slot,1)
            original=period_flash.Service.__init__
            # The observation site masks long numbers. Independently cover
            # that privacy case instead of randomly generating one as a title.
            from test_managed_direct import nonce
            from monitor.readout import filtered
            self.assertIsNone(filtered("coast-123456789abc"))
            title="coast-"+nonce(6)
            batch=[call("memory_read","index"),call("sandbox_job","printf x >> seen-once; FINAL='"+title+"'"),
                   call("sandbox_job","touch unexpected-more")]
            seen=[]
            def answer(raw):
                messages=json.loads(raw)["messages"]
                seen.append(len(messages))
                if len(seen)==1:
                    return chat(tools=batch)
                return chat("```bash\nFINAL='unexpected'\n```")
            def install(service,authority):
                original(service,authority)
                self.assertFalse(service.external)
                service.fixture.respond=answer
            with patch.object(period_flash.Service,"__init__",install):
                owner.entry("offline-long",str(slot))
            path,=slot.glob("v2-*")
            info,frame=owner.receipts(path)
            stamp=owner.read(path/"sealed")
            self.assertEqual(len(seen),1)
            self.assertTrue(stamp["ok"] and stamp["stopped"] and stamp["replay_matches"])
            self.assertFalse(stamp["external"] or stamp["failures"] or stamp["automatic_resume"])
            self.assertFalse(any(stamp["pending"].values()) or frame["mail"]["unknown"])
            self.assertEqual(frame["report"]["providers"]["deepseek"]["units"],1)
            self.assertEqual(frame["grant"],info["authority"]["id"])
            self.assertEqual(private_log(slot,1),prefix)
            self.assertTrue(private_log(slot,2).startswith(prefix))
            image=slot/"checkpoints/v2"
            target,=image.rglob("seen-once")
            self.assertEqual(target.read_text(),"x")
            self.assertFalse(list(image.rglob("unexpected-more")))
            actions=[c["data"] for c in changes(slot,2,"action")]
            self.assertEqual({x["call"] for x in actions if x.get("call")},
                             {batch[0]["id"],batch[1]["id"]})
            display=json.loads(Readout(str(slot)).snapshot())
            self.assertTrue(any(n["text"]==title and n["kind"]=="final" for r in display["rows"]
                                for n in r.get("notes",[])))
            review=owner.entry("preflight",str(slot))
            self.assertTrue(review["ready"])
            self.assertEqual(stamp["digest"],review["continuity_digest"])
            self.assertFalse(review["new_calls"] or review["new_effects"])

    def test_D02_M06_C13_feedback_across_real_controller_and_one_seal(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d).resolve()
            slot=folder/"slot"
            legacy=old_checkout(folder)/"deploy/pisces-night"
            first=subprocess.run([legacy,"--offline",slot,"--once"],env=sealed.BASE_ENV,
                input=b"Two equally interesting passages.",capture_output=True,timeout=140)
            self.assertEqual(first.returncode,0,first.stderr[-240:])
            prefix=private_log(slot,1)
            original=period_flash.Service.__init__
            suffix="".join(secrets.choice(string.ascii_lowercase) for _ in range(14))
            filename="record-"+suffix
            secret="discard-"+suffix
            denied=call("sandbox_job","printf staged > "+filename+"; printf "+secret+" > ."+suffix+
                            "; printf "+secret)
            approved=call("sandbox_job","printf fixed > "+filename+"; cat "+filename)
            seen=[]
            def answer(raw):
                messages=json.loads(raw)["messages"]
                tools=[m for m in messages if m["role"]=="tool"]
                seen.append(len(tools))
                if len(seen)==1:
                    return chat(tools=[denied])
                receipt=json.loads(tools[-1]["content"])
                if len(seen)==2:
                    self.assertEqual(tools[-1]["tool_call_id"],denied["id"])
                    self.assertEqual((receipt["rc"],receipt["stdout"]),(125,""))
                    self.assertIn("protected_name",receipt["stderr"])
                    self.assertNotIn(secret,tools[-1]["content"])
                    return chat(tools=[approved])
                self.assertEqual(len(seen),3)
                self.assertEqual(tools[-1]["tool_call_id"],approved["id"])
                self.assertEqual(receipt["rc"],0)
                self.assertIn("fixed",receipt["stdout"])
                return chat("```bash\nFINAL='The allowed copy was saved.'\n```")
            def install(service,authority):
                original(service,authority)
                self.assertFalse(service.external)
                service.fixture.respond=answer
            with patch.object(period_flash.Service,"__init__",install):
                owner.entry("offline-budget",str(slot))
            path,=slot.glob("v2-*")
            info,frame=owner.receipts(path)
            stamp=owner.read(path/"sealed")
            self.assertEqual(seen,[0,1,2])
            self.assertTrue(stamp["ok"] and stamp["stopped"] and stamp["replay_matches"])
            self.assertFalse(stamp["external"] or stamp["failures"] or stamp["automatic_resume"])
            self.assertFalse(any(stamp["pending"].values()) or frame["mail"]["unknown"])
            self.assertEqual(frame["report"]["providers"]["deepseek"]["units"],3)
            self.assertEqual(frame["grant"],info["authority"]["id"])
            self.assertFalse((path/"stage").exists())
            self.assertEqual(private_log(slot,1),prefix)
            self.assertTrue(private_log(slot,2).startswith(prefix))
            review=owner.entry("preflight",str(slot))
            self.assertTrue(review["ready"])
            self.assertIsNone(review.get("fault_review"))
            self.assertEqual(stamp["digest"],review["continuity_digest"])
            self.assertFalse(review["new_calls"] or review["new_effects"])
            actions=[c["data"] for c in changes(slot,2,"action")]
            reject,=[a for a in actions if a.get("denial")]
            self.assertEqual(reject["state"],"cancelled")
            self.assertEqual(reject["reason"],"protected_name")
            self.assertFalse(reject["effects"] or reject["pending"])
            ok,=[a for a in actions if a["call"]==approved["id"] and a["state"]=="finished"]
            self.assertEqual([x["operation"] for x in ok["effects"]],["publish"])
            image=slot/"checkpoints/v2"
            target,=image.rglob(filename)
            self.assertEqual(target.read_text(),"fixed")
            self.assertFalse(list(image.rglob("."+suffix)))
            display=json.loads(Readout(str(slot)).snapshot())
            rows=display["calls"]
            self.assertEqual(display["providers"]["deepseek"]["monolith_receive"],4096)
            self.assertEqual({x["cap"] for x in rows if x["provider"]=="deepseek"},{4096})
            item,=[x for x in rows if x.get("refusals")]
            self.assertEqual(item["refusals"],[[0,"protected"]])
            self.assertNotIn(secret,json.dumps(display))
            self.assertNotIn(suffix,json.dumps(item))
            self.assertNotIn("protected_name",json.dumps(display))
            stage=owner.read(path/("actions-%03d"%item["n"]))
            self.assertEqual(publication_refusals(stage),[(0,"protected")])
            for bad in (dict(grant=hashed("other")),dict(request="stale"),dict(receipt="tampered"),
                        dict(refusals=[[0,"secret"]]),dict(refusals=None),dict(refusal_proof=None),
                        dict(actions=[["sandbox_job",0]])):
                self.assertFalse(publication_refusals(dict(stage,**bad)))
            results=[x for row in rows for x in row.get("actions",[]) if row["provider"]=="deepseek"]
            self.assertEqual(results,[["sandbox_job",125],["sandbox_job",0]])
            if os.environ.get("H01_EVIDENCE"):
                doc=dict(schema="pisces.denial.test/1",remote_peers="synthetic",external=False,
                    single_use_workers=True,results=results,calls=len(seen),tool_history=seen,
                    first_effects=len(reject["effects"]),next_effects=len(ok["effects"]),
                    verified_file=hashed(target.read_text()),replay_matches=stamp["replay_matches"],
                    pending=stamp["pending"],stage_absent=True,original_unchanged=True)
                (Path(os.environ["H01_EVIDENCE"])/"period-refusal.json").write_text(
                    json.dumps(doc,sort_keys=True,indent=2)+"\n")
