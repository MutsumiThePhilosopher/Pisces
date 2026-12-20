"""Sealed transport regression. Fake SSE and Slack, production owner, broker, bwrap and replay."""
from __future__ import annotations

import json
import secrets
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from deep_fixture import call, chat
from native import BASE
from pisces_h01.codec import Rejected
from pisces_h01.continuity.communication import literal
from pisces_h01.continuity.journal import attachment
from pisces_h01.continuity.providers.increment import confirmed, read
from sandbox import managed_period as owner, period_flash, sealed
from test_dual_vault import old_checkout, run
from test_period_mail import private_log


class NativePost(unittest.TestCase):
    def test_standalone_tool_posts_once_next_input_sees_two_confirmations(self):
        self.exercise(False)

    def test_no_authority_from_pipes_suffix_batch_or_help_then_fresh_proposal(self):
        self.exercise(True)

    def test_outer_owner_accepts_only_one_bound_literal_for_offered_operation(self):
        from sandbox.period_mail import proposal_parts
        e=dict(provider="deepseek",mode="tools")
        for op in ("share","answer"):
            other="share" if op=="answer" else "answer"
            body="A new page.\n[[next]]\nI remembered it."
            code=literal(op,body)
            item=dict(name="sandbox_job",value=code,id="one")
            rec=dict(provider="deepseek",response=None,tools=(item,))
            for suffix in ("","\n"):
                tool=dict(item,value=code+suffix)
                self.assertEqual(proposal_parts(e,SimpleNamespace(**dict(rec,tools=(tool,))),op,2),
                                 ("A new page.","I remembered it."))
            bad=[dict(rec,response=code),dict(rec,provider="codex"),
                 dict(rec,tools=(item,dict(item,id="two"))),
                 dict(rec,tools=(dict(item,name="world_query"),))]
            for invalid in ("echo ok\n"+code,code+"\ntrue",code+"\n\n",
                           code.replace("<<'MESSAGE'","<<MESSAGE"),literal(other,body),
                           code.replace("page.","page.\nMESSAGE\ncat file"),
                           literal(op,"https://invalid.example"),literal(op,"The page was a1234567c.")):
                bad.append(dict(rec,tools=(dict(item,value=invalid),)))
            for attempt in bad:
                with self.assertRaises(Rejected):
                    proposal_parts(e,SimpleNamespace(**attempt),op,2)
            for mode,limit in (("tools",1),("text",2)):
                with self.assertRaises(Rejected):
                    proposal_parts(dict(e,mode=mode),SimpleNamespace(**rec),op,limit)

    def exercise(self, hostile):
        # A random hex nonce can contain a seven-digit number. Separate
        # intentionally filtered payloads from the positive control.
        marker="".join(secrets.choice("abcdefghjkmnpqrstuvwxyz") for _ in range(12))
        pieces=["I found a map of the river.", "The page reference was "+marker+"."]
        code=literal("share","\n[[next]]\n".join(pieces))
        attempts=[]
        if hostile:
            attempts.extend([
                ["printf %s 'A note' | continuity share"],
                [code+"\ntrue"],
                [code,"true"],
                ["continuity share --help"],
                ["continuity keep <<'INPUT'\n{\"wrong\":true}\nINPUT"],
                ["printf '%s' 'scratch' > /tmp/trace && printf '%s' note > /lab/notes/cache.md"],
                ["test ! -f /tmp/trace && cat /lab/notes/cache.md"],
                [literal("share","The page reference was aa1234567b.")],
            ])
        attempts.append([code+("\n" if hostile else "")])
        runs=[]
        simulate=owner.Window.simulation
        start=period_flash.Service.__init__

        def synthetic(window):
            simulate(window,terra_target_tokens=400000,autonomous_output=50000)

        def initialize(service, authority):
            start(service, authority)
            self.assertFalse(service.external)
            self.assertEqual(service.a.grant.purpose,"synthetic")
            def model(body):
                messages=json.loads(body)["messages"]
                current=read(confirmed(messages))
                runs.append((current,[json.loads(m["content"]) for m in messages
                                      if m["role"]=="tool"]))
                i=len(runs)-1
                service.fixture.called+=1
                if i<len(attempts):
                    return chat(tools=[call("sandbox_job",s) for s in attempts[i]])
                return chat("```bash\nFINAL='I will return to the map later.'\n```")
            service.fixture.respond=model

        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            slot=base/"slot"
            old=old_checkout(base)/"deploy/pisces-night"
            boot=subprocess.run([old,"--offline",slot,"--once"],env=sealed.BASE_ENV,
                     input=b"On the two shores.",capture_output=True,timeout=175)
            self.assertEqual(boot.returncode,0,boot.stderr[-160:])
            def launch(op):
                return run([BASE/"deploy/pisces-continuity","--"+op,slot],None,sealed.BASE_ENV)
            launch("extend-archive")
            launch("extend-image")
            with patch.object(owner.Window,"simulation",synthetic), \
                    patch.object(period_flash.Service,"__init__",initialize):
                owner.entry("offline-owl",str(slot))
            stats=launch("status")
            self.assertTrue(stats["archived"])
            self.assertEqual(stats["completed"],1)
            self.assertEqual(len(runs),len(attempts)+1)
            self.assertEqual([s["communication"]["operation"] for s,_ in runs[:-1]],
                             ["share"]*len(attempts))
            state,tools=runs[-1]
            last=tools[-1]
            self.assertEqual(last["rc"],0,last["stderr"])
            receipt=json.loads(last["stdout"])
            self.assertEqual(receipt,dict(purpose="share",parts=["simulated","simulated"],
                                           confirmed=0,requested=2,simulation=True))
            self.assertIn("sandbox_job.code",runs[0][0]["communication"]["options"])
            self.assertNotIn("communication",state)
            self.assertIn(marker,json.dumps(state["paired_feedback"]))
            self.assertEqual(stats["messages"]["share"],2)
            self.assertEqual(stats["messages"]["delivered"],0)
            self.assertEqual(stats["messages"]["simulated"],5)
            if hostile:
                for i in (1,2,3):
                    bad=runs[i][1][-len(attempts[i-1])]
                    self.assertEqual(bad["rc"],75)
                    self.assertIn("literal_message",bad["stderr"])
                    self.assertNotIn(marker,bad["stderr"])
                self.assertEqual(runs[4][1][-1]["rc"],0)
                self.assertIn("<<'MESSAGE'",runs[4][1][-1]["stdout"])
                self.assertEqual(runs[5][1][-1]["rc"],75)
                self.assertIn("unexpected_field",runs[5][1][-1]["stderr"])
                self.assertEqual(runs[7][1][-1]["stdout"],"note")
                blocked=runs[8][1][-1]
                self.assertEqual(blocked["rc"],75)
                self.assertIn("outbound_filter",blocked["stderr"])
                self.assertNotIn("1234567",blocked["stderr"])
            # Only native trajectory sequence expresses order. Attachment
            # directory enumeration is unrelated to the time of delivery.
            end=private_log(slot,2)
            rows=[json.loads(line) for line in end[len(private_log(slot,1)):].splitlines()]
            ctl=SimpleNamespace(directory=slot/"checkpoints/v2/private")
            committed=[]
            for row in rows:
                if row["type"]!="continuity.event" or row["body"]["kind"]!="part.terminal":
                    continue
                event=attachment(ctl,row["body"]["attachment"])
                for x in event["changes"]:
                    if x["collection"]=="part" and x["data"]["purpose"]=="share":
                        self.assertTrue(x["expected"])
                        committed.append(x["data"])
            self.assertEqual([x["index"] for x in committed],[1,2])
            self.assertEqual(len({x["group"] for x in committed}),1)
            self.assertTrue(all(x["state"]=="simulated" for x in committed))
            self.assertLessEqual(committed[0]["ended"],committed[1]["at"])
            self.assertEqual([x["out"] for x in committed],
                [x["step_id"] for x in rows if x["type"]=="message" and x["content"] in pieces])
            self.assertEqual([x["content"] for x in rows if x["type"]=="message"
                              and x["content"] in pieces],pieces)
            self.assertTrue(launch("preflight")["ready"])
            self.assertEqual(private_log(slot,2),end)
