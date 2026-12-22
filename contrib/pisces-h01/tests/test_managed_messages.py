"""Paired Slack only. Substitute only the model, clock and Slack wire."""
from __future__ import annotations

import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import secrets

from continuity_fixture import AsyncCase
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.communication import literal, parse_product
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Grant
from pisces_h01.runtime import session
from sandbox.continuity_vault import unsettled
import test_managed_direct as base
from test_managed_native import bash, until


def info(q):
    return json.loads(q["messages"][-1]["content"].split("\n",1)[1])


def outbound(n):
    return [x["content"] for x in n.rows("message") if x.get("from")==n.name]


class Correspondence(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post
    count=base.Direct.count

    def clean(self):
        self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
        with session(self.control) as r:
            r.drain()
            self.assertFalse(r.cfg["external_delivery_enabled"])
            self.assertEqual(r.db.execute("SELECT SUM(contact) FROM accounts").fetchone()[0],0)
        self.assertFalse(any(unsettled(replay(self.control)).values()))

    def test_M05_C11_initial_separate_lookup_then_detail(self):
        initial="The earlier edition has another ending."
        asked="Can you check the current edition?"
        marker="".join(secrets.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(12))
        detail="I checked the new ending. The inscription reads "+marker+"."
        (self.native.work/"edition").write_text(marker)
        async def scenario(j,t,g,p):
            turns=[]
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                self.post(asked)
                ident=await dm.poll()
                async def model(pkt,activity,q):
                    role=pkt.envelope["role"]
                    turns.append(role)
                    if role=="responder":
                        self.assertEqual(info(q)["communication"]["operation"],"reply")
                        self.assertIn("DEFER:",info(q)["communication"]["options"])
                        self.assertNotIn(marker,pkt.raw.decode())
                        return "DEFER: Read the current edition.\n"+initial
                    if role=="notes":
                        self.assertEqual(self.count(),1)
                        return "They asked about the latest edition."
                    self.assertEqual(role,"monolith")
                    n=turns.count("monolith")
                    if n<=2:
                        self.assertEqual(info(q)["communication"]["operation"],"answer")
                        self.assertIn(asked,pkt.raw.decode())
                        self.assertIn(initial,pkt.raw.decode())
                        self.assertEqual(outbound(self.native),[initial])
                    if n==1:
                        self.assertEqual(len(self.native.rows("delivery")),1)
                        self.assertNotIn(marker,pkt.raw.decode())
                        return bash("cat edition")
                    if n==2:
                        self.assertIn(marker,pkt.raw.decode())
                        self.time+=4
                        return bash(literal("answer",detail))
                    self.assertIn("simulated",pkt.raw.decode())
                    self.assertNotIn("communication",info(q))
                    return bash("FINAL='The new edition differs.'")
                p.respond=model
                short=await dm.respond()
                self.assertEqual((short.code,short.errors),(0,[]),short)
                self.assertEqual(self.count(),1)
                self.assertEqual(len(dm.outbound.ready()),1)
                follow=await dm.outbound.follow()
                self.assertEqual((follow.code,follow.errors),(0,[]),follow)
                self.assertEqual(turns,["responder","notes","monolith","monolith","monolith"])
                self.assertEqual(self.count(),2,[r.data for r in j.items("action").values()])
                self.assertEqual(outbound(self.native),[initial,detail])
                one=j.get("reply",ident).data
                later=j.get("followup",follow.thread).data
                part,=[x.data for x in j.items("part").values()]
                self.assertEqual((one["state"],later["state"],part["state"]),("simulated",)*3)
                self.assertEqual(one["id"],later["reply"])
                first=j.get("unit",follow.units[0]).data
                read=j.get("action",follow.jobs[0]).data
                second=j.get("unit",follow.units[1]).data
                self.assertTrue(one["ended"]<=first["presented"]<read["ended"]<=second["presented"]
                                <part["ended"])
                self.assertEqual(p.peak,1)
                self.assertEqual([r["resolves"] for r in self.native.rows("observation")
                                  if r.get("resolves")],[one["incoming"]])
                self.assertIsNone(await dm.outbound.follow())
                self.assertIsNone(await dm.respond())
                if os.getenv("H01_EVIDENCE"):
                    data=dict(transport="simulated",provider="synthetic",native=True,
                              peak=p.peak,roles=turns,first=one["ended"],research=first["presented"],
                              observation=read["ended"],detail=second["presented"],
                              second_receipt=part["ended"],changed=marker in detail,
                              earlier_input_had_marker=marker in p.calls[0][0].raw.decode(),
                              later_input_had_marker=marker in p.calls[3][0].raw.decode(),
                              replies=[one["body_hash"],part["digest"]])
                    (Path(os.environ["H01_EVIDENCE"])/"two-stage.json").write_text(
                        json.dumps(data,indent=2)+"\n")
        self.drive(scenario,paired_dm=True,reply_parts=3,followups=True,options=dict(workspace=True))
        self.clean()

    def test_M05_C11_three_parts_plus_fresh_unprompted_initiative(self):
        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                self.post("What changed?")
                await dm.poll()
                replies=["A new chapter appeared.","It has a new title.","And there is a map."]
                shares=["That map reminds me of the river.","I found a different reading."]
                async def model(pkt,a,q):
                    role=pkt.envelope["role"]
                    if role=="responder":
                        return "\n[[next]]\n".join(replies)
                    if role=="notes":
                        return "They asked about the updates."
                    n=sum(1 for x,_ in p.calls if x.envelope["role"]=="monolith")
                    if n==1:
                        self.assertEqual(info(q)["communication"]["operation"],"share")
                        prior,=info(q)["paired_feedback"]["recent"]
                        self.assertEqual(prior["received"],"What changed?")
                        self.assertEqual([x["text"] for x in prior["parts"]],replies)
                        self.assertTrue(all(x["state"]=="simulated" for x in prior["parts"]))
                        return bash(literal("share","\n[[next]]\n".join(shares)))
                    self.assertNotIn("communication",info(q))
                    latest=info(q)["paired_feedback"]["recent"][0]
                    self.assertEqual([x["text"] for x in latest["parts"]],shares)
                    return bash("FINAL='A memory of a river.'")
                p.respond=model
                async def tick():
                    for i in range(1,5):
                        await until(lambda:self.count()>=i,24)
                        self.time+=4
                clock=asyncio.create_task(tick())
                result=await dm.respond()
                self.assertEqual((result.code,result.errors),(0,[]),result)
                self.assertEqual(outbound(self.native),replies)
                self.assertFalse(dm.ready())
                result=await h.step(t)
                self.assertEqual((result.code,result.errors),(0,[]),result)
                self.assertEqual(outbound(self.native),replies+shares)
                await clock
                self.assertEqual(self.count(),5)
                self.assertEqual(len(self.native.rows("delivery")),5)
                self.assertEqual(len(j.items("part")),4)
                self.assertEqual(len(set(x.data["group"] for x in j.items("part").values())),2)
        self.drive(scenario,paired_dm=True,reply_parts=3,initiative_limit=1,options=dict(workspace=True))
        self.clean()

    def test_M05_C05_intervening_correction_supersedes_delayed_detail(self):
        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                self.post("Compare London and Rome.")
                await dm.poll()
                original="London appears first in my notes."
                async def model(pkt,a,q):
                    if pkt.envelope["role"]=="notes":
                        return "Two cities."
                    if pkt.envelope["role"]=="responder":
                        if "Lyon" in pkt.raw.decode():
                            return "Lyon is in France."
                        return "DEFER: Investigate differences.\n"+original
                    self.post("Correction. Lyon. Which country?")
                    await dm.poll()
                    return bash(literal("answer","Rome is in Italy."))
                p.respond=model
                await dm.respond()
                delayed=await dm.outbound.follow()
                self.assertEqual(j.get("followup",delayed.thread).data["state"],"superseded")
                self.assertTrue(delayed.errors)
                self.assertEqual(outbound(self.native),[original])
                self.assertEqual(len(dm.ready()),1)
                self.assertEqual(len(j.items("part")),0)
                await dm.respond()
                self.assertEqual(outbound(self.native),[original,"Lyon is in France."])
                self.assertIsNone(await dm.outbound.follow())
                self.assertEqual(self.count(),2)
        self.drive(scenario,paired_dm=True,reply_parts=3,followups=True)
        self.clean()

    def test_C11_M05_correction_between_parts_and_invalid_literal(self):
        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                self.post("Which note?")
                await dm.poll()
                async def model(pkt,a,q):
                    if pkt.envelope["role"]=="notes":
                        return "Asked about a note."
                    if pkt.envelope["role"]=="responder":
                        if "Instead" in pkt.raw.decode():
                            return "NO_REPLY"
                        return "I found the note.\n[[next]]\nThis part is stale."
                    n=sum(x.envelope["role"]=="monolith" for x,_ in p.calls)
                    if n==1:
                        return bash("echo 'This block mixes commands.'\n"+literal("share","Invalid."))
                    if n==2:
                        return bash("continuity share <<MESSAGE\n$PWD\nMESSAGE")
                    if n==3:
                        return bash(literal("share","An unrelated anthology kept private."))
                    return bash("FINAL='This stayed private.'")
                p.respond=model
                task=asyncio.create_task(dm.respond())
                await until(lambda:self.count()==1)
                self.post("Instead, never mind.")
                await dm.poll()
                await task
                self.assertEqual(len(dm.ready()),1)
                await dm.respond()
                result=await h.step(t)
                self.assertEqual(len(result.jobs),4,result)
                self.assertEqual([j.get("action",k).data["state"] for k in result.jobs[:2]],["failed"]*2)
                self.assertEqual(outbound(self.native),["I found the note."])
                self.assertEqual(self.count(),1)
                self.assertFalse(j.items("part"))
        self.drive(scenario,paired_dm=True,reply_parts=3,followups=True,initiative_limit=1)
        self.clean()

    def test_M05_C15_no_capability_from_model_handoffs_or_repeated_text(self):
        for body in ("Reference 867530912.", "Hi\n[[next]]\nHi","NO_REPLY\n[[next]]\nHello","DEFER: keep\nOK",
                     "A\n[[next]]\nB\n[[next]]\nC\n[[next]]\nD","Bad\n[[next]]\n@channel",
                     "A\n[[next]]\nDEFER: surprise","[[next]]\nX","hi\n[[next]]\n",
                     "Good\n[[next]]\nhttps://example.invalid"):
            with self.assertRaises(Rejected):
                parse_product(body,3,reply=True)
        async def scenario(j,t,g,p):
            default=json.loads(json.dumps(asdict(g.grant)))
            for k,v in (("reply_parts",4),("initiative_limit",7),("followups",1)):
                with self.assertRaises(Rejected):
                    Grant.load(dict(default,**{k:v}))
            for k in ("reply_parts","initiative_limit","followups","coalesce_ms"):
                default.pop(k)
            # Pre-meter grants never contained nullable balance fields.
            self.assertIsNone(default.pop("flash_paid_micro"))
            self.assertIs(default.pop("event_dm"),False)
            self.assertIsNone(default.pop("terra_spent"))
            # The pre-meter wire predates the optional Owl switches.
            self.assertIs(default["scheduling"].pop("coalition_rank"),False)
            self.assertIs(default["scheduling"].pop("image_cognition"),False)
            self.assertIs(default["scheduling"].pop("image_recall"),True)
            self.assertIs(default["scheduling"].pop("shared_mind"),False)
            self.assertIs(default["scheduling"].pop("unified_agency"),False)
            for flag in ("common_projection","measured_routing","h02_dynamics","h02_local_only"):
                self.assertIs(default["scheduling"].pop(flag),False)
            self.assertEqual(hashed(default),g.grant.fingerprint)
            self.assertEqual(Grant.load(default),g.grant)
            with self.assertRaises(Rejected):
                Grant.load(dict(default,paired_dm=False,followups=True))
            async def model(pkt,a,q):
                self.assertNotIn("DEFER:",info(q)["communication"]["options"])
                return "DEFER: More work.\nI will check."
            p.respond=model
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                ident=self.post("Can you look it up?")
                await dm.poll()
                result=await dm.respond()
                self.assertTrue(result.errors)
                self.assertEqual(j.get("reply",ident).data["state"],"failed")
                self.assertFalse(dm.outbound.ready())
                self.assertEqual(self.count(),0)
                self.assertFalse(outbound(self.native))
        self.drive(scenario,paired_dm=True)
        self.clean()

    def test_M05_C11_M14_automatic_handoff_and_grouped_inputs(self):
        from pisces_h01.continuity.cognitiond import Cognition
        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                owner=Cognition(h,direct=dm)
                first=self.post("Which summary?")
                await dm.poll()
                second=self.post("The third one.")
                await dm.poll()
                async def model(pkt,a,q):
                    if pkt.envelope["role"]=="notes":
                        return "They specified which summary."
                    if pkt.envelope["role"]=="responder":
                        self.assertIn("Which summary?",pkt.raw.decode())
                        self.assertIn("The third one.",pkt.raw.decode())
                        return "DEFER: Reconsider the third version.\nThe earlier summary is incomplete."
                    if pkt.envelope["thread"]==t:
                        self.assertEqual(self.count(),2)
                        return bash("FINAL='Back to my original interest.'")
                    followups=[x for x,_ in p.calls if x.envelope["thread"]==pkt.envelope["thread"]]
                    if len(followups)==1:
                        self.assertEqual(self.count(),1)
                        self.time+=4
                        return bash(literal("answer","The third summary includes the appendix."))
                    return bash("FINAL='I compared their scope.'")
                p.respond=model
                result=await owner.run()
                self.assertEqual(result["phase"],"rounds",result)
                self.assertEqual(result["failures"],[],result)
                self.assertEqual(result["started"],1)
                self.assertEqual(j.get("reply",first).data["grouped_into"],second)
                self.assertEqual(len(j.items("inbox")),2)
                self.assertEqual([x.data["state"] for x in j.items("followup").values()],["simulated"])
                self.assertEqual(self.count(),2)
                self.assertEqual(p.peak,1)
        self.drive(scenario,paired_dm=True,reply_parts=3,followups=True,options=dict(workspace=True),
                   coalesce_ms=60)
        self.clean()

    def test_M05_M06_missing_part_receipt_blocks_tail_and_recovery(self):
        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                self.post("What did you find?")
                await dm.poll()
                async def model(pkt,a,q):
                    return "A map.\n[[next]]\nAnd a notebook.\n[[next]]\nAnother page."
                p.respond=model
                submit=dm.outbound._post
                def lost(*args):
                    submit(*args)
                    raise OSError("lost_after_terminal")
                dm.outbound._post=lost
                task=asyncio.create_task(dm.respond())
                await until(lambda:self.count()==1)
                self.time+=4
                await task
                self.assertEqual(self.count(),2)
                self.assertEqual(outbound(self.native),["A map.","And a notebook."])
                self.assertTrue(dm.outbound.blocked)
                self.assertEqual([x.data["state"] for x in j.items("part").values()],["unknown"])
                self.assertEqual(g.controls.reason,"force")
                self.assertIn("part",unsettled(j))
                with self.assertRaisesRegex(Rejected,"part_reconciliation"):
                    await dm.recover()
        self.drive(scenario,paired_dm=True,reply_parts=3)
        self.assertTrue(unsettled(replay(self.control))["part"])
        self.assertEqual(self.count(),2)
