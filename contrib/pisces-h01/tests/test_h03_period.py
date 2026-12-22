"""An old sealed identity enters one explicitly unified, wholly offline OWL period."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from native import BASE
from sandbox import managed_period as owner, period_flash, period_mail, sealed
from test_dual_vault import old_checkout, run
from test_period_mail import private_log


class SealedUnified(unittest.TestCase):
    def test_terra_at_rest(self):
        self.exercise("codex")

    def test_flash_receives_while_active(self):
        self.exercise("deepseek")

    def test_signed_common_managed_terra_at_rest(self):
        self.exercise("codex",common=True)

    def exercise(self,provider,common=False):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            slot=base/"slot"
            night=old_checkout(base)/"deploy/pisces-night"
            initial=subprocess.run([night,"--offline",slot,"--once"],env=sealed.BASE_ENV,
                input=b"On the two shores.",capture_output=True,timeout=125)
            self.assertEqual(initial.returncode,0,initial.stdout[-240:])
            before=private_log(slot,1)
            guard=(slot/"guard").read_bytes()
            def launch(action):
                return run([BASE/"deploy/pisces-continuity","--"+action,slot],None,sealed.BASE_ENV)
            prior=launch("shadow")
            self.assertEqual(launch("extend-archive")["limit"],96)
            self.assertFalse(launch("extend-image")["started"])
            simulation=owner.Window.simulation
            def configure(window):
                simulation(window)
                g=window.grant
                self.assertTrue(g.managed_image and g.purpose=="synthetic")
                window.grant=replace(g,scheduling=replace(g.scheduling,shared_mind=True,unified_agency=True,common_projection=common))
            store=owner.offline_store
            def simulated(p,stack):
                fake=store(p,stack)
                rpc=fake.rpc
                def history(token,method,data):
                    packet,scopes=rpc(token,method,data)
                    if method=="conversations.history" and provider=="deepseek" and not reading:
                        packet=dict(packet,messages=[])
                    return packet,scopes
                fake.rpc=history
                return fake
            reading=[]
            received=asyncio.Event()
            exchange=period_flash.Service.exchange
            async def during_read(service,request,body,profile,opts,fence,sent,feed):
                async def submitted():
                    await sent()
                    reading.append(request)
                    await asyncio.wait_for(received.wait(),20)
                return await exchange(service,request,body,profile,opts,fence,submitted,feed)
            start=[]
            ack=[]
            first_inputs=[]
            inputs=[]
            projection_parts=[]
            arrived=period_mail.Mailbox.arrived
            submit=period_mail.Mailbox.submit
            confirm=period_mail.Mailbox.confirm_input
            def presented(box,packet,wire):
                posts=confirm(box,packet,wire)
                e=packet.envelope
                if e["role"]=="monolith":
                    projection_parts.extend(p for p in packet.manifest["included"] if p.get("kind")=="image_workspace" and p.get("common_projection") is True)
                    inputs.append((e["thread"],e["session"],e["generation"],packet.manifest["system_hash"]))
                    if packet.manifest.get("first_reply"):
                        first_inputs.append((e["request"],time.monotonic()))
                return posts
            async def incoming(box,*args):
                start.append(time.monotonic())
                await arrived(box,*args)
                received.set()
            def post(box,packet):
                status=submit(box,packet)
                ack.append(time.monotonic())
                return status
            with patch.object(owner.Window,"simulation",configure),patch.object(owner,"offline_store",simulated), \
                 patch.object(period_flash.Service,"exchange",during_read), \
                 patch.object(period_mail.Mailbox,"confirm_input",presented), \
                 patch.object(period_mail.Mailbox,"arrived",incoming),patch.object(period_mail.Mailbox,"submit",post):
                result=owner.entry("offline-owl",str(slot))
            path,=slot.glob("v2-*")
            frame=owner.read(path/"drained")
            self.assertTrue(result["ok"],frame["summary"])
            self.assertEqual(result["mail"]["simulated"],2)
            self.assertFalse(result["external"] or result["charged"] or result["provider_turns"])
            self.assertFalse(result["mail"]["sent"] or result["mail"]["unknown"])
            self.assertTrue(result["replay_matches"])
            if common:
                self.assertTrue(projection_parts,"signed common projection was not actually presented")
                self.assertTrue(all("common_board" not in p for p in projection_parts))
                self.assertTrue(any(p["native_cards"] and p["refs"] for p in projection_parts))
                from test_period_vault import changes
                self.assertTrue(any(r["data"]["content"]["kind"]=="common_continuation"
                                    and r["data"].get("publication") for r in changes(slot,2,"workspace")))
            self.assertEqual(len(start),1)
            self.assertEqual(len(ack),2)
            self.assertTrue(first_inputs)
            seen_at=first_inputs[0][1]
            self.assertLessEqual(start[0],seen_at)
            reservations=[owner.read(p) for p in sorted(path.glob("reservation-*"))]
            calls=[r for r in reservations if r["role"]=="monolith"]
            self.assertNotIn("responder",[r["role"] for r in reservations])
            self.assertEqual({r["provider"] for r in calls},{provider})
            self.assertEqual(len({r["segment"] for r in calls}),1)
            self.assertEqual(len(calls),3)
            self.assertEqual(len(inputs),len(calls))
            self.assertEqual(len(set(inputs)),1)
            usage=[owner.read(path/f"receipt-{r['ordinal']:03}")["usage"] for r in calls]
            cached=sum(u["cached"] for u in usage) if all("cached" in u for u in usage) else None
            if provider=="deepseek":
                self.assertEqual(cached,90)
            attempts=[owner.read(p) for p in path.glob("mail-attempt-*")]
            self.assertEqual(sorted((r["purpose"],r["index"]) for r in attempts),[("reply",1),("reply",2)])
            self.assertEqual({r["request"] for r in attempts},{calls[-2]["request"]})
            # A reader may observe the question and look something up first.
            presented_at,=[at for req,at in first_inputs if req==calls[-2]["request"]]
            self.assertLessEqual(seen_at,presented_at)
            self.assertLessEqual(presented_at,ack[0])
            self.assertTrue(private_log(slot,2).startswith(before))
            self.assertEqual((slot/"guard").read_bytes(),guard)
            stats=launch("status")
            self.assertTrue(stats["archived"] and not stats["unresolved"])
            self.assertEqual(stats["messages"]["visible_posts"],2)
            self.assertEqual(stats["messages"]["reply"],2)
            self.assertEqual(stats["messages"]["share"],0)
            from monitor.readout import Readout
            raw=Readout(str(slot)).snapshot()
            view=json.loads(raw)
            self.assertTrue(view["checked"] and view["owl"])
            self.assertEqual(sum(len(r["posts"]) for r in view["calls"]),2)
            self.assertTrue(any(r["role"]=="monolith" and r.get("reply_texts")==2 for r in view["calls"]))
            self.assertNotIn(b"endings",raw)
            after=launch("preflight")
            self.assertTrue(after["ready"])
            self.assertEqual(after["root"],prior["root"])
            self.assertEqual(after["continuity_digest"],result["digest"])
            if os.getenv("H01_EVIDENCE"):
                report=dict(provider=provider,external=False,transport="simulated",model="simulated",
                    first_seen_seconds=round(seen_at-start[0],3),
                    author_presented_seconds=round(presented_at-start[0],3),
                    author_to_ack_seconds=round(ack[0]-presented_at,3),
                    first_ack_seconds=round(ack[0]-start[0],3),monolith=len(calls),responder=0,
                    monolith_input=sum(u["in_tok"] for u in usage),monolith_cached=cached,
                    stable_session_and_system=True,messages=stats["messages"],replay_matches=True)
                (Path(os.environ["H01_EVIDENCE"])/("h03-"+provider+".json")).write_text(
                    json.dumps(report,sort_keys=True,indent=2)+"\n")
