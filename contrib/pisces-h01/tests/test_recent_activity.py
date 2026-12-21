"""Synthetic Slack and model transport. Real owner, renderer, native workers and receipts."""
import asyncio
import json
import os
from pathlib import Path
import secrets

from continuity_fixture import AsyncCase,Provider
from deep_fixture import HTTP,call,chat
from pisces_h01 import library
from pisces_h01.codec import canonical,hashed
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity import activity
from pisces_h01.continuity.providers import compat
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import MIXED
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.runtime import session
from test_managed_native import bash
from test_managed_messages import outbound,info
import test_managed_direct as base


class CrossRole(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post
    count=base.Direct.count

    def test_M05_C11_flash_activity_reaches_first_terra_reply(self):
        hidden=base.nonce(8)
        private=base.nonce(8)
        title=base.nonce(8)
        page=2+secrets.randbelow(3)
        question="What have you been up to lately? "+base.nonce(8)
        written=base.nonce(8)
        own="When water meets the light "+written+"."
        recorded=base.nonce(8)
        table=("A "+private+" personal note.\n")*210+"End."
        shelf=self.native.id/"library"
        (shelf/"draft.md").rename(self.home/"first-draft")
        with session(self.control) as r:
            r.drain()
            card=dict(title=title,summary="A few studies",starts=[dict(topic="Wind",page=1)])
            library.offer(r,table,[],1,book=dict(sha256=library.index(table)["sha256"],card=card))
            visible=library.context(r)
            self.assertNotIn("edition",visible)
            self.assertEqual(visible["draft_status"],"first_listing")
        catalogue=library.library_command("shelf info",[],shelf)
        self.assertEqual(catalogue["draft_status"],visible["draft_status"])
        self.assertNotIn("edition",catalogue)
        old=dict(catalogue,edition=1)
        del old["draft_status"]
        self.assertEqual(activity.shelf(self.control,"pisces-h01 shelf info",canonical(catalogue)),
                         dict(kind="shelf_catalog",edition=hashed(old)))
        self.assertIsNone(activity.shelf(self.control,"pisces-h01 shelf info",
                                         canonical(dict(catalogue,draft_status="changed"))))
        record=library.page(table,str(page))
        forged=canonical(dict(record,text="unrelated"))
        self.assertIsNone(activity.observed(self.control,"pisces-h01 shelf read "+str(page),forged))
        self.assertIsNone(activity.observed(self.control,"echo untrusted",canonical(record)))
        self.assertIsNone(activity.observed(self.control,"traj tail 1",canonical(
                    dict(step_id="12345678-1234-4321-8000-123456789abc"))))
        flash=companion(9,"synthetic")
        seen={}
        async def scenario(j,tid,g,p):
            arrive=asyncio.Event()
            release=asyncio.Event()
            async def deep(calls):
                if len(calls)==1:
                    return chat(tools=[call("sandbox_job",
                           "printf '%s' '"+own+"' > reflections.md; "
                           "traj append --field type=thought --field source=monolith --field content="+recorded+
                           "; pisces-h01 shelf info; pisces-h01 shelf read "+str(page))],
                                opaque=hidden)
                self.assertIn(private,canonical(calls[-1]))
                arrive.set()
                await asyncio.wait_for(release.wait(),24)
                return chat(bash("FINAL='An observation.'"))
            wire=HTTP(deep)
            g.providers["deepseek"]=DeepSeek(flash,wire)
            async def terra(pkt,a,q):
                role=pkt.envelope["role"]
                if role=="notes":
                    return "No changes."
                self.assertEqual(role,"responder")
                system,prompt=compat.render(pkt,g.grant,False)
                raw=system+"\n"+prompt
                self.assertEqual(json.loads(prompt),q["messages"])
                self.assertIn(question,raw)
                for word in [hidden,"pisces-h01 shelf read","links or private material"]:
                    self.assertNotIn(word,raw)
                for word in [private,title,own,recorded]:
                    self.assertIn(word,raw)
                for word in ["--field type=thought"]:
                    self.assertNotIn(word,raw)
                data=info(dict(messages=json.loads(prompt)))
                material=data.get("recent_activity",{})
                evidence=[x for x in pkt.manifest["included"] if x["kind"]=="recent_activity"]
                rows=material.get("recent",[])
                pages=[n for row in rows for n in row.get("pages",[])]
                valid=bool(len(evidence)==1 and evidence[0]["hash"]==hashed(material)
                     and evidence[0]["refs"] and all(j.events[r]["kind"]=="action.terminal"
                         for r in evidence[0]["refs"]))
                self.assertEqual(rows[0]["book"],title)
                self.assertEqual(rows[0]["passage"]["text"],record["text"])
                self.assertEqual(rows[0]["writing"]["text"],own)
                self.assertEqual(rows[0]["entry"]["text"],recorded)
                seen.update(rendered=True,received=bool(rows),passage=True,authored=True,verified=valid,correct_page=pages==[page],
                            background_running=bool(material.get("active")),leaked=False)
                return ("A page I just looked at was "+str(pages[0])+". "+rows[0]["writing"]["text"] if pages and valid
                        else "That detail is missing.")
            p.respond=terra
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start)
                owner=Cognition(host,direct=dm)
                await owner.opportunity()
                try:
                    await asyncio.wait_for(arrive.wait(),26)
                    self.post(question)
                    await dm.poll()
                    reply=asyncio.create_task(dm.respond())
                    from test_managed_native import until
                    await until(lambda: any(x.invocation.role=="responder" for x in g.queue))
                    invocation=next(x.invocation for x in g.queue if x.invocation.role=="responder")
                    from dataclasses import replace
                    profile=g.grant.backends["codex"]
                    def recent(iv=invocation,backend=profile):
                        return activity.records(j,g.grant,iv,backend)
                    self.assertTrue(recent())
                    live=recent()[0][0]
                    for item in ("writing","entry","book","passage","pages"):
                        self.assertIn(item,live.keys())
                    prior=(self.native.work/"reflections.md").read_bytes()
                    (self.native.work/"reflections.md").write_text("An unrelated, newer text.")
                    self.assertNotIn("writing",recent()[0][0])
                    (self.native.work/"reflections.md").write_bytes(prior)
                    self.assertFalse(recent(replace(invocation,sources=())))
                    self.assertFalse(recent(backend=replace(profile,domains=("public",))))
                    from unittest.mock import patch
                    with patch.object(j,"clock",return_value=j.clock()+activity.AGE+1):
                        self.assertFalse(recent())
                    with patch.object(j,"monotonic",return_value=j.monotonic()+activity.AGE/1000+1):
                        self.assertFalse(recent())
                finally:
                    release.set()
                await asyncio.gather(owner.foreground,reply)
                if wire.failure:raise wire.failure
                self.assertEqual(self.count(),1)
                self.assertEqual(len(wire.calls),2)
                self.assertEqual(len([p for p,q in p.calls if p.envelope["role"]=="responder"]),1)
                seen["direct"]=outbound(self.native)==["A page I just looked at was "+str(page)+". "+own]
                if os.getenv("H01_EVIDENCE"):
                    (Path(os.environ["H01_EVIDENCE"])/"cross-role.json").write_text(canonical(seen))
                self.assertTrue(seen["background_running"] and seen["received"] and seen["correct_page"] and seen["verified"] and seen["direct"],seen)
        self.drive(scenario,paired_dm=True,options=dict(workspace=True),extra=(Provider(flash),),
                   policy_version=MIXED,calls=9,tool_seconds=20)
