"""Capture actual synthetic requests at the last observable process boundaries.

Runs unchanged on the pinned baseline and the new branch. No production import,
private identity, credential, real model, network or live Slack access.
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import time

from continuity_fixture import AsyncCase,Provider
from deep_fixture import HTTP,call,chat
from pisces_h01.codec import canonical
from pisces_h01.continuity.communication import literal
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import MIXED
from pisces_h01.continuity.providers import compat
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.tariff import companion
from test_managed_native import bash
from test_managed_messages import outbound
import test_managed_direct as base

SAMPLE="A visitor disputed the first date. The archive points to a revision. Which date is uncertain."
CUSTOM="I am Pisces. My own project is named Argent. My phrase is rainbow optics."
QUESTION="I disagreed with the original date and you declined to publish it. Which record was amended?"
NOTES="The visitor reports a disagreement and earlier refusal. The date is still uncertain."


def terra_capture(packet,g,body,*,usage=None):
    """Actual compat.serve → ephemeral subprocess stdin, synthetic stdio service."""
    assert g.purpose=="synthetic"
    usage=usage or dict(inputTokens=143,outputTokens=45,reasoningOutputTokens=12)
    with tempfile.TemporaryDirectory() as root:
        path=Path(root)
        (path/"synth.json").write_text(canonical(dict(response=body,usage=usage)))
        events=[]
        spec=dict(frame="pisces.compat/2",grant=asdict(g),envelope=packet.envelope,
                  manifest=packet.manifest,block=json.loads(packet.raw),
                  deadline=int(time.monotonic()*1000)+60000)
        compat.serve(json.loads(canonical(spec)),str(Path(__file__).resolve().with_name("audit-stdio")),
                     dict(CODEX_HOME=root,LANG="C.UTF-8",PATH="/usr/bin:/bin"),events.append,live=False)
        result=events[-1]
        assert result["op"]=="terminal" and result["state"]=="completed",result.get("reason")
        assert result["submitted"]==1 and result["response"]==body and result["retries"]==0
        rpc={k:json.loads((path/(k+".json")).read_text()) for k in ("thread","turn")}
        system,text=compat.render(packet,g,False)
        assert rpc["thread"]["params"]["baseInstructions"]==system
        assert rpc["turn"]["params"]["input"]==[dict(type="text",text=text)]
        assert rpc["turn"]["params"]["effort"]==packet.envelope["effort"]
        return rpc,result


def save(label,request):
    if os.environ.get("H01_EVIDENCE"):
        root=Path(os.environ["H01_EVIDENCE"])/"prompt-renders"
        root.mkdir(exist_ok=True)
        (root/(label+".json")).write_text(canonical(request)+"\n")


def instrument(g,p,choose,scenario):
    failures=[]
    roles=[]
    async def adapter(packet,activity,block):
        try:
            role=packet.envelope["role"]
            assert g.grant.purpose=="synthetic" and role==packet.envelope["role"]
            roles.append(role)
            reply=choose(role,roles,block)
            wire,result=terra_capture(packet,g.grant,reply)
            save(f"{scenario}-{len(roles):02d}-{role}",wire)
            return result["response"]
        except Exception as exc:
            failures.append(exc)
            raise
    p.respond=adapter
    return roles,failures


def windows(*,calls=15,receive=10000):
    # One unmodified fixture runs on the old checkout, old-sized grants on
    # this checkout and a fresh window grant. No production selector.
    from pisces_h01.continuity import policy
    if not hasattr(policy,"window") or os.environ.get("H01_COMPARE_LEGACY")=="1":
        return {}
    from pisces_h01.continuity.scheduler import Scheduling
    b=policy.Backend("codex","gpt-offline-terra","codex_ephemeral",calls,("synthetic",),max_output=receive)
    return dict(profile=policy.window(b),scheduling=Scheduling().window())


class Capture(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post
    count=base.Direct.count

    def test_terra_native_idle_recap_continue(self):
        n=self.native
        n.call("recap",n.root,"--context","--raw-tail","0")
        for i in range(11):
            n.append("thought",source="monolith",content=SAMPLE+" Record "+chr(65+i))
        (n.id/"core_identity_prompt.md").write_text(CUSTOM+"\n")
        async def scenario(j,t,g,p):
            def choose(role,seen,block):
                if role=="recap":
                    return canonical(dict(summary=SAMPLE,themes=["date"],step_ids=[]))
                self.assertEqual(role,"monolith")
                self.assertIn(CUSTOM,canonical(block))
                if seen.count(role)==1:
                    return bash("printf '%s' 'Amended entry'")
                self.assertIn("Amended entry",canonical(block))
                return bash("FINAL='Both accounts are still open.'")
            seen,errors=instrument(g,p,choose,"auto")
            async with Host(g,n) as h:
                result=await h.step(t)
                if errors:
                    raise errors[0]
                self.assertEqual(result.finish,"local_final",result)
                self.assertEqual(seen,["recap","monolith","monolith"])
                self.assertEqual((n.id/"core_identity_prompt.md").read_text(),CUSTOM+"\n")
        self.drive(scenario,options=dict(workspace=True),**windows())

    def test_explicit_goal_and_unavailable_nested_model(self):
        n=self.native
        marker="Index the two copies of the manual."
        n.call("mem","add","--type","goal",marker)
        async def scenario(j,t,g,p):
            def choose(role,seen,block):
                # The live compat adapter rejects auxiliary grants. Exercise
                # the actual sandbox error, never enable another provider.
                self.assertEqual(role,"monolith")
                if len(seen)==1 or windows():
                    self.assertIn(marker,canonical(block))
                if len(seen)==1:
                    return bash("printf '%s' 'Which index contains revision B?' | llm")
                self.assertIn("llm: command not found",canonical(block))
                self.assertIn("127",canonical(block))
                return bash("FINAL='Record still requires checking.'")
            seen,errors=instrument(g,p,choose,"nested")
            async with Host(g,n) as h:
                result=await h.step(t)
                if errors:
                    raise errors[0]
                self.assertEqual(result.finish,"local_final",result)
                self.assertEqual(seen,["monolith","monolith"])
                self.assertFalse(g.grant.auxiliary)
                self.assertEqual(len(j.items("action")),2)
        self.drive(scenario,options=dict(workspace=True),tool_seconds=25,**windows())

    def test_terra_reply_notes_and_followup(self):
        async def scenario(j,t,g,p):
            def choose(role,seen,block):
                if role=="responder":
                    self.assertIn(QUESTION,canonical(block))
                    return "DEFER: Check the amendment.\nTwo dates are on file."
                if role=="notes":
                    self.assertIn(QUESTION,canonical(block))
                    return NOTES
                self.assertEqual(role,"monolith")
                if seen.count(role)==1:
                    return bash("printf 'It was entry B.'")
                if seen.count(role)==2:
                    self.assertIn("It was entry B.",canonical(block))
                    self.time+=4
                    return bash(literal("answer","Entry B was amended."))
                self.assertIn("simulated",canonical(block))
                return bash("FINAL='Unresolved dating.'")
            seen,errors=instrument(g,p,choose,"chat")
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                self.post(QUESTION)
                await dm.poll()
                await dm.respond()
                if errors:
                    raise errors[0]
                await dm.outbound.follow()
                if errors:
                    raise errors[0]
                self.assertEqual(seen,["responder","notes","monolith","monolith","monolith"])
                self.assertEqual(outbound(self.native),["Two dates are on file.","Entry B was amended."])
                self.assertEqual(self.count(),2)
                self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
        self.drive(scenario,paired_dm=True,reply_parts=3,followups=True,options=dict(workspace=True),**windows())

    def test_T03_T04_normal_reply_notes_revision_and_no_reply(self):
        revised="The visitor amended the first date. The earlier disagreement and refusal stand reported."
        questions=(QUESTION,"Correction. It was entry A, not B.","No answer needed.")
        async def scenario(j,t,g,p):
            def choose(role,seen,block):
                if role=="responder":
                    i=seen.count(role)-1
                    self.assertIn(questions[i],canonical(block))
                    if windows():
                        self.assertEqual(canonical(block).count(questions[i]),1)
                        self.assertIn("last conversation message",canonical(block))
                    if i:
                        self.assertIn(NOTES if i==1 else revised,canonical(block))
                    return ("Which entry?","Entry A.","NO_REPLY")[i]
                self.assertEqual(role,"notes")
                if seen.count(role)==1:
                    return NOTES
                self.assertIn(NOTES,canonical(block))
                self.assertIn(questions[1],canonical(block))
                return revised
            seen,errors=instrument(g,p,choose,"decision")
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start)
                for question in questions:
                    self.post(question)
                    key=await dm.poll()
                    await dm.respond()
                    if errors:
                        raise errors[0]
                self.time+=4
                await dm.poll()
                self.assertFalse(dm.ready())
                if windows():
                    from pisces_h01.continuity.scope import NOTES as SCHEMA
                    from pisces_h01.continuity.journal import replay
                    records=[x.data for x in j.items("manifest").values() if x.data.get("schema")==SCHEMA]
                    self.assertEqual(len(records),2)
                    self.assertEqual(records[1]["previous_source"],records[0]["trigger"])
                    self.assertEqual(records[1]["previous_notes"],NOTES)
                    self.assertIn(records[0]["trigger"],records[1]["sources"])
                    self.assertEqual(j.checksum(),replay(self.control).checksum())
                self.assertEqual(j.get("reply",key).data["state"],"no_reply")
                self.assertEqual(seen,["responder","notes"]*2+["responder"])
                self.assertEqual(outbound(self.native),["Which entry?","Entry A."])
                self.assertEqual(self.count(),2)
                self.assertFalse(any(x=="chat.postMessage" for x,_ in self.web.calls))
        self.drive(scenario,paired_dm=True,options=dict(workspace=True),**windows())

    def test_flash_tools_on_wire(self):
        cfg=windows(calls=12,receive=15000)
        profile=companion(12,"synthetic",money=True,extended=True,output=15000,
                          **(dict(target=cfg["profile"].target) if cfg else {}))
        async def scenario(j,t,g,p):
            def compose(requests):
                save(f"flash-{len(requests):02d}-monolith",requests[-1])
                if len(requests)==1:
                    return chat(tools=[call("sandbox_job","printf 'Synthetic revision K'")],opaque="")
                self.assertIn("Synthetic revision K",canonical(requests[-1]))
                return chat(bash("FINAL='Entry K.'"),opaque="")
            http=HTTP(compose)
            g.providers["deepseek"]=DeepSeek(profile,http)
            async with Host(g,self.native) as h:
                from pisces_h01.continuity.cognitiond import Cognition
                owner=Cognition(h,direct=Paired(h,self.store,self.start))
                await owner.opportunity()
                result=await owner.foreground
                if http.failure:
                    raise http.failure
                self.assertEqual(result.finish,"local_final",result)
                self.assertEqual(len(http.calls),2)
                self.assertIn("tools",http.calls[0])
                self.assertFalse(p.calls)
        self.drive(scenario,paired_dm=True,options=dict(workspace=True),extra=(Provider(profile),),
                   initiative_limit=1,policy_version=MIXED,calls=12,tool_seconds=20,receive=15000,
                   flash_paid_micro=0,terra_spent=0,**cfg)
