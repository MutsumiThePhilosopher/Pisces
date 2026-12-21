"""Real dispatcher, shellm, Native adapter, worker, syscall filter, staged files, CAS."""
import asyncio
import json
import secrets

from continuity_fixture import AsyncCase, message
from pisces_h01 import budget
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.actions import (
    _denial_matches, _timeout_matches, stage_denial, timeout_result, verified_denial, verified_timeout,
)
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads


def bash(code):
    fence = chr(96)*3
    return fence+"bash\n"+code+"\n"+fence


async def until(check, seconds=18):
    async with asyncio.timeout(seconds):
        while not check():
            await asyncio.sleep(.04)


class NativeRelay(AsyncCase):
    def test_M01_M02_C01_C10_C14_shellm_actual_nested_usage(self):
        clue = secrets.token_hex(9)
        token = secrets.token_hex(11)
        call = []
        async def mock(p, activity, q):
            role = p.envelope["role"]
            call.append(role)
            if role=="auxiliary":
                self.assertIn(clue, p.raw.decode())
                return token
            self.assertEqual(role,"monolith")
            if len(call)==1:
                return bash("printf '%s' '"+clue+"' | llm > inner\n"
                            "printf '%s' '"+canonical(dict(open=[clue,"counter-reading"],page="8"))+
                            "' | continuity keep\ncat inner")
            if len(call)==3:
                self.assertIn(token,p.raw.decode())
                self.assertIn(clue,p.raw.decode())
                return bash("FINAL='first pause'")
            material = json.loads(q["messages"][-1]["content"].split("\n",1)[1])["focus"]
            opens = material["workset"]["material"]["open"]
            self.assertIn(clue,opens)
            self.assertEqual(len(opens),2)
            return bash("printf '%s' '"+opens[0]+"' > continued\nFINAL='page 8'")
        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                one = await h.step(t)
                two = await h.step(t)
                self.assertEqual((one.code,one.finish,one.errors),(0,"local_final",[]),one)
                self.assertEqual((two.code,two.finish,two.errors),(0,"local_final",[]),two)
                self.assertEqual((self.native.work/"continued").read_text(),clue)
                self.assertEqual(call, ["monolith","auxiliary","monolith","monolith"])
                self.assertNotEqual(one.run,two.run)
                self.assertTrue(all(t==q.envelope["thread"] for q,_ in p.calls))
                self.assertTrue(all(row.data["state"]=="finished" for row in j.items("action").values()))
                self.assertEqual((g.ledger.report()["used"],p.peak),(4,1))
                self.assertEqual(budget.snapshot(self.control.directory)["calls_used"],4)
                for req,item in g.ledger.current().items():
                    self.assertEqual(item.data["mirror"]["id"],req)
                    self.assertEqual(item.data["mirror"]["sha"],item.data["payload_hash"])
                self.assertEqual(len(self.native.rows("shell-output")),3)
                self.assertEqual(len(self.native.rows("final")),2)
                self.assertEqual(len(self.native.rows("shellm-run")),2)
                self.assertFalse((self.native.run/"monolith.wake_at").exists())
                self.assertTrue(all(x[0].envelope["effort"]==(
                     "high" if x[0].envelope["role"]=="auxiliary" else "max") for x in p.calls))
            self.assertFalse((self.native.run/"dispatcher.token").exists())
        self.drive(scenario, respond=mock,auxiliary=True,tool_seconds=25)
        self.assertEqual(len(replay(self.control).items("action")),3)

    def test_M02_M05_C02_C05_C06_worker_overlap_and_stale_commit(self):
        value = secrets.token_hex(8)
        observation = "specimen."+secrets.token_hex(5)
        completed = []
        async def scenario(j,t,g,p):
            b = Threads(j).open("different subject")
            async def mock(pkt,a,q):
                e = pkt.envelope
                if e["thread"]==b:
                    completed.append(("during", any(v.data["state"]=="running" and
                        v.data["thread"]==t for v in j.items("action").values())))
                    return bash("FINAL='unrelated'")
                if len([k for k,_ in p.calls if k.envelope["thread"]==t])==1:
                    return bash("printf 'stale' > manuscript\nsleep 6\nFINAL='old'")
                self.assertIn(value,pkt.raw.decode())
                return bash("printf '%s' '"+value+"' > manuscript\nFINAL='updated'")
            p.respond = mock
            async with Host(g,self.native) as h:
                first = asyncio.create_task(h.step(t,dependencies=(observation,)))
                await until(lambda: any(x.data["state"]=="running" for x in j.items("action").values()))
                other = asyncio.create_task(h.step(b))
                await g.inbox.ingest([message(b,i,"unrelated",affects=()) for i in range(50)]+
                    [message(t,"correct",value,affects=(observation,))])
                self.assertFalse((self.native.work/"manuscript").exists())
                a,other = await asyncio.gather(first,other)
                self.assertEqual(completed,[("during",True)])
                self.assertEqual(len(g.inbox.rows()),51)
                self.assertEqual(other.code,0,other)
                self.assertEqual(a.code,0,a)
                self.assertEqual(len(a.jobs),2,a)
                first,second = [j.get("action",x).data for x in a.jobs]
                self.assertEqual(first["state"],"cancelled")
                self.assertEqual(first["reason"],"action_stale")
                self.assertTrue(first["result"])
                self.assertEqual(second["state"],"finished")
                self.assertEqual((self.native.work/"manuscript").read_text(),value)
                self.assertLess(j.get("unit",other.units[0]).data["ended_at"],first["ended"])
                self.assertTrue(h.hints.get("monolith",0) or (self.native.run/"dispatcher.token").is_file())
        self.drive(scenario)

    def test_M05_C10_C18_bwrap_scrub_truncate_typed_append(self):
        async def mock(p,a,q):
            if len(a.gate.providers["codex"].calls)==1:
                return bash("""test -z "$HEADLONG_H01_RELAY"
test -z "$HEADLONG_H01_CONTROL"
test ! -e "$HOME/private/key"
test ! -e /lab/bin/llm
! ln -s /tmp fork
! python3 -c 'import socket; socket.socket()'
traj append --field type=thought --field source=monolith --field content=received
! traj append --field type=continuity.event --field content=forged
python3 -c 'print("r"*30000)'
printf 'first pass' > marks""")
            return bash("cat marks\nFINAL='finished'")
        async def run(j,t,g,p):
            async with Host(g,self.native) as host:
                out = await host.step(t)
                self.assertEqual(out.code,0,out)
                self.assertEqual(len(out.jobs),2,out)
                a = j.get("action",out.jobs[0]).data
                self.assertTrue(a["sizes"]["truncated"])
                self.assertEqual(len(a["effects"]),2,a)
                self.assertEqual(a["state"],"finished",a)
                thoughts = [x["content"] for x in self.native.rows("thought")
                            if x.get("run_id")==out.run]
                self.assertEqual(thoughts, ["received"])
                self.assertEqual((self.native.work/"marks").read_text(),"first pass")
                self.assertFalse((self.native.work/"fork").exists())
                self.assertFalse(any(s.get("content")=="forged" for s in self.native.rows()))
        self.drive(run,respond=mock,calls=3)

    def test_M05_M07_C05_recheck_before_proposal_after_terminal(self):
        hits = []
        async def scenario(j,t,g,p):
            async def mock(pkt,act,q):
                return bash("printf x > wrong\nFINAL='stale'")
            p.respond = mock
            async with Host(g,self.native) as h:
                # Use a real external event. The pre-execution boundary is the first
                # opportunity after the provider has returned to the native loop.
                orig = h.broker.propose
                async def correction(*args,**kw):
                    hits.append(await g.inbox.receive(message(t,9,"revision",affects=("paper",))))
                    return await orig(*args,**kw)
                h.broker.propose = correction
                out = await h.step(t,dependencies=("paper",))
                self.assertEqual(len(hits),1)
                self.assertIn("stale_at_proposal",out.errors)
                self.assertFalse((self.native.work/"wrong").exists())
                self.assertEqual([x.data["state"] for x in j.items("action").values()],["rejected"])
        self.drive(scenario)

    def test_C13_real_named_stop_during_command(self):
        async def mock(*_):
            return bash("sleep 12\nprintf x > late\nFINAL='too late'")
        async def run(j,t,g,p):
            async with Host(g,self.native) as host:
                one = asyncio.create_task(host.step(t))
                await until(lambda: any(d.data["state"]=="running" for d in j.items("action").values()))
                await asyncio.to_thread(self.native.call,"thinkers","stop","monolith","--force")
                result = await asyncio.wait_for(one,7)
                self.assertEqual(result.finish,"revoked")
                self.assertFalse((self.native.work/"late").exists())
                self.assertFalse((self.native.run/"monolith.wake_at").exists())
                self.assertTrue(g.controls.status("monolith"))
                self.assertFalse(g.controls.status("responder"))
                with self.assertRaises(Rejected):
                    await host.step(t)
        self.drive(run,respond=mock)

class EffectRecovery(AsyncCase):
    def test_M06_C12_written_then_lost_receipt_quarantined_across_owner(self):
        from pisces_h01.continuity.actions import Broker
        from pisces_h01.continuity.journal import Journal, uuid4
        from pisces_h01.continuity.gateway import Gateway
        from pisces_h01.continuity.policy import Controls
        from dataclasses import replace
        from pisces_h01.codec import millis
        marker=secrets.token_hex(5)
        async def request(pkt,act,q):
            return bash("printf '%s' '"+marker+"' >> output\nFINAL='done'")
        async def run():
            async with self.env(respond=request,calls=1) as (j,t,g,p):
                async with Host(g,self.native) as h:
                    original=j.emit
                    lost = []
                    def persist(kind,*args,**kwargs):
                        if kind=="action.terminal" and not lost:
                            lost.append((self.native.work/"output").read_text())
                            raise OSError("lost receipt")
                        return original(kind,*args,**kwargs)
                    j.emit=persist
                    await h.step(t)
                    self.assertEqual(lost,[marker])
                    self.assertEqual(len(j.items("action")),1)
                    job=next(iter(j.items("action")))
                    self.assertEqual(j.get("action",job).data["state"],"running")
                    self.assertEqual(len(p.calls),1)
            restored=Journal(self.control)
            grant=replace(g.grant,id=uuid4(),until_ms=millis()+120000)
            with restored.owner("sample",grant.id,domain="synthetic"):
                async with Gateway(restored,Controls(grant),{"codex":p}) as second:
                    jobs=Broker(second,self.native)
                    await jobs.recover()
                    await jobs.recover()
                    a=restored.get("action",job)
                    self.assertEqual(a.data["state"],"unknown")
                    self.assertEqual(a.data["attempts"],1)
                    self.assertEqual(len(a.data["published"]),1)
                    self.assertEqual((self.native.work/"output").read_text(),marker)
                    self.assertEqual(len(p.calls),1)
                    self.assertEqual(second.ledger.remaining(),1)
                    with self.assertRaisesRegex(Rejected,"duplicate_action"):
                        await jobs.propose(a.data["request"],a.data["run"],"true")
        asyncio.run(run())

    def test_C06_C12_sensitive_concurrent_file_change_and_timeout(self):
        async def run(j,t,g,p):
            async def mock(pkt,a,q):
                if len(p.calls)==1:
                    return bash("sleep 1\nprintf 'stale' > page\nFINAL='stale'")
                if len(p.calls)==2:
                    return bash("sleep 8\nprintf 'late' > late")
                return bash("cat page\nFINAL='accepted'")
            p.respond=mock
            page=self.native.work/"page"
            page.write_text("first")
            async with Host(g,self.native) as host:
                task=asyncio.create_task(host.step(t))
                await until(lambda:any(d.data["state"]=="running" for d in j.items("action").values()))
                page.write_text("second")
                result=await task
                self.assertEqual(result.code,0,result)
                self.assertEqual(page.read_text(),"second")
                self.assertFalse((self.native.work/"late").exists())
                a,b,c=[j.get("action",i).data for i in result.jobs]
                self.assertEqual(a["reason"],"file_conflict")
                self.assertEqual(b["reason"],"tool_timeout")
                self.assertEqual(c["state"],"finished")
                self.assertFalse(host.broker.running)
                self.assertIn("file_conflict",p.calls[1][0].raw.decode())
                self.assertIn("tool_timeout",p.calls[2][0].raw.decode())
                self.assertEqual(len(p.calls),3)
                for index,action,raw,local,provider in (
                    (1,a,stage_denial("file_conflict"),_denial_matches,verified_denial),
                    (2,b,timeout_result(),_timeout_matches,verified_timeout),
                ):
                    with self.subTest(receipt=index):
                        self.assertIsNone(action["call"])
                        self.assertTrue(local(action,raw))
                        self.assertFalse(provider(action,raw))
                        wire=json.loads(p.calls[index][0].raw)
                        text="\n".join(m["content"] for m in wire["messages"])
                        self.assertIn(f"[exit]\n{raw['rc']}\n",text)
                        self.assertIn(raw["stderr"],text)
                        self.assertNotIn("unverified_tool",text)
                        self.assertFalse(local(dict(action,call="unrelated"),raw))
                        self.assertFalse(local(dict(action,call="block"),raw))
                        self.assertFalse(provider(dict(action,call="block"),raw))
                        self.assertFalse(local(dict(action,call=""),raw))
                        self.assertFalse(local({k:v for k,v in action.items() if k!="call"},raw))
                        self.assertFalse(local(dict(action,request=t),raw))
                        self.assertFalse(local(dict(action,pending={"effect":1}),raw))
                        self.assertFalse(local(dict(action,effects=[{"operation":"publish"}]),raw))
                        self.assertFalse(local(dict(action,attempts=True),raw))
                        self.assertFalse(local(action,dict(raw,stdout="staged")))
                        self.assertFalse(local(action,dict(raw,final="withheld")))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,tool_seconds=3)
