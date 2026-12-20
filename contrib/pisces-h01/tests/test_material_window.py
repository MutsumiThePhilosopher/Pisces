"""Large, offline end-to-end cases. Only the provider and Slack wire are synthetic."""
import hashlib
import json
import secrets
import unittest

from continuity_fixture import AsyncCase
from deep_fixture import HTTP,call,chat,profile
from pisces_h01 import channel,library,render
from pisces_h01.codec import Rejected,canonical,hashed
from pisces_h01.runtime import session
from pisces_h01.continuity import activity,recall
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import window
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.tools import memory
from sandbox.period_echo import verified_pair
import test_managed_direct as base
from test_managed_native import bash
from test_native_history import settings,save


class Materials(AsyncCase):
    def test_long_index_full_text_worker_packets_and_following_turn(self):
        n=self.native
        folder=n.id/"memories"
        folder.mkdir(exist_ok=True)
        names=sorted("vol_"+base.nonce(9) for _ in range(44))
        marker=base.nonce(9)
        large="甲 "+marker+"\n"+("notes during a walk.\n"*6400)+"中🌅"+marker+"末"
        for i,k in enumerate(names):
            (folder/(k+".md")).write_text(large if not i else base.nonce(9))
        raw=large.encode()
        def serve(calls):
            rows=[m for m in calls[-1]["messages"] if m["role"]=="tool"]
            if len(calls)==1:
                return chat(tools=[call("memory_read","index"),call("memory_read",names[0])])
            self.assertGreaterEqual(len(rows),2)
            # The two boundary markers in one API receipt must not be
            # reinjected via the merged user history or continuity state.
            self.assertEqual(canonical(calls[-1]["messages"]).count(marker),2)
            old=calls[-2]["messages"]
            self.assertEqual(calls[-1]["messages"][:len(old)],old)
            idx,entry=[json.loads(json.loads(x["content"])["stdout"]) for x in rows[:2]]
            self.assertTrue(set(names)<=set(idx["ids"]))
            self.assertEqual(entry["text"],large)
            self.assertEqual(entry["hash"],hashlib.sha256(raw).hexdigest())
            self.assertIsNone(entry["next"])
            if len(calls)==2:
                return chat(tools=[call("sandbox_job",
                    "head -c 225000 /dev/zero | tr '\\0' r | jq -Rs '{note: .}' | continuity keep")])
            if len(calls)==3:
                self.assertTrue(json.loads(json.loads(rows[-1]["content"])["stdout"])["staged"])
                return chat(tools=[call("sandbox_job","continuity read")])
            work=json.loads(json.loads(rows[-1]["content"])["stdout"])
            self.assertEqual(work["workset"]["material"]["note"],"r"*225000)
            return chat(bash("FINAL='A transient handoff.'"))
        async def scenario(j,t,g,p):
            http=HTTP(serve)
            g.providers["deepseek"]=DeepSeek(p.profile,http)
            async with Host(g,n) as host:
                s=await host.step(t)
                if http.failure:
                    raise http.failure
                states=[(v.data["state"],v.data["receipt"]["reason"]) for v in g.ledger.current().values()]
                self.assertEqual((s.finish,len(http.calls)),("local_final",4),(s,states))
                self.assertEqual(Threads(j).get(t)[1].data["material"]["note"],"r"*225000)
                prefixes=[v.data["receipt"]["protocol"]["prefix"] for v in g.ledger.current().values()]
                self.assertEqual([x["previous"] for x in prefixes],[None]*4)
                self.assertEqual([x["rows"]["via_tool"] for x in prefixes],[0,2,2,2])
                save("memory-large.json",dict(index=len(names),memory_bytes=len(raw),
                     via_tool=[x["rows"]["via_tool"] for x in prefixes],
                     wire_bytes=[len(canonical(c).encode()) for c in http.calls],
                     action_states=[v.data["state"] for v in j.items("action").values()]))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(scenario,profile=window(profile()),scheduling=Scheduling().window(),tool_seconds=20)
        got=[]
        query=names[0]+"@0,6001"
        while query:
            item=memory(folder,query,window(profile()))
            self.assertEqual(item["offset"],sum(map(len,got)))
            got.append(item["text"])
            query=item["next"]
        self.assertEqual("".join(got),large)
        cursor=memory(folder,names[0]+"@0,500",None)["next"]
        (folder/(names[0]+".md")).write_text("changed")
        self.assertEqual(memory(folder,cursor,None)["status"],"version_changed")

    def test_sandbox_large_output_and_long_thought(self):
        n=self.native
        tag=base.nonce(9)
        n.work.mkdir(exist_ok=True)
        value="文"+tag+" "+"b"*154000+"🌊"
        (n.work/"input.txt").write_text(value)
        async def scenario(j,t,g,p):
            async def serve(packet,activity,request):
                if len(p.calls)==1:
                    return bash("jq -Rs '{type:\"thought\",content:.}' input.txt | traj append\ncat input.txt")
                self.assertIn(value,canonical(request))
                return bash("FINAL='recorded.'")
            p.respond=serve
            async with Host(g,n) as host:
                s=await host.step(t)
                self.assertEqual(s.finish,"local_final",s)
                self.assertEqual(len(p.calls),2)
                self.assertTrue(any(x["content"]==value for x in n.rows("thought")))
                rows=[a.data for a in j.items("action").values()]
                self.assertEqual([a["state"] for a in rows],["finished","finished"])
                self.assertFalse(any(a.get("refusals") for a in rows))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            save("explicit-long.json",dict(bytes=len(value.encode()),hash=hashed(value),calls=len(p.calls)))
        self.drive(scenario,profile=window(settings(15)["profile"]),receive=15000,
                   scheduling=Scheduling().window(),tool_seconds=20)


class Personal(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post
    count=base.Direct.count

    def test_range_real_sandbox_file_and_versions(self):
        n=self.native
        sentence=base.nonce(9)
        text=("First paragraph "+sentence+"\n\n")+("Where was it? 山间🍃\n"*830)+"\n\nLast "+sentence
        shelf=n.id/"library"
        (shelf/"draft.md").rename(self.home/"prior-sample")
        with session(self.control) as r:
            r.drain()
            card=dict(title=base.nonce(9),summary="Synthetic record",starts=[dict(topic="T",page=1)])
            library.offer(r,text,[],1,book=dict(sha256=library.index(text)["sha256"],card=card))
        first=library.page(text,"1")
        def read(*args):
            return library.library_command("shelf read",list(args),shelf)
        self.assertEqual(read("1"),first)
        self.assertEqual(read("paragraph","2")["text"],text[len(text.split("\n\n",1)[0])+2:text.index("Last")])
        self.assertEqual(read("chars","50","219")["text"],text[50:219])
        matches=library.library_command("shelf find",[sentence],shelf)["matches"]
        self.assertEqual([v["paragraph"] for v in matches],[1,3])
        part=read("2-10")
        fake=dict(part,end=part["end"]-1)
        self.assertFalse(activity.observed(self.control,"pisces-h01 shelf read 2-10",canonical(fake)))
        self.assertEqual(part["text"],text[1200:12000])
        cmd=("pisces-h01 shelf read 2-10\nhead -c 170500 /dev/zero | tr '\\0' Z | "
             "pisces-h01 files create field.md\npisces-h01 files read field.md chars 9 170500")
        cfg=settings()
        def serve(calls):
            if len(calls)==1:
                return chat(tools=[call("sandbox_job",cmd)])
            msg=[m for m in calls[-1]["messages"] if m["role"]=="tool"]
            self.assertEqual(len(msg),1)
            returned=json.loads(msg[0]["content"])
            self.assertEqual(returned["rc"],0,returned["stderr"][:200])
            rows=[json.loads(x) for x in returned["stdout"].splitlines()]
            self.assertEqual(rows[0],part)
            self.assertEqual(rows[1]["written"],170500)
            self.assertEqual(rows[-1]["text"],"Z"*170491)
            return chat(bash("FINAL='Stopped here.'"))
        async def scenario(j,t,g,p):
            http=HTTP(serve)
            g.providers["deepseek"]=DeepSeek(g.grant.backends["deepseek"],http)
            async with Host(g,n) as host:
                dm=Paired(host,self.store,self.start)
                await dm.poll()
                with self.store.locked():
                    binding=verified_pair(self.store,j.instance,self.store.verify()["binding"])
                g.compiler.pair_digest=binding
                owner=Cognition(host,direct=dm)
                await owner.opportunity()
                s=await owner.foreground
                if http.failure:
                    raise http.failure
                self.assertEqual(s.finish,"local_final",(s,len(http.calls)))
                self.assertEqual(len(http.calls),2)
                action=next(x.data for x in j.items("action").values() if x.data.get("call"))
                self.assertEqual(action["activity"]["ranges"],[[1200,12000,library.digest(text[1200:12000])]])
                view=activity.classify(action)
                activity.enrich(self.control,action,view,set(),wide=True)
                self.assertEqual(view["ranges"],[part])
                self.assertEqual((n.work/"field.md").read_text(),"Z"*170500)
                self.assertIn("Z"*170500,canonical(view))
                chain=Threads(j)
                other=chain.open("Archive",delta=dict(note=base.nonce(9)))
                for i in range(9):
                    chain.revise(other,i+1,dict(page="r"*5000,position="q"*10000,
                                arguments=[str(i)+"z"*3200]*30,draft="随笔"*1024))
                backend=g.grant.backends["codex"]
                def fetch(data):
                    return recall.experiences(j,g.grant,backend,binding,data)[0]
                series=fetch(dict(limit=9,page_bytes=1400000))
                self.assertEqual(len(series["revisions"]),9)
                fragments=[]
                query=dict(page_bytes=9500)
                while query:
                    out=fetch(query)
                    if "fragment" not in out:
                        break
                    fragments.append(out["fragment"])
                    query=out["next"]
                    if not query.get("offset"):
                        break
                self.assertGreater(len("".join(fragments)),65536)
                self.assertEqual(json.loads("".join(fragments)),series["revisions"][0])
                save("range-work.json",dict(source_bytes=len(text.encode()),range=[1200,12000],
                      private_note_bytes=170500,revisions=len(series["revisions"]),
                      fragments=len(fragments),record_hash=hashed(series["revisions"][0])))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(scenario,**cfg)


class Protocol(unittest.TestCase):
    def test_fragment_integrity_and_references(self):
        raw=secrets.token_bytes(510003)
        frames=list(channel.packets(raw))
        with self.assertRaises(Rejected):
            list(channel.packets(raw,500))
        def run(packets):
            stream=channel.decoder(packets[0],channel.BLOCK_FRAME)
            next(stream)
            try:
                for part in packets[1:]:
                    stream.send(part)
            except StopIteration as e:
                return e.value
        self.assertEqual(run(frames),raw)
        for changed in (frames[:1]+frames[2:],frames[:1]+[frames[1][:-1]],frames[:2]+frames[1:],
                        frames[:-1]+[frames[-1][:-1]+bytes([frames[-1][-1]^1])]):
            with self.assertRaises(Rejected):
                run(changed)
        self.assertIsNone(run(frames[:-1]))
        words="[f09eac13] thought: quotation [ccffeede] appears inside a thought"
        data=dict(summary="Open.",themes=["date"],step_ids=["ccffeede"])
        with self.assertRaises(Rejected):
            render.validate_summary("rollup",words,canonical(data))
        data.update(step_ids=["f09eac13"])
        self.assertEqual(render.validate_summary("rollup",words,canonical(data)),canonical(data))
