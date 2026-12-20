"""V01/V03/V09/V10/V12. No private data or live providers.

Synthetic sandbox files travel through actual bin/llm, shellm, context, native
transport, compiler, provider codec and receipt validation. The two stubs are
the app-server stdio process and HTTP response, never a context producer.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import secrets
import sys
import tempfile
import time

from continuity_fixture import AsyncCase
from deep_fixture import HTTP,call,chat,profile
from pisces_h01 import meter
from pisces_h01.codec import canonical, hashed
from pisces_h01.continuity.capacity import counter
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import window, Backend
from pisces_h01.continuity.providers import compat
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.increment import confirmed,read
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.journal import replay
from test_managed_native import bash
from test_native_history import save

K=1024
# Stages refer to supplied material. The last targets a safe 512K total.
LEVELS=(16,32,64,128,256,384,512)
UNIT=("河边有三片不同色泽的云，风吹过高草。记录没有注明来处。"
      " The early record was written in the margin of the second edition. "
      "def shade(x): return (x + 2) % 5   "
      '{"area":"valley","source":"unconfirmed","version":3}  '+"弯月🌙\n")
WORDS="abcdefghijklmnpqrstuvwxyz"


def label():
    return "".join(secrets.choice(WORDS) for _ in range(16))


def workload(lane,level,labels):
    # Both projections quote stdout once at the decoded model-input boundary.
    # HTTPS or JSON-RPC escaping is transport, not a second token charge.
    c=counter(lane)
    def cost(text):
        return c.text(canonical(text))
    rows=UNIT*128
    goal=level*K if level!=512 else (487000 if lane=="codex" else 489000)
    n=max(1,int(128*goal/cost(rows)))
    return ("head record "+labels[0]+"\n"+UNIT*(n//2)+"middle record "+labels[1]+
            "\n"+UNIT*(n-n//2)+"last record "+labels[2])


def common(a,b):
    size=min(len(a),len(b))
    if a[:size]==b[:size]:
        return size
    lo,hi=0,size
    while lo<hi:
        m=(lo+hi+1)//2
        if a[:m]==b[:m]:
            lo=m
        else:
            hi=m-1
    return lo


def coordinates(lane,item):
    # Not a claim about the provider's internal chat template, cost or hit.
    # Compare logical model input. Also keep the separately measured RPC size.
    if lane=="codex":
        a,b=item
        system=a["params"]["baseInstructions"]
        schema=canonical(b["params"]["outputSchema"])
        text=b["params"]["input"][0]["text"]
        history=json.loads(text)
        return (system+"\n"+schema+"\n"+text).encode(),len(history),read(history[-1])
    state=read(confirmed(item["messages"]))
    return (canonical(item.get("tools"))+"\n"+canonical(item["messages"])).encode(),len(item["messages"]),state


def synthetic(directory,answers,captures,*,completion=83):
    def command():
        i=len(captures)
        root=directory/str(i)
        root.mkdir(mode=0o700)
        # These are declared synthetic meter values, never evidence of hits.
        tokens=dict(inputTokens=202,reasoningOutputTokens=12,outputTokens=completion)
        if i:
            tokens["cachedInputTokens"]=50
        (root/"synth.json").write_text(canonical(dict(response=answers[i],usage=tokens)))
        captures.append(root)
        return [sys.executable,"-IS",str(Path(__file__).resolve().with_name("audit-worker")),
                str(root),"--stub"]
    return command


def read_rpc(root):
    pair=tuple((root/(k+".json")).read_bytes() for k in ("thread","turn"))
    return tuple(json.loads(b) for b in pair),sum(map(len,pair))


class Ladder(AsyncCase):
    def check_level(self,lane,level):
        n=self.native
        stamps=[label() for _ in range(3)]
        change=label()
        material=workload(lane,level,stamps)
        n.work.mkdir(exist_ok=True)
        (n.work/"source.txt").write_text(material)
        first="cat source.txt"
        update="printf '%s' '"+change+"'"
        end="FINAL='end of sample'"
        replies=[bash(x) for x in (first,update,end)]
        deep=lane=="deepseek"
        model=profile(calls=8,buffer_seconds=450) if deep else Backend(
              "codex","gpt-offline-terra","codex_ephemeral",8,("synthetic",),max_output=10000)
        cfg=dict(profile=window(model),calls=8,receive=10000,tool_seconds=20,
                 duration=450000,inactivity_ms=300000,scheduling=Scheduling().window())

        async def run():
            async with self.env(**cfg) as (j,t,g,p):
                with tempfile.TemporaryDirectory() as folder:
                    captures=[]
                    if deep:
                        http=HTTP([chat(tools=[call("sandbox_job",first)]),chat(replies[1]),chat(replies[2])])
                        engine=DeepSeek(p.profile,http)
                    else:
                        engine=compat.Ephemeral(g.grant,
                            dict(namespace=synthetic(Path(folder),replies,captures)),None)
                    g.providers[lane]=engine
                    start=time.monotonic()
                    async with Host(g,n) as host:
                        s=await host.step(t)
                    elapsed=round((time.monotonic()-start)*1000)
                    units=list(g.ledger.current().values())
                    checks=[(r.data["state"],(r.data.get("receipt") or {}).get("reason")) for r in units]
                    if deep and http.failure:
                        raise http.failure
                    self.assertEqual(s.finish,"local_final",(s,checks))
                    self.assertEqual(checks,[("completed",None)]*3)
                    if deep:
                        captured=[(m,len(canonical(m).encode())) for m in http.calls]
                    else:
                        captured=list(map(read_rpc,captures))
                    self.assertEqual(len(captured),3)
                    results=[]
                    prior=b""
                    for i,((item,size),record) in enumerate(zip(captured,units,strict=True)):
                        x=record.data
                        m=x["manifest"]
                        local,count,state=coordinates(lane,item)
                        rec=x["receipt"]
                        protocol=rec["protocol"]
                        used=protocol["capacity"]
                        self.assertEqual(x["receive"],used["reserved_output_tokens"])
                        self.assertEqual(x["receive"],10000)
                        self.assertTrue(used["fits"])
                        self.assertLessEqual(used["safe_total_tokens"],meter.TARGET)
                        self.assertFalse(m["omitted"] and any(f["kind"]=="native" for f in m["omitted"]))
                        self.assertEqual(protocol.get("rollover"),None)
                        self.assertEqual(state["orientation"]["remaining"],8-i)
                        if deep:
                            self.assertEqual(item["max_tokens"],10000)
                            if i:
                                old=captured[i-1][0]["messages"]
                                self.assertEqual(item["messages"][:len(old)],old)
                                self.assertEqual(item["tools"],captured[0][0]["tools"])
                                tools=[v for v in item["messages"] if v["role"]=="tool"]
                                self.assertEqual(len(tools),1)
                                self.assertEqual(json.loads(tools[0]["content"])["stdout"],material)
                                assistants=[v for v in item["messages"] if v["role"]=="assistant"]
                                self.assertEqual(len(assistants),i)
                                self.assertTrue(all("reasoning_content" in v for v in assistants))
                        else:
                            self.assertTrue(item[0]["params"]["ephemeral"])
                            self.assertEqual(item[1]["params"]["effort"],x["effort"])
                            self.assertEqual(rec["usage"].get("cached"),50 if i else None)
                            if i:
                                messages=json.loads(item[1]["params"]["input"][0]["text"])
                                self.assertTrue(any(material in v["content"] for v in messages))
                        for fact in stamps:
                            self.assertEqual(local.count(fact.encode()),int(i>0))
                        self.assertEqual(change.encode() in local,i==2)
                        stable=common(prior,local)
                        fraction=stable/len(prior) if prior else None
                        if i==2 and level>=64:
                            self.assertGreater(fraction,.95)
                        results.append(dict(provider=lane,model=model.model,role=x["role"],
                            bounds=used,profile_version=m["prompt_version"],scope="synthetic",
                            generation=protocol.get("segment",x["generation"]),wire_bytes=size,
                            provider_frame_bytes=protocol["wire_bytes"],native_bytes=m["bytes"],
                            cold=m["capacity"],manifest_hash=hashed(m),message_count=count,
                            stable_input_bytes=stable,prior_input_bytes=len(prior),reused_fraction=fraction,
                            local_bytes=len(local),change=["cold","book","append"][i],
                            prefix_hash=hashlib.sha256(local[:stable]).hexdigest(),
                            rollover=protocol.get("rollover"),omitted=m["omitted"],
                            first_observable_event_ms=rec.get("first_ms"),wall_ms=x["elapsed_ms"],
                            actual_input_tokens=None,actual_output_tokens=None,reasoning_tokens=None,
                            cached=None,uncached=None,cache_write=None,cache_retention=None,
                            usage="SYNTHETIC",injected_usage=rec["usage"],charged_micro=0))
                        prior=local
                    if level==512:
                        # Cold and warm physical representations have different overhead.
                        self.assertGreater(results[-1]["cold"]["safe_total_tokens"],meter.TARGET*.95)
                        self.assertGreater(results[-1]["bounds"]["safe_total_tokens"],meter.TARGET*.95)
                    self.assertEqual(replay(self.control).checksum(),j.checksum())
                    self.assertEqual(len(j.items("action")),3)
                    save(f"ladder-{lane}-{level}.json",dict(material_sha256=hashed(material),
                         anchor_hashes=list(map(hashed,stamps)),anchor_checks=6,
                         material_bytes=len(material.encode()),material_chars=len(material),elapsed_ms=elapsed,
                         level=level,rows=results))
        asyncio.run(asyncio.wait_for(run(),timeout=460))


def case(lane,level):
    def test(self):
        self.check_level(lane,level)
    return test


for _lane in ("deepseek","codex"):
    for _level in LEVELS:
        setattr(Ladder,f"test_{_lane}_{_level:03d}",case(_lane,_level))
