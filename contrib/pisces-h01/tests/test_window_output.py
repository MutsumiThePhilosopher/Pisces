"""V07. Actual Host, RPC stream, Shellm, sandbox commit and native full replay."""
from __future__ import annotations

import asyncio
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

from continuity_fixture import AsyncCase, Provider
from deep_fixture import HTTP,chat
from pisces_h01 import meter
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import window,Backend
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.providers import compat
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.journal import replay
from test_managed_native import bash
from test_native_history import save,settings
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
import test_managed_direct as base
from test_window_ladder import label, synthetic


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


class Output(AsyncCase):
    setUp=base.Direct.setUp

    def probe(self,lane,total,ceiling=15000):
        n=self.native
        deep=lane=="deepseek"
        m=Backend(
             "codex","gpt-offline-terra","codex_ephemeral",4,("synthetic",),max_output=15000)
        cfg=dict(profile=window(m),calls=4,receive=15000,tool_seconds=20,
                 duration=450000,inactivity_ms=300000,scheduling=Scheduling().window())
        if deep:
            cfg.update(settings(8))
        if ceiling==50000:
            cfg.update(settings(8))
            terra=window(replace(m,max_output=ceiling,limit=8),400000)
            flash=companion(8,"synthetic",money=True,extended=True,output=ceiling,target=524288)
            cfg.update(profile=terra,extra=(Provider(flash),),receive=ceiling)
        unit=(" "*96)+"林间🌿"
        count=meter.count(unit*1000,lane)
        copies=(48600000 if ceiling==50000 else 14600000)//count
        text=label()+"\n"+unit*copies+"\n"+label()
        script=bash("FINAL='"+text+"'\nprintf 'received' > marker")
        raw=meter.count(script,lane)
        self.assertGreater(len(text.encode()),131072)
        if ceiling==50000:
            self.assertTrue(47500<raw<49800,raw)
        else:
            self.assertTrue(14000<raw<14900,raw)
        async def run():
            async with self.env(**cfg) as (j,t,g,p):
                with tempfile.TemporaryDirectory() as directory:
                    traces=[]
                    if deep:
                        h=HTTP([chat(script,completion=total)])
                        engine=DeepSeek(g.grant.profiles[1],h)
                    else:
                        engine=compat.Ephemeral(g.grant,dict(namespace=synthetic(
                             Path(directory),[script],traces,completion=total)),None)
                    g.providers[lane]=engine
                    async with Host(g,n) as host:
                        if deep:
                            owner=Cognition(host,direct=Paired(host,self.store,self.start))
                            await owner.opportunity()
                            result=await owner.foreground
                            self.assertFalse(p.calls)
                        else:
                            result=await host.step(t)
                    if deep and h.failure:
                        raise h.failure
                    units=[r.data for r in g.ledger.current().values()]
                    self.assertEqual(len(units),1)
                    x=units[0]
                    rec=x.get("receipt") or {}
                    outcome=(result.finish,x["state"],rec.get("reason"),result.errors)
                    marker=n.work/"marker"
                    finals=n.rows("final")
                    evidence=dict(provider=lane,role=x["role"],capacity=x["manifest"]["capacity"],
                     allowance=x["receive"],usage_fixture=total,encoding_estimate=raw,
                     text_bytes=len(text.encode()),text_sha256=digest(text),
                     state=x["state"],reason=rec.get("reason"),finish=result.finish,
                     actions=len(j.items("action")),commit=marker.exists(),finals=len(finals))
                    self.assertEqual(x["receive"],ceiling)
                    if deep:
                        self.assertEqual(h.calls[0]["max_tokens"],ceiling)
                    if total==ceiling:
                        self.assertEqual(result.finish,"local_final",outcome)
                        self.assertEqual(x["state"],"completed")
                        self.assertEqual(marker.read_text(),"received")
                        self.assertEqual(len(finals),1)
                        self.assertEqual(rec["usage"]["out_tok"],total)
                        step=finals[0]["step_id"]
                        body=n.call("traj","show",step,"--full","--field","content").stdout.rstrip("\n")
                        evidence["readback_sha256"]=digest(body)
                        self.assertEqual((len(body),digest(body)),(len(text),digest(text)))
                        row=json.loads(n.call("traj","tail","-n","1","--raw","--full-scan",
                                 "--filter","type=final").stdout)
                        self.assertEqual(row["step_id"],step)
                        self.assertEqual(digest(row["content"]),digest(text))
                        self.assertEqual(n.rows("final")[0]["content"],text)
                    else:
                        self.assertEqual((x["state"],rec.get("reason")),("rejected","output_limit"),outcome)
                        self.assertEqual((result.finish,result.code,result.errors),("output_limit",0,[]))
                        self.assertFalse(g.draining)
                        self.assertEqual(rec["usage"]["out_tok"],total)
                        self.assertFalse(marker.exists())
                        self.assertFalse(finals)
                        self.assertFalse(j.items("action"))
                    self.assertEqual(replay(self.control).checksum(),j.checksum())
                    save(f"output-{lane}-{total}.json",evidence)
        asyncio.run(asyncio.wait_for(run(),timeout=180))

    def test_v07_codex(self):
        self.probe("codex",15000)

    def test_v07_flash(self):
        self.probe("deepseek",15000)

    def test_v07_codex_over(self):
        self.probe("codex",15001)

    def test_v07_flash_over(self):
        self.probe("deepseek",15001)

    def test_terra_50000(self):
        self.probe("codex",50000,50000)

    def test_flash_50000(self):
        self.probe("deepseek",50000,50000)

    def test_terra_50001(self):
        self.probe("codex",50001,50000)

    def test_flash_50001(self):
        self.probe("deepseek",50001,50000)
