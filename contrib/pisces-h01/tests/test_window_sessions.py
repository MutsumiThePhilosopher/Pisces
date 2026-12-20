"""Check actual outbound requests across corrections, retention and a broken stream."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

from continuity_fixture import AsyncCase,invoke
from deep_fixture import HTTP,profile,chat
from pisces_h01.codec import Rejected,canonical
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import window
from pisces_h01.continuity.providers import deepseek
from pisces_h01.continuity.providers.increment import read,confirmed
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash
from test_native_history import save
from test_window_ladder import label,common,coordinates


def config():
    return dict(profile=window(profile(buffer_seconds=450)),scheduling=Scheduling().window(),
                duration=850000,tool_seconds=20,inactivity_ms=300000)


class Sessions(AsyncCase):
    def test_V12_V13_V14_revisions_and_opaque_expiry(self):
        keys=[label() for _ in range(3)]
        previous,current,private=keys
        marks=[]
        cfg=config()
        cfg["profile"]=replace(cfg["profile"],segment_age_seconds=96)
        async def exercise(j,t,g,p):
            timer=SimpleNamespace(t=0.0)
            timer.monotonic=lambda:timer.t
            service=HTTP([chat(bash("FINAL='done'"),opaque=private) for _ in range(5)])
            g.providers["deepseek"]=engine=deepseek.DeepSeek(p.profile,service)
            with patch.object(deepseek,"time",timer):
                th=Threads(j)
                th.revise(t,1,dict(questions=[previous],position=previous))
                async with Host(g,self.native) as host:
                    old=b""
                    for i,(moment,why) in enumerate(((1,None),(50,None),(101,"segment_age"),
                                                    (601,"expired"),(608,"scope_changed"))):
                        timer.t=moment
                        if i==1:
                            th.revise(t,th.get(t)[0].version,dict(position=current))
                        if i==4:
                            # A real protocol version is part of the scope. A new
                            # one forces a cold projection even within retention.
                            engine.version+=".synthetic-upgrade"
                        result=await host.step(t)
                        self.assertEqual(result.finish,"local_final",(result,[(u.data["role"],u.data["state"],u.data["receipt"]["reason"]) for u in g.ledger.current().values()]))
                        item=service.calls[-1]
                        raw,size,data=coordinates("deepseek",item)
                        self.assertEqual(data["focus"]["workset"]["material"]["position"],previous if not i else current)
                        self.assertIn(previous,raw.decode())  # still an explicit, open question
                        self.assertEqual(engine.evidence[-1]["rollover"],why)
                        self.assertEqual(len(engine.transcripts),1)
                        if why or not i:
                            self.assertNotIn(private,raw.decode())
                            self.assertEqual(size,2)
                            self.assertNotIn("unchanged",read(json.loads(item["messages"][-1]["content"])["input"][-1]))
                        else:
                            self.assertIn(private,raw.decode())
                            self.assertEqual(item["messages"][:len(service.calls[i-1]["messages"])],
                                             service.calls[i-1]["messages"])
                        rec=list(g.ledger.current().values())[-1].data["receipt"]
                        prefix=rec["protocol"]["prefix"]
                        self.assertEqual(prefix["retained_seconds"],450)
                        self.assertEqual(prefix["age_seconds"],96)
                        self.assertEqual(prefix["previous"] and prefix["previous"]["reason"],why)
                        marks.append(dict(test_clock_seconds=moment,reason=why,prefix_bytes=common(old,raw),
                                 messages=size,previous=prefix["previous"],tokens=rec["protocol"]["capacity"]))
                        old=raw
                self.assertNotIn(private,self.native.log.read_text())
                self.assertNotIn(private,canonical([x.data for x in g.ledger.current().values()]))
                self.assertEqual(len(marks),5)
                save("retention.json",dict(synthetic=True,rows=marks))
        self.drive(exercise,**cfg)

    def test_V14_disconnect_requires_reconciliation(self):
        actual,opaque=label(),label()
        async def exercise(j,t,g,p):
            service=HTTP([chat(bash("echo "+actual),opaque=opaque),
                          chat(bash("touch second.txt"),include=False)])
            g.providers["deepseek"]=engine=deepseek.DeepSeek(p.profile,service)
            async with Host(g,self.native) as host:
                result=await host.step(t)
                self.assertEqual(result.finish,"unknown",(result,[(u.data["role"],u.data["state"],u.data["receipt"]["reason"]) for u in g.ledger.current().values()]))
                self.assertEqual(len(service.calls),2)
                self.assertTrue(actual in canonical(service.calls[1]))
                self.assertIn("current_wake",read(confirmed(service.calls[1]["messages"])))
                self.assertEqual(len(j.items("action")),1)
                self.assertFalse((self.native.work/"second.txt").exists())
                self.assertFalse(engine.transcripts)
                meta=next(iter(engine.retired.values()))
                self.assertEqual(meta["reason"],"transport_uncertain")
                self.assertNotIn(opaque,canonical(meta))
                row=list(g.ledger.current().values())[-1].data["receipt"]
                self.assertFalse(row["remote_end"])
                self.assertEqual(row["state"],"unknown")
                self.assertEqual(row["protocol"]["wire_bytes"],len(canonical(service.calls[-1]).encode()))
                with self.assertRaisesRegex(Rejected,"reconciliation_required"):
                    await g.submit(invoke(t))
                self.assertEqual(len(service.calls),2)
                save("disconnect.json",dict(synthetic=True,metadata=meta,remote_end=row["remote_end"],
                       estimated=row["protocol"]["capacity"],terminal=row["state"],
                       reason=row["reason"],actions=1,proposals_after_disconnect=0))
        self.drive(exercise,**config())
