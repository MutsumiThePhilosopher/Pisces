"""Cold capacity pressure and warm transcript replacement in an actual Headlong run."""
import asyncio
import json
from pathlib import Path
import tempfile

from continuity_fixture import AsyncCase
from deep_fixture import HTTP,call,chat,profile
from pisces_h01 import meter
from pisces_h01.codec import canonical,hashed
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend,window
from pisces_h01.continuity.providers import compat
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.deep_history import validate
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash
from test_native_history import save
from test_window_ladder import coordinates,label,read_rpc,synthetic,workload


class Pressure(AsyncCase):
    def test_terra_conservative_window_pressure(self):
        self.sample("codex","roll",256,verified=True)

    def test_terra_exact_470000_window_pressure(self):
        self.sample("codex","roll",458,decimal=470000)

    def test_terra_exact_400000_window_pressure(self):
        self.sample("codex","roll",390,decimal=400000)

    def sample(self,lane,mode,level=512,*,verified=False,decimal=False):
        n=self.native
        deep=lane=="deepseek"
        model=profile(calls=8,buffer_seconds=450) if deep else Backend(
              "codex","gpt-offline-terra","codex_ephemeral",8,("synthetic",),max_output=10000)
        from sandbox.period_span import verified_terra
        target=decimal if decimal else 524288 if verified else level*1024
        effective=level*1024 if verified else target
        backend=verified_terra(window(model,target),level*1024 if verified else None)
        cfg=dict(profile=backend,calls=8,receive=10000,tool_seconds=25,
                 duration=450000,inactivity_ms=300000,scheduling=Scheduling().window(target))
        durable=label()
        a,b=[label() for _ in range(3)],[label() for _ in range(3)]
        chunk=workload(lane,level*3//5,a)
        last=workload(lane,level*3//5,b)
        if mode in ("oversize","focus"):
            chunk=workload(lane,level*5//4,a)
        if mode=="streams":
            chunk="+ "+a[0]+"\n"+chunk+"\n++ "+a[1]+"\n+ "+a[-1]
        if mode=="dense":
            # Long repeated UTF-8 spans, substantially more bytes than tokens.
            chunk=a[0]+" "*1800000+a[1]+" "*1800000+a[2]
        n.work.mkdir(exist_ok=True)
        (n.work/"first.txt").write_text(chunk)
        (n.work/"last.txt").write_text(last)
        commands=["cat first.txt"]
        if mode=="streams":
            commands=["cat first.txt; cat last.txt >&2",
                      "s=$(traj tail --filter type=shell-output --full-scan -n 1 --raw | jq -r .step_id); "
                      "traj show \"$s\" --full --field stdout | tail -n 1"]
        if mode=="roll":
            commands.append("cat last.txt")
        if mode=="focus":
            commands=["echo '{\"page_bytes\":16384}' | continuity read"]
        if mode=="oversize":
            commands.append("tail -n 1 first.txt")
        replies=[bash(s) for s in commands]+[bash("FINAL='done'")]
        async def run():
            async with self.env(**cfg) as (j,t,g,p):
                delta=dict(position=durable)
                if mode=="focus":
                    delta["draft"]=chunk
                if mode=="oversize":
                    delta["draft"]=workload(lane,level*5//4,b)
                Threads(j).revise(t,1,delta)
                with tempfile.TemporaryDirectory() as directory:
                    files=[]
                    if deep:
                        h=HTTP([chat(tools=[call("sandbox_job",s)]) for s in commands]+[chat(replies[-1])])
                        engine=DeepSeek(p.profile,h)
                    else:
                        engine=compat.Ephemeral(g.grant,dict(namespace=synthetic(Path(directory),replies,files)),None)
                    g.providers[lane]=engine
                    async with Host(g,n) as host:
                        end=await host.step(t)
                    if deep and h.failure:
                        raise h.failure
                    units=[r.data for r in g.ledger.current().values()]
                    trace=[(x["state"],(x.get("receipt") or {}).get("reason")) for x in units]
                    self.assertEqual((end.finish,trace),("local_final",[("completed",None)]*len(replies)),end)
                    requests=h.calls if deep else [read_rpc(f)[0] for f in files]
                    self.assertEqual(len(requests),len(replies))
                    records=[]
                    for unit,item in zip(units,requests,strict=True):
                        raw,count,state=coordinates(lane,item)
                        protocol=unit["receipt"]["protocol"]
                        size=protocol["capacity"]
                        omitted=unit["manifest"]["omitted"]
                        self.assertEqual(size["target_tokens"],target)
                        self.assertEqual(size["effective_tokens"],effective)
                        self.assertLessEqual(size["safe_total_tokens"],effective)
                        self.assertEqual(state["focus"]["workset"]["material"]["position"],durable)
                        if deep:
                            self.assertFalse(validate(item["messages"],True))
                        records.append(dict(bounds=size,wire=len(canonical(item).encode()),history=count,
                            rollover=protocol.get("rollover"),previous=(protocol.get("prefix") or {}).get("previous"),
                            omitted=omitted))
                    full=canonical(requests[-1])
                    outputs=[]
                    for row in n.rows("shell-output"):
                        if row.get("stdout_ref"):
                            recovered=n.call("traj","show",row["step_id"],"--full","--field","stdout")
                            self.assertTrue(recovered.stdout.endswith("\n"))
                            body=recovered.stdout[:-1]
                            self.assertEqual(len(body.encode()),row["stdout_bytes"])
                            self.assertEqual(body,(n.log.parent/row["stdout_ref"]).read_text())
                        else:
                            body=row["stdout"]
                        outputs.append(body)
                    self.assertEqual(outputs.pop(),"")
                    if mode=="roll":
                        self.assertTrue(all(v in canonical(requests[1]) for v in a))
                        self.assertTrue(all(v in full for v in b))
                        self.assertTrue(all(v not in full for v in a))
                        self.assertTrue(any(x["kind"]=="native" for x in records[-1]["omitted"]))
                        self.assertEqual(outputs,[chunk,last])
                        if deep:
                            self.assertEqual(records[-1]["rollover"],"context_boundary")
                            self.assertEqual(records[-1]["history"],2)
                            self.assertEqual(records[-1]["previous"]["recoverable"],"explicit_only")
                            self.assertEqual(records[-1]["previous"]["unfinished"],0)
                            self.assertEqual(records[-1]["previous"]["messages"],7)
                    elif mode=="oversize":
                        self.assertEqual(outputs[0],chunk)
                        self.assertIn(a[-1],full)
                        self.assertEqual(Threads(j).portable(t)["workset"]["material"]["draft"],delta["draft"])
                        self.assertTrue(any(x["kind"]=="workset" for x in records[1]["omitted"]))
                        cut=next(r for r in records[1]["omitted"] if r["kind"]=="native_part")
                        self.assertEqual(cut["why"],"capacity")
                        self.assertIn(cut["refs"][0],canonical(requests[1]))
                        self.assertTrue(0<cut["shown_chars"]<cut["chars"])
                    elif mode=="focus":
                        self.assertEqual(Threads(j).portable(t)["workset"]["material"]["draft"],chunk)
                        self.assertIn("continuity read",full)
                        self.assertTrue(any(x["kind"]=="workset" for x in records[0]["omitted"]))
                        self.assertIn(a[0],full)
                        self.assertIn("next",json.loads(outputs[0]))
                    elif mode=="streams":
                        # Stock shellm consumes the terminator in shell substitution.
                        # Native API receipts preserve it for this one-line result.
                        self.assertEqual(outputs,[chunk,"+ "+a[-1]+("\n" if deep else "")])
                        rec=n.rows("shell-output")[0]
                        actual=n.call("traj","show",rec["step_id"],"--full","--field","stderr")
                        self.assertEqual(actual.stdout,last+"\n")
                        self.assertNotIn("+ cat first.txt",actual.stdout)
                    elif mode=="dense":
                        self.assertEqual(outputs,[chunk])
                        self.assertTrue(all(v in full for v in a))
                        self.assertGreater(records[-1]["wire"],3*1024**2)
                        self.assertFalse(any(x["kind"]=="native" for x in records[-1]["omitted"]))
                    self.assertEqual(len(j.items("action")),len(replies))
                    self.assertEqual(replay(self.control).checksum(),j.checksum())
                    save(f"pressure-{lane}-{mode}-{level}.json",dict(profile=level,
                         material_bytes=len(chunk.encode()),digest=hashed(chunk),records=records,synthetic=True))
        asyncio.run(asyncio.wait_for(run(),timeout=460))


def example(lane,mode,level):
    def run(self):
        self.sample(lane,mode,level)
    return run


for _p in ("deepseek","codex"):
    for _mode,_level in (("roll",512),("oversize",128),("focus",128),("dense",256),("streams",128)):
        setattr(Pressure,f"test_{_p}_{_mode}",example(_p,_mode,_level))
