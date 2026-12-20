"""Long real native output at a cold protocol boundary. All material is synthetic."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import unittest

from continuity_fixture import AsyncCase
from deep_fixture import HTTP,call,chat,profile
from pisces_h01.codec import canonical
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from test_managed_native import bash


class Compact(unittest.TestCase):
    def test_selector_does_not_copy_arbitrary_script_or_url(self):
        from pisces_h01.continuity.tools import operation
        raw=lambda s: operation(dict(name="sandbox_job",value=s))
        for example in ["cat ./目录/file.md","traj tail --full-scan -n 4 --filter type=final",
                        "pisces-h01 shelf read 3","mem list","files read doc-7.md"]:
            self.assertEqual(raw(example),example)
        for example in ["cat ../../file","cat /file","cat doc.md ; echo extra",
                        "cat $(date)","cat doc.md\ncat second.md","eval bad",
                        "head -c1 /root","files read https://invalid.local"]:
            self.assertRegex(raw(example),r"^sandbox job [0-9a-f]{12}$")

    def test_mandatory_feedback_and_native_recovery(self):
        exe=Path(__file__).resolve().parents[3]/"bin/context"
        with tempfile.TemporaryDirectory() as directory:
            f=Path(directory)/"root"
            rows=[]
            def add(kind,**data):
                rows.append(dict(type=kind,run_id="r1",step_id="id"+str(len(rows)),**data))
            add("prompt",text="immutable")
            for i in range(31):
                add("shell-output",stdout="old "+str(i)+"🌱潮汐"*1600,exit=0)
            add("feedback",text="incoming-unique")
            add("reasoning",cmd="cat final-record")
            last="start🌱"+("月潮"*1900)+"central✨"+"归途"*1900+"end"
            add("shell-output",stdout=last,exit=0)
            f.write_text("".join(canonical(r)+"\n" for r in rows))
            args=[str(exe),"--traj_dir",directory,f.name,"--run","r1","--pin","id0",
                  "--full-types","prompt","--assistant-types","reasoning","--prefer-results",
                  "--max-bytes"]
            result=subprocess.run([*args,"28672"],capture_output=True,check=True,timeout=20)
            self.assertLessEqual(len(result.stdout),28672)
            text="\n".join(x["content"] for x in json.loads(result.stdout))
            for item in ("immutable","[earlier steps elided]","incoming-unique","cat final-record",last):
                self.assertTrue(item in text)
            refused=subprocess.run([*args,"82"],capture_output=True,timeout=20)
            self.assertNotEqual(refused.returncode,0)
            self.assertEqual(refused.stdout,b"")
            self.assertIn(b"mandatory context",refused.stderr)


class Recovery(AsyncCase):
    def test_D04_C13_last_reading_survives_mid_field_elision(self):
        n=self.native
        marker="line"+secrets.token_hex(9)
        book="source-"+secrets.token_hex(4)+".md"
        tail="tail"+secrets.token_hex(7)
        anchor="edge"+secrets.token_hex(8)
        section=("潮汐与星图。"*444)
        body=anchor+section+marker+section+tail
        (n.work/book).write_text(body)
        other="past-"+secrets.token_hex(5)+".md"
        (n.work/other).write_text("a"*5500)
        opaque="opaque"+secrets.token_hex(4)
        readings=[]
        def reply(calls):
            i=len(calls)
            rows=calls[-1]["messages"]
            if i<=3:
                return chat(tools=[call("sandbox_job","cat "+other)])
            if i==4:
                return chat(tools=[call("sandbox_job","cat "+book)],opaque=opaque*3050)
            if i>5:
                return chat(bash("FINAL='Extra request.'"))
            current=json.loads(rows[-1]["content"])
            full="\n".join(x["content"] for x in current["input"][:-1])
            readings.append(dict(cold=len(rows)==2,start=anchor in full,middle=marker in full,
                    end=tail in full,complete=body in full,source=book in full,
                    obsolete=opaque in canonical(rows),native_bytes=len(full.encode())))
            if body in full and book in full:
                return chat(bash("printf '%s' "+marker[::-1]+" > passage\nFINAL='Revisited.'"))
            return chat(bash("FINAL='Missing source or evidence.'"))
        async def run(j,t,g,p):
            wire=HTTP(reply)
            g.providers["deepseek"]=d=DeepSeek(p.profile,wire)
            async with Host(g,n) as h:
                result=await h.step(t)
            if wire.failure:raise wire.failure
            f=n.work/"passage"
            bundle=dict(synthetic=True,requests=len(wire.calls),input_bytes=len(body.encode()),
                        rollover=d.evidence[-1]["rollover"],observations=readings,
                        acted=f.exists() and f.read_text()==marker[::-1],finish=result.finish)
            if os.getenv("H01_EVIDENCE"):
                (Path(os.environ["H01_EVIDENCE"])/"reading.json").write_text(canonical(bundle))
            self.assertEqual(len(wire.calls),5,bundle)
            self.assertEqual(result.finish,"local_final",bundle)
            self.assertEqual(bundle["rollover"],"context_boundary")
            self.assertTrue(bundle["acted"],bundle)
            self.assertFalse(readings[0]["obsolete"])
            self.assertTrue(readings[0]["cold"])
            self.assertTrue(all(len(canonical(x).encode())<=65536 for x in wire.calls))
        self.drive(run,calls=7,profile=profile(calls=7,max_input=65536),tool_seconds=20)

    def test_D02_C11_oversized_multibyte_batch_has_each_exit_and_recovery_link(self):
        n=self.native
        titles=["file-"+secrets.token_hex(5)+".md" for _ in range(3)]
        for i,title in enumerate(titles):
            (n.work/title).write_text("begin"+str(i)+"故园与海岸"*1350+"end"+str(i))
        def reply(calls):
            if len(calls)==1:
                return chat(tools=[call("sandbox_job","cat "+title) for title in titles])
            if len(calls)==2:
                rows=calls[-1]["messages"]
                messages=json.loads(rows[-1]["content"])["input"][:-1]
                text="\n".join(m["content"] for m in messages)
                self.assertEqual(text.count("[exit]\n0"),3)
                for i,title in enumerate(titles):
                    self.assertIn(title,text)
                    self.assertTrue(any(m["role"]=="assistant" and "cat "+title in m["content"]
                                        for m in messages), "missing command for batch item "+str(i))
                    self.assertIn("begin"+str(i),text)
                    self.assertIn("end"+str(i),text)
                self.assertGreaterEqual(text.count("read with: traj show "),3)
            return chat(bash("FINAL='Partial.'"))
        async def run(j,t,g,p):
            wire=HTTP(reply)
            g.providers["deepseek"]=DeepSeek(p.profile,wire)
            async with Host(g,n) as h:
                result=await h.step(t)
            if wire.failure:raise wire.failure
            self.assertEqual((result.finish,len(wire.calls)),("local_final",2),result)
            self.assertTrue(all(len(canonical(x).encode())<=65536 for x in wire.calls))
        self.drive(run,calls=3,profile=profile(calls=3,max_input=65536),tool_seconds=20)
