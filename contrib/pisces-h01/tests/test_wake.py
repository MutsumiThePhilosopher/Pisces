"""All personal slots in this test are fresh, local, offline and synthetic."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from native import BASE
from pisces_h01 import library, web
from pisces_h01.codec import Rejected
from sandbox import interval, vault


class Reading(unittest.TestCase):
    def test_read_pair_stays_within_existing_file_scope(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder/"older.json").write_text("historical")
            (folder/"current.json").write_text("current")
            (folder/"link.json").symlink_to("current.json")
            pair = library.files("files read-pair", ["older.json", "current.json"], folder)
            self.assertTrue(pair["untrusted"])
            for row, name, data in zip(pair["files"], ("older.json", "current.json"),
                                       ("historical", "current"), strict=True):
                self.assertEqual(row["name"], name)
                self.assertEqual(row["version"], library.digest(data))
                self.assertEqual(row["text"], data)
            for names in (["older.json"], ["older.json", "older.json"],
                          ["older.json", "../current.json"], ["older.json", "current.json", "link.json"]):
                with self.assertRaises(Rejected):
                    library.files("files read-pair", names, folder)
            with self.assertRaises(OSError):
                library.files("files read-pair", ["older.json", "link.json"], folder)

    def test_T12_local_screening_pagination_and_paths(self):
        raw = ("A local draft. $(touch nope)\n联系 someone@example.invalid\n" +
               "https://example.invalid/path\n12345678901234\n"+"星"*1800).encode()
        clean, n = library.prepare(raw)
        self.assertEqual(n, 3)
        self.assertNotIn("example.invalid", clean)
        self.assertNotIn("12345678901234", clean)
        self.assertEqual(library.prepare(clean.encode()), (clean,0))
        self.assertEqual("".join(library.page(clean, str(i))["text"] for i in (1,2)), clean)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder/"note.md").write_text(clean)
            (folder/"link.md").symlink_to("note.md")
            for name in ("../note.md","/test.txt",".hidden.md","sub/file.md","foo.sh","*.md","x$(foo).txt"):
                with self.assertRaises(Rejected):
                    library.files("files read",[name], folder)
            with self.assertRaises(OSError):
                library.files("files read",["link.md"],folder)
            self.assertEqual(library.files("files list",[],folder)["names"],["note.md"])
            self.assertEqual(library.files("files read",["note.md","2"],folder)["text"],clean[1200:])

    def test_T05_T12_numeric_reports_only(self):
        now=web.utc("2026-12-18T12:15:00Z")
        doc = {"type":"FeatureCollection","features":[
            {"geometry":{"type":"Point","coordinates":[10,20,30]},
             "properties":{"type":"earthquake","time":now,"mag":4.1,"place":"$(touch bad)"}}]}
        a = web.normalize("seismic",doc,now)
        self.assertEqual(a["samples"],[[now,4.1,20,10,30]])
        self.assertNotIn("touch",json.dumps(a))
        b = web.normalize("geomagnetic",[["time_tag","Kp","a_running","station_count"],
                                         ["2026-12-18 12:00:00","4.33","4","8"]],now)
        row = dict(time_tag="2026-12-18T12:00:00Z",Kp=4.33,a_running=4,station_count=8)
        self.assertEqual(web.normalize("geomagnetic",[dict(row,Kp=None),row],now),b)
        for invalid in ([],[row,[]],[dict(row,Kp=True)],[dict(row,station_count=3.5)],
                        [dict(row,Kp=13)],[dict(row,Kp="echo hi")],[dict(row,station_count=None)]):
            with self.assertRaises(Rejected):
                web.normalize("geomagnetic",invalid,now)
        c = web.normalize("weather",{"current":{"time":"2026-12-18T12:00","temperature_2m":2,
               "wind_speed_10m":10},"current_units":{"temperature_2m":"°C","wind_speed_10m":"km/h"},
               "utc_offset_seconds":0},now)
        self.assertEqual(len(web.validated([a,b,c])),3)
        for feeds in ([a,a],[dict(b,url="http://localhost/")],[dict(c,samples=[[now,"text",4]])],
                      [dict(a,samples=[[now,4.1,0,500,0]])],[dict(c,source="other")]):
            with self.assertRaises(Rejected):
                web.validated(feeds)
        with self.assertRaises(Rejected):
            web.endpoint("http://169.254.169.254/")
        self.assertEqual(web.validated([]),[])

    def test_T09_fixed_intervals_and_unspendable_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"budget"
            wall=[10000]
            elapsed=[0]
            plan=interval.create(d,10000+11*3600,False,False,start=wall[0])
            self.assertEqual(len(plan),44)
            g=interval.Grant(d,clock=lambda:wall[0],elapsed=lambda:elapsed[0])
            calls=[]
            def run(i,grant):
                calls.append(wall[0])
                for _ in range(3):
                    grant.reserve()
                with self.assertRaisesRegex(Rejected,"turn_quota"):
                    grant.reserve()
                return {"ok":True,"provider_turns":0,"checkpoint":i,"result":{
                    "calls":3,"edition":i,"sent_external":False,"complete":True,"counts":{},
                    "paused":True,"presented":True,"draft_opening":i==1,"replay_matches":True,
                    "ledger_matches":True,"usage":{"in_tok":13,"out_tok":7}}}
            def advance(n):
                wall[0]+=n
                elapsed[0]+=n
            status=g.run(plan,run,wait=advance)
            self.assertEqual(calls,plan)
            self.assertEqual((status["reserved"],status["completed"]),(132,44))
            self.assertEqual((status["checkpoints"],status["partial"],status["unmetered"]),(44,0,0))
            self.assertFalse(any(status["native_totals"].values()))
            self.assertFalse(status["running"])
            with self.assertRaises(Rejected):
                g.run(plan,run,wait=advance)
            interval.control(d,"pause")
            with self.assertRaises(Rejected):
                g.authorize()
            interval.control(d,"resume")
            interval.control(d,"stop")
            with self.assertRaises(Rejected):
                interval.control(d,"resume")
            with self.assertRaises(Rejected):
                g.authorize()
            with self.assertRaises(Rejected):
                interval.slots(0,11*3600+1)

    def test_T08_T11_T12_private_read_file_write_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp)/"new"
            def pulse(new):
                p=subprocess.run([BASE/"deploy/pisces-wake","--offline-"+("new" if new else "resume"),slot],
                    input=("Private synthetic text. $(touch injected)\n" + "云上有风。"*96000 if new else ""),
                    capture_output=True,text=True,timeout=100,env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"})
                self.assertEqual(p.returncode,0,p.stdout[:500])
                self.assertNotIn("Private synthetic",p.stdout+p.stderr)
                result=json.loads(p.stdout)
                self.assertTrue(result["ok"] and result["simulated"])
                self.assertEqual(result["provider_turns"],0)
                own = [r for r in result["requests"] if r["hint"]=="monolith"]
                self.assertEqual(len(own),2)
                self.assertEqual([r["effort"] for r in own],["max","max"])
                self.assertEqual([r["wake_turns"] for r in own], [3-r["index"] for r in own])
                self.assertTrue(all("wake_turns" not in r for r in result["requests"]
                                    if r["hint"]!="monolith"))
                data=result["result"]
                self.assertEqual(data["shell_exits"],[0,0])
                self.assertEqual(data["draft_opening"],new)
                self.assertTrue(data["presented"] and data["ledger_matches"] and data["replay_matches"])
                self.assertTrue(data["stopped"] and data["paused"] and not data["sent_external"])
                self.assertEqual(data["counts"]["thought"],1)
                return data
            first=pulse(True)
            second=pulse(False)
            self.assertEqual(first["steps"],second["prior_steps"])
            self.assertEqual(first["root"],second["root"])
            store=slot/"checkpoints/v2/ids/pisces"
            self.assertEqual((store/"workdir/MyNotes.md").read_text(),"first\nresumed\n")
            self.assertFalse((store/"workdir/injected").exists())
            self.assertNotIn("injected",os.listdir(store/"library"))
            log,=(store/"trajectories").glob("*/trajectory.jsonl")
            rows=[json.loads(i) for i in log.read_bytes().splitlines()]
            offers=[i for i in rows if i.get("kind")=="h01.library.offered"]
            self.assertEqual(len(offers),2)
            self.assertEqual(offers[1]["causal_refs"],[offers[0]["step_id"]])
            self.assertEqual(offers[0]["payload"]["draft"],offers[1]["payload"]["draft"])
            self.assertNotIn("Private synthetic",json.dumps(offers))
            self.assertFalse(any(i["type"] in ("delivery","message") for i in rows))
            prompts=[i["content"] for i in rows if i["type"]=="prompt"]
            self.assertIn("Private synthetic",prompts[0])
            self.assertIn("pisces-h01 shelf read PAGE",prompts[0])
