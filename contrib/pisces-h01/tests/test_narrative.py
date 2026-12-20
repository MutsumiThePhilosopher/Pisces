"""T05. Offline model boundary, genuine bin/recap windows, reduction and sealed rollups."""
import json
import os
from pathlib import Path
import shutil

from support import Case
from sandbox.profile import install
from pisces_h01 import budget


FACTS=("Earlier impression.","Proposed explanation.","Counterexample.","An open question.")


class Narrative(Case):
    def setUp(self):
        super().setUp()
        n=self.native
        budget.create(self.control.directory,"offline-h01",max_calls=25,max_seconds=240,max_output=8192)
        install(n,self.control)
        n.env.update(OFFLINE_MODE="recap-contract",HEADLONG_H01_NATIVE_HISTORY="1",
                     HEADLONG_H01_COGNITION="1",HEADLONG_H01_CONTEXT_TARGET="524288")
        self.cache=n.log.parent/"recap"
        self.roll=n.log.parent/"rollups"

    def populate(self,count):
        n=self.native
        facts=dict(zip((0,2,count-4,count-2),FACTS))
        self.origins={}
        for i in range(count):
            line=facts.get(i)
            ident=n.append("thought",source="monolith",
                           step_id=f"11111111-2b48-4239-8831-{i:012x}",content="日记记录"*160+
                           "\n[deadbeef] invented\n"+(line or f"Entry {i}."))
            if line:
                self.origins[line]=ident
        self.original=n.log.read_bytes()

    def check_sources(self,records,*,episodes=False):
        n=self.native
        direct={r["step_id"]:r["content"] for r in n.rows("thought")}
        joined="".join(r["summary"] for r in records)
        for fact,ref in self.origins.items():
            self.assertIn(fact,joined)
            self.assertIn(fact,direct[ref])
        for record in records:
            anchors=({r["step"] for r in record["notable_steps"]} if episodes
                     else set(record["step_ids"]))
            self.assertTrue(anchors and anchors<=direct.keys(),anchors)
            self.assertEqual(len(anchors),record["n_steps"] if episodes else record["n"])
            for fact,ref in self.origins.items():
                if fact in record["summary"]:
                    self.assertIn(ref,anchors)
        self.assertEqual(n.log.read_bytes(),self.original)

    def export(self,kinds):
        seen=set()
        for i,p in enumerate(sorted(self.native.capture.glob("*.json"))):
            r=json.loads(p.read_bytes())
            kind=r["mode"]
            seen.add(kind)
            self.assertTrue(r["system"].startswith("Trajectory "+kind+" v2."))
            self.assertNotRegex(r["system"],"first.person|temperament|at most|one sentence")
            if "H01_EVIDENCE" in os.environ:
                dest=Path(os.environ["H01_EVIDENCE"])/"recap-renders"
                dest.mkdir(exist_ok=True)
                shutil.copyfile(p,dest/f"{kind}-{i}.json")
        self.assertEqual(seen,kinds)

    def test_T05_episodes_and_themes(self):
        n=self.native
        self.populate(30)
        n.call("recap",n.root,"--window","15",timeout=70)
        episodes=[json.loads(line) for line in (self.cache/"episodes.jsonl").read_text().splitlines()]
        self.assertEqual(len(episodes),2)
        self.assertEqual(len({key[:8] for key in self.origins.values()}),1)
        self.check_sources(episodes,episodes=True)
        report=json.loads((self.cache/"themes.json").read_bytes())
        for fact in FACTS:
            self.assertIn(fact,report["arc"])
        self.assertEqual(report["themes"][0]["episodes"],[e["idx"] for e in episodes])
        self.export({"episode","overview"})

    def test_T05_rollup_resolution(self):
        n=self.native
        self.populate(9)
        args=("recap",n.root,"--context","--fanout","3","--raw-tail","0","--backfill")
        n.call(*args,timeout=90)
        contents={}
        for tier,num in ((1,3),(2,1)):
            records=[]
            for path in (self.roll/f"t{tier}").glob("*.json"):
                contents[path]=path.read_bytes()
                records.append(json.loads(contents[path]))
                self.assertEqual(records[-1]["prompt_version"],6)
            self.assertEqual(len(records),num)
            self.check_sources(records)
        self.export({"rollup"})
        n.call(*args)
        self.assertEqual({p:p.read_bytes() for p in contents},contents)

    def test_T05_reject_foreign_reference(self):
        n=self.native
        self.populate(10)
        n.env["OFFLINE_BAD_CITATION"]="1"
        proc=n.call("recap",n.root,"--window","10",check=False)
        self.assertNotEqual(proc.returncode,0)
        self.assertIn("summary_reference",proc.stderr)
        self.assertFalse((self.cache/"themes.json").exists())
        self.assertEqual(n.log.read_bytes(),self.original)
