"""Tamper tests on *copies* of the released, entirely synthetic prompts."""
import json
from pathlib import Path
import runpy
import shutil
import tempfile
import unittest

from native import BASE
from pisces_h01.codec import canonical, hashed


class PairedArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker=runpy.run_path(str(BASE/"experiments/check-prompt-study"))

    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p=Path(d.name).resolve()
        self.src=self.checker["ROOT"]

    def copy_arm(self,case,side="new"):
        path=self.p/case/side
        shutil.copytree(self.src/case/side,path)
        self.checker["inspect_arm"](self.p,case,side)
        return path

    def test_T08_T11_T12_usage_must_match_provider_including_rejections(self):
        case="reading"
        path=self.copy_arm(case)
        name=path/"provider-2.json"
        old=json.loads(name.read_bytes())
        obj={**old,"measured":dict(old["measured"],think_tok=0)}
        name.write_text(canonical(obj))
        with self.assertRaisesRegex(ValueError,"refusal receipt"):
            self.checker["inspect_arm"](self.p,case,"new")
        name.write_text(canonical(old))
        (path/"accepted-2.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"rejected reply executed"):
            self.checker["inspect_arm"](self.p,case,"new")

    def test_T08_T11_T12_rehashed_rewrite_of_earlier_feedback(self):
        case="problem"
        path=self.copy_arm(case)
        qfile=path/"request-3.json"
        request=json.loads(qfile.read_bytes())
        wire=request["wire"]
        messages=self.checker["messages"](wire)
        messages[2]["content"]="invented evidence"
        wire["input"][0]["text"]=canonical(messages)
        request["sha256"]=hashed(wire)
        base=wire["baseInstructions"]
        request["prompt_sha256"]=hashed(dict(system=base[base.index("You are running in shellm"):],
                   messages=messages,max_output=request["max_output"]))
        qfile.write_text(canonical(request))
        rfile=path/"result.json"
        r=json.loads(rfile.read_bytes())
        r["requests"][-1]["sha256"]=request["prompt_sha256"]
        r["result"]["interrupted"]=[request["prompt_sha256"]]
        rfile.write_text(canonical(r))
        with self.assertRaisesRegex(ValueError,"mutated feedback"):
            self.checker["inspect_arm"](self.p,case,"new")

    def test_T08_T11_T12_network_failure_cannot_be_counted_as_voluntary(self):
        case="quiet"
        path=self.copy_arm(case)
        rfile=path/"result.json"
        r=json.loads(rfile.read_bytes())
        r["ending"]="voluntary_final"
        rfile.write_text(canonical(r))
        with self.assertRaisesRegex(ValueError,"stop classification"):
            self.checker["inspect_arm"](self.p,case,"new")
        r["result"].update(interrupted=[],complete=True)
        rfile.write_text(canonical(r))
        with self.assertRaisesRegex(ValueError,"interruption"):
            self.checker["inspect_arm"](self.p,case,"new")

    def test_T08_T11_T12_missing_and_extra_receipts(self):
        case="association"
        path=self.copy_arm(case)
        extra=path/"accepted-4.json"
        extra.write_text("{}")
        with self.assertRaisesRegex(ValueError,"unexpected receipt"):
            self.checker["inspect_arm"](self.p,case,"new")
        extra.unlink()
        (path/"provider-1.json").unlink()
        with self.assertRaisesRegex(ValueError,"missing provider receipt"):
            self.checker["inspect_arm"](self.p,case,"new")
