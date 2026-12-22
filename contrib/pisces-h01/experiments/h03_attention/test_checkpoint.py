import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from checkpoint import export,restore,save
from nominations import EvidenceHead,Nominations,Proposal


class Checkpoint(unittest.TestCase):
    def test_cut_before_replace_then_reopen_another_process(self):
        reg={"eye":"perception","thought":"continuation"}
        n=Nominations(reg)
        n.update("eye",1,(Proposal("gauge",(("a",1,{"sample":5}),),.9),))
        n.update("thought",1,(Proposal("unfinished",(("b",1,{"next":"compare cases"}),),.4),))
        heads={key:EvidenceHead(1,("synthetic",)) for key in ("a","b")}
        original=n.elect(1,heads,slots=1,byte_cap=2000)
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"checkpoint.json"
            self.assertTrue(save(path,n))
            n.update("eye",2,())
            def cut():
                raise InterruptedError("before rename")
            with self.assertRaises(InterruptedError):
                save(path,n,before_replace=cut)
            ans=subprocess.check_output([sys.executable,"-c",'''
from checkpoint import restore
from nominations import EvidenceHead
import sys
n=restore(sys.argv[1],{"eye":"perception","thought":"continuation"})
h={key:EvidenceHead(1,("synthetic",)) for key in ("a","b")}
print(n.elect(1,h,slots=1,byte_cap=2000).digest)
print(n.elect(2,{"b":h["b"]},slots=1,byte_cap=2000).decision["selected"][0]["lane"])
''',str(path)],cwd=Path(__file__).resolve().parent,text=True).splitlines()
            self.assertEqual(ans,[original.digest,"continuation"])
            self.assertTrue(save(path,n))
            self.assertFalse(save(path,n))
            recovered=restore(path,reg)
            with self.assertRaises(ValueError):
                recovered.update("eye",1,())
            only=recovered.elect(2,heads,slots=3,byte_cap=2000)
            self.assertEqual([x["lane"] for x in only.decision["selected"]],["continuation"])

    def test_diverged_checkpoint_cannot_rewrite_committed_version_or_scope(self):
        reg={"eye":"perception"}
        first,stale=Nominations(reg),Nominations(reg)
        first.update("eye",1,(Proposal("a",(("a",1,1),),1),))
        stale.update("eye",1,(Proposal("a",(("a",1,2),),1),))
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"checkpoint.json"
            save(path,first)
            with self.assertRaises(ValueError):
                save(path,stale)
            with self.assertRaises(ValueError):
                restore(path,{"eye":"recall"})
            self.assertEqual(json.loads(path.read_bytes()),export(first))
