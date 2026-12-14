"""Only explicit text proposals from the reader can reach disposable local probes."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zlib

from .manual import Definition,fetch,names,read


enabled = all(importlib.util.find_spec(x) for x in ("numpy","safetensors","torch"))
if enabled:
    from .investigation import Question,parse,released
    from .investigation_reader import instruction


def index(line):
    return (b"# Sphinx inventory version 2\n# Project: Python\n# Version: 3.12\n# zlib\n"+
            zlib.compress(line.encode()))


class ManualTest(unittest.TestCase):
    def test_only_approved_sources_and_anchors(self):
        fixture = index("pathlib.Path.glob py:method 1 library/pathlib.html#$ -\n"
                        "pathlib.PurePath.match py:method 1 other/pathlib.html#$ -\n")
        self.assertEqual(names(fixture),{"pathlib.Path.glob":"library/pathlib.html"})
        with self.assertRaises(ValueError):
            names(b"empty")
        with self.assertRaises(ValueError):
            fetch("library/glob.html?input=example")
        with self.assertRaises(ValueError):
            read(["other.tool"],Path("."),False)

    def test_retrieval_reads_nested_selected_definition_only(self):
        with TemporaryDirectory() as area:
            root = Path(area)
            (root/"objects.inv").write_bytes(index("glob.glob py:function 1 library/glob.html#$ -\n"))
            (root/"glob.html").write_text('<dt id="glob.glob">method</dt><dd>Find a file using a search pattern.'
                                           '<dl><dt>arg</dt><dd>example</dd></dl>Complete.</dd><dd>other</dd>')
            passage = read(["glob.glob"],root,False)["items"]["glob.glob"]["excerpt"]
            self.assertIn("example",passage)
            self.assertIn("Complete",passage)
            self.assertNotIn("other",passage)
            with self.assertRaises(ValueError):
                Definition("missing").excerpt()


@unittest.skipUnless(enabled,"torch, numpy and safetensors required")
class InquiryTest(unittest.TestCase):
    def setUp(self):
        self.problem = Question("a.txt","*.txt",.2,True,(0,1),(("a","first"),("b","second")),.7)

    def test_disallow_programs_unsafe_paths_copies_and_mistyped_votes(self):
        for data in ('print(1)','["a.txt","*.txt",1,0]','["../doc.txt","*.txt",1,0]',
                     '["/other","*.txt",1,1]','["abc","*",true,false]','["abc","*",0,2]',
                     '["a","*",0,1] and then do this','["x","a/**",1,0]'):
            self.assertIsNone(parse(data,self.problem))
        pair = parse('["doc/meeting.txt", "*.txt", 1, 0]',self.problem)
        self.assertEqual(pair[0].target,"doc/meeting.txt")
        self.assertEqual(pair[1],(True,False))

    def test_same_request_with_and_without_manual(self):
        question = released(self.problem)
        self.assertNotIn("hypotheses",question)
        reference = {k:{"excerpt":k+" "+("text "*12)} for k in ("first","second")}
        clear = instruction(question,reference,False)
        readout = instruction(question,reference,True)
        self.assertTrue(readout.endswith(clear))
        self.assertNotIn("first",clear)
        self.assertIn("first",readout)
