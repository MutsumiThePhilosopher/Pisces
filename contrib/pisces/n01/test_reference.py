"""The option position, spelling and local grading key are not features."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from .reference import Query
from . import reference_course as course,reference_student as student,reference_teach as teach
from .reference_fit import distribution,stats,check


class References(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(543)
        self.model = student.Reader(12)
        self.query = Query(("fish","ice","fish*","hill"),"ice and fish*. fish* works.","Which works?")

    def test_registered_pairs_and_duplicates(self):
        for phase,pairs in enumerate((192,24,64)):
            cases = list(course.examples(phase))
            out = stats(cases,[n for _,n,r in cases])
            self.assertEqual(out["pairs"],[pairs,pairs])
        items = course.material()
        self.assertEqual(len(set(items)),len(items))
        self.assertEqual(teach.checksum(items),
                         "6dda1ad69f7fb8a4ecc24958e76579698b134f7ebd49cce855ef6431b404f7eb")

    def test_longest_spans_rename_and_permutation(self):
        q = self.query
        self.assertEqual([n for c,n in student.spans(q)[0] if n>=0],[1,2,2])
        before = self.model.propose(q)
        after = self.model.propose(replace(q,candidates=q.candidates[::-1]))
        torch.testing.assert_close(torch.tensor(before),torch.tensor(after[-2::-1]+after[-1:]))
        other = Query(("a6","b7","c8","d9"),"b7 and c8. c8 works.",q.question)
        self.assertEqual(before,self.model.propose(other))
        self.assertEqual(before[0],before[3])

    def test_null_is_a_distinct_option_and_padding_is_inert(self):
        wide = Query(tuple(str(n) for n in range(12)),"最早的1写错了。","查哪一份？")
        short = Query(("maybe",),"不知道","哪份")
        alone = self.model.propose(short)
        a,b = distribution(self.model,[wide,short])
        self.assertEqual((len(a),len(b)),(13,2))
        torch.testing.assert_close(torch.tensor(b),torch.tensor(alone))
        self.assertAlmostEqual(sum(a),1.,places=6)
        with self.assertRaises(ValueError):
            replace(short,candidates=("x","x"))
        with self.assertRaises(ValueError):
            replace(short,report="")

    def test_quantization_round_trip_and_binding(self):
        from hashlib import sha256
        qs = [self.query,replace(self.query,question="what?")]
        raw = teach.pack([dict(scores=v,mass=.75,outside=False) for v in distribution(self.model,qs)])
        manifest = dict(n=2,items=teach.checksum(qs),digest=sha256(raw).hexdigest())
        rows = check(raw,qs,manifest)
        self.assertTrue(all(abs(sum(r["scores"])-1)<1.e-6 for r in rows))
        with self.assertRaises(ValueError):
            check(raw,qs[::-1],manifest)
        with self.assertRaises(ValueError):
            teach.unpack(raw+raw,qs)
        with self.assertRaises(ValueError):
            teach.unpack(raw,qs[:1])

    def test_portable_frozen_weights(self):
        before = self.model.propose(self.query)
        with TemporaryDirectory() as d:
            path = Path(d)/"example.safetensors"
            info = student.save(path,self.model,dict(seed=543))
            reader = student.load(path)
            self.assertEqual(reader.revision,info["digest"])
            self.assertEqual(reader(self.query),before)
            self.assertFalse(any(p.requires_grad for p in reader.model.parameters()))
            with self.assertRaises(FileExistsError):
                student.save(path,self.model,{})


if __name__=="__main__":
    unittest.main()
