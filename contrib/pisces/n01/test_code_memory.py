import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .code_scene import apply_change,check,direct,tasks


available = all(importlib.util.find_spec(p) for p in ("torch","safetensors","numpy"))
if available:
    from safetensors.torch import save_file
    import torch

    from .code_grade import compact_index,consult,raw_summary
    from .code_memory import Notebook,encode,features,inclusive,pieces,quantize,unpack
    from .code_turn import later,open_matrix,write


# The original functions belong solely to this fixture and do no I/O.
SOURCE = """def trim_entry(text):
    return text.strip()

def leading(text):
    return text[:1]

def render(title):
    return "标记 " + trim_entry(title)

def initials(title):
    return leading(title).upper()
"""


class Source(unittest.TestCase):
    def test_same_alternatives_but_two_valid_opposite_answers(self):
        first,second = tasks(SOURCE,4)
        self.assertEqual(first.options,second.options)
        self.assertNotEqual(first.choice,second.choice)
        self.assertEqual((first.partner,second.partner),(1,0))
        for q in (first,second):
            self.assertEqual(check(SOURCE,q,q.choice),(True,1))
            self.assertEqual(check(SOURCE,q,1-q.choice),(False,0))

    def test_excludes_other_references_and_shared_dependencies(self):
        self.assertNotIn("leading",direct(SOURCE+"\nfirst = leading\n")[1])
        ambiguous = SOURCE+"\ndef measure(x):\n    return len(trim_entry(x))\n"
        self.assertEqual(direct(ambiguous)[1],{"leading":"initials"})
        extra = SOURCE+"\ndef leading(x):\n    return str(x)\n"
        self.assertNotIn("leading",direct(extra)[1])

    def test_real_rename_and_execution_for_controlled_sample_only(self):
        for q in tasks(SOURCE,397):
            for position in (0,1):
                body,new,edited = apply_change(SOURCE,q,position)
                scope = {"__builtins__":{}}
                exec(compile(body,"example","exec"),scope)
                self.assertIn(new,scope)
                if position!=q.choice:
                    with self.assertRaises(NameError):
                        scope[q.options[q.choice]]("text")
                else:
                    self.assertEqual(scope["render"](" x "),"标记 x")
                    self.assertEqual(scope["initials"]("alice"),"A")


@unittest.skipUnless(available,"torch, numpy and safetensors required")
class State(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(6705)

    def test_scan_equals_sequential_gate_including_padding(self):
        signal = torch.randn(4,39,5)
        gate = torch.rand(4,39,1)
        gate[:,20:24] = 0.
        gate[:,29] = 1.
        prior = torch.zeros_like(signal[:,0])
        history = []
        for k in range(signal.size(1)):
            prior = (1-gate[:,k])*prior+gate[:,k]*signal[:,k]
            history.append(prior)
        torch.testing.assert_close(inclusive(signal,gate),torch.stack(history,1))

    def test_loss_projection_is_equivalent_in_output_and_gradient(self):
        net = Notebook()
        seq = pieces(SOURCE)
        self.assertEqual("".join(seq),SOURCE)
        keys,x = encode(seq,64,5914),features(seq)
        q = encode([s for v in tasks(SOURCE,7) for s in v.visible()],64,5914).reshape(2,3,64)
        ok = torch.ones(1,len(seq),dtype=torch.bool)
        state = net.impression(keys[None],x[None],ok)
        scores = net.project(state,q[None])
        fused = scores[:,:,1]-scores[:,:,0]
        match,contrast = keys@q[:,0].T,keys@(q[:,2]-q[:,1]).T
        training = net.projected_training(match[None],contrast[None],x[None],ok)
        torch.testing.assert_close(fused,training)
        left = torch.autograd.grad(fused.sum(),list(net.parameters()))
        right = torch.autograd.grad(training.sum(),list(net.parameters()))
        for a,b in zip(left,right,strict=True):
            torch.testing.assert_close(a,b,rtol=1.e-4,atol=1.e-6)

    def test_strict_shape_and_no_indirect_text(self):
        net = Notebook().eval()
        value,scale = quantize(write(net,SOURCE,64,4427,"main"))
        self.assertEqual(value.numel()+4,4100)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"memory.safetensors"
            save_file({"matrix":value,"step":scale},path)
            torch.testing.assert_close(open_matrix(path,64),unpack(value,scale))
            with self.assertRaises(ValueError):
                open_matrix(path,128)
            save_file({"matrix":value,"step":scale,"index":torch.ones(1)},path)
            with self.assertRaises(ValueError):
                open_matrix(path,64)

    def test_question_symmetry_for_zero_and_swapped_options(self):
        net = Notebook()
        records = [[task.visible() for task in tasks(SOURCE,16)]]
        state = write(net,SOURCE,32,1754,"main")
        null = later(net,state,records,1754,"empty")
        self.assertTrue((null==.5).all())
        original = later(net,state,records,1754,"same")
        flipped = later(net,state,[[[w,b,a] for w,a,b in records[0]]],1754,"same")
        torch.testing.assert_close(original+flipped,torch.ones_like(original))
        with self.assertRaises(ValueError):
            later(net,state,records,1754,"other")

    def test_explicit_index_budget(self):
        self.assertEqual(len(raw_summary(SOURCE,37)),37)
        self.assertEqual(compact_index(SOURCE,4),b"")
        full = compact_index(SOURCE,2048)
        for task in tasks(SOURCE,5):
            self.assertEqual(consult(full,task),task.choice)
