import importlib.util
import unittest

enabled = all(importlib.util.find_spec(k) for k in ("numpy","torch","safetensors"))
if enabled:
    import torch
    from .file_verbal import visible
    from .file_verbal_grade import evaluate,readback
    from .file_scene import Evidence


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class ExplicitControl(unittest.TestCase):
    def test_bound_history_separately_from_late_preference(self):
        messages = [["选中","成功","现在呢"]]
        only,amount = visible(messages,"question")
        self.assertEqual(only,["现在呢\n"])
        self.assertEqual(amount,[0])
        window,amount = visible(messages,"full")
        self.assertEqual(window,["选中\n成功\n现在呢\n"])
        self.assertEqual(amount,[len("选中\n成功".encode())])
        with self.assertRaises(ValueError):
            visible([messages[0]+["truth"]],"full")

    def test_no_command_on_outside_vocabulary_and_no_credit_for_silence(self):
        called = []
        def attempt(row,command):
            called.append(command)
            return (),Evidence((False,False),3,2),None
        test = evaluate([(attempt,None)]*2,torch.tensor([3,3]),torch.tensor([-1,2]),
                        torch.tensor([[0.,0.,0.,1.]]*2),("cancel",),("cancel",))
        self.assertEqual(called,[2,2])
        self.assertEqual(test["physical"],[1,1,0,0])
        self.assertEqual(test["singles"],[2,2,1,1])
        self.assertEqual(test["off_list"],[0,1])
        self.assertEqual(test["deferred"],2)

    def test_native_token_and_normalized_confidence_are_separate(self):
        prefix = "full.belief."
        inputs = {prefix+"token":torch.tensor([-1,0]),
                  prefix+"mass":torch.tensor([[.1,.2,.1,.2],[.6,.1,.1,.0]]),
                  prefix+"choice":torch.tensor([[.2,.3,.2,.3],[.7,.2,.1,.0]])}
        native,choices,prior = readback(inputs,"full","belief",torch.tensor([1,0]))
        self.assertEqual(native.tolist(),[0,-1])
        self.assertEqual(int(choices[1].argmax()),1)
        self.assertLess(float(prior[1].sum()),1.)
        inputs[prefix+"mass"][0,0] = float("nan")
        with self.assertRaises(ValueError):
            readback(inputs,"full","belief",torch.tensor([1,0]))
