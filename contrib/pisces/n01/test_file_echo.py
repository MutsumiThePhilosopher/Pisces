import importlib.util
from types import SimpleNamespace
import unittest

enabled = all(importlib.util.find_spec(k) for k in ("torch","numpy","safetensors"))
if enabled:
    import torch
    from .file_echo import Exchange,Spec,encode,examples


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class SemanticTransition(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(873)
        self.net = Exchange(Spec(8,16,.02,8991))
        embedding = torch.nn.Embedding(256,16).requires_grad_(False)

        def tokens(lines):
            return torch.tensor([[ord(c)%256 for c in line] for line in lines])

        def language(inputs_embeds,past_key_values,use_cache,output_hidden_states,return_dict):
            self.assertIsNone(past_key_values)
            self.assertFalse(use_cache)
            middle = inputs_embeds.cumsum(1)
            z = middle.tanh().cumsum(1)
            return SimpleNamespace(hidden_states=(inputs_embeds,middle,z),last_hidden_state=z,past_key_values=None)
        self.pipe = SimpleNamespace(language=language,embeddings=lambda lines:embedding(tokens(lines)),
                                    tokens=tokens,prefix="a")

    def test_transition_gradient_and_only_path(self):
        old = torch.randn(3,8,requires_grad=True)
        y = self.net(self.pipe,old,["end"]*3)
        raw = torch.autograd.grad(y[:,2].sum(),(old,self.net.expand.weight))
        self.assertTrue(all(t.square().sum()>0 for t in raw))
        with torch.no_grad():
            self.net.expand.weight.zero_()
            hidden = self.net(self.pipe,old,["end"]*3)
            self.assertTrue(torch.equal(hidden,hidden[[2,0,1]]))
            self.net.reduce.weight.zero_()
            constant = self.net(self.pipe,old,["car","cat","bar"])
            self.assertTrue(torch.equal(constant,constant[[1,2,0]]))

    def test_grouping_never_mixes_episodes_or_uses_label(self):
        old = torch.randn(7,8)
        old[2] = old[1]
        read = ["oui","yes","yes","stop","done","aa","bbb"]
        y,n = encode(self.net,self.pipe,old,read,3)
        v,m = encode(self.net,self.pipe,old.flip(0),read[::-1],1)
        self.assertEqual((n,m),(6,6))
        torch.testing.assert_close(y,v.flip(0))
        self.assertTrue(torch.equal(y[1],y[2]))
        self.assertEqual(len(examples(old,4).unique()),4)
        with self.assertRaises(ValueError):
            encode(self.net,self.pipe,old,read[1:],1)

    def test_only_write_directions_fit_readback(self):
        old = torch.randn(8,8)
        observed,n = encode(self.net,self.pipe,old,["x","y"]*4,2,capture=True)
        self.assertEqual(tuple(observed.shape),(8,2,16))
        target = observed[:,1,:8]
        self.assertLess(self.net.regress(observed,target,.00001),.001)
        with self.assertRaises(ValueError):
            self.net.normalize(observed[:,:1])
