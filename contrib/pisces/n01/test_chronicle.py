import importlib.util
from types import SimpleNamespace
import unittest


enabled = all(importlib.util.find_spec(x) for x in ("torch","safetensors","numpy"))
if enabled:
    import torch
    from .chronicle import Traces,Association,capture,features,recall
    from .continuity import Life,Mark
    from .encounters import IDENTITIES,request
    from .lived import Source,panel
    from .slate import Resolver,Spec


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class Archive(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(515815)
        self.model = Resolver(Spec(width=16,rank=12,sketch=4,hidden=16,depth=1)).eval()
        self.d = self.model.c.row-2

    def agent(self):
        life = Life(self.model.memory,"3"*64)
        for i in range(2):
            life.observe(Mark(i+1,"observation",True),torch.randn(self.d),5.)
        return life

    def sample(self):
        life = self.agent()
        ticket = life.propose(6,1.)
        prior = life.state.clone()
        record = capture(life,ticket,Mark(31,"receipt",False),torch.randn(self.d))
        self.assertEqual(record.acted_on.item(),6)
        self.assertTrue(torch.equal(prior,record.before))
        self.assertTrue(torch.equal(life.state,record.after()))
        return record

    def test_only_an_actual_immediate_receipt_makes_a_record(self):
        life = self.agent()
        ticket = life.propose(6,2.)
        self.assertIsNone(capture(life,ticket,Mark(1,"receipt",False),torch.randn(self.d)))
        self.assertFalse(life.archive)
        ticket = life.propose(6,2.)
        life.advance(.1)
        with self.assertRaises(ValueError):
            capture(life,ticket,Mark(11,"receipt",False),torch.randn(self.d))
        self.assertTrue(life.allowed(ticket))
        life.revoke([1])
        with self.assertRaises(ValueError):
            capture(life,ticket,Mark(12,"receipt",False),torch.randn(self.d))
        self.assertFalse(life.archive)

    def test_unrelated_decline_and_address_validation(self):
        first,second,third = self.sample(),self.sample(),self.sample()
        archive = Traces(*(torch.stack(v,1) for v in zip(first,second,third)))
        self.assertEqual(archive.bytes_per_record,first.bytes_per_record)
        self.assertEqual(archive.bytes_per_record,self.model.c.bytes+8+self.d*4)
        selected = recall(archive,torch.tensor([1]))
        self.assertTrue(torch.equal(second.before,selected.prior))
        self.assertTrue(torch.equal(second.after(),selected.revised))
        missing = recall(archive,torch.tensor([3]))
        self.assertFalse(missing.present.any() or missing.prior.any() or missing.revised.any())
        for i in (-1,4,1.5):
            with self.assertRaises(ValueError):
                recall(archive,torch.tensor([i]))
        with self.assertRaises(ValueError):
            features(self.model,archive._replace(acted_on=torch.zeros_like(archive.acted_on)),torch.randn(1,self.d))

    def test_panel_uses_each_visit_once_and_declines_only_uninvestigated_subjects(self):
        size = len(IDENTITIES["dev"])
        ids = {request("dev",i,1,0).text:i for i in range(size)}
        world = SimpleNamespace(index=ids,queries=torch.arange(size)[:,None].repeat(1,self.d).float())
        bank = [Source(self.sample(),i,i,i,0) for i in range(size)]
        tasks = panel(world,bank,"dev",2,120,False)
        self.assertTrue(torch.equal(tasks.old_choice[::2],tasks.cues[::2,0].long()))
        self.assertTrue((tasks.old_choice[1::2]==-1).all())
        self.assertTrue((tasks.correct[1::2]==3).all())
        self.assertTrue(torch.equal(tasks.episodes.before[::2],tasks.episodes.before[1::2]))
        self.assertEqual(len(tasks.episodes.before[::2].flatten(0,1).unique(dim=0)),6)
        with self.assertRaises(ValueError):
            panel(world,bank,"dev",3,120,False)
        with self.assertRaises(ValueError):
            panel(world,bank,"dev",1,120,False,{})

    def test_association_follows_content_when_archive_is_permuted(self):
        from .contrasts import candidates
        first,second,third = self.sample(),self.sample(),self.sample()
        archive = Traces(*(torch.stack(v,1) for v in zip(first,second,third)))
        reader = Association(len(self.model.c.channels))
        cue = torch.randn(1,self.d)
        perm = archive.pick((slice(None),[2,0,1]))
        a = reader(features(self.model,archive,cue))
        b = reader(features(self.model,perm,cue))
        torch.testing.assert_close(a[:,[2,0,1,3]],b)
        for name,score in candidates(self.model,archive,cue).items():
            self.assertTrue(torch.isfinite(score).all())
            comparison = candidates(self.model,perm,cue)[name]
            torch.testing.assert_close(score[:,[2,0,1]],comparison)
            self.assertEqual(score.shape[-1],16 if name=="combined" else 8)
        with self.assertRaises(ValueError):
            features(self.model,archive,cue[:,:-1])
