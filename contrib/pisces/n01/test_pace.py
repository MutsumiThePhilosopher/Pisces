"""Deadline utility, checkpoint validity and external authority over work."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

enabled = all(importlib.util.find_spec(k) for k in ("numpy","torch","safetensors"))
if enabled:
    import torch
    from .pace import Timing,Proposal,probability,pick,decide
    from .pace_data import BATCHES,signal
    from .pace_room import examples,sequence
    from .pace_study import evaluate,estimate,summarize
    from .pace_work import Archive,imprint,perform
    from .pace_live import enact,withdraw,corpus
    from .pace_return import inspect
    from .crossed_scene import episodes
    from .crossed_turn import Encoder
    from .rival_turn import store
    from .test_weave import Tiny
    from .weave import Model


@unittest.skipUnless(enabled,"optional tensor packages")
class Pace(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(185446)
        torch.set_num_threads(1)
        self.contract = "3"*64
        self.signal = [dict(ms=4.,cpu=3.,wait=.5,slices=2)]*3
        self.batch = examples("dev",564,32)
        self.core = Tiny()
        self.stream = Encoder(self.core,Model(self.core.decoder.c).eval().requires_grad_(False),False)

    def test_timed_work_equals_cold_encoding(self):
        batch = self.batch[:5]
        cold = store(self.stream,[[list(t) for t in episode] for episode in batch])
        torch.testing.assert_close(imprint(self.stream,batch),cold)

    def test_withdrawal_during_save_retains_last_complete_checkpoint(self):
        with TemporaryDirectory() as tmp:
            book = Archive(tmp,self.contract)
            receipt = perform(self.stream,book,self.batch[:2],audit=True)
            self.assertTrue(receipt["accepted"])
            before = book.digest
            events = []
            def check():
                events.append(True)
                if len(events)==3:
                    book.stop()
                    return False
                return True
            result = perform(self.stream,book,self.batch[:3],check=check)
            self.assertFalse(result["accepted"])
            self.assertFalse(book.staging.exists())
            self.assertEqual((book.digest,book.version),(before,1))
            data = Archive.resume(tmp,self.contract,1,before)
            torch.testing.assert_close(data,imprint(self.stream,self.batch[:2]))
            with self.assertRaises(PermissionError):
                perform(self.stream,book,self.batch)
            for expected in ((self.contract,2,before),("b"*64,1,before),(self.contract,1,"x"*64)):
                with self.assertRaises(ValueError):
                    Archive.resume(tmp,*expected)
            book.current.write_bytes(book.current.read_bytes()[:-15])
            with self.assertRaises(ValueError):
                Archive.resume(tmp,self.contract,1,before)

    def test_no_permission_and_late_results_are_distinct(self):
        prices = {4:dict(ms=9.,cpu=6.,count=4,accepted=True)}
        result = evaluate(Proposal(4,1.2),10.,prices)
        self.assertTrue(result["late"])
        self.assertEqual((result["delivered"],result["value"]),(0,-16))
        self.assertEqual(evaluate(Proposal(0,.2),10.,prices)["value"],0)
        self.assertEqual(evaluate(Proposal(4,.2),10.,prices)["value"],4)
        prices[4]["accepted"] = False
        with self.assertRaises(ValueError):
            evaluate(Proposal(4,.2),10.,prices)

    def test_inputs_hold_only_size_and_actual_telemetry(self):
        row = signal(self.signal,self.batch)
        self.assertEqual(len(row),19)
        x = torch.tensor([row,row])
        x[1,4:] *= 2.
        net = Timing(False)
        for values in net(x):
            self.assertEqual(values[0],values[1])
        sensor = Timing(True)
        self.assertFalse(torch.equal(sensor(x)[0][:1],sensor(x)[0][1:]))
        self.assertIn(decide(sensor,self.signal,self.batch,20.).count,(0,*BATCHES))

    def test_more_time_cannot_reduce_probability_and_bad_bets_can_be_declined(self):
        location = torch.linspace(1.,5.,len(BATCHES))
        width = torch.full_like(location,.2)
        self.assertTrue((probability(location,width,5.)<=probability(location,width,30.)).all())
        self.assertEqual(pick(torch.zeros_like(location)),0)
        self.assertEqual(pick(torch.ones_like(location)),32)
        self.assertEqual(pick(torch.tensor([1.,.9,.8,.1,.05,.02])),1)
        with self.assertRaises(ValueError):
            pick(location*float("nan"))
        with self.assertRaises(ValueError):
            probability(location,width,0.)

    def test_only_complete_windows_can_be_resampled(self):
        with self.assertRaises(ValueError):
            summarize([{}]*23)
        profile = list(sequence(192,1684,(0,1,2)))
        self.assertEqual(profile,list(sequence(192,1684,(0,1,2))))
        self.assertEqual(set(profile),{0,1,2})

    def test_optional_work_is_executed_at_most_once_and_misses_are_charged(self):
        with TemporaryDirectory() as root:
            book = Archive(root,self.contract)
            skip,receipt = enact(self.stream,book,self.batch,Proposal(0,.02),12.)
            self.assertIsNone(receipt)
            self.assertTrue(skip["idle"])
            self.assertFalse(book.current.exists())
            late,receipt = enact(self.stream,book,self.batch,Proposal(4,20.),12.)
            self.assertTrue(late["late"])
            self.assertTrue(receipt["accepted"])
            self.assertEqual((book.version,late["value"]),(1,-16))
            self.assertTrue(withdraw(self.stream,book)["unchanged"])
            with self.assertRaises(PermissionError):
                enact(self.stream,book,self.batch,Proposal(2,.02),22.)

    def test_restored_impressions_answer_after_late_questions(self):
        for split in ("dev","days","rooms"):
            pair = list(episodes(corpus(split),41519,3))
            observations = examples(split,41519,3)
            questions = [list(x[0].questions) for x in pair]
            with TemporaryDirectory() as root:
                book = Archive(root,self.contract)
                perform(self.stream,book,observations,audit=True)
                expect = inspect(self.stream,imprint(self.stream,observations),questions)
                withdraw(self.stream,book)
                state = Archive.resume(root,self.contract,book.version,book.digest)
                restored = inspect(self.stream,state,questions)
                self.assertEqual(expect,restored)
                self.assertEqual(len(expect["answers"]),4)
                self.assertEqual(expect["questions"],24)
                with self.assertRaises(ValueError):
                    inspect(self.stream,state,questions[1:])
