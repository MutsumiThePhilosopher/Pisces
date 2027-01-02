"""Small random Qwen3, exercising the same row, masking and training code as T0."""

from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from multistream.memory.v03.audit import audit
from multistream.memory.v03.neural import Engine
from multistream.memory.v03.train import Sample, StructuredProjector, Trainer, WriterGradientError, fit_projection


class NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(2)
        torch.manual_seed(17)
        cls.model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            max_position_embeddings=256, tie_word_embeddings=True, attn_implementation='sdpa'))
        cls.channel = torch.nn.Embedding(3, 32)
        cls.tokenizer = SimpleNamespace(eos_token_id=0)
        cls.samples = [
            Sample([[0, 3, 5, 7], [0, 8], [0] * 8], [[0, 0, 0]] + [[i, 0, i] for i in range(1, 17)]),
            Sample([[0, 3, 5], [0, 8, 7], [0] * 8], [[0, 0, 0]] * 10),
        ]

    def engine(self, kind='m1', update='row'):
        return Engine(self.model, self.channel, self.tokenizer, 'cpu', kind, update)

    def test_prefix_isolation_same_path_replay_and_disabled_path(self):
        engine = self.engine()
        result = audit(engine)
        self.assertTrue(result['passed'], result)
        self.assertEqual((result['predictions'], result['state_bytes'], result['layer']), (240, 2048, 2))
        self.assertEqual(engine.memory.gru.input_size, 384)
        self.assertFalse(any(param.requires_grad for param in self.model.parameters()))
        self.assertFalse(self.channel.weight.requires_grad)

    def test_padding_does_not_advance_position_or_affect_future_logits(self):
        engine = self.engine()
        engine.reset(2)
        engine.consume([[1, 2, 3], [4, 5, 6]])
        before = engine.export()
        engine.consume([[7, 8, 9], [77, 88, 99]], valid=[True, False])
        self.assertEqual(engine.positions.tolist(), [2, 1])
        self.assertEqual(before[1], engine.export()[1])
        self.assertNotEqual(before[0], engine.export()[0])
        mixed = engine.logits([[0, 0, 0], [1, 2, 3]])[1]
        engine.reset(1)
        engine.consume([[4, 5, 6]])
        torch.testing.assert_close(mixed, engine.logits([[1, 2, 3]])[0])

    def test_event_ablation_and_read_only_transplant(self):
        engine = self.engine(update='event')
        engine.consume([[12, 3, 4]])
        snapshot = engine.export()
        engine.consume([[0, 4, 5]])
        self.assertEqual(snapshot, engine.export())
        engine.reset(1, snapshot, freeze=True)
        transferred = engine.logits([[1, 2, 3]])
        self.assertEqual(snapshot, engine.export())
        engine.reset(1)
        self.assertFalse(torch.equal(transferred, engine.logits([[1, 2, 3]])))

    def test_dropped_writer_detected_before_optimizer_commit(self):
        engine = self.engine()
        trainer = Trainer(engine)
        before = engine.memory.projection.weight.detach().clone()
        with self.assertRaises(WriterGradientError):
            trainer.update(self.samples, detach_writer=True)
        self.assertEqual(trainer.step, 0)
        self.assertTrue(torch.equal(before, engine.memory.projection.weight))
        self.assertFalse(trainer.optimizer.state)

    def test_recompute_and_resume_match_uninterrupted_backprop(self):
        trainer = Trainer(self.engine(), microbatch=2, checkpoint=False)
        result = trainer.update(self.samples)
        self.assertEqual(result['positions'], 25)
        self.assertGreater(result['first_writer_grad'], 0)
        for gate in result['gates']:
            self.assertAlmostEqual(gate, 0.04742587, places=6)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            trainer.save(path, {'baseline': 'tiny'})
            expected_rng = (random.random(), np.random.random(), torch.rand(1).item())
            expected = trainer.update(self.samples)
            restored = Trainer(self.engine(), microbatch=2)
            with self.assertRaises(ValueError):
                restored.load(path, {'baseline': 'wrong'})
            self.assertEqual(restored.load(path, {'baseline': 'tiny'}), 1)
            self.assertEqual(expected_rng, (random.random(), np.random.random(), torch.rand(1).item()))
            actual = restored.update(self.samples)
            for key in ('loss', 'first_writer_grad', 'grad_norm', 'step'):
                self.assertEqual(expected[key], actual[key])
            for first, second in zip(trainer.engine.memory.parameters(), restored.engine.memory.parameters()):
                self.assertTrue(torch.equal(first, second))

    def test_m2_empty_slots_hard_write_and_long_gradients(self):
        sample = Sample([[0, 5, 9], [0] * 64], self.samples[0].query)
        for kind in ('m1', 'm2', 'm2-hard'):
            with self.subTest(kind=kind):
                engine = self.engine(kind)
                memory = engine.memory
                blank = memory.init(1)
                self.assertEqual(blank.numel() * blank.element_size(), 2048)
                empty = memory.retrieve(torch.randn(1, 2, 32), blank)
                self.assertEqual(int(empty.count_nonzero()), 0)
                if kind == 'm2-hard':
                    updated = memory.advance(blank, torch.randn(1, 384))
                    self.assertEqual(int(updated.view(8, 64).ne(0).any(-1).sum()), 1)
                result = Trainer(engine).update([sample])
                self.assertGreater(result['first_writer_grad'], 0)
                self.assertFalse(result['truncated'])

    def test_structured_projection_keeps_the_action_network_fixed(self):
        engine = self.engine()
        projector = StructuredProjector(4)
        before = [p.detach().clone() for p in engine.memory.parameters()]
        initial = projector.linear.weight.detach().clone()
        loss = fit_projection(engine, projector, torch.randn(2, 4), self.samples)
        self.assertGreater(loss, 0)
        self.assertFalse(torch.equal(initial, projector.linear.weight))
        for old, new in zip(before, engine.memory.parameters()):
            self.assertTrue(torch.equal(old, new))
            self.assertTrue(new.requires_grad)
