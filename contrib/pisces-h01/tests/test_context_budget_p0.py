import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.context_budget import ContextBudget


class ContextBudgetTest(unittest.TestCase):
    def test_chinese_wire_is_not_rejected_using_token_window_as_bytes(self):
        src = ('这个观察来自真实工具回执。' * 80).encode()
        b = ContextBudget(len(src), 1024, 128)
        self.assertGreater(len(src), 1024 - 128)
        self.assertTrue(b.accepts_wire(src))
        self.assertFalse(b.accepts_wire(src + b'x'))
        d = b.diagnostic(src)
        self.assertEqual(d['wire_bytes'], len(src))
        self.assertEqual(d['nominal_input_tokens'], 896)
        self.assertIsNone(d['estimated_input_tokens'])

    def test_rollover_retains_old_until_replacement_commits(self):
        a = object.__new__(DeepSeek)
        a.profile = NS(mode='text', model='deepseek-flash', max_input=512, context_window=1024)
        a.stream = False
        old = NS(bound='bound', tools=False, expiry=float('inf'), pending=(),
                 delta=lambda *_: ([dict(role='user', content='旧' * 800)], []))
        a.transcripts = {'s': old}
        a.drop = Mock()
        packet = NS(envelope=dict(session='s', role='monolith', effort='high', receive=64))
        with patch('pisces_h01.continuity.providers.deepseek.scope', return_value='bound'):
            a.new = lambda *_: NS(delta=lambda *_: ([dict(role='user', content='新')], []))
            _, _, _, _, reason, d = a.select(packet, {})
            self.assertEqual(reason, 'context_boundary')
            self.assertGreater(d['cold_from_bytes'], 512)
            self.assertIs(a.transcripts['s'], old)
            a.new = lambda *_: old
            with self.assertRaisesRegex(Exception, 'provider_input_limit'):
                a.select(packet, {})
        a.drop.assert_not_called()
        self.assertIs(a.transcripts['s'], old)

    def test_unknown_window_and_cold_boundary_visible(self):
        d = ContextBudget(1024, None, 128).diagnostic(b'short', cold_from_bytes=2048)
        self.assertEqual(d['cold_from_bytes'], 2048)
        self.assertIsNone(d['nominal_input_tokens'])
        self.assertIsNone(d['estimated_input_tokens'])
