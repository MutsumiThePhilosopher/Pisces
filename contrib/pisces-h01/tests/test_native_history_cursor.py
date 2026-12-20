from types import SimpleNamespace
import json
import unittest

from pisces_h01.continuity.providers.codex_session import Conversation
from pisces_h01.continuity.providers.deep_history import Transcript
from pisces_h01.continuity.providers.native_history import native_delta


class NativeHistoryCursor(unittest.TestCase):
    def setUp(self):
        self.old = dict(role="user", content="事实"*100_000)
        self.merged = dict(self.old, content=self.old["content"]+"\n---\n核验结果")
        self.tail = dict(role="user", content="current evidence")
        self.packet = SimpleNamespace(envelope=dict(segment="original", seq=2, revision=1, role="monolith"),
            manifest=dict(withdrawal_version=0,domains=["synthetic"]))
        self.native = dict(system="stable", messages=[self.merged, self.tail])
        _, self.checks = native_delta([self.old], [], same_segment=False)

    def test_both_provider_paths_share_exact_append_and_cold_recovery(self):
        c = Conversation("thread", "scope", 0, prior=self.checks, segment="original")
        d = Transcript("scope", 0, False, (), 1, previous=self.checks, segment="original")
        for p in (c, d):
            def parsed():
                payload, _ = p.delta(self.packet, self.native)
                return json.loads(payload if isinstance(payload, str) else payload[-1]["content"])["input"]
            self.assertEqual(parsed(), [dict(self.old, content="核验结果"), self.tail])
            p.segment = "another"
            self.assertEqual(parsed(), [self.merged, self.tail])

    def test_a_deliberate_repeat_or_edit_is_not_elided(self):
        self.assertEqual(native_delta([self.old,self.old],self.checks,same_segment=True)[0],[self.old])
        edited = dict(self.old,content="纠正后的事实")
        self.assertEqual(native_delta([edited],self.checks,same_segment=True)[0],[edited])
