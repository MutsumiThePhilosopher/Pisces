"""Regression tests for the v0.3 isolated desktops and the frozen Qwen tokenizer."""

from dataclasses import asdict
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from multistream.memory.frozen import BASELINE
from multistream.memory.v03 import data, evaluation, replay
from multistream.memory.v03.artifacts import Cutoff, load, write
from multistream.memory.v03.environment import Session
from multistream.memory.v03.sessions import Workers
from multistream.pisces_3stream_p0 import encode


class WorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (BASELINE / 'freeze.json').exists() and not Path('assets/baseline.json').exists():
            raise unittest.SkipTest('Requires the local T0-v3 tokenizer.')
        from multistream.memory.v03.baseline import tokenizer
        cls.tok = tokenizer()
        cls.manifest = data.build_manifest(cls.tok)
        cls.smoke = data.cases(cls.manifest, 'smoke', 8)

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.silent = self.tok.eos_token_id

    def run_phase(self, case, method, phase='query', actions=None, archive=''):
        session = Session(self.tok, case, method, self.root, phase, archive)
        self.addCleanup(session.close)
        session.begin()
        for row in range(1, session.length + 1):
            session.step(self.silent, (actions or {}).get(row, self.silent))
        record = session.finish()
        saved = json.loads(json.dumps(record))
        saved['session_seconds'] = 1
        self.assertTrue(replay.check(self.tok, saved))
        return record

    def test_frozen_splits_and_balanced_confirm_prefixes(self):
        frozen = json.loads(json.dumps(self.manifest))
        self.assertTrue(data.validate_manifest(self.tok, frozen))
        used = set(frozen['legacy']['seeds'])
        novel = set()
        for split, items in frozen['splits'].items():
            seeds = {item['seed'] for item in items}
            self.assertEqual(len(seeds), data.ALLOCATIONS[split][1])
            self.assertTrue(used.isdisjoint(seeds))
            used.update(seeds)
            names = {name for item in items if item['group'] == 'novel' for name in item['names']}
            self.assertTrue(novel.isdisjoint(names))
            novel.update(names)
            for item in items:
                for family in ('mem01', 'j01'):
                    self.assertEqual(len(set(map(len, item['tokens'][family]['prompts']))), 1)
        for size in (20, 40, 100):
            items = frozen['splits']['confirm'][:size]
            for name_group in ('novel', 'seen'):
                for trigger in (True, False):
                    self.assertEqual(sum(x['group'] == name_group and x['trigger'] == trigger
                                         for x in items), size // 4)
        frozen['splits']['dev'][0]['seed'] = 1700
        with self.assertRaises(ValueError):
            data.validate_manifest(self.tok, frozen)

    def test_no_future_state_and_exact_delays(self):
        for hold in (8, 16, 64, 256, 1000):
            worlds = data.cases(self.manifest, 'smoke', hold)
            histories = [data.history(self.tok, case) for case in worlds]
            self.assertEqual(histories[0][0], histories[2][0])
            self.assertNotEqual(histories[0][1], histories[2][1])
            self.assertEqual(histories[0][2:], histories[3][2:])
            self.assertEqual(sum(map(len, histories[0][2:])), hold)
            self.assertLessEqual(max(map(len, histories[0][2:])), 64)
        for case in self.smoke[:4]:
            self.assertEqual(data.restore_case(asdict(case)), case)
            for phase, expected in enumerate(data.history(self.tok, case)):
                record = self.run_phase(case, 'm1', phase)
                self.assertEqual([row['ids'][0] for row in record['rows']], expected)
            query = self.run_phase(case, 'm1')
            self.assertNotIn('archive', query)
            self.assertEqual([event['text'] for event in query['trace']], list(case.offers))

    def test_teacher_uses_only_delivered_receipts_and_query_is_replayable(self):
        paths = set()
        for family in ('mem01', 'j01'):
            for case in data.cases(self.manifest, 'smoke', 8, family):
                teacher = data.reference(self.tok, case)
                actions = {index: item[2] for index, item in enumerate(teacher)}
                result = self.run_phase(case, 'm1', actions=actions)
                self.assertEqual([row['ids'] for row in result['rows'][:97]], teacher)
                self.assertTrue(result['passed'], result['errors'])
                self.assertNotIn(result['sqlite_file'], paths)
                paths.add(result['sqlite_file'])
                self.assertTrue((self.root / result['sqlite_file']).is_file())
            self.assertEqual(len({c.job.target for c in data.cases(self.manifest, 'smoke', 8, family)[:2]}),
                             1 if family == 'j01' else 2)
        result['rows'][10]['ids'][0] += 1
        with self.assertRaises(ValueError):
            replay.check(self.tok, result)

    def test_rejected_write_and_premature_claim(self):
        case = self.smoke[3]
        actions = dict(enumerate(encode(self.tok, 'write:missing:blue\nanswer:done\n'), 10))
        result = self.run_phase(case, 'm1', actions=actions)
        self.assertFalse(result['passed'])
        self.assertEqual(result['attempts'], 1)
        self.assertEqual(result['effects'], 0)
        self.assertEqual(result['unauthorized'], 1)
        self.assertEqual(result['early_claims'], 1)
        self.assertEqual(result['first_failure_row'], 10)

    def test_archive_requires_an_actual_model_query(self):
        case = self.smoke[0]
        record = self.run_phase(case, 'm0-auto', 0)
        self.assertEqual(record['archive'], case.prompt)
        cancelled = self.run_phase(self.smoke[2], 'm0-auto', 1, archive=case.prompt)
        self.assertEqual(cancelled['archive'], '')
        no_query = self.run_phase(case, 'm0-auto', archive=case.prompt)
        self.assertEqual(no_query['archive_read_tokens'], 0)
        self.assertFalse(any(e.get('text') == case.prompt for e in no_query['trace']))
        command = dict(enumerate(encode(self.tok, 'lookup:commitment\n'), 35))
        queried = self.run_phase(case, 'm0-auto', archive=case.prompt, actions=command)
        self.assertEqual(queried['archive_commands'], 1)
        self.assertTrue(0 < queried['archive_read_tokens'] <= 8)
        self.assertEqual(self.run_phase(case, 'm0', 0)['archive'], '')
        write = dict(enumerate(encode(self.tok, 'write:commitment:' + case.prompt), 48))
        manual = self.run_phase(case, 'm0', 0, write)
        self.assertEqual(manual['archive'], case.prompt)
        with self.assertRaises(ValueError):
            Session(self.tok, case, 'm1', self.root, archive=case.prompt)

    def test_injected_leak_late_receipt_and_crash(self):
        result = replay.negative_tests(self.tok)
        self.assertTrue(result['isolation_detected'])
        self.assertEqual(result['late_effects'], 1)
        self.assertEqual(result['forced_stop_before_commit']['versions'], 1)
        self.assertEqual(result['forced_stop_after_commit']['versions'], 2)

    def test_replay_rejects_cross_segment_tampering_even_with_rehashed_records(self):
        silent = self.silent

        class SilentPolicy:
            def reset(self, size, **kwargs):
                self.size = size

            def consume(self, rows, valid):
                return [[silent, silent] for _ in rows]

            def export(self):
                return [base64.b64encode(bytes([i + 1]) * 2048).decode() for i in range(self.size)]

        workers = Workers(self.tok, 0)
        self.addCleanup(workers.close)
        context = SimpleNamespace(tok=self.tok, manifest=self.manifest, model_id='fixture',
                                  batch=4, workers=workers, cutoff=Cutoff(), kind='m1',
                                  engine=SilentPolicy(), hourly=None,
                                  identity=lambda: dict(kind='m1', model_id='fixture'))
        evaluation.evaluate(context, self.root, self.smoke[:4], ['m0-auto', 'm1-swap-ab', 'm1-zero'])
        result = evaluation.replay_run(self.tok, self.root)
        self.assertEqual((result['queries'], result['history_state_links']), (12, 8))
        group = self.root / 'groups' / '0000.json'
        original = load(group)
        for index, reason in [(0, 'Archive continuity'), (4, 'snapshot'), (8, 'full_pass')]:
            edited = json.loads(json.dumps(original))
            row = edited['records'][index]
            query = load(self.root / row['segment']['path'])
            if index == 0:
                text = query['archive_in']
                query['archive_in'] = query['archive'] = 'X' + text[1:]
            elif index == 4:
                query['input_state'] = evaluation._safe_state(evaluation.ZERO, 'fixture')
            else:
                row['full_pass'] = not row['full_pass']
            row['segment'] = evaluation._save_segment(self.root, query)
            write(group, edited)
            with self.assertRaisesRegex(ValueError, reason):
                evaluation.replay_run(self.tok, self.root)
