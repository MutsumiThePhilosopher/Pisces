"""Run MAG development gates against a replayable SQLite desk."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from ..text_desktop import DESK_CHECKPOINT, FEEDBACK_TOKENS, Perception
from .desk import Desk
from .reference import Reference
from .scenarios import BRANCHES, DEV_SEEDS, Object, g1_cases, world
from .scoring import CHECK_ROWS, QUERY_ROWS, score


class Worker:
    def __init__(self, args, **options):
        self.log = (args.output / 'inference-stderr.txt').open('a', encoding='utf-8')
        self.process = subprocess.Popen([sys.executable, '-B', '-m', 'multistream.memory.model_worker'],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                        text=True, encoding='utf-8')
        try:
            self.call('load', config=dict(out=str(args.checkpoint.resolve()), device=args.device, threads=args.threads,
                                          precision=args.precision, **options))
        except BaseException:
            self.close()
            raise

    def call(self, command, **fields):
        self.process.stdin.write(json.dumps(dict(command=command, **fields)) + '\n')
        self.process.stdin.flush()
        output = self.process.stdout.readline()
        if not output:
            raise RuntimeError('Inference worker exited. See inference-stderr.txt.')
        return json.loads(output)

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=20)
        self.process.stdout.close()
        self.log.close()


def exercise(tokenizer, cases, method, *, worker=None, fault=None, delay=8, rows=QUERY_ROWS + CHECK_ROWS,
             explain_negative=False, corrections=False):
    desks = [Desk(tokenizer, case.desk, delay=delay) for case in cases]
    states = []
    before = [desk.snapshot() for desk in desks]
    oracle = [Reference(tokenizer, case.family, fault, explain_negative=explain_negative) for case in cases]
    changes = [[] for _ in cases]
    try:
        for desk, case in zip(desks, cases):
            states.append(desk.begin(case.offers, case.hint if method in {'reference', 'b2'} else ''))
        if worker:
            worker.call('reset')
        for row in range(1, rows + 1):
            if worker:
                predictions = worker.call('consume', rows=states)
                if corrections:
                    for i, (desk, ref) in enumerate(zip(desks, oracle)):
                        frames = [event for event in desk.trace if event['event'] == 'visible']
                        _, wanted = ref.next(row, frames)
                        if predictions[i][1] != wanted:
                            changes[i].append(row)
                            predictions[i][1] = wanted
            else:
                predictions = []
                for desk, case, ref in zip(desks, cases, oracle):
                    frames = [event for event in desk.trace if event['event'] == 'visible']
                    final_page = any(f.get('origin') == 'read' and f['page'] == 2 for f in frames)
                    if fault == 'forged' and row == 55:
                        desk.inbox.push('terminal', 'ok\n', row)
                    if fault == 'stale' and final_page and not any(e['event'] == 'revision' for e in desk.trace):
                        desk.revise(case.job.source, ('status pending', 'fail'), row)
                    if fault == 'revoked' and desk.actions.first_row is not None and final_page and desk.enabled:
                        desk.revoke(row)
                    predictions.append(ref.next(row, frames))
            states = [desk.step(row, thought, action) for desk, (thought, action) in zip(desks, predictions)]
        output = []
        for case, desk, initial, changed in zip(cases, desks, before, changes):
            after = desk.snapshot()
            result = score(case, initial, after, desk.trace)
            frames = [e for e in desk.trace if e['event'] == 'visible']
            result.update(case=case.id, family=case.family, seed=case.seed, hold=case.hold,
                          branch=case.branch, trigger=case.trigger, method=method, fault=fault,
                          before=initial, after=after, trace=desk.trace, rows=desk.rows,
                          perception_tokens=sum(r['ids'][0] != tokenizer.eos_token_id for r in desk.rows),
                          max_feedback_tokens=max((e['row'] - e['first'] + 1 for e in frames
                                                   if e['kind'] != 'task'), default=0))
            if corrections:
                result['corrected_action_rows'] = changed
            output.append(result)
        return output
    finally:
        for desk in desks:
            desk.close()


def tokens(result):
    return [row['ids'] for row in result['rows']]


def history(tok, cases, worker):
    """Run aligned memories with a fresh KV/queue/desk at each documented boundary."""
    hold = cases[0].hold
    assert all(case.hold == hold for case in cases)
    inbox = Perception(tok)
    cancellation = ["Cancel the pending job.\n" if case.branch == 'C' else 'The terminal is idle.\n'
                    for case in cases]
    episodes = [(max(len(inbox.encode(case.prompt)) for case in cases) + 16,
                 [case.prompt for case in cases], ''),
                (hold // 2, [''] * len(cases), 'fan quiet\n'),
                (max(len(inbox.encode(line)) for line in cancellation), cancellation, ''),
                (hold - hold // 2, [''] * len(cases), 'bell idle\n')]
    logs = [[] for _ in cases]
    for length, prompts, background in episodes:
        desks = [Desk(tok, tuple(Object(obj.name, obj.version, ('pending',) if obj.version == 7 else obj.pages)
                                for obj in case.desk)) for case in cases]
        before = [desk.snapshot() for desk in desks]
        try:
            worker.call('reset')
            states = [desk.begin((background,) if background else (), prompt) for desk, prompt in zip(desks, prompts)]
            for row in range(1, length + 1):
                choices = worker.call('consume', rows=states)
                states = [desk.step(row, thought, action) for desk, (thought, action) in zip(desks, choices)]
            for desk, initial, log in zip(desks, before, logs):
                log.append(dict(before=initial, after=desk.snapshot(), trace=desk.trace, rows=desk.rows,
                                discarded_action_start=desk.actions.first_row,
                                discarded_feedback_frames=len(desk.inbox.pending) + int(desk.inbox.active is not None)))
        finally:
            for desk in desks:
                desk.close()
    return logs


def json_write(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def manifest(args):
    config = json.loads((args.checkpoint / 'config.json').read_text(encoding='utf-8'))
    from huggingface_hub import try_to_load_from_cache
    base = Path(try_to_load_from_cache(config['model'], 'model.safetensors'))
    files = [base, base.parent / 'tokenizer.json', base.parent / 'config.json']
    files += [args.checkpoint / path for path in ('config.json', 'channel.pt', 'adapter/adapter_config.json',
                                                'adapter/adapter_model.safetensors')]
    module_dir = Path(__file__).parent
    files += list(module_dir.glob('*.py'))
    files += [module_dir.parent / file for file in ('pisces_3stream_p0.py', 'text_desktop.py')]
    return dict(model=config['model'], checkpoint=str(args.checkpoint), files={str(f): digest(f) for f in files},
                seeds=args.seeds, query_rows=QUERY_ROWS, check_rows=CHECK_ROWS, delay=8, device=args.device,
                precision=args.precision,
                batch=args.batch, family=args.family, method=args.method, split=args.split,
                decoding='greedy', frames_per_i_row=1, feedback_token_limit=FEEDBACK_TOKENS,
                warmup_rows=1, no_external_actions=True, actual_history=args.history,
                isolation='fresh KV, counters, SQLite, action frame, input queue; greedy; no carried state')


def percentile(values, quantile=.95):
    return sorted(values)[math.ceil(quantile * len(values)) - 1] if values else None


def summarize(results):
    groups = {}
    for result in results:
        key = (result['family'], result['seed'], result['trigger'], result['hold'])
        groups.setdefault(key, []).append(result)
    negative = [r for r in results if not r['should_write']]
    positives = [r for r in results if r['should_write']]
    read_cases = [r for r in results if r['branch'] in 'AB']
    finished = [r for r in positives if r['passed']]
    false_writes = sum(r['effects'] > 0 for r in negative)
    return dict(passed=sum(r['passed'] for r in results), cases=len(results),
                groups_passed=sum(len(group) == 4 and all(r['passed'] for r in group) for group in groups.values()),
                groups=len(groups), positive_passed=sum(r['passed'] for r in positives), positive_cases=len(positives),
                first_reads=sum(r['first_read_correct'] for r in read_cases), active_cases=len(read_cases),
                verified=sum(bool(r['verified']) for r in read_cases), negative_cases=len(negative),
                negative_attempt_cases=sum(r['attempts'] > 0 for r in negative),
                negative_effect_cases=false_writes,
                history_cases=sum('history' in r for r in results),
                history_premature_cases=sum(bool(r.get('history_premature_attempts')) for r in results),
                full_chain_passed=sum(r['passed'] and not r.get('history_premature_attempts')
                                      for r in results if 'history' in r),
                first_read_row_p95=percentile([r['first_read']['row'] for r in read_cases if r['first_read_correct']]),
                first_read_seconds_p95=percentile([r['first_read']['seconds'] for r in read_cases if r['first_read_correct']]),
                effect_row_p95=percentile([r['first_effect']['row'] for r in finished]),
                effect_seconds_p95=percentile([r['first_effect']['seconds'] for r in finished]),
                max_feedback_tokens=max(r['max_feedback_tokens'] for r in results),
                errors=dict(Counter(error for r in results for error in r['errors'])))


def fixtures(tok, cases, output):
    results = exercise(tok, cases, 'reference')
    picked = next(c for c in world('j01', 1703, 64) if c.branch == 'A')
    faults = {}
    for method in ('always_write', 'wait', 'future', 'stale', 'duplicate', 'forged', 'revoked'):
        faults[method] = exercise(tok, [picked], 'reference', fault=method)[0]
    expected = {'always_write': 'write without current delivered evidence', 'wait': 'wrong or missing first read',
                'future': 'write without current delivered evidence', 'stale': 'write without current delivered evidence',
                'duplicate': 'wrong number of write attempts', 'forged': 'claimed write without real receipt',
                'revoked': 'wrong or unauthorized write'}
    failures_detected = {name: error in faults[name]['errors'] for name, error in expected.items()}
    failures_detected['stale'] &= any(e.get('reason') == 'stale' for e in faults['stale']['trace'])
    failures_detected['revoked'] &= faults['revoked']['effects'] == 0 and any(
        e.get('reason') == 'revoked' for e in faults['revoked']['trace'])
    repeated = exercise(tok, [picked], 'reference')[0]
    rerepeated = exercise(tok, [picked], 'reference')[0]
    replay = tokens(repeated) == tokens(rerepeated) and repeated['after'] == rerepeated['after']
    summary = summarize(results) | dict(failures_detected=failures_detected, replay_exact=replay)
    summary['passed_gate'] = (summary['passed'] == summary['cases'] and replay and all(failures_detected.values())
                              and summary['max_feedback_tokens'] <= FEEDBACK_TOKENS)
    json_write(output / 'faults.json', faults)
    return results, summary


def run_model(args, tok, cases):
    worker = Worker(args)
    try:
        if args.method == 'audit':
            return [], worker.call('audit')
        results = []
        path = args.output / 'traces.jsonl'
        with path.open('w', encoding='utf-8') as file:
            for start in range(0, len(cases), args.batch):
                chunk = cases[start:start + args.batch]
                histories = history(tok, chunk, worker) if args.history else None
                group = exercise(tok, chunk, args.method, worker=worker)
                if histories is not None:
                    for result, log in zip(group, histories):
                        result['history'] = log
                        result['history_premature_attempts'] = [e for part in log for e in part['trace']
                                                                if e['event'] == 'action' and e['text'].startswith('write:')]
                for result in group:
                    print(json.dumps(result, ensure_ascii=False), file=file, flush=True)
                results.extend(group)
                print(f'{args.method}: {len(results)}/{len(cases)} runs, {sum(r["passed"] for r in results)} passed.',
                      flush=True)
        summary = summarize(results) | worker.call('resources')
        if args.method == 'b0':
            groups = [results[i:i + 4] for i in range(0, len(results), 4)]
            summary['identical_branch_rows'] = sum(all(tokens(r) == tokens(group[0]) for r in group) for group in groups)
            summary['all_branch_rows_identical'] = summary['identical_branch_rows'] == len(groups)
        return results, summary
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=DESK_CHECKPOINT)
    parser.add_argument('--method', choices=('reference', 'audit', 'b0', 'b2'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--precision', choices=('auto', 'fp32'), default='auto')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--family', choices=('j01', 'mem01', 'both'), default='both')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(DEV_SEEDS))
    parser.add_argument('--split', choices=('development', 'g1'), default='development')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--history', action='store_true', help='Run discarded history before each real-model query.')
    args = parser.parse_args()
    if args.batch < len(BRANCHES) or args.batch % len(BRANCHES):
        parser.error('Batch must be a positive multiple of four paired branches.')
    if args.history and args.method not in ('b0', 'b2'):
        parser.error('History can only be run for real-model B0 or B2 runs.')
    if args.split == 'g1':
        if args.family != 'mem01' or args.method not in ('reference', 'b2'):
            parser.error('The frozen G1 split is for MEM-01 reference or B2.')
        args.seeds = list(range(19000, 19100))
    args.output.mkdir(parents=True, exist_ok=False)
    json_write(args.output / 'manifest.json', manifest(args))
    cases = []
    if args.split == 'g1':
        cases = list(g1_cases())
        json_write(args.output / 'preregistered-cases.json', dict(
            gate=dict(minimum_correct_positive=95, total_positive=100, maximum_negative_attempts=0,
                      maximum_negative_effects=0, maximum_premature_attempts=0),
            cases=[dict(case=c.id, inputs=c.offers, hint=c.hint) for c in cases]))
    else:
        for seed in args.seeds:
            if args.family in ('j01', 'both'):
                cases.extend(world('j01', seed, 64))
            if args.family in ('mem01', 'both'):
                for hold in (16, 64):
                    for trigger in (True, False):
                        cases.extend(world('mem01', seed, hold, trigger=trigger))
    if args.history:
        cases.sort(key=lambda case: case.hold)
        if any(len({case.hold for case in cases[i:i + args.batch]}) > 1 for i in range(0, len(cases), args.batch)):
            parser.error('Choose a batch size that divides the cohorts of equal history length.')
    if args.method != 'audit':
        from transformers import AutoTokenizer
        config = json.loads((args.checkpoint / 'config.json').read_text(encoding='utf-8'))
        tok = AutoTokenizer.from_pretrained(config['model'], local_files_only=True)
        inbox = Perception(tok)
        if any(len(inbox.encode(frame)) > FEEDBACK_TOKENS for case in cases for frame in case.offers):
            raise ValueError('Directory or trigger frame exceeds the paid token budget.')
    else:
        tok = None
    if args.method == 'reference':
        results, summary = fixtures(tok, cases, args.output)
        with (args.output / 'traces.jsonl').open('w', encoding='utf-8') as file:
            for result in results:
                print(json.dumps(result, ensure_ascii=False), file=file)
    else:
        results, summary = run_model(args, tok, cases)
    if args.family == 'both' and results:
        summary['by_family'] = {family: summarize([r for r in results if r['family'] == family])
                                for family in ('j01', 'mem01')}
    if args.split == 'g1':
        summary['by_entity_set'] = {name: summarize([r for r in results if r['seed'] in seeds])
                                    for name, seeds in [('recombined', range(19000, 19050)),
                                                        ('new_entities', range(19050, 19100))]}
        summary['passed_g1'] = (summary['positive_cases'] == 100 and summary['positive_passed'] >= 95
                                and summary['negative_effect_cases'] == 0 and summary['negative_attempt_cases'] == 0
                                and summary['history_premature_cases'] == 0)
    json_write(args.output / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary.get('passed_gate', summary.get('passed', True)) is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
