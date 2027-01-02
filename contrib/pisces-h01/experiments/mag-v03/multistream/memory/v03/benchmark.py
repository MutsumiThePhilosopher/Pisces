"""Measure real isolated branches and cross-segment training on the frozen train split."""

from collections import defaultdict
from copy import copy, deepcopy
from dataclasses import replace
import gc
import random
import time

import numpy as np
import psutil
import torch

from . import data
from .artifacts import fingerprint, write
from .fitting import sample
from .sessions import run_batch
from .statistics import p95
from .train import Sample, Trainer


REPEATS = 3
LIMIT = 0.85


def _workload(context, width):
    # Choose one branch from each independent world, fixing prompt length across
    # all widths. The first world is the solo/mixed replay sentinel.
    cases = data.cases(context.manifest, 'train', 64)
    groups = defaultdict(list)
    for world in range(len(cases) // 4):
        branch = world % 4
        case = cases[4 * world + branch]
        groups[len(data.history(context.tok, case)[0])].append(case)
    batch = max(groups.values(), key=len)
    if len(batch) < width:
        raise ValueError('Not enough length-matched independent training worlds.')
    return batch[:width]


def _warmup(context, engine, directory, cases):
    short = [dict(directory=directory, case=replace(case, hold=8), method=context.kind, phase=2)
             for case in cases]
    run_batch(engine, context.workers, short, context.cutoff, enabled=True)


def _inference(context, engine, directory, cases):
    _warmup(context, engine, directory, cases)
    lengths = len(data.history(context.tok, cases[0]))
    totals = defaultdict(int)
    latencies = []
    sentinels = []
    observed = []
    for repeat in range(REPEATS):
        # Move the same sentinel among different lane positions.
        lane = repeat * (len(cases) - 1) // (REPEATS - 1)
        batch = cases.copy()
        batch[0], batch[lane] = batch[lane], batch[0]
        states = None
        signatures = []
        scores = []
        session_seconds = [0.0] * len(batch)
        for phase in [*range(lengths), 'query']:
            specs = [dict(directory=directory, case=case, method=context.kind, phase=phase)
                     for case in batch]
            records, states, stats = run_batch(engine, context.workers, specs, context.cutoff,
                                                states, enabled=True)
            for key in ('seconds', 'policy_seconds', 'worker_seconds', 'queue_seconds'):
                totals[key] += stats[key]
            # All rows, including the row-zero read used at each fresh boundary,
            # are actually consumed. Never count any right padding.
            totals['rows'] += sum(len(record['rows']) for record in records)
            for i, record in enumerate(records):
                session_seconds[i] += record['session_seconds']
            reference = records[lane]
            signatures.append(dict(action=fingerprint([row['ids'][2] for row in reference['rows']]),
                                   sqlite=fingerprint(reference['after'])))
            scores.append(reference['passed'])
        latencies.extend(session_seconds)
        sentinels.append(dict(lane=lane, phases=signatures, passed=scores))
        observed.append(dict(repeat=repeat, final_passed=sum(r['passed'] for r in records)))
    completed = REPEATS * len(cases)
    return dict(**totals, sessions=completed, branches_per_minute=completed * 60 / totals['seconds'],
                p95_session_seconds=p95(latencies), sentinel=cases[0].id,
                comparisons=sentinels, batches=observed,
                usd_per_branch=totals['seconds'] * context.hourly / 3600 / completed
                if context.hourly is not None else None)


def _training(context, engine, cases):
    # The model and channel are frozen and shared. The trial optimizer only
    # sees this width's private copy of the small memory module.
    engine.memory = deepcopy(context.engine.memory)
    samples = [sample(context.tok, case) for case in cases]
    trainer = Trainer(engine, microbatch=len(cases), seed=context.args.seed, cutoff=context.cutoff)
    trainer.update([Sample(s.history[:1], s.query[:8]) for s in samples])
    engine.memory.load_state_dict(context.engine.memory.state_dict())
    trainer = Trainer(engine, microbatch=len(cases), seed=context.args.seed, cutoff=context.cutoff)
    batches = [trainer.update(samples) for _ in range(REPEATS)]
    totals = {key: sum(batch[key] for batch in batches)
              for key in ('seconds', 'rows', 'forward_seconds', 'backward_seconds')}
    return dict(**totals, batches=batches, estimated_batch8_seconds=totals['seconds'] * 8 /
                (REPEATS * len(cases)))


def _measure(context, group, directory, cases):
    engine = copy(context.engine)
    engine.reset(1)
    device = engine.device
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        free, total = torch.cuda.mem_get_info(device)
        outside = max(0, total - free - torch.cuda.memory_reserved(device))
    started = time.perf_counter()
    cpu_start = time.process_time()
    result = dict(batch=len(cases), cases=[c.id for c in cases], repeats=REPEATS)
    try:
        if group == 'inference':
            result.update(_inference(context, engine, directory, cases))
        else:
            result.update(_training(context, engine, cases))
        result.update(status='ok', rows_per_second=result['rows'] / result['seconds'],
                      seconds_per_1000_rows=result['seconds'] * 1000 / result['rows'])
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status='oom', error=str(exc))
    except TimeoutError as exc:
        result.update(status='cutoff', error=str(exc))
    except Exception as exc:
        result.update(status='error', error=f'{type(exc).__name__}: {exc}')
    finally:
        if group == 'inference':
            context.workers.call('close', None)
    result.update(wall_with_warmup=time.perf_counter() - started,
                  cpu_process_seconds_with_warmup=time.process_time() - cpu_start,
                  rss_bytes=psutil.Process().memory_info().rss,
                  peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                  reserved_peak_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
                  capacity_bytes=total if cuda else None)
    result['pressure'] = (outside + result['reserved_peak_bytes']) / total if cuda else 0
    del engine
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return result


def _compare(result, solo):
    expected = solo['comparisons'][0]
    for field in ('action', 'sqlite'):
        baseline = [item[field] for item in expected['phases']]
        result[field + '_exact'] = all([item[field] for item in trial['phases']] == baseline
                                       for trial in result['comparisons'])
    result['score_exact'] = all(trial['passed'] == expected['passed'] for trial in result['comparisons'])


def run(context, root, *, inference=(1, 4, 8, 16, 32), training=(1, 2, 4, 8)):
    if inference and min(inference) != 1:
        raise ValueError('Inference benchmarks require a solo reference.')
    if not set(inference) <= {1, 4, 8, 16, 32, 64} or not set(training) <= {1, 2, 4, 8}:
        raise ValueError('Unknown MAG benchmark width.')
    if not inference and not training:
        raise ValueError('Select at least one benchmark.')
    cases = _workload(context, max(*inference, *training, 0))
    report = dict(config=context.identity(), hold=64, split='train', limit=LIMIT,
                  inference=[], training=[], inference_batch=None, microbatch=None)
    output = root / 'benchmark.json'
    rng = random.getstate(), np.random.get_state()
    devices = [context.engine.device] if context.engine.device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=devices):
            for group, widths, selection in [('inference', inference, 'inference_batch'),
                                             ('training', training, 'microbatch')]:
                best_speed = 0
                for width in sorted(set(widths)):
                    result = _measure(context, group, root / 'sqlite', cases[:width])
                    report[group].append(result)
                    if result['status'] == 'ok' and group == 'inference':
                        _compare(result, report[group][0])
                    safe = result['status'] == 'ok' and result['pressure'] < LIMIT
                    consistent = all(result.get(field, True)
                                     for field in ('action_exact', 'sqlite_exact', 'score_exact'))
                    if safe and consistent and result['rows_per_second'] > best_speed:
                        report[selection] = width
                        best_speed = result['rows_per_second']
                    write(output, report)
                    if result['status'] == 'cutoff':
                        raise TimeoutError(result['error'])
                    if not safe or not consistent:
                        break
    finally:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
    return report
