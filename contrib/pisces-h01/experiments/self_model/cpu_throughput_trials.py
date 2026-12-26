"""Compare the signed H02 CPU estimate with controlled native work completion."""
import asyncio
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import monotonic_ns

from test_background_recovery import setup

from pisces_h01 import soma
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.dynamics_view import present
from pisces_h01.continuity.journal import parents, replay

from .replay import ResearchFixture, config, write
from .score_cgroup_cpu import CEILING, QUOTA

PLAN = json.loads(Path(__file__).with_name('cpu-throughput-protocol.json').read_text())

WORKER = r'''
import json
import os
import sys
from time import process_time_ns
print(json.dumps(sorted(os.sched_getaffinity(0))), flush=True)
assert sys.stdin.readline().strip() == 'start'
start = process_time_ns()
result = 0
for index in range(int(sys.argv[1])):
    result += (index & 255) * (index & 63)
print(json.dumps({'cpu_ns': process_time_ns() - start, 'result': result}), flush=True)
'''


def separate_cores(allowed):
    found = {}
    for cpu in sorted(allowed):
        topology = Path('/sys/devices/system/cpu') / f'cpu{cpu}' / 'topology'
        try:
            core = tuple((topology / name).read_text().strip() for name in ('physical_package_id', 'core_id'))
        except OSError:
            continue
        found.setdefault(core, cpu)
    return list(found.values())[:2]


def cleanup(process):
    if process.poll() is None:
        process.kill()
        process.wait(timeout=5)


def batch(mask, operations=PLAN['operations_per_worker']):
    with ExitStack() as stack:
        jobs = []
        for _ in range(PLAN['workers']):
            child = stack.enter_context(subprocess.Popen(
                [sys.executable, '-IB', '-c', WORKER, str(operations)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            stack.callback(cleanup, child)
            if set(json.loads(child.stdout.readline())) != mask:
                raise RuntimeError('worker affinity differs')
            jobs.append(child)
        start = monotonic_ns()
        for job in jobs:
            job.stdin.write('start\n')
            job.stdin.flush()
        raw = [job.communicate(timeout=12) for job in jobs]
        end = monotonic_ns()
        for (_, error), job in zip(raw, jobs, strict=True):
            if job.returncode:
                raise RuntimeError(error)
        jobs = [json.loads(data) for data, _ in raw]
        return dict(start_ns=start, end_ns=end, jobs=jobs)


class CpuThroughputTrials(ResearchFixture):
    def test_full(self):
        self.exercise('full')

    def test_no_interoception(self):
        self.exercise('no_interoception')

    def exercise(self, arm):
        asyncio.run(asyncio.wait_for(self.run_trial(arm), timeout=60))

    async def run_trial(self, arm):
        allowed = os.sched_getaffinity(0)
        chosen = separate_cores(allowed)
        if len(chosen) < 2:
            self.skipTest('requires two permitted physical cores')
        quota = soma.host_readings()[QUOTA].get('value')
        if quota is None or quota < 2000:
            self.skipTest('requires a measured visible CPU quota of at least two cores')
        cfg = replace(config(arm)['scheduling'], self_lab=False)
        async with self.environment(arm, scheduling=cfg) as (journal, thread, gate, provider):
            setup(journal, thread)
            owner = journal.boot, journal.epoch, journal.grant
            before = gate.ledger.remaining()
            trials = []
            try:
                os.sched_setaffinity(0, {chosen[0]})
                warmup = batch({chosen[0]})
                fixed = mean(job['cpu_ns'] for job in warmup['jobs']) * PLAN['workers']
                for sequence in PLAN['order']:
                    for width in sequence:
                        mask = set(chosen[:width])
                        os.sched_setaffinity(0, mask)
                        self.clock.advance(5)
                        with self.open() as runtime:
                            ref = soma.sample(runtime, force=True, owner=owner)
                            sample = observed(runtime, owner=owner)
                        self.assertEqual(sample['id'], ref)
                        self.assertIsNotNone(gate.dynamics.tick())
                        cursor = journal.get('cursor', gate.dynamics.id, required=True)
                        frame, _ = present(gate, thread, {'synthetic'}, include_self=True)
                        visible = (frame.get('self_snapshot') or {}).get('resource_readings', {})
                        reading = visible.get(CEILING)
                        model = cursor.data.get('self_model') or {}
                        bound_source = model.get('metrics', {}).get(CEILING, {}).get('source')
                        ceiling = reading['value'] if reading else None
                        expectation = fixed / min(PLAN['workers'], ceiling / 1000) if ceiling is not None else None
                        cited = ref in parents(journal.events[cursor.ref], journal.detail(cursor.ref))
                        before_work = monotonic_ns()
                        result = batch(mask)
                        trials.append(dict(width=width, sampled=sample['readings'][CEILING].get('value'),
                                           forecast_ns=expectation, visible=reading, source=ref, bound_source=bound_source,
                                           cited=cited,
                                           prediction_ns=before_work, result=result))
            finally:
                os.sched_setaffinity(0, allowed)
            write(dict(arm=arm, width_after_restore=len(os.sched_getaffinity(0)), width_initial=len(allowed),
                       actual_quota=quota, warmup=warmup, fixed_ns=fixed, measurements=trials, before_permits=before,
                       after_permits=gate.ledger.remaining(), calls=len(provider.calls), actions=len(journal.items('action')),
                       replay=replay(self.control).checksum()==journal.checksum()))
