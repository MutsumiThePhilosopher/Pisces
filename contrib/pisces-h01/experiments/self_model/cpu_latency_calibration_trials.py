"""Calibrate on earlier same-scope work, then predict two fixed unseen sizes."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic_ns

from test_background_recovery import setup

from pisces_h01 import soma
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.dynamics_view import present
from pisces_h01.continuity.journal import parents, replay

from .cpu_throughput_trials import batch, separate_cores
from .replay import ResearchFixture, config, write
from .score_cgroup_cpu import CEILING, QUOTA

PLAN = json.loads(Path(__file__).with_name('cpu-latency-calibration-protocol.json').read_text())


def make_forecasts(width, operations, calibration):
    fraction = operations / PLAN['calibration_operations_per_worker']
    one = calibration[1] * fraction
    return dict(width_calibrated=calibration[width]*fraction, fixed_one_cpu=one,
                linear_ceiling=one/width, swapped_width_calibration=calibration[3-width]*fraction)


class CpuLatencyCalibrationTrials(ResearchFixture):
    def test_calibrate_then_predict(self):
        asyncio.run(asyncio.wait_for(self.exercise(), timeout=65))

    async def exercise(self):
        allowed = os.sched_getaffinity(0)
        chosen = separate_cores(allowed)
        if len(chosen) < 2:
            self.skipTest('requires two permitted physical cores')
        quota = soma.host_readings()[QUOTA].get('value')
        if quota is None or quota < 2000:
            self.skipTest('requires a visible quota of at least two CPUs')
        cfg = replace(config('full')['scheduling'], self_lab=False)
        async with self.environment('full', scheduling=cfg) as (journal, thread, gate, provider):
            setup(journal, thread)
            owner = journal.boot, journal.epoch, journal.grant
            permits = gate.ledger.remaining()
            calibration, estimates = [], []
            try:
                for width in PLAN['calibration_order']:
                    mask = set(chosen[:width])
                    os.sched_setaffinity(0, mask)
                    work = batch(mask, PLAN['calibration_operations_per_worker'])
                    calibration.append(dict(width=width, work=work))
                rates = {w:median(r['work']['end_ns'] - r['work']['start_ns'] for r in calibration if r['width'] == w)
                         for w in (1,2)}
                committed_ns = monotonic_ns()
                for width, operations in PLAN['holdout']:
                    mask = set(chosen[:width])
                    os.sched_setaffinity(0, mask)
                    self.clock.advance(5)
                    with self.open() as runtime:
                        source = soma.sample(runtime, force=True, owner=owner)
                        reading = observed(runtime, owner=owner)
                    self.assertEqual(reading['id'], source)
                    self.assertIsNotNone(gate.dynamics.tick())
                    cursor = journal.get('cursor', gate.dynamics.id, required=True)
                    frame, _ = present(gate, thread, {'synthetic'}, include_self=True)
                    visible = frame['self_snapshot']['resource_readings'][CEILING]
                    model = cursor.data['self_model']['metrics'][CEILING]
                    self.assertEqual(visible['value'], 1000*width)
                    got_width = visible['value'] // 1000
                    values = make_forecasts(got_width, operations, rates)
                    before = monotonic_ns()
                    work = batch(mask, operations)
                    estimates.append(dict(width=width, operations=operations, visible=visible, model_source=model['source'],
                                          source=source, predicted_ns=before, forecasts=values, work=work,
                                          cited=source in parents(journal.events[cursor.ref], journal.detail(cursor.ref))))
            finally:
                os.sched_setaffinity(0, allowed)
            write(dict(calibration=calibration, rates_ns=rates, committed_ns=committed_ns,
                       heldout=estimates, quota=quota, permits_before=permits, permits_after=gate.ledger.remaining(),
                       restored=os.sched_getaffinity(0)==allowed, replay=replay(self.control).checksum()==journal.checksum(),
                       model_calls=len(provider.calls), actions=len(journal.items('action'))))
