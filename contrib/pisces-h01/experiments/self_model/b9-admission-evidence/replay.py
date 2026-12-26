import sys
sys.dont_write_bytecode = True
assert sys.flags.dont_write_bytecode

import asyncio
from collections import Counter
from pathlib import Path
import json
import tempfile
from hashlib import sha256

source = Path('/opt/pisces-h01/releases') / sys.argv[1] / 'contrib/pisces-h01'
sys.path.insert(0, str(source))
from sandbox.deep_autonomy import Authority
from pisces_h01.continuity.journal import uuid4


class SimulatedTransportAuthority(Authority):
    async def relay(self, controller, meta, body):
        live_shape = self.live
        self.live = False
        try:
            await super().relay(controller, meta, body)
        finally:
            self.live = live_shape


raw = json.dumps(dict(goal='', local_documents=[], paired_events_oldest_first=[
    dict(sequence=1, source='synthetic', ref='synthetic-1', text='The local shelf holds a synthetic blue catalogue.'),
    dict(sequence=2, source='synthetic', ref='synthetic-2', text='We looked at the index yesterday.')]))
case = dict(raw=raw, sha256=sha256(raw.encode()).hexdigest())
for name, live, cap in [('live_shape', True, 491520), ('dry_equal_cap', False, 491520)]:
    with tempfile.TemporaryDirectory(prefix='pisces-b9-diagnostic-') as folder:
        run = SimulatedTransportAuthority(Path(folder), uuid4(), 120, cap, live=live, b9=case)
        result = asyncio.run(run.run())
        trace = [json.loads(line) for line in run.trace.read_text().splitlines()]
        print(json.dumps(dict(mode=name, phase=result['phase'], proof=result['b9_flash'],
                              events=Counter(row['kind'] for row in trace),
                              service=[row['details'].get('service') for row in trace if row['kind']=='focus.yielded'],
                              receipt_match=run.receipt_report(result['phase']), fixture_responses=len(run.rows),
                              https_workers=0), sort_keys=True), flush=True)
