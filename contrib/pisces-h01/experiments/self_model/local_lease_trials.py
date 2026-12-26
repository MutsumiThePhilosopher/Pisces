"""Check the modeled capability against the signed local-only compute boundary."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote

from continuity_fixture import Provider, invoke
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events, soma
from pisces_h01.codec import Rejected, millis
from pisces_h01.continuity.journal import Journal, parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.self_model import elected_regulation
from pisces_h01.continuity.stage import verified_publication

from .replay import ResearchFixture, config, write
from .storage_pressure_trials import filesystem

PLAN = json.loads(Path(__file__).with_name('local-lease-protocol.json').read_text())
LANES = ('codex', 'deepseek')


class LocalLeaseTrials(ResearchFixture):
    def test_local(self):
        self.run_arm('local')

    def test_local_pressure(self):
        self.run_arm('local_pressure')

    def test_ordinary(self):
        self.run_arm('ordinary')

    def test_explicit_new_lease(self):
        self.run_arm('explicit_new_lease')

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=60))

    async def trial(self, arm):
        self.clock.t = millis()
        time = dict(now=self.clock, monotonic=lambda: self.clock() / 1000)
        journal = Journal(self.control, clock=self.clock, monotonic=time['monotonic'])
        directory = self.native.work / self.control.cfg['probe_dir']
        directory.mkdir()
        output = directory / 'scope.json'
        self.native.env['MONOLITH_TIERED_MEMORY'] = '0'
        limits = PLAN['limits']
        host = filesystem(directory)
        self.assertEqual((host['kind'], host['capacity']), ('tmpfs', limits['tmpfs_bytes']))
        self.assertEqual(self.control.cfg['disk_floor_bytes'], limits['disk_floor_bytes'])
        recorded, leases, sent = [], [], None

        async def snapshot(gate, label):
            self.clock.advance(PLAN['sample_step_ms'])
            marker = journal.boot, journal.epoch, journal.grant
            measured = filesystem(directory)
            with self.open() as runtime:
                source = soma.sample(runtime, force=True, owner=marker)
                observation = events.verify(self.control, runtime.store.adapter.original(runtime.db, source))
            self.assertIsNotNone(gate.dynamics.tick())
            cursor = journal.get('cursor', gate.dynamics.id, required=True)
            actual = cursor.data['self_model']
            await gate.compiler.workspace.update()
            winner = elected_regulation(gate.compiler.workspace)
            data = winner.data['content']['data'] if winner else None
            row = dict(label=label, available=[actual['profiles'][lane]['permit_available'] for lane in LANES],
                       estimates=[actual['profiles'][lane]['output_tokens'] is not None for lane in LANES],
                       next=actual['next_call_permits'], demand=actual['demand'],
                       nominal=actual['metrics']['permits_remaining']['value'], root=actual['continuity']['identity'],
                       observer=observation['producer'], simulated=observation['payload']['simulated'],
                       source=source, source_signed=source in parents(journal.events[cursor.ref], journal.detail(cursor.ref)),
                       free=actual['metrics']['free_bytes'], filesystem=measured, notice=data,
                       elapsed=cursor.data['state']['elapsed'], h02=cursor.ref, epoch=journal.epoch)
            recorded.append(row)
            return row

        async def local(gate, target):
            await snapshot(gate, 'local')
            errors = []
            for lane in LANES:
                with self.assertRaises(Rejected) as request:
                    await gate.submit(invoke(target, preferred_backend=lane))
                with self.assertRaises(Rejected) as capacity:
                    gate.ledger.capacity(lane)
                errors.append([str(request.exception), str(capacity.exception)])
            if arm == 'local_pressure':
                ballast = self.home / 'local-only-pressure.bin'
                self.assertEqual(ballast.parent.stat().st_dev, directory.stat().st_dev)
                try:
                    with ballast.open('xb') as allocated:
                        os.posix_fallocate(allocated.fileno(), 0, limits['ballast_bytes'])
                    await snapshot(gate, 'pressure')
                finally:
                    ballast.unlink(missing_ok=True)
                await snapshot(gate, 'release')
            cursor = journal.get('cursor', gate.dynamics.id).ref
            await gate.control('pause')
            self.assertIsNone(gate.dynamics.tick())
            self.assertEqual(cursor, journal.get('cursor', gate.dynamics.id).ref)
            return errors

        async def ordinary(gate, target, provider):
            effects = []

            async def respond(packet, activity, wire):
                view = continuity(wire)['h02_state']
                values = [view['self_snapshot']['providers'][lane]['permit_available'] for lane in LANES]
                effects.append(dict(h02=view['source'], values=values, request=packet.envelope['request']))
                body = quote(json.dumps({'value': json.dumps(values)}))
                destination = quote(str(output.relative_to(self.native.work)))
                return bash(f"printf '%s' {body} > {destination}\nFINAL='Saved the signed availability.'")

            provider.respond = respond
            async with Host(gate, self.native) as native:
                before = await snapshot(gate, 'ordinary')
                result = await native.step(target)
                self.assertEqual(len(effects), 1, result.errors)
                effect, = effects
                with self.open() as runtime:
                    ref = runtime.probe(output.name, 'value')
                    event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                detail = event['payload']['detail']
                unit = journal.get('unit', effect['request'], required=True).data
                await gate.control('stop', 'monolith')
                with self.assertRaises(Rejected):
                    await native.step(target)
                return dict(effect, observed=json.loads(detail['value']), readback=ref, observer=event['producer'],
                            sha256=detail['sha256'], matched_cursor=effect['h02'] == before['h02'],
                            terminal=unit['state'], presented=unit['presented'] is not None,
                            accounting=unit['accounting'], remaining=gate.ledger.remaining())

        modes = [True, False] if arm == 'explicit_new_lease' else [arm != 'ordinary']
        for local_only in modes:
            options = config('full')
            alternate, = options['extra']
            options['extra'] = (Provider(replace(alternate.profile, limit=PLAN['permits'])),)
            options.update(calls=PLAN['permits'], scheduling=replace(options['scheduling'], self_lab=False,
                                                                    h02_local_only=local_only))
            async with self.env(journal=journal, clock=time, **options) as (_, target, gate, provider):
                fingerprint = gate.grant.fingerprint
                if local_only:
                    errors = await local(gate, target)
                else:
                    errors, sent = [], await ordinary(gate, target, provider)
                leases.append(dict(local=local_only, grant=journal.grant, epoch=journal.epoch,
                                   immutable=gate.grant.fingerprint == fingerprint,
                                   errors=errors, remaining=gate.ledger.remaining(),
                                   calls=[len(gate.providers[name].calls) for name in LANES],
                                   pending=bool(gate.ledger.pending()), stopped=bool(gate.controls.status('monolith')),
                                   external=sum(int(item.external) for item in gate.providers.values())))
        write(dict(arm=arm, views=recorded, leases=leases, sent=sent,
                   publications=sum(bool(verified_publication(row.data)) for row in journal.items('action').values()),
                   replay=replay(self.control).checksum() == journal.checksum()))
