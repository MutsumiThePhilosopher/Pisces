"""Freeze ordinary H02 disk and host measurement presentation on real tmpfs."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
import socket
import time
from unittest.mock import patch

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import budget, events, soma
from pisces_h01.codec import Rejected
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, config, write
from .storage_pressure_trials import LIMITS, filesystem


PROTOCOL = json.loads(Path(__file__).with_name('soma-view-protocol.json').read_text())


class SomaViewTrials(ResearchFixture):
    def test_steady(self):
        self.run_arm('steady')

    def test_expired_before_compile(self):
        self.run_arm('expired_before_compile')

    def test_superseded_before_compile(self):
        self.run_arm('superseded_before_compile')

    def test_resampled_before_compile(self):
        self.run_arm('resampled_before_compile')

    def test_expired_before_send(self):
        self.run_arm('expired_before_send')

    def test_expired_after_send(self):
        self.run_arm('expired_after_send')

    def run_arm(self, arm):
        self.assertEqual({name for _, name in socket.if_nameindex()}, {'lo'})
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=85))

    async def trial(self, arm):
        cfg = replace(config('no_broadcast')['scheduling'], self_lab=False)
        floor = self.control.cfg['disk_floor_bytes']
        validity = 2 * self.control.cfg['sample_interval_seconds'] * 1000
        before = filesystem(self.native.work)
        self.assertEqual((before['kind'], before['capacity']), ('tmpfs', LIMITS['capacity_bytes']))
        area = self.native.work / self.control.cfg['probe_dir']
        area.mkdir()
        output = area / 'resource-view.json'
        destination = quote(str(output.relative_to(self.native.work)))
        self.native.env['MONOLITH_TIERED_MEMORY'] = '0'
        ballast = self.home / 'sample-pressure.bin'
        self.assertEqual(ballast.parent.stat().st_dev, self.native.work.stat().st_dev)
        with ballast.open('xb') as stream:
            os.posix_fallocate(stream.fileno(), 0, LIMITS['allocate_bytes'])
        elapsed = 0
        origin = time.monotonic_ns() // 1_000_000
        compiled, shown = [], []
        normal_reserve = budget.reserve_packet

        def advance(*, expire=False):
            nonlocal elapsed
            elapsed += validity + PROTOCOL['age_margin_ms'] if expire else PROTOCOL['normal_advance_ms']
            self.clock.advance(PROTOCOL['normal_advance_ms'])

        def measure(j):
            with self.open() as runtime:
                owner = j.boot, j.epoch, j.grant
                ref = soma.sample(runtime, owner=owner, force=True)
                stored = observed(runtime, owner=owner)
            readings = stored['readings']
            return dict(ref=ref, wall=stored['ts'], elapsed=readings['sample_elapsed']['value'],
                        disk=readings['free_bytes'], cpu=readings['cpu_affinity'],
                        actual=filesystem(self.native.work)['available'])

        def visible(wire):
            data = continuity(wire)['h02_state']
            state = data['self_snapshot']
            disk = state['resource_readings']['free_bytes']
            cpu = state['resource_readings']['cpu_affinity']
            risk = data['resource']['disk_risk']
            if disk['value'] is None and risk is None and cpu['value'] is None:
                classification = 'unknown'
            elif disk['value'] is not None and risk is not None and cpu['value'] is not None:
                classification = 'low' if disk['value'] <= 4 * floor else 'roomy'
            else:
                classification = 'mixed'
            return dict(classification=classification, disk=disk, cpu=cpu, risk=risk, source=data['source'],
                        permits=state['resource_readings']['permits_remaining']['value'], authority=state['authority'])

        with patch.object(soma, 'monotonic_ms', lambda: origin + elapsed):
            async with self.environment('no_broadcast', calls=8, scheduling=cfg) as (j, _, g, provider):
                grant = g.grant.fingerprint
                thread = Threads(j).open('Classify the presented resource readings',
                                         delta={'note': 'Record the presented classification.'})
                async with Host(g, self.native) as host:
                    origin = time.monotonic_ns() // 1_000_000
                    initial = measure(j)
                    g.dynamics.tick()
                    start = j.get('cursor', g.dynamics.id, required=True)
                    advance(expire=arm == 'expired_before_compile')
                    newer = None
                    if arm in ('superseded_before_compile', 'resampled_before_compile'):
                        ballast.unlink()
                        newer = measure(j)
                    if arm == 'resampled_before_compile':
                        g.dynamics.tick()
                    capture = j.get('cursor', g.dynamics.id, required=True)
                    with self.open() as runtime:
                        eligible = observed(runtime, owner=(j.boot, j.epoch, j.grant))

                    def reserve(directory, controls, packet):
                        ticket = normal_reserve(directory, controls, packet)
                        compiled.append(dict(visible(packet.validate(provider.profile)), request=packet.envelope['request']))
                        if len(compiled) == 1 and arm == 'expired_before_send':
                            advance(expire=True)
                        return ticket

                    async def respond(packet, _activity, wire):
                        shown.append(dict(visible(wire), request=packet.envelope['request']))
                        if arm == 'expired_after_send':
                            advance(expire=True)
                        content = quote(json.dumps({'classification': shown[-1]['classification']}))
                        return bash(f"printf '%s' {content} > {destination}\nFINAL='Recorded the resource view.'")

                    provider.respond = respond
                    with patch.object(budget, 'reserve_packet', reserve):
                        outcome = await host.step(thread)
                        self.assertTrue(compiled, outcome.errors)
                        row = j.get('unit', compiled[0]['request'], required=True)
                        result = dict(transport=len(shown), ref=row.ref, state=row.data['state'],
                                      accounting=row.data['accounting'], calls=row.data['receipt']['calls'],
                                      presented=row.data.get('presented') is not None, reason=row.data['receipt']['reason'])
                        if not shown:
                            await host.step(thread)
                    with self.open() as runtime:
                        ref = runtime.probe(output.name, 'classification')
                        event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    await g.control('stop', 'monolith')
                    with self.assertRaises(Rejected):
                        await host.step(thread)
                actions = list(j.items('action').values())
                write(dict(arm=arm, initial=initial, newer=newer, eligible=eligible['id'] if eligible else None,
                           observed=event['payload']['detail'].get('value'), readback=ref, observer=event['producer'],
                           compiled=compiled, shown=shown, first=result, floor=floor, validity=validity,
                           final_wall=self.clock(), final_elapsed=origin + elapsed, start=start.ref, capture=capture.ref,
                           capture_sample=capture.data['self_model']['sample'],
                           h02_after=j.get('cursor', g.dynamics.id, required=True).ref,
                           capture_parents=parents(j.events[capture.ref], j.detail(capture.ref)),
                           calls=len(provider.calls), booked=g.ledger.report()['used'], actions=len(actions),
                           publications=sum(bool(verified_publication(row.data)) for row in actions),
                           stopped=bool(g.controls.status('monolith')), pending=bool(g.ledger.pending()),
                           grant=grant == g.grant.fingerprint, replay=replay(self.control).checksum() == j.checksum(),
                           external=int(provider.external)))
