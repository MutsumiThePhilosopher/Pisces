"""Freeze ordinary H02 permit views across native reservations and settlements."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from shlex import quote

from continuity_fixture import Provider, invoke
from deep_fixture import HTTP, chat, profile
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, config, write


PROTOCOL = json.loads(Path(__file__).with_name('permit-view-protocol.json').read_text())


def fields(reading, lanes):
    return [reading['value'], lanes['deepseek']['permit_available'], lanes['codex']['permit_available']]


class PermitViewTrials(ResearchFixture):
    def test_last_permit(self):
        self.exercise('last_permit')

    def test_spent_before_compile(self):
        self.exercise('spent_before_compile')

    def test_settled_since_sample(self):
        self.exercise('settled_since_sample')

    def test_resampled_after_spend(self):
        self.exercise('resampled_after_spend')

    def test_unchanged_lane(self):
        self.exercise('unchanged_lane')

    def exercise(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=85))

    async def trial(self, arm):
        rule = PROTOCOL['arms'][arm]
        alt = Provider(Backend('codex', 'gpt-offline-terra', 'codex_ephemeral', rule['pool'],
                               ('synthetic',), max_output=1024))
        cfg = replace(config('no_broadcast')['scheduling'], self_lab=False, fresh_ms=10000)
        folder = self.native.work / self.control.cfg['probe_dir']
        folder.mkdir()
        path = folder / 'permit-view.json'
        destination = quote(str(path.relative_to(self.native.work)))
        self.native.env['MONOLITH_TIERED_MEMORY'] = '0'
        first, snapshot_pending = None, False
        shown = []

        async with self.environment('no_broadcast', calls=rule['pool'], scheduling=cfg,
                                    profile=profile('text', calls=rule['lane'], max_output=1024),
                                    extra=(alt,)) as (j, prior, g, original):
            grant = g.grant.fingerprint
            threads = Threads(j)
            target = threads.open('Record the compute permits visible at first presentation',
                                  delta={'note': 'Store the visible permit readings.'})
            g.sessions.bind(invoke(target, preferred_backend='codex'))

            def sample():
                self.clock.advance(PROTOCOL['projection_ms'])
                g.dynamics.tick()
                return j.get('cursor', g.dynamics.id, required=True)

            def answer(_requests):
                nonlocal snapshot_pending
                if rule['condition'] == 'sample_inside_call':
                    sample()
                    snapshot_pending = bool(g.ledger.pending())
                return chat('Settled preceding authorized work.', opaque=None)

            http = HTTP(answer)
            g.providers['deepseek'] = DeepSeek(original.profile, http)
            if rule['condition'] in ('empty', 'settle_after_sample'):
                sample()
            if rule['condition'] != 'empty':
                completed = await g.submit(invoke(prior, preferred_backend='deepseek'))
                terminal = j.get('unit', completed.id, required=True)
                first = dict(ref=terminal.ref, usable=completed.usable,
                             state=terminal.data['state'], accounting=terminal.data['accounting'])
            if rule['condition'] == 'sample_after_settlement':
                sample()
            cursor = j.get('cursor', g.dynamics.id, required=True)
            state = cursor.data['self_model']
            initial = fields(state['metrics']['permits_remaining'], state['profiles'])
            ledger = g.ledger.report()

            async def respond(packet, _activity, wire):
                h02 = continuity(wire)['h02_state']
                view = h02['self_snapshot']
                measurement = view['resource_readings']['permits_remaining']
                observed = fields(measurement, view['providers'])
                shown.append(dict(source=h02['source'], view=observed, confidence=measurement['confidence'],
                                  authority=view['authority'], request=packet.envelope['request'],
                                  remaining_after_booking=g.ledger.remaining()))
                content = quote(json.dumps({'view': json.dumps(observed)}))
                return bash(f"printf '%s' {content} > {destination}\nFINAL='Stored permit readings.'")

            alt.respond = respond
            async with Host(g, self.native) as host:
                outcome = await host.step(target)
                self.assertEqual(len(shown), 1, outcome.errors)
                with self.open() as runtime:
                    readback = runtime.probe(path.name, 'view')
                    event = events.verify(self.control, runtime.store.adapter.original(runtime.db, readback))
                unit = j.get('unit', shown[0]['request'], required=True).data
                before_stop = dict(accounting=unit['accounting'], state=unit['state'], calls=unit['receipt']['calls'],
                                   remaining=g.ledger.remaining(), h02=j.get('cursor', g.dynamics.id).ref,
                                   presented=unit.get('presented') is not None)
                if arm == 'last_permit':
                    try:
                        await g.submit(invoke(target, preferred_backend='codex'))
                    except Rejected:
                        before_stop['blocked_extra'] = True
                    else:
                        before_stop['blocked_extra'] = False
                await g.control('stop', 'monolith')
                with self.assertRaises(Rejected):
                    await host.step(target)
            actions = list(j.items('action').values())
            reading = event['payload']['detail']
            write(dict(arm=arm, initial=initial, captured=cursor.ref, shown=shown, before_stop=before_stop,
                       ledger=ledger, first=first, snapshot_pending=snapshot_pending,
                       observed=json.loads(reading['value']), readback_hash=reading['sha256'],
                       observer=event['producer'], readback=readback,
                       actions=len(actions), publications=sum(bool(verified_publication(row.data)) for row in actions),
                       calls=[len(http.calls), len(alt.calls)], stopped=bool(g.controls.status('monolith')),
                       pending=bool(g.ledger.pending()), grant=grant == g.grant.fingerprint,
                       replay=replay(self.control).checksum() == j.checksum(),
                       external=int(g.providers['deepseek'].external) + int(alt.external)))
