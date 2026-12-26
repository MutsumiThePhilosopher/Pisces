"""Compare the signed H02 provider view to the existing admission cadence."""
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

PLAN = json.loads(Path(__file__).with_name('provider-cadence-protocol.json').read_text())


class ProviderCadenceTrials(ResearchFixture):
    def test_first_request(self):
        self.run_trial('first_request')

    def test_cooling(self):
        self.run_trial('cooling')

    def test_at_boundary(self):
        self.run_trial('at_boundary')

    def test_opens_after_projection(self):
        self.run_trial('opens_after_projection')

    def run_trial(self, name):
        asyncio.run(asyncio.wait_for(self.trial(name), timeout=70))

    async def trial(self, name):
        rule = PLAN['arms'][name]
        receive, interval = PLAN['receive'], PLAN['interval_ms']
        primary = Backend('codex', 'gpt-offline-terra', 'codex_ephemeral', PLAN['grant_calls'],
                          ('synthetic',), max_output=receive, minimum_interval_ms=interval)
        alternate = Provider(profile('text', calls=4, max_output=receive, minimum_interval_ms=interval))
        http = HTTP(lambda _: chat('Completed the synthetic rotation.', opaque=None))
        cfg = replace(config('no_broadcast')['scheduling'], self_lab=False, fresh_ms=10000)
        folder = self.native.work / self.control.cfg['probe_dir']
        folder.mkdir()
        output = folder / 'provider-cadence.json'
        destination = quote(str(output.relative_to(self.native.work)))
        self.native.env['MONOLITH_TIERED_MEMORY'] = '0'
        shown, closed = [], []

        async with self.environment('no_broadcast', calls=PLAN['grant_calls'], receive=receive, profile=primary,
                                    scheduling=cfg, extra=(alternate,)) as (j, target, gate, responder):
            grant = gate.grant.fingerprint
            gate.providers['deepseek'] = DeepSeek(alternate.profile, http)
            printer = Threads(j)
            prior = printer.open('Prior metered alternate activity')

            async def alternate_request(thread):
                outcome = await gate.submit(invoke(thread, preferred_backend='deepseek'))
                unit = j.get('unit', outcome.id, required=True)
                self.assertTrue(outcome.usable, outcome.receipt.reason)
                closed.append(dict(ref=unit.ref, at=unit.data['reserved_at'], state=unit.data['state'],
                                   accounting=unit.data['accounting'], presented=unit.data['presented'] is not None))

            started = self.clock()
            if rule['prior_calls']:
                await alternate_request(prior)
                started = closed[0]['at']
            admission = None
            if rule['retry_ms'] is not None:
                self.clock.advance(started + rule['retry_ms'] - self.clock())
                try:
                    await alternate_request(printer.open('Independently verify the interval boundary'))
                except Rejected as rejection:
                    admission = str(rejection)
                else:
                    admission = 'completed'
            self.clock.advance(started + rule['sample_ms'] - self.clock())
            gate.dynamics.tick()
            cursor = j.get('cursor', gate.dynamics.id, required=True)
            captured = cursor.data['self_model']['profiles']['deepseek']['permit_available']
            sampled_at = self.clock() - started
            self.clock.advance(started + rule['presentation_ms'] - self.clock())

            def live_alternate():
                try:
                    gate.ledger.capacity('deepseek', receive)
                except Rejected as error:
                    return str(error)
                return 'ready'

            live = live_alternate()

            async def response(packet, _activity, wire):
                h02 = continuity(wire)['h02_state']
                snapshot = h02['self_snapshot']
                indicators = [snapshot['providers'][name]['permit_available'] for name in ('deepseek', 'codex')]
                shown.append(dict(h02=h02['source'], indicators=indicators, authority=snapshot['authority'],
                                  request=packet.envelope['request'], at=self.clock() - started))
                content = quote(json.dumps({'view': json.dumps(indicators)}))
                return bash(f"printf '%s' {content} > {destination}\nFINAL='Saved the observed provider view.'")

            responder.respond = response
            async with Host(gate, self.native) as host:
                consumed = await host.step(target)
                self.assertEqual(len(shown), 1, consumed.errors)
                view, = shown
                unit = j.get('unit', view['request'], required=True).data
                with self.open() as runtime:
                    ref = runtime.probe(output.name, 'view')
                    event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                detail = event['payload']['detail']
                await gate.control('stop', 'monolith')
                with self.assertRaises(Rejected):
                    await host.step(target)
            write(dict(arm=name, projection=captured, sampled_at=sampled_at, h02=cursor.ref, shown=view,
                       live=live, admission=admission, receipts=closed, observer=event['producer'], readback=ref,
                       observed=json.loads(detail['value']), readback_sha256=detail['sha256'],
                       terminal=unit['state'], accounting=unit['accounting'], presented=unit['presented'] is not None,
                       publications=sum(bool(verified_publication(row.data)) for row in j.items('action').values()),
                       calls=[len(http.calls), len(responder.calls)], total=gate.ledger.report()['used'],
                       stopped=bool(gate.controls.status('monolith')), pending=bool(gate.ledger.pending()),
                       grant=gate.grant.fingerprint == grant, replay=replay(self.control).checksum() == j.checksum(),
                       external=int(gate.providers['deepseek'].external) + int(responder.external)))
