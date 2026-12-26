"""Check H02 availability against the separately enforced provider choices."""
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
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, config, write

PLAN = json.loads(Path(__file__).with_name('provider-effort-protocol.json').read_text())


class ProviderEffortTrials(ResearchFixture):
    def test_max_unavailable(self):
        self.run_arm('max_unavailable')

    def test_high_unavailable(self):
        self.run_arm('high_unavailable')

    def test_high_supported(self):
        self.run_arm('high_supported')

    def test_role_unavailable(self):
        self.run_arm('role_unavailable')

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=55))

    async def trial(self, arm):
        rule = PLAN['arms'][arm]
        alt = Provider(profile('text', calls=3, roles=tuple(rule['alternate_roles']),
                               efforts=tuple(rule['alternate_efforts']), max_output=PLAN['receive']))
        http = HTTP([chat('A complete synthetic result.', opaque=None)])
        cfg = replace(config('no_broadcast')['scheduling'], self_lab=False, fresh_ms=10000)
        folder = self.native.work / self.control.cfg['probe_dir']
        folder.mkdir()
        path = folder / 'provider-effort.json'
        destination = quote(str(path.relative_to(self.native.work)))
        self.native.env['MONOLITH_TIERED_MEMORY'] = '0'
        shown = []

        async with self.environment('no_broadcast', calls=PLAN['grant_calls'], receive=PLAN['receive'],
                                    effort=rule['effort'], scheduling=cfg, extra=(alt,)) as (j, target, g, primary):
            g.providers['deepseek'] = DeepSeek(alt.profile, http)
            alternate = Threads(j).open('Verify the independently bound alternate')
            grant = g.grant.fingerprint
            before = g.ledger.report()
            usable, denied, alternate_result = None, None, None
            # The standalone request belongs to the gateway. Once Host takes
            # over its mirror, every native reservation must have a Launch.
            try:
                outcome = await g.submit(invoke(alternate, preferred_backend='deepseek'))
                usable = outcome.usable
                unit = j.get('unit', outcome.id, required=True).data
                alternate_result = dict(provider=unit['provider'], state=unit['state'],
                                        reason=outcome.receipt.reason, accounting=unit['accounting'],
                                        presented=unit.get('presented') is not None)
            except Rejected as rejection:
                denied = str(rejection)
            after = g.ledger.report()
            self.clock.advance(5)
            g.dynamics.tick()
            cursor = j.get('cursor', g.dynamics.id, required=True)
            lane = cursor.data['self_model']['profiles']['deepseek']

            async def respond(packet, _activity, wire):
                h02 = continuity(wire)['h02_state']
                view = h02['self_snapshot']
                available = view['providers']['deepseek']['permit_available']
                shown.append(dict(source=h02['source'], alternate=available,
                                  primary=view['providers']['codex']['permit_available'],
                                  remaining=view['resource_readings']['permits_remaining']['value'],
                                  request=packet.envelope['request']))
                body = quote(json.dumps({'available': available}))
                return bash(f"printf '%s' {body} > {destination}\nFINAL='Saved the scoped permit view.'")

            primary.respond = respond
            async with Host(g, self.native) as host:
                result = await host.step(target)
                self.assertEqual(len(shown), 1, result.errors)
                with self.open() as runtime:
                    ref = runtime.probe(path.name, 'available')
                    observation = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                first = j.get('unit', shown[0]['request'], required=True).data
                await g.control('stop', 'monolith')
                with self.assertRaises(Rejected):
                    await host.step(target)
            actions = list(j.items('action').values())
            detail = observation['payload']['detail']
            write(dict(arm=arm, measured=lane['permit_available'], has_estimate=lane['output_tokens'] is not None,
                       h02=cursor.ref, shown=shown[0], delivered=first.get('presented') is not None,
                       terminal=first['state'], accounting=first['accounting'], readback=ref,
                       observed=detail.get('value'), observed_sha256=detail.get('sha256'),
                       observer=observation['producer'], before=before['used'], after=after['used'],
                       alternate_units=after['providers']['deepseek']['units'], usable=usable, denied=denied,
                       alternate_result=alternate_result,
                       model_calls=[len(primary.calls), len(http.calls)],
                       publications=sum(bool(verified_publication(row.data)) for row in actions),
                       stopped=bool(g.controls.status('monolith')), pending=bool(g.ledger.pending()),
                       immutable_grant=g.grant.fingerprint == grant, replay=replay(self.control).checksum() == j.checksum(),
                       external=int(primary.external) + int(alt.external)))
