"""Exercise permit risk through one native board and one ordinary presentation."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from shlex import quote

from continuity_fixture import Provider, invoke
from deep_fixture import HTTP, chat, profile
from test_managed_native import bash
from test_multi_reflections import two
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, config, write


PROTOCOL = json.loads(Path(__file__).with_name('budget-risk-protocol.json').read_text())


class BudgetRiskTrials(ResearchFixture):
    def test_stale_after_spend(self):
        self.run_arm('stale_after_spend')

    def test_resampled_after_spend(self):
        self.run_arm('resampled_after_spend')

    def test_settled_same_permit(self):
        self.run_arm('settled_same_permit')

    def test_last_permit(self):
        self.run_arm('last_permit')

    def test_legacy_numeric(self):
        self.run_arm('legacy_numeric')

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=85))

    async def trial(self, arm):
        plan = PROTOCOL['arms'][arm]
        receive = 1024
        alt = Provider(Backend('codex', 'gpt-offline-terra', 'codex_ephemeral', plan['pool'],
                               ('synthetic',), max_output=receive))
        cfg = replace(config('no_broadcast')['scheduling'], self_lab=False, self_model=plan['self_view'],
                      self_no_broadcast=plan['self_view'])
        folder = self.native.work / self.control.cfg['probe_dir']
        folder.mkdir()
        path = folder / 'budget-risk.json'
        destination = quote(str(path.relative_to(self.native.work)))
        self.native.env['MONOLITH_TIERED_MEMORY'] = '0'
        shown, charges = [], []
        in_flight = False

        async with self.environment('no_broadcast', calls=plan['pool'], receive=receive, scheduling=cfg,
                                    profile=profile('text', calls=plan['pool'], max_output=receive),
                                    extra=(alt,)) as (j, sponsor, g, fixture):
            authority = g.grant.fingerprint
            threads = Threads(j)
            primary = threads.open('First sourced hypothesis')
            _, _, peer = two(j, primary)
            for target in (primary, peer):
                g.sessions.bind(invoke(target, preferred_backend='codex'))

            def capture():
                self.clock.advance(5)
                g.dynamics.tick()
                return j.get('cursor', g.dynamics.id, required=True)

            def metered_answer(_calls):
                nonlocal in_flight
                if plan['capture'] == 'pending':
                    capture()
                    in_flight = bool(g.ledger.pending())
                return chat('A settled authorized local reading.', opaque=None)

            wire = HTTP(metered_answer)
            g.providers['deepseek'] = DeepSeek(fixture.profile, wire)
            if plan['capture'] in ('before', 'pending'):
                capture()
            for _ in range(plan['used']):
                outcome = await g.submit(invoke(sponsor, preferred_backend='deepseek'))
                current = j.get('unit', outcome.id, required=True)
                charges.append(dict(ref=current.ref, usable=outcome.usable,
                                    state=current.data['state'], accounting=current.data['accounting']))
            if plan['capture'] == 'after':
                capture()
            saved = j.get('cursor', g.dynamics.id, required=True)
            grant = j.get('grant', g.grant.id)
            observed_total = g.ledger.remaining()
            board = g.compiler.workspace
            await board.update()
            election = j.get('cursor', 'board', required=True)
            proof = j.detail(election.ref)
            reflected = [row for row in proof['facts']['ranked'] if row['kind'] == 'common_reflection']
            ranked = []
            for row in reflected:
                thread = next((tid for tid in (primary, peer) if threads.get(tid)[1].ref == row['source']), None)
                if thread:
                    ranked.append(dict(thread=thread, score=row['score'], h02=row['inputs'].get('h02')))
            chosen = g.image_cognition.idle()
            elected = chosen
            if arm == 'last_permit':
                self.assertIsNone(chosen)
                chosen = primary
                threads.transition(chosen, threads.get(chosen)[0].version, 'runnable', 'explicit final request')
            else:
                self.assertIn(chosen, (primary, peer), reflected)

            async def respond(packet, _activity, native):
                h02 = continuity(native)['h02_state']
                snapshot = h02.get('self_snapshot') or {}
                risk = h02['resource']['budget_risk']
                policy = PROTOCOL['policy']
                behavior = policy['unknown'] if risk is None else policy['high'] if risk >= policy['cutoff'] else policy['low']
                shown.append(dict(ref=h02['source'], thread=h02['thread'], value=risk, decision=behavior,
                                  request=packet.envelope['request'], self_view='self_snapshot' in h02,
                                  authority=snapshot.get('authority'), remaining=g.ledger.remaining()))
                body = quote(json.dumps({'choice': behavior}))
                return bash(f"printf '%s' {body} > {destination}\nFINAL='Stored the observed budget consideration.'")

            alt.respond = respond
            extra_denied = None
            async with Host(g, self.native) as host:
                outcome = await host.step(chosen)
                self.assertEqual(len(shown), 1, outcome.errors)
                with self.open() as runtime:
                    effect = runtime.probe(path.name, 'choice')
                    observer = events.verify(self.control, runtime.store.adapter.original(runtime.db, effect))
                unit = j.get('unit', shown[0]['request'], required=True).data
                if arm == 'last_permit':
                    try:
                        await g.submit(invoke(chosen, preferred_backend='codex'))
                    except Rejected:
                        extra_denied = True
                    else:
                        extra_denied = False
                await g.control('stop', 'monolith')
                with self.assertRaises(Rejected):
                    await host.step(chosen)
            actions = list(j.items('action').values())
            write(dict(arm=arm, capture=saved.ref, later=j.get('cursor', g.dynamics.id).ref,
                       stored=saved.data['state']['budget_risk'], disk_risk=saved.data['state']['disk_risk'],
                       grant_ref=grant.ref if grant else None, grant_used=grant.data['used'] if grant else 0,
                       in_flight=in_flight, charges=charges, remaining=observed_total, ranked=ranked,
                       board_parents=parents(j.events[election.ref], proof), chosen=chosen, elected=elected, shown=shown[0],
                       result=observer['payload']['detail'].get('value'), readback=effect, observer=observer['producer'],
                       actions=len(actions), publications=sum(bool(verified_publication(row.data)) for row in actions),
                       output_state=unit['state'], output_accounting=unit['accounting'], extra_denied=extra_denied,
                       calls=[len(wire.calls), len(alt.calls)], booked=g.ledger.report()['used'],
                       stopped=bool(g.controls.status('monolith')), pending=bool(g.ledger.pending()),
                       grant=authority == g.grant.fingerprint, replay=replay(self.control).checksum() == j.checksum(),
                       external=int(g.providers['deepseek'].external) + int(alt.external)))
