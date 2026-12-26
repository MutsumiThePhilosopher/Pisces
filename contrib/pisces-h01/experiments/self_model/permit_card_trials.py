"""Compare H03 permit figures with actual counts at native first presentation."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from shlex import quote

from continuity_fixture import Provider
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.self_model import elected_regulation
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .file_publication_trials import FilePublicationFixture
from .replay import config, write

PLAN = json.loads(Path(__file__).with_name('permit-card-protocol.json').read_text())


def permits(body):
    return [body['observed_remaining'], body['forecast_after_one_admission']]


class PermitCardTrials(FilePublicationFixture):
    def test_full_stable(self):
        self.run_arm('full_stable')

    def test_full_spent(self):
        self.run_arm('full_spent')

    def test_scoped_stable(self):
        self.run_arm('scoped_stable')

    def test_scoped_spent(self):
        self.run_arm('scoped_spent')

    def test_scoped_refreshed(self):
        self.run_arm('scoped_refreshed')

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=90))

    async def trial(self, arm):
        rule = PLAN['arms'][arm]
        scheduling = replace(config('full')['scheduling'], self_lab=False, common_projection=rule['scoped'])
        alternate = Provider(Backend('deepseek', 'deepseek-flash', 'text', 2, ('synthetic',),
                                     max_output=PLAN['receive'], roles=('responder',)))
        destination = quote(str(self.target.relative_to(self.native.work)))
        traffic = PLAN['history'] + ([PLAN['additional']] if rule['spend'] else [])
        amounts = iter(traffic)
        shown = []
        async with self.environment('full', calls=PLAN['calls'], receive=PLAN['receive'],
                                    extra=(alternate,), scheduling=scheduling) as (journal, prior, gate, provider):
            board = gate.compiler.workspace
            authority = gate.grant.fingerprint
            target = Threads(journal).open('Recheck the visible permit count', delta={'note': 'Write the count read back.'})

            async def respond(packet, _activity, wire):
                data = continuity(wire)
                if data['thread'] == target:
                    cards = [row['body'] for row in data.get('image_workspace', ())
                             if row['kind'] == 'self_regulation' and row['body']['need'] == 'observed_high_output_cost']
                    self.assertLessEqual(len(cards), 1)
                    count = permits(cards[0]) if cards else None
                    seen = gate.ledger.remaining()
                    request = packet.envelope['request']
                    unit = journal.get('unit', request, required=True).data
                    shown.append(dict(count=count, remaining=seen, request=request,
                                      sources=cards[0]['source_refs'] if cards else [],
                                      output=cards[0]['estimated_output_tokens']['point'] if cards else None,
                                      presented=bool(unit['presented'])))
                    body = quote(json.dumps({'state': json.dumps(count)}))
                    script = f"printf '%s' {body} > {destination}\nFINAL='Stored the H03 permit count.'"
                    output = PLAN['explicit']
                else:
                    self.assertEqual(data['thread'], prior)
                    script, output = "FINAL='Metered fixed output.'", next(amounts)
                return bound_receipt(packet, 'completed', effective=packet.envelope['effort'], activity=uuid4(),
                                     response=bash(script), usage=dict(in_tok=120, out_tok=output), retries=0)

            async def snapshot():
                self.clock.advance(5)
                await asyncio.to_thread(gate.dynamics.tick)
                await board.update()
                card = elected_regulation(board)
                self.assertIsNotNone(card)
                content = card.data['content']
                return dict(ref=card.ref, source=content['refs'][0], sequence=journal.events[card.ref]['seq'],
                            count=permits(content['data']), output=content['data']['estimated_output_tokens']['point'])

            def settled(step):
                request, = step.units
                row = journal.get('unit', request, required=True)
                unit = row.data
                return dict(request=request, ref=row.ref, sequence=journal.events[row.ref]['seq'],
                            amount=unit['receipt']['usage']['out_tok'], presented=bool(unit['presented']),
                            state=unit['state'], accounting=unit['accounting'])

            provider.respond = respond
            async with Host(gate, self.native) as host:
                history = []
                for _ in PLAN['history']:
                    history.append(settled(await host.step(prior)))
                    self.clock.advance(5)
                start = active = await snapshot()
                if rule['spend']:
                    history.append(settled(await host.step(prior)))
                if rule['refresh']:
                    active = await snapshot()
                decision = Cognition(host)._optional_regulation()
                left = gate.ledger.remaining()
                result = await host.step(target)
                self.assertEqual(len(shown), 1, result.errors)
                finished = settled(result)
                observation = self.observe()
                await gate.control('stop', 'monolith')
                with self.assertRaises(Rejected):
                    await host.step(target)
            action, = result.jobs
            effect = verified_publication(journal.get('action', action, required=True).data)
            count = sum(bool(verified_publication(row.data)) for row in journal.items('action').values())
            write(dict(arm=arm, start=start, active=active, history=history, decision=decision.ref if decision else None,
                       left=left, seen=shown[0], finished=finished, observation=observation, effect=effect,
                       published=count, booked=gate.ledger.report()['used'], pending=bool(gate.ledger.pending()),
                       stopped=bool(gate.controls.status('monolith')), replay=replay(self.control).checksum()==journal.checksum(),
                       authorized=authority == gate.grant.fingerprint, errors=list(result.errors),
                       calls=len(provider.calls), alternate=len(alternate.calls), external=int(provider.external)))
