"""Observe whether a prior monetary advisory survives signed native settlement."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from shlex import quote

from continuity_fixture import Provider
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.tariff import quoted
from pisces_h01.continuity.self_model import elected_regulation
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, config, write

PLAN = json.loads(Path(__file__).with_name('money-card-protocol.json').read_text())


class MoneyCardTrials(ResearchFixture):
    def test_steady_board(self):
        self.run_arm('steady_board')

    def test_steady_projection(self):
        self.run_arm('steady_projection')

    def test_settled_board(self):
        self.run_arm('settled_board')

    def test_settled_projection(self):
        self.run_arm('settled_projection')

    def test_still_tight(self):
        self.run_arm('still_tight')

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=95))

    async def trial(self, arm):
        rule = PLAN['arms'][arm]
        profile = quoted('deepseek-flash', 'tools', PLAN['calls'], cap=1_000_000, max_output=PLAN['receive'])
        peak = profile.price(profile.max_input, PLAN['receive'])
        meter = PLAN['metering']
        first = meter['history']
        charge = profile.price(first['in_tok'], first['out_tok'], first['cached'])
        profile = replace(profile, cost_cap=peak + charge + (3 * charge // 4))
        alternate = Provider(Backend('codex', 'gpt-offline-terra', 'codex_ephemeral', 1, ('synthetic',),
                                     max_output=1024, roles=('responder',)))
        schedule = replace(config('full')['scheduling'], self_lab=False, common_projection=rule['scoped'])
        folder = self.native.work / self.control.cfg['probe_dir']
        folder.mkdir()
        file = folder / 'money-card.json'
        destination = quote(str(file.relative_to(self.native.work)))
        self.native.env['MONOLITH_TIERED_MEMORY'] = '0'
        shown, history = [], []

        async with self.environment('full', calls=PLAN['calls'], receive=PLAN['receive'],
                                    profile=profile, extra=(alternate,), scheduling=schedule) as (j, prior, gate, provider):
            grant = gate.grant.fingerprint
            board = gate.compiler.workspace
            target = Threads(j).open('Publish the independently checked monetary advice view',
                                     delta={'note': 'Write the presented current money margin boolean.'})

            def terminal(step):
                unit, = step.units
                row = j.get('unit', unit, required=True)
                return dict(ref=row.ref, amount=row.data['amount'], usage=row.data['receipt']['usage'],
                            state=row.data['state'], presented=row.data['presented'] is not None,
                            accounting=row.data['accounting'], seq=j.events[row.ref]['seq'])

            async def respond(packet, _activity, wire):
                data = continuity(wire)
                if data['thread'] == prior:
                    usage = meter[rule['second']] if history else first
                    script = "FINAL='Settled synthetic metering.'"
                else:
                    cards = [card['body'] for card in data.get('image_workspace', ())
                             if card['kind'] == 'self_regulation' and card['body']['need'] == 'money_margin']
                    self.assertLessEqual(len(cards), 1)
                    current = j.get('cursor', gate.dynamics.id, required=True)
                    shown.append(dict(visible=bool(cards), sources=cards[0]['source_refs'] if cards else [],
                                      request=packet.envelope['request'], h02=current.ref,
                                      h02_seq=j.events[current.ref]['seq'],
                                      h02_demand=current.data['self_model']['demand']))
                    value = quote(json.dumps({'margin': bool(cards)}))
                    script = f"printf '%s' {value} > {destination}\nFINAL='Saved the observed monetary margin.'"
                    usage = meter['cheap']
                return bound_receipt(packet, 'completed', effective=packet.envelope['effort'], activity=uuid4(),
                                     response=bash(script), usage=usage, retries=0)

            provider.respond = respond
            async with Host(gate, self.native) as host:
                history.append(terminal(await host.step(prior)))
                self.clock.advance(5)
                gate.dynamics.tick()
                await board.update()
                view = j.get('cursor', gate.dynamics.id, required=True)
                election = j.get('cursor', 'board', required=True)
                card = elected_regulation(board)
                self.assertIsNotNone(card)
                old = dict(ref=card.ref, source=card.data['content']['refs'][0], h02=view.ref,
                           election=election.ref, notice=card.data['content']['data'],
                           money=view.data['self_model']['profiles']['deepseek']['money'], seq=j.events[card.ref]['seq'])
                if rule['second']:
                    history.append(terminal(await host.step(prior)))
                still = dict(h02=j.get('cursor', gate.dynamics.id).ref, election=j.get('cursor', 'board').ref)
                ledger = gate.ledger.report()
                result = await host.step(target)
                self.assertEqual(len(shown), 1, result.errors)
                outcome = terminal(result)
                with self.open() as runtime:
                    readback = runtime.probe(file.name, 'margin')
                    event = events.verify(self.control, runtime.store.adapter.original(runtime.db, readback))
                await gate.control('stop', 'monolith')
                with self.assertRaises(Rejected):
                    await host.step(target)
            detail = event['payload']['detail']
            write(dict(arm=arm, old=old, still=still, history=history, ledger=ledger, peak=peak, cap=profile.cost_cap,
                       shown=shown[0], observed=detail['value'], readback=readback, observer=event['producer'],
                       sha256=detail['sha256'], outcome=outcome,
                       publications=sum(bool(verified_publication(a.data)) for a in j.items('action').values()),
                       calls=len(provider.calls), used=gate.ledger.report()['used'], alt_calls=len(alternate.calls),
                       stopped=bool(gate.controls.status('monolith')), pending=bool(gate.ledger.pending()),
                       grant=grant == gate.grant.fingerprint, replay=replay(self.control).checksum() == j.checksum(),
                       external=int(provider.external)))
