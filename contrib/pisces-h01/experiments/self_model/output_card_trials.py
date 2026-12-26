"""Distinguish H03 scheduling advice from the figures carried in a native packet."""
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
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import parents, replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.self_model import elected_regulation
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, config, write


PLAN = json.loads(Path(__file__).with_name('output-card-protocol.json').read_text())


def numbers(notice):
    return [notice['estimated_output_tokens']['point'], notice.get('recent_output_tokens')]


class OutputCardTrials(ResearchFixture):
    def test_unchanged(self):
        self.run_arm('unchanged')

    def test_high_changed(self):
        self.run_arm('high_changed')

    def test_drop(self):
        self.run_arm('drop')

    def test_reproject(self):
        self.run_arm('reproject')

    def test_after_presentation(self):
        self.run_arm('after_presentation')

    def test_conflict_changed(self):
        self.run_arm('conflict_changed')

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=85))

    async def trial(self, arm):
        rule = PLAN['arms'][arm]
        cfg = replace(config('full')['scheduling'], self_lab=False, common_projection=rule['scoped'])
        alternate = Provider(Backend('deepseek', 'deepseek-flash', 'text', 2, ('synthetic',),
                                     max_output=PLAN['receive'], roles=('responder',)))
        area = self.native.work / self.control.cfg['probe_dir']
        area.mkdir()
        output = area / 'output-card.json'
        destination = quote(str(output.relative_to(self.native.work)))
        self.native.env['MONOLITH_TIERED_MEMORY'] = '0'
        first = iter(PLAN[rule['history']])
        fourth_requested = False
        old, shown, history = {}, [], []

        async with self.environment('full', calls=PLAN['calls'], receive=PLAN['receive'],
                                    extra=(alternate,), scheduling=cfg) as (j, prior, gate, provider):
            authority = gate.grant.fingerprint
            board = gate.compiler.workspace
            threads = Threads(j)
            target = threads.open('Store the published H03 output estimate',
                                  delta={'note': 'Read back the selected H03 card only.'})

            def capture():
                self.clock.advance(5)
                gate.dynamics.tick()
                return j.get('cursor', gate.dynamics.id, required=True)

            async def respond(packet, _activity, native):
                data = continuity(native)
                if data['thread'] == prior:
                    script = "FINAL='Metered fixed output.'"
                    if fourth_requested:
                        state = capture()
                        await board.update()
                        card = elected_regulation(board)
                        self.assertIsNotNone(card)
                        request = packet.envelope['request']
                        unit = j.get('unit', request, required=True).data
                        old.update(ref=card.ref, cursor=state.ref, source=card.data['content']['refs'][0],
                                   seq=j.events[card.ref]['seq'], request=request, received=bool(unit['presented']),
                                   amounts=numbers(card.data['content']['data']),
                                   need=card.data['content']['data']['need'], left=gate.ledger.remaining())
                        amount = rule['fourth']
                    else:
                        amount = next(first)
                else:
                    cards = [row['body'] for row in data.get('image_workspace', ())
                             if row['kind'] == 'self_regulation' and row['body']['need'] in (
                                 'observed_high_output_cost', 'output_estimate_conflict')]
                    self.assertLessEqual(len(cards), 1)
                    value = numbers(cards[0]) if cards else None
                    shown.append(dict(data=value, sources=cards[0]['source_refs'] if cards else [],
                                      request=packet.envelope['request'], remaining=gate.ledger.remaining()))
                    contents = quote(json.dumps({'view': json.dumps(value)}))
                    script = f"printf '%s' {contents} > {destination}\nFINAL='Stored the H03 view.'"
                    amount = rule['explicit']
                return bound_receipt(packet, 'completed', effective=packet.envelope['effort'], activity=uuid4(),
                                     response=bash(script), usage=dict(in_tok=120, out_tok=amount), retries=0)

            def settled(step):
                ref, = step.units
                unit = j.get('unit', ref, required=True)
                data = unit.data
                return dict(ref=unit.ref, request=ref, received=bool(data['presented']), state=data['state'],
                            accounting=data['accounting'], output=data['receipt']['usage']['out_tok'],
                            seq=j.events[unit.ref]['seq'])

            provider.respond = respond
            async with Host(gate, self.native) as host:
                for _ in PLAN[rule['history']]:
                    history.append(settled(await host.step(prior)))
                    self.clock.advance(5)
                fourth_requested = True
                history.append(settled(await host.step(prior)))
                if rule['refresh']:
                    capture()
                    await board.update()
                cursor = j.get('cursor', gate.dynamics.id, required=True)
                selected = j.get('cursor', 'board', required=True)
                policy = Cognition(host)._optional_regulation()
                decision = policy.ref if policy else None
                available = gate.ledger.remaining()
                step = await host.step(target)
                self.assertEqual(len(shown), 1, step.errors)
                result = settled(step)
                with self.open() as runtime:
                    ref = runtime.probe(output.name, 'view')
                    event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                await gate.control('stop', 'monolith')
                with self.assertRaises(Rejected):
                    await host.step(target)
            structure = j.detail(selected.ref)
            actions = list(j.items('action').values())
            measurement = event['payload']['detail']
            write(dict(arm=arm, old=old, history=history, cursor=cursor.ref, selected=selected.ref, decision=decision,
                       board_parents=parents(j.events[selected.ref], structure), shown=shown, readback=ref,
                       observer=event['producer'], observed=json.loads(measurement.get('value', 'null')),
                       digest=measurement.get('sha256'), reading=measurement, errors=list(step.errors),
                       result=result, remaining=available, actions=len(actions), calls=len(provider.calls),
                       published=sum(bool(verified_publication(a.data)) for a in actions),
                       booked=gate.ledger.report()['used'], stopped=bool(gate.controls.status('monolith')),
                       pending=bool(gate.ledger.pending()), grant=authority == gate.grant.fingerprint,
                       replay=replay(self.control).checksum() == j.checksum(), external=int(provider.external),
                       alternate_calls=len(alternate.calls)))
