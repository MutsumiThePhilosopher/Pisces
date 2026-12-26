"""Observe a metered output conflict in an ordinary native presentation."""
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
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, config, write


PROTOCOL = json.loads(Path(__file__).with_name('output-view-protocol.json').read_text())


def values(card):
    if card is None:
        return None
    return [card['estimated_output_tokens']['point'], card['recent_output_tokens']]


class OutputViewTrials(ResearchFixture):
    def test_steady(self):
        self.run_arm('steady')

    def test_rebound(self):
        self.run_arm('rebound')

    def test_same_need_changed(self):
        self.run_arm('same_need_changed')

    def test_refreshed(self):
        self.run_arm('refreshed')

    def test_other_lane(self):
        self.run_arm('other_lane')

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=85))

    async def trial(self, arm):
        fixed = PROTOCOL['arms'][arm]
        limit, receive = (PROTOCOL[name] for name in ('calls', 'receive'))
        cfg = replace(config('no_broadcast')['scheduling'], self_lab=False)
        alt = Provider(Backend('codex', 'gpt-offline-terra', 'codex_ephemeral', limit,
                               ('synthetic',), max_output=receive))
        area = self.native.work / self.control.cfg['probe_dir']
        area.mkdir()
        output = area / 'output-view.json'
        relative = quote(str(output.relative_to(self.native.work)))
        self.native.env['MONOLITH_TIERED_MEMORY'] = '0'
        shown, history = [], []
        extra = fixed['extra']
        out_tokens = PROTOCOL['past'] + ([extra] if type(extra) is int else [])
        meter = HTTP([chat('Authorized fixed local sample.', opaque=None, completion=n) for n in out_tokens])

        async with self.environment('no_broadcast', calls=limit, receive=receive, scheduling=cfg,
                                    profile=profile('text', calls=limit, max_output=receive),
                                    extra=(alt,)) as (j, prior, gate, raw):
            grant = gate.grant.fingerprint
            gate.providers['deepseek'] = DeepSeek(raw.profile, meter)
            threads = Threads(j)
            target = threads.open('Report the visible output disagreement',
                                  delta={'note': 'Store the output estimate summary.'})
            gate.sessions.bind(invoke(target, preferred_backend='codex'))

            async def consume(thread, lane):
                outcome = await gate.submit(invoke(thread, preferred_backend=lane))
                row = j.get('unit', outcome.id, required=True)
                facts = row.data
                history.append(dict(ref=row.ref, usable=outcome.usable, state=facts['state'],
                                    accounting=facts['accounting'], provider=facts['provider'],
                                    receive=facts['receive'], output=facts['receipt']['usage']['out_tok'],
                                    seq=j.events[row.ref]['seq']))

            def capture():
                self.clock.advance(5)
                gate.dynamics.tick()
                return j.get('cursor', gate.dynamics.id, required=True)

            for _ in PROTOCOL['past']:
                await consume(prior, 'deepseek')
            starting = capture()
            if type(extra) is int:
                await consume(prior, 'deepseek')
            elif extra == 'codex':
                alternate = threads.open('Independent service use')
                await consume(alternate, 'codex')
            saved = capture() if fixed['refreshed'] else starting
            model = saved.data['self_model']
            primary = model['profiles']['deepseek']
            current_permits = gate.ledger.remaining()

            async def respond(packet, _activity, native):
                h02 = continuity(native)['h02_state']
                actual = h02['self_snapshot']
                conflict = actual.get('output_estimate_conflict')
                pair = values(conflict)
                shown.append(dict(source=h02['source'], request=packet.envelope['request'], data=pair,
                                  upper=conflict['estimated_output_tokens']['upper'] if conflict else None,
                                  authority=actual['authority'], remaining=gate.ledger.remaining()))
                body = quote(json.dumps({'view': json.dumps(pair)}))
                return bash(f"printf '%s' {body} > {relative}\nFINAL='Stored the visible estimate.'")

            alt.respond = respond
            async with Host(gate, self.native) as host:
                finished = await host.step(target)
                self.assertEqual(len(shown), 1, finished.errors)
                unit = j.get('unit', shown[0]['request'], required=True).data
                with self.open() as runtime:
                    ref = runtime.probe(output.name, 'view')
                    event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                await gate.control('stop', 'monolith')
                with self.assertRaises(Rejected):
                    await host.step(target)
            actions = list(j.items('action').values())
            actual = event['payload']['detail']
            write(dict(arm=arm, history=history, start=starting.ref, capture=saved.ref,
                       later=j.get('cursor', gate.dynamics.id).ref, demand=model['demand'],
                       point=primary['output_tokens']['point'], upper=primary['output_tokens']['upper'],
                       latest=primary['latest_comparable_output']['value'],
                       samples=primary['output_tokens']['refs'],
                       h02_parents=parents(j.events[saved.ref], j.detail(saved.ref)),
                       shown=shown[0], observed=json.loads(actual['value']), readback=ref,
                       digest=actual['sha256'], observer=event['producer'], current_permits=current_permits,
                       last=dict(presented=unit.get('presented') is not None, accounting=unit['accounting'],
                                 state=unit['state']),
                       calls=[len(meter.calls), len(alt.calls)], booked=gate.ledger.report()['used'],
                       actions=len(actions), publications=sum(bool(verified_publication(row.data)) for row in actions),
                       stopped=bool(gate.controls.status('monolith')), pending=bool(gate.ledger.pending()),
                       grant=grant == gate.grant.fingerprint, replay=replay(self.control).checksum() == j.checksum(),
                       external=int(gate.providers['deepseek'].external) + int(alt.external)))
