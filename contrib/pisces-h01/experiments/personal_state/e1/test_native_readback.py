from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity.personal_migration import RECEIPT
from pisces_h01.continuity.policy import Grant

from .native_readback import audit_window, effect_count


class NativeReadback(TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        terms = dict(id='00000000-0000-4000-8000-000000000001', until_ms=80000,
                     duration_ms=60000, calls=1, primary='codex', mode='active',
                     profiles=[dict(provider='codex', model='gpt-offline-example', mode='codex_ephemeral',
                                    limit=1, domains=['private'])], purpose='private')
        self.grant = Grant.load(terms)
        path = directory / 'grant.json'
        path.write_text(canonical(terms))
        self.response = dict(response='A test-only conclusion.', tools=[])
        self.response_path = directory / 'response.json'
        self.response_path.write_text(canonical(self.response))
        self.links = dict(presented='wire', terminal='end', grant=str(path), mount='retire',
                          response=str(self.response_path))
        self.archive = 'a' * 64
        self.obs = dict(source='paired.dm', revision=1, occurred=17, phase='final', coverage='complete',
                        content='Synthetic test observation')
        self.frozen = dict(model='gpt-offline-example', current=hashed([self.obs]), withdrawn=True,
                           resources=hashed({k: v for k, v in terms.items() if k not in ('id', 'until_ms')}))
        self.events = []

    def event(self, ref, kind, facts=None, **changes):
        event = dict(event=ref, seq=len(self.events) + 1, ingested=20 + len(self.events),
                     boot='test-boot', epoch=1, grant=self.grant.id, kind=kind)
        data = dict(facts=facts or {}, changes=[dict(collection=kind, id=key, data=value)
                    for kind, rows in changes.items() for key, value in rows.items()])
        self.events.append((event, data))

    def run_window(self, arm='withdrawn', *, stale=False):
        self.event('open', 'runtime.opened', {'policy': {'fingerprint': self.grant.fingerprint}})
        self.event('thread', 'thread.created', thread={'t': dict(topic=None, goal=None, next_action=None)},
                   workset={'t': dict(material={})})
        self.event('received', 'inbox.ingested', inbox={'i': dict(observation=self.obs)})
        unit = dict(thread='t', state='running', policy=self.grant.fingerprint)
        if arm != 'blank':
            mount = dict(schema=RECEIPT, thread='t', fingerprint=self.archive, state='mounted',
                         grant=self.grant.id, epoch=1, generation=1, until=70000)
            self.event('mount', 'workspace.proposed', dict(source='personal_migration'), cursor={'archive': mount})
            if self.frozen['withdrawn']:
                retired = dict(mount, state='retired', retired_mount='mount')
                self.event('retire', 'workspace.proposed', dict(source='personal_migration'),
                           cursor={'archive': retired})
            else:
                self.links['mount'] = 'mount'
        authority = 'mount' if stale else 'some-other-card'
        self.event('publication', 'workspace.proposed', dict(common_publication=dict(content=dict(
            kind='common_care_concern', refs=[authority], data=dict(authority_ref=authority)))))
        self.event('wire', 'input.presented', dict(request='r', inputs=['i']), unit={'r': unit},
                   access={'board.t.care': dict(request='r', ref='publication', state='presented')})
        receipt = dict(model='gpt-offline-example', remote_end=True, harness_end=True,
                       result_hash=hashed([self.response['response'], self.response['tools']]))
        self.event('end', 'compute.terminal', dict(request='r', late=False),
                   unit={'r': dict(unit, state='completed', accounting='known', receipt=receipt)})
        index = {event['event']: (event, data) for event, data in self.events}
        return audit_window(index, self.events, self.links, self.frozen, self.archive, arm=arm)

    def test_native_access_and_withdrawal(self):
        self.assertEqual(self.run_window(), ('r', 8, 1))

    def test_stale_care_access_after_withdrawal_is_rejected(self):
        with self.assertRaisesRegex(Rejected, 'e1_retired_broadcast'):
            self.run_window(stale=True)

    def test_same_ordinary_observation_is_required_in_blank_arm(self):
        self.obs['content'] = 'Different context'
        with self.assertRaisesRegex(Rejected, 'e1_paired_current'):
            self.run_window('blank')

    def test_reject_changed_call_budget(self):
        self.frozen['resources'] = '0' * 64
        with self.assertRaisesRegex(Rejected, 'e1_resource_scope'):
            self.run_window('blank')

    def test_reject_changed_model_result(self):
        self.response_path.write_text(canonical(dict(response='Substituted conclusion', tools=[])))
        with self.assertRaisesRegex(Rejected, 'e1_model_result'):
            self.run_window('blank')

    def test_reject_effect_from_another_request(self):
        self.run_window('blank')
        self.event('action', 'action.terminal', action={'a': dict(request='another', state='finished', rc=0)})
        index = {event['event']: (event, data) for event, data in self.events}
        self.links['effects'] = {'observer-ref': 'action'}
        with self.assertRaisesRegex(Rejected, 'e1_effect_action'):
            effect_count(None, index, self.links, 'r')
