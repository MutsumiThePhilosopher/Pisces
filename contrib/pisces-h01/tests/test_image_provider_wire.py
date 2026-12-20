"""Actual adapters with offline stdio and HTTP wire peers."""
import json
from dataclasses import replace

from continuity_fixture import AsyncCase, Provider, invoke
from deep_fixture import HTTP, chat
from test_app_session import Local
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.codex_session import Codex
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


def image_view(outer):
    return json.loads(outer['input'][-1]['content'].split('\n', 1)[1])['image_workspace']


class ProviderWire(AsyncCase):
    def run_pair(self, fn):
        terra = Backend('codex','gpt-offline-terra','codex_ephemeral',4,
                        ('synthetic',),max_output=1024)
        flash = Backend('deepseek','deepseek-flash','text',4,
                        ('synthetic',),max_output=1024)
        self.drive(fn,calls=8,receive=1024,profile=terra,extra=(Provider(flash),),
                   scheduling=Scheduling(image_cognition=True),options=dict(workspace=True))

    def test_signed_evidence_reaches_both_real_adapter_wire_contracts(self):
        async def run(j,t,g,p):
            threads=Threads(j)
            source=threads.open('estuary salinity',delta={'note':'Estuary salinity was observed at dawn.'})
            ref=threads.get(source)[1].ref
            local=Local(self.home)
            local.mode('period')
            g.providers['codex']=Codex(p.profile,local)
            http=HTTP([chat("Returned an interpretation.",opaque='fixture-hidden-provider-text')])
            g.providers['deepseek']=DeepSeek(g.grant.backends['deepseek'],http)
            results={}
            for provider in ('codex','deepseek'):
                work=threads.open('estuary salinity',delta={'goal':'Review estuary salinity'})
                out=await g.submit(replace(invoke(work),preferred_backend=provider))
                self.assertTrue(out.usable,out)
                self.assertEqual(out.receipt.provider,provider)
                row=j.get('unit',out.id,required=True).data
                self.assertIsNotNone(row.get('presented'))
                self.assertEqual(row['accounting'],'known')
                self.assertIn(ref,{r for x in row['manifest']['included'] for r in x.get('refs',())})
                self.assertNotIn('fixture-hidden-provider-text',canonical(row))
                self.assertNotIn('simulated opaque',canonical(row))
                results[provider]=out.receipt.usage
            self.assertFalse(p.calls)
            codex,=local.calls('turn/start')
            deep,=http.calls
            views=(image_view(json.loads(codex['input'][0]['text'])),
                   image_view(json.loads(deep['messages'][-1]['content'])))
            for view in views:
                self.assertTrue(any(card['kind']=='recall' and ref in card['refs'] for card in view),view)
            self.assertEqual(results['codex']['in_tok'],251)
            self.assertEqual(results['deepseek']['in_tok'],142)
            self.assertFalse(g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.run_pair(run)

    def test_unknown_terminal_never_starts_second_provider(self):
        async def run(j,t,g,p):
            http=HTTP([chat('unfinished',terminal=False,include=False)])
            g.providers['deepseek']=DeepSeek(g.grant.backends['deepseek'],http)
            out=await g.submit(replace(invoke(t),preferred_backend='deepseek'))
            self.assertEqual(out.state,'unknown',out)
            self.assertFalse(out.usable)
            self.assertIn(out.id,g.ledger.pending())
            other=Threads(j).open('second work')
            with self.assertRaisesRegex(Rejected,'reconciliation_required'):
                await g.submit(replace(invoke(other),preferred_backend='codex'))
            self.assertEqual(len(http.calls),1)
            self.assertFalse(p.calls)
        self.run_pair(run)
