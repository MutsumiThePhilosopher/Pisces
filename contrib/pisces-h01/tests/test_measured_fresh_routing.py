import asyncio
from continuity_fixture import AsyncCase,Provider,invoke
from pisces_h01.continuity.journal import replay,uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads

class MeasuredFreshRouting(AsyncCase):
    def test_fast_flash(self): self.exercise('deepseek')
    def test_fast_terra(self): self.exercise('codex')
    def exercise(self,fast):
        async def respond(packet,activity,q):
            n=packet.envelope['provider']
            await asyncio.sleep(.002 if n==fast else 1.5)
            return bound_receipt(packet,'completed',effective=packet.envelope['effort'],activity=uuid4(),
                response='a complete result',usage=dict(in_tok=121,out_tok=58,cached=36),calls=1,retries=0)
        terra=Backend('codex','gpt-offline-terra','codex_ephemeral',12,('synthetic',),max_output=1024)
        flash=Backend('deepseek','deepseek-flash','text',12,('synthetic',),max_output=1024)
        peer=Provider(flash,respond)
        async def run(j,t,g,p):
            ts=Threads(j)
            p.respond=respond
            def fresh(): return ts.open('Same independent test')
            first=await g.submit(invoke(fresh()))
            assert first.usable and j.get('unit',first.id).data['provider']=='codex'
            for i in range(3):
                for n in ('codex','deepseek'):
                    o=await g.submit(invoke(fresh(),preferred_backend=n))
                    assert o.usable
                    u=j.get('unit',o.id).data
                    assert u['routing']['footprint'] and u['routing']['basis']=='explicit'
            next_tid=fresh()
            out=await g.submit(invoke(next_tid))
            assert out.usable
            row=j.get('unit',out.id)
            assert row.data['provider']==fast,row.data.get('routing')
            info=row.data['routing']; assert info['basis']=='elapsed_ms_high_confidence',info
            assert min(v['count'] for v in info['observed'].values())>=3
            for v in info['observed'].values():
                assert v['cache_fraction']==36/121 and v['amount'] is None
                for ref in v['refs']:
                    assert ref in j.events and j.events[ref]['grant']==g.grant.id
            assert len(j.items('unit'))==8 and not g.ledger.pending()
            again=await g.submit(invoke(next_tid)); assert again.usable
            assert j.get('unit',again.id).data['provider']==fast
            assert 'routing' not in j.get('unit',again.id).data
            assert replay(self.control).checksum()==j.checksum()
        self.drive(run,profile=terra,extra=(peer,),calls=24,receive=1024,
            scheduling=Scheduling(image_cognition=True,measured_routing=True),options=dict(workspace=True))
