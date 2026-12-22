from dataclasses import replace
from unittest.mock import patch
from continuity_fixture import AsyncCase, invoke, message
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.threads import Threads, image_impression_sources
from pisces_h01.continuity import cognition_memory as memory
from test_multi_reflections import settings, two
from test_background_recovery import seal
from test_workspace import continuity

class JointRecallReflection(AsyncCase):
    def test_old_recall_and_two_reflections_one_election(self):
        async def run(j,t,g,p):
            ts=Threads(j)
            cue='xylophane estuary'
            source=ts.open('Old signed evidence',delta={'note':cue+' signed sediment reading.'})
            source_ref=ts.get(source)[1].ref
            ts.transition(source,1,'dormant','saved')
            for i in range(5):
                d=ts.open('Distractor',delta={'note':f'Workshop reading {i}.'})
                ts.transition(d,1,'dormant','saved')
            a,b,other=two(j,t)
            reader=ts.open(cue)
            private=ts.open('Private',delta={'note':cue+' PRIVATE SENTINEL'},domains=('private',))
            private_ref=ts.get(private)[1].ref
            ts.transition(private,1,'dormant','saved')
            assert sum(j.events[w.ref]['seq']>j.events[source_ref]['seq'] for w in j.items('workset').values())>memory.MAX_RECORDS*memory.MAX_PAGES
            g.image_cognition.memory_encoder=lambda texts:[(0.,0.) for _ in texts]
            board=g.compiler.workspace
            cap=1
            def collect(*_): return [],'normal',cap,12000,[],0
            with patch.object(board,'_collect',side_effect=collect):
                await g.inbox.receive(message(a,44,'Competing observation'))
                await board.update()
                ranked=j.detail(j.get('cursor','board').ref)['facts']['ranked']
                assert sum(r['kind']=='common_reflection' for r in ranked)==2,ranked
                assert any(r['kind']=='common_recall' for r in ranked),ranked
                assert g.image_cognition.idle() is None
                assert not p.calls
                cap=8
                await board.update()
                selected=j.get('cursor','board').data['selected']
                kinds=[j.get('workspace',i).data['content']['kind'] for i in selected]
                assert 'common_recall' in kinds and 'common_reflection' in kinds,kinds
                out=await g.submit(invoke(reader,preferred_backend='codex'))
                assert out.usable
                pkt,wire=p.calls[-1]
                cards=[c for c in continuity(wire)['image_workspace'] if c['kind']=='recall']
                assert any(source_ref in {x['ref'] for x in (c['body']['seed'],*c['body']['linked'])} for c in cards),cards
                assert private_ref not in canonical(pkt.manifest)
                assert source_ref in image_impression_sources(j,j.get('unit',out.id).data)
                ts.transition(reader,ts.get(reader)[0].version,'dormant','quiet')
                await board.update()
                elected=g.image_cognition.idle()
                assert elected in {t,other}
                loser=other if elected==t else t
                assert ts.get(loser)[0].data['state']=='dormant'
                reflection=await g.submit(invoke(elected,preferred_backend='codex'))
                assert reflection.usable
                packet,wire=p.calls[-1]
                assert len([c for c in continuity(wire)['image_workspace'] if c['kind']=='reflect'])==1
                assert packet.manifest['background_plan']['sources']==g.image_cognition._idle_state()[1]['active']['refs']
                s=seal(j,elected,'closed')
                g.image_cognition.settle_idle(elected,j.get('service',s).ref,interrupted=False,modified=False,completed=True)
                assert loser in {x[-1].thread for x in g.image_cognition.idle_candidates()}
                ts.revise(source,ts.get(source)[0].version,{'note':'Corrected unrelated finding.'})
                assert not g.valid(pkt.envelope)
                hits=g.image_cognition._memory({'synthetic'},cue,include_intentions=True)
                assert not any(source_ref in {x['ref'] for x in (h['seed'],*h['linked'])} for h in hits)
            assert replay(self.control).checksum()==j.checksum()
        cfg=settings()
        cfg['scheduling']=replace(cfg['scheduling'],image_recall=True)
        with patch.object(memory,'MAX_RECORDS',2): self.drive(run,**cfg)
