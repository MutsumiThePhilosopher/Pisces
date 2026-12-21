"""Same signed synthetic prehistory cloned into independent causal H02 arms.

The cloned fixtures are disposable counterfactuals, not a second fact source.
Provider wire/receipts are synthetic, not semantic performance.
"""
import asyncio, contextlib, json, shutil, tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from test_grounded_motivation_research import EvidenceMotivation
from test_multi_reflections import two
from continuity_fixture import Provider,invoke
from pisces_h01.codec import canonical,key
from pisces_h01.config import Control
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal,uuid4,replay
from pisces_h01.continuity.policy import Controls
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.dynamics import advance,assimilate
from test_workspace import continuity

class H02Ablations(EvidenceMotivation):
    def test_same_signed_snapshot_five_arms_actual_board_gateway(self):
        async def run():
            cfg=self.options()
            cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True)
            async with self.env(**cfg) as (j,t,g,p):
                ts=Threads(j); board=g.compiler.workspace
                _,_,other=two(j,t)
                def digest(tid): return canonical(dict(target=key("image-idle-wander",tid),value_digest="0"*64))
                a=await self.observe(j,g,t,"synthetic.h02-check","before.a",digest(t))
                b=await self.observe(j,g,other,"synthetic.h02-check","before.b",digest(other))
                initial=g.dynamics.tick()
                with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                    await board.update()
                    winner=g.image_cognition.idle()
                    loser=other if winner==t else t
                    before=a if winner==t else b
                    sid,acquired=self.open_service(j,winner)
                    self.assertTrue((await g.submit(invoke(winner,preferred_backend="codex"))).usable)
                    row,_,_=g.image_cognition._idle_state()
                    after=await self.observe(j,g,winner,"synthetic.h02-check","after.first",digest(winner),(row.ref,before,acquired))
                    g.image_cognition.settle_idle(winner,self.close(j,winner,sid),interrupted=False,
                                       modified=False,completed=True,check_refs=(before,after))
                    ts.transition(winner,ts.get(winner)[0].version,"dormant","quiet")
                    self.clock.advance(122000)
                    _,edges=g.dynamics.graph()
                    events,roots,_=g.dynamics.feedback(initial)
                    self.assertEqual(len(events),1)
                    # Actual verified event happened at initial fixture clock.
                    fed=assimilate(initial,events)
                    fed=replace(fed,nodes=tuple(replace(n,feedback_refs=roots[events[0].seq])
                                    if n.id==events[0].node else n for n in fed.nodes))
                    full=g.dynamics.tick()
                    self.assertIsNotNone(full)
                    no_assoc=replace(advance(fed,122.,()),risk=full.risk,occupancy=full.occupancy)
                    no_feedback=replace(advance(initial,122.,edges),risk=full.risk,occupancy=full.occupancy)
                    frozen=replace(initial,risk=full.risk,occupancy=full.occupancy)
                    basegrant=g.grant
                    self.assertEqual(replay(self.control).checksum(),j.checksum())
            outcomes={}
            with tempfile.TemporaryDirectory() as arms:
                for label,state in (("full",None),("off",None),("frozen",frozen),
                                     ("association_off",no_assoc),("feedback_off",no_feedback)):
                    folder=Path(arms)/label
                    shutil.copytree(self.home,folder)
                    ctrl_dir=folder/"private"
                    binding=ctrl_dir/"binding.json"
                    data=json.loads(binding.read_text())
                    data["identity"]=str(folder/"ids"/self.native.name)
                    binding.write_text(canonical(data))
                    # Rebuild disposable projection, never reuse source inode cache.
                    for cache in (ctrl_dir/"view").glob("projection.sqlite*"): cache.unlink()
                    ctl=Control(ctrl_dir)
                    jj=Journal(ctl,clock=self.clock,monotonic=lambda:self.clock()/1000)
                    grant=replace(basegrant,id=uuid4(),until_ms=self.clock()+600000,duration_ms=600000,
                                  scheduling=replace(basegrant.scheduling,h02_dynamics=label!="off"))
                    providers={p.provider:Provider(p) for p in grant.profiles}
                    with jj.owner("sample",grant.id,domain="synthetic",policy=dict(fingerprint=grant.fingerprint)):
                        async with Gateway(jj,Controls(grant,now=self.clock,monotonic=lambda:self.clock()/1000),
                                    providers,workspace=True,common_attention=True,multi_reflections=True) as gg:
                            board=gg.compiler.workspace
                            if label=="full":
                                self.assertEqual(gg.dynamics.read(),full)
                            cm=patch.object(gg.dynamics,"read",return_value=state) if state is not None else contextlib.nullcontext()
                            with cm,patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                                await board.update()
                                cursor=jj.get("cursor","board")
                                rank=jj.detail(cursor.ref)["facts"]["ranked"]
                                ws={tsid:jj.get("workset",tsid).ref for tsid in (winner,loser)}
                                scores={tid:next(x["score"] for x in rank if x["kind"]=="common_reflection"
                                                  and x["source"]==ref) for tid,ref in ws.items()}
                                elected=gg.image_cognition.idle()
                                self.assertIn(elected,(winner,loser))
                                receipt=await gg.submit(invoke(elected,preferred_backend="codex"))
                                self.assertTrue(receipt.usable)
                                self.assertEqual(len(providers["codex"].calls),1)
                                packet,wire=providers["codex"].calls[0]
                                self.assertEqual(packet.manifest["background_plan"]["sources"],
                                                 gg.image_cognition._idle_state()[1]["active"]["refs"])
                                self.assertTrue(any(c["kind"]=="reflect" for c in continuity(wire)["image_workspace"]))
                                outcomes[label]=dict(winner="repeated" if elected==winner else "other",
                                     repeated=scores[winner],other=scores[loser],actual_wire=True,known_receipt=True,
                                     reasons={tid:next(x["reason"] for x in rank if x["kind"]=="common_reflection" and x["source"]==ref) for tid,ref in ws.items()})
            print("H02_ABLATIONS",json.dumps(outcomes,sort_keys=True))
            self.assertEqual(outcomes["full"]["winner"],"other")
            self.assertLess(outcomes["full"]["repeated"],outcomes["full"]["other"])
            self.assertEqual(outcomes["feedback_off"]["repeated"],outcomes["feedback_off"]["other"])
            self.assertEqual(outcomes["frozen"]["repeated"],outcomes["frozen"]["other"])
            self.assertNotEqual(outcomes["association_off"]["other"],outcomes["full"]["other"])
        asyncio.run(asyncio.wait_for(run(),timeout=240))
