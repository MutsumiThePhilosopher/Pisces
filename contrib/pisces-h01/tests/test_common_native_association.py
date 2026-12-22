"""One common board must admit only validated original native raw pointers."""
from unittest.mock import patch
from continuity_fixture import AsyncCase,Provider,invoke,message
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay,uuid4
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import image_impression_sources
from test_workspace import continuity

class CommonNativeAssociation(AsyncCase):
    def exercise(self,projection=False,capacity=False):
        n=self.native;needle="pelicanarch"
        n.append("thought",source="monolith",content="Earlier "+needle+" concealed evidence")
        source=n.rows("thought")[-1]["step_id"]
        for i in range(16):n.append("thought",source="monolith",content=f"Earlier inventory {i}")
        for i in range(22):n.append("thought",source="monolith",content=f"Different repeated records {i}")
        n.append("thought",source="monolith",content="New question "+needle)
        trigger=n.rows("thought")[-1]["step_id"]
        async def run(j,tid,g,p):
            from pisces_h01.continuity.workspace import optional
            from pisces_h01.continuity.threads import Threads
            board=g.compiler.workspace
            if capacity:
                from test_multi_reflections import two
                a,b,other=two(j,tid)
                tid=Threads(j).open("Current unrelated reader")
                g.dynamics.tick()
                await g.inbox.receive(message(tid,99,"Competing actual sensor"))
            incoming=[];forged=[]

            original=board._collect
            def inspect(*args,**kwargs):
                result=original(*args,**kwargs)
                source_rows=[x for x in result[0] if x["kind"]=="association"]
                incoming.extend(source_rows)
                if source_rows:
                    x=source_rows[0]
                    unknown=uuid4()
                    fake=optional("association",dict(x["_data"],local="traj show "+unknown),
                                  [unknown,trigger],j.clock(),.99)
                    duplicate=dict(x,id=uuid4(),score=.99)
                    forged.extend((fake["id"],duplicate["id"]))
                    return ([*result[0],fake,duplicate],*result[1:])
                return result
            with patch.object(board,"_collect",side_effect=inspect):
                if capacity:
                    # The H02 producer is intentionally inhibited while the
                    # foreground Gateway is admitting work. Exercise the real
                    # single board before dispatch, then actual wire packing.
                    await board.update(reader=tid)
                    pre=j.get("cursor","board")
                    pre_rank=j.detail(pre.ref)["facts"]["ranked"]
                    self.assertEqual(len(pre.data["selected"]),1)
                    self.assertTrue(any(x["kind"]=="common_reflection" for x in pre_rank),pre_rank)
                    self.assertEqual([x["reason"] for x in pre_rank if x["kind"]=="association"],["capacity"])
                    self.assertIsNone(g.image_cognition.idle())
                out=await g.submit(invoke(tid,preferred_backend="codex"))
            self.assertTrue(out.usable,out.receipt.reason)
            self.assertTrue(any(x["refs"]==[source,trigger] for x in incoming),incoming)
            packet,wire=p.calls[-1]
            cards=continuity(wire).get("image_workspace",[])
            raw=[c for c in cards if c["kind"]=="association"]
            selected=j.get("cursor","board")
            ranked=j.detail(selected.ref)["facts"]["ranked"]
            self.assertFalse(set(forged)&{x["id"] for x in ranked})
            self.assertFalse(g.image_cognition.fresh_refs((source,trigger),{"synthetic"}))
            if capacity:
                self.assertFalse(raw)
                self.assertEqual(len(selected.data["selected"]),1)
                self.assertEqual([x["reason"] for x in ranked if x["kind"]=="association"],["capacity"])
                self.assertIsNone(g.image_cognition.idle())
                self.assertFalse(any(c["kind"]=="reflect" for c in cards))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
                return
            self.assertEqual(len(raw),1,dict(candidate_reached_producer=True,cards=cards))
            self.assertEqual(raw[0]["body"]["source_refs"],[source,trigger])
            self.assertEqual(raw[0]["body"]["local"],"traj show "+source)
            self.assertNotIn("concealed evidence",canonical(raw))
            self.assertNotIn(needle,canonical(raw))
            selected=j.get("cursor","board")
            self.assertLessEqual(len(selected.data["selected"]),selected.data["cap"])
            self.assertLessEqual(selected.data["charged"],selected.data["budget"])
            self.assertNotIn(source,image_impression_sources(j,j.get("unit",out.id).data))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),duration=300000,
                   scheduling=Scheduling(image_cognition=True,image_recall=not projection,common_projection=projection,
                                         h02_dynamics=True,background=1 if capacity else 3),
                   options=dict(workspace=True,common_attention=True,multi_reflections=True))

    def test_old_native_pointer_common_board_h02(self):
        self.exercise()

    def test_old_native_pointer_scoped_common_publication(self):
        self.exercise(True)

    def test_raw_pointer_cannot_bypass_h02_common_capacity(self):
        self.exercise(capacity=True)
