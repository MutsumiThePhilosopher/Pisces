"""Current compat/2 boundary witness: released frame does not revoke inner turn.

This is an intentionally negative capability test, not a requirement that a
future negotiated compat/3 worker should generate after a pending drain.
No actual process, provider, credentials or network.
"""
import asyncio
import io
from unittest.mock import patch

from continuity_fixture import AsyncCase,invoke
from native import BASE
from pisces_h01.codec import canonical,parse
from pisces_h01.continuity.providers import compat
from test_terra_drain import Pipe


class InnerProcess:
    """Synchronous, read-only RPC setup responses; turn ACK intentionally lost."""
    def __init__(self):
        self.stdin=io.BytesIO()
        model="gpt-offline-terra"
        frames=[
            dict(id=1,result={}),
            dict(id=2,result=dict(data=[dict(model=model,isDefault=True,hidden=False,
                    supportedReasoningEfforts=[dict(reasoningEffort="max")])])),
            dict(id=3,result=dict(modelProvider="openai",model=model,approvalPolicy="never",
                    thread=dict(id="synthetic",ephemeral=True),
                    sandbox=dict(type="readOnly",networkAccess=False))),
        ]
        self.stdout=io.BytesIO(b"".join((canonical(row)+"\n").encode() for row in frames))
    def __enter__(self):
        return self
    def __exit__(self,*args):
        pass
    def terminate(self):
        pass
    def wait(self,timeout=None):
        return 0


class CurrentBoundary(AsyncCase):
    def test_v2_already_released_frame_cannot_withhold_inner_turn(self):
        async def run(j,t,g,p):
            outer=Pipe()
            inner=InnerProcess()
            provider=compat.Ephemeral(g.grant,{},None)
            provider.command=lambda *args:["synthetic"]
            async def launch(*args,**kwargs):
                return outer
            g.providers["codex"]=provider
            inv=invoke(t)
            inv.native["system"]=(BASE/"thinkers/continuous/shellm.md").read_text().rstrip("\n")
            with patch.object(compat.asyncio,"create_subprocess_exec",launch):
                query=g.enqueue(inv)
                await asyncio.wait_for(outer.ready.wait(),5)
                self.assertEqual(len(outer.writes),1)
                self.assertFalse(g.active.presented)
                frame=parse(outer.writes[0],compat.MAX)
                # The real owner signs drain while the already delegated
                # worker is only about to process its complete input frame.
                await g.drain()
                self.assertTrue(g.draining)
                self.assertFalse(inner.stdin.getvalue())
                notices=[]
                with patch.object(compat.subprocess,"Popen",return_value=inner):
                    compat.serve(frame,"synthetic",dict(CODEX_HOME=str(self.home)),
                                 notices.append,live=False)
                methods=[parse(row)["method"] for row in inner.stdin.getvalue().splitlines()]
                self.assertEqual(methods,["initialize","initialized","model/list","thread/start","turn/start"])
                self.assertEqual([row["op"] for row in notices],["present","terminal"])
                self.assertEqual(notices[-1]["submitted"],1)
                self.assertEqual(notices[-1]["state"],"unknown")
                for row in notices:
                    outer.stdout.feed_data((canonical(row)+"\n").encode())
                outer.stdout.feed_eof()
                outer.returncode=0
                result=await asyncio.wait_for(query,5)
                self.assertEqual(result.state,"unknown")
                self.assertIn(result.id,g.ledger.pending())
                self.assertEqual(j.get("unit",result.id).data["accounting"],"unknown")
        self.drive(run)
