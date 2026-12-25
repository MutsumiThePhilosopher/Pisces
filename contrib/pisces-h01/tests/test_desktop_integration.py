"""Actual H01 Gateway/Host/Broker/Journal + real desktop, fake DeepSeek wire only."""
import asyncio, json, pathlib, tempfile, os, sys, time, uuid
from continuity_fixture import AsyncCase,Provider,invoke
from deep_fixture import HTTP, chat, profile
from pisces_h01.codec import canonical, hashed
from pisces_h01.continuity.desktop_bridge import DesktopBridge, Permit, enable_protocol, disable_protocol, KIND
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.deep_wire import definitions
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from test_managed_native import bash
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_workspace import continuity

def call(req):
    return dict(type="function",id=uuid.uuid4().hex,function=dict(name=KIND,arguments=canonical({"request":canonical(req)})))

def payload(calls):
    m=next(x for x in reversed(calls[-1]["messages"]) if x["role"]=="tool")
    return json.loads(m["content"])

class DesktopIntegration(AsyncCase):
    def test_default_tools_unchanged(self):
        self.assertNotIn(KIND,[x["function"]["name"] for x in definitions()])

    def test_sensor_native_inbox_and_scope(self):
        async def run(j,tid,g,p):
            root=pathlib.Path(tempfile.mkdtemp(dir=self.home))
            async with Client(root,[Application("shell",("/bin/bash","--noprofile","--norc","-i"))]) as desk:
                open_=desk.open("shell")
                await asyncio.sleep(.2)
                b=DesktopBridge(g,desk,Permit(g.grant.id,tid,("shell",)),guard=lambda:True,projector=view)
                ids=await b.sample()
                self.assertTrue(ids)
                rows=[j.get("inbox",i,required=True).data["observation"] for i in ids]
                self.assertTrue(all(x["source"]=="desktop.sensor" for x in rows))
                self.assertTrue(all(x["threads"]==[tid] for x in rows))
                self.assertTrue(any(open_ in x["content"] for x in rows))
                self.assertFalse(any("pisces$" in x["content"] for x in rows))
                self.assertEqual(await b.sample(),[])
                await b.stop()
        self.drive(run)

    def test_desktop_observation_competes_in_native_workspace(self):
        async def run(j,tid,g,p):
            root=pathlib.Path(tempfile.mkdtemp(dir=self.home))
            async with Client(root,[Application("shell",("/bin/bash","--noprofile","--norc","-i"))]) as desk:
                window=desk.open("shell")
                await asyncio.sleep(.2)
                bridge=DesktopBridge(g,desk,Permit(g.grant.id,tid,("shell",)),guard=lambda:True,projector=view)
                await bridge.sample()
                # Competing unfinished cognition joins the normal native board.
                other=Threads(j).open("Unfinished investigation",delta={"continuations":["Another concern"]})
                first=await g.submit(invoke(tid,preferred_backend="codex"))
                self.assertTrue(first.usable)
                packet,wire=p.calls[-1]
                cards=continuity(wire).get("image_workspace",[])
                self.assertTrue(any(c["kind"]=="observation" and window in canonical(c) for c in cards),cards)
                self.assertTrue(any(x["kind"]=="image_workspace" for x in packet.manifest["included"]))
                print("DESKTOP_NATIVE_ELECTED",len(cards))
                await bridge.stop()
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),
                   scheduling=Scheduling(image_cognition=True,image_recall=False),
                   options=dict(workspace=True,common_attention=True))

    def test_native_browser_action_and_receipt(self):
        exe=os.environ.get("PISCES_DESKTOP_CHROMIUM")
        if not exe or not pathlib.Path(exe).is_file():
            self.skipTest("operator must supply verified Chromium path")
        async def run(j,tid,g,p):
            async def serve_page(reader,writer):
                try:
                    first=(await reader.readline()).decode(errors="ignore").split()
                    path=first[1] if len(first)>1 else "/"
                    while (await reader.readline()).strip():pass
                    html=('<html><title>Survey</title><h1>Survey</h1><a href="/answer">Public technique</a></html>' if path=="/" else
                          '<html><title>Answer</title><h1>Evidence from browser</h1><script>document.body.append("Unique-JS-4971")</script></html>')
                    body=html.encode()
                    writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()+body)
                    await writer.drain()
                finally:writer.close();await writer.wait_closed()
            server=await asyncio.start_server(serve_page,"127.0.0.1",0)
            url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
            root=pathlib.Path(tempfile.mkdtemp(dir=self.home))
            web=pathlib.Path(__file__).resolve().parents[1]/"experiments/text_desktop/web_tui.py"
            flag={"enabled":True}; views=[]; stages=[]
            enable_protocol()
            try:
                async with Client(root,[Application("web",(sys.executable,str(web),"--url",url,"--chromium",exe,"--screenshot",str(root/"shot.png")))]) as desk:
                    bridge=DesktopBridge(g,desk,Permit(g.grant.id,tid,("web",)),guard=lambda:flag["enabled"],projector=view)
                    async def reply(calls):
                        i=len(calls)-1
                        stages.append(i)
                        self.assertIn(KIND,[t["function"]["name"] for t in calls[-1]["tools"]])
                        if i==0:return chat(tools=[call({"op":"observe"})])
                        raw=payload(calls)
                        self.assertEqual(raw["rc"],0 if i<9 else 125)
                        if i in (1,3,5,7):
                            v=json.loads(raw["stdout"]);views.append(v)
                            base={"generation":v["generation"],"focus_epoch":v["focus_epoch"]}
                            if i==1:
                                return chat(tools=[call(dict(op="open",app="web",**base))])
                            text=canonical(v["screen"]["rows"])
                            if i==3:self.assertIn("Public technique",text)
                            if i==5:self.assertIn("FOCUS: A Public technique",text)
                            if i==7:
                                self.assertIn("Unique-JS-4971",text)
                                # Withdrawal between observation and proposed action.
                                flag["enabled"]=False
                            return chat(tools=[call(dict(op="input",window=v["focus"],
                                    revision=v["screen"]["revision"],key="TAB" if i==3 else "ENTER",
                                    **base))])
                        if i in (2,4,6):
                            await asyncio.sleep(.8)
                            return chat(tools=[call({"op":"observe"})])
                        if i==8:
                            # The withheld input must have a denied result; no action dispatched.
                            self.assertEqual(raw["rc"],125)
                            return chat("Browser observation verified.")
                        self.fail(f"unexpected response {i}: {raw}")
                    # Correctly check revoked request in its own stage.
                    async def serve(calls):
                        if len(calls)>=9:
                            raw=payload(calls)
                            self.assertEqual(raw["rc"],125)
                            self.assertIn("revoked",raw["stderr"])
                            return chat(bash("FINAL='Browser observation verified.'"))
                        return await reply(calls)
                    http=HTTP(serve)
                    g.providers["deepseek"]=DeepSeek(p.profile,http)
                    async with Host(g,self.native,desktop_bridge=bridge) as host:
                        segment=await host.step(tid)
                        if http.failure:raise http.failure
                        print("NATIVE_SEGMENT",segment.finish,segment.code)
                        self.assertEqual((segment.finish,segment.code),("local_final",0),segment)
                        finals=[r["content"] for r in self.native.rows("final") if r["run_id"]==segment.run]
                        self.assertEqual(finals,["Browser observation verified."])
                        self.assertGreaterEqual(len(http.calls),9)
                        rows=[r.data for r in j.items("action").values() if r.data.get("capability")==KIND]
                        self.assertEqual(len(rows),8)
                        self.assertEqual(sum(r["state"]=="failed" for r in rows),1)
                        self.assertEqual(sum(r["state"]=="finished" for r in rows),7)
                        self.assertTrue(any("desktop.sensor"==r.data["observation"]["source"] for r in j.items("inbox").values()))
                        self.assertFalse(g.ledger.pending())
            finally:
                disable_protocol()
                server.close();await server.wait_closed()
        self.drive(run,profile=profile(calls=16),calls=16,options=dict(workspace=True))
