"""A trusted closed loopback port must be reported without killing the TUI."""
import asyncio, pathlib, tempfile, time, sys, json
from desktop import Application, Desktop
HERE=pathlib.Path(__file__).resolve().parent
async def main():
    srv=await asyncio.start_server(lambda r,w: w.close(),'127.0.0.1',0)
    port=srv.sockets[0].getsockname()[1];srv.close();await srv.wait_closed()
    with tempfile.TemporaryDirectory(prefix='pisces-error-') as tmp:
        async with Desktop(pathlib.Path(tmp),[Application('browser',(sys.executable,str(HERE/'web_tui.py'),'--url',f'http://127.0.0.1:{port}/','--chromium',str(HERE/'chromium-deb/root/usr/lib/chromium/chromium-headless-shell'),'--screenshot',str(pathlib.Path(tmp)/'unused.png')))]) as desk:
            desk.open('browser')
            end=time.monotonic()+16
            while time.monotonic()<end:
                o=desk.observe();t='\n'.join(o['screen']['rows'])
                if 'navigation failed' in t:
                    assert not o['screen']['exited']
                    print(json.dumps({'pass':True,'screen':o['screen']['rows']}));return
                if o['screen']['exited']:break
                await asyncio.sleep(.05)
            raise RuntimeError(repr(o))
if __name__=='__main__':asyncio.run(main())
