"""Test local Chromium JS form and real screenshots through text-desktop PTY."""
import asyncio, json, pathlib, tempfile, time, sys
from desktop import Application, Desktop, KEYS
KEYS["F8"]=b"\x1b[19~"

HERE=pathlib.Path(__file__).resolve().parent
CHROM=HERE/'chromium-deb/root/usr/lib/chromium/chromium-headless-shell'
PAGES={
"/": '<html><title>Browser laboratory</title><h1>Browser laboratory</h1><a href="/interactive">Open interactive page</a></html>',
"/interactive": '''<html><title>Interactive page</title><h1>Interactive page</h1>
<label>Callsign <input name="callsign" aria-label="Callsign"></label>
<button onclick="document.getElementById('response').textContent='Recorded: '+document.querySelector('input').value">Confirm</button>
<p id="response" aria-live="polite">Awaiting response</p><p id="tick">Waiting</p>
<script>setTimeout(()=>{document.getElementById('tick').textContent='JS background event 918'},3000)</script>
<canvas id="chart" width="300" height="120"></canvas><script>const c=document.querySelector('canvas').getContext('2d');c.fillStyle='royalblue';c.fillRect(20,30,230,65);c.fillStyle='white';c.font='24px sans-serif';c.fillText('Visual only',50,70);</script>
</html>'''
}
async def main():
  hits=[]
  async def serve(reader,writer):
    try:
      line=await asyncio.wait_for(reader.readline(),2)
      parts=line.decode(errors='ignore').split(); path=parts[1] if len(parts)>1 else '/'
      for _ in range(60):
        if not (await asyncio.wait_for(reader.readline(),2)).strip():break
      hits.append(path)
      body=PAGES.get(path,'not found').encode()
      status='200 OK' if path in PAGES else '404 Not Found'
      writer.write(f"HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()+body)
      await writer.drain()
    finally: writer.close();await writer.wait_closed()
  server=await asyncio.start_server(serve,'127.0.0.1',0)
  url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
  screenshot=HERE/'evidence/chromium.png'
  screenshot.unlink(missing_ok=True)
  try:
    with tempfile.TemporaryDirectory(prefix='pisces-chrom-') as tmp:
      async with Desktop(pathlib.Path(tmp),[
       Application('web',(sys.executable,str(HERE/'web_tui.py'),'--url',url,'--chromium',str(CHROM),'--screenshot',str(screenshot))),
       Application('terminal',('/bin/bash','--noprofile','--norc','-i'))
       ],event_limit=128) as desk:
        async def wait_for(phrase,timeout=12):
          end=time.monotonic()+timeout
          while time.monotonic()<end:
            obs=desk.observe()
            if phrase in '\n'.join(obs['screen']['rows']):return obs
            if obs['screen']['exited']: raise RuntimeError(repr(obs))
            await asyncio.sleep(.04)
          raise RuntimeError("missing "+phrase+" screen "+repr(obs))
        async def inp(**kw):
          o=desk.observe(); r=desk.input(generation=o['generation'],window=o['focus'],revision=o['screen']['revision'],focus_epoch=o['focus_epoch'],**kw)
          assert r['status']=='sent';await asyncio.sleep(.15)
        def log(step,obs):
          print(json.dumps({'step':step,'screen':obs['screen']['rows']},ensure_ascii=False),flush=True)
        w=desk.open('web')
        log('modern start',await wait_for('Open interactive page'))
        await inp(key='TAB'); await wait_for('FOCUS: A Open interactive page')
        await inp(key='ENTER')
        log('actual navigation',await wait_for('Awaiting response'))
        await inp(key='TAB'); await wait_for('FOCUS: INPUT Callsign')
        await inp(text='Owl')
        await inp(key='TAB'); await wait_for('FOCUS: BUTTON Confirm')
        await inp(key='ENTER');log('JS form result',await wait_for('Recorded: Owl'))
        # Background JS event after switching focus; allow async sensor to observe it.
        desk.open('terminal'); await wait_for('pisces$')
        await asyncio.sleep(3.3)
        assert any(e["kind"]=="screen" and e["window"]==w and any("JS background event 918" in v for v in e["rows"].values()) for e in desk.events)
        desk.switch(w);log('async JS update',await wait_for('JS background event 918'))
        # Capture the real browser's pixels as an optional distinct observation.
        await inp(key='F8'); await wait_for('image captured')
        data=screenshot.read_bytes()
        assert data[:8]==b'\x89PNG\r\n\x1a\n' and len(data)>1000
        print(json.dumps({'pass':True,'requests':hits,'screenshot_bytes':len(data),'browser_sandbox':True}))
  finally: server.close();await server.wait_closed()
if __name__=='__main__':asyncio.run(main())
