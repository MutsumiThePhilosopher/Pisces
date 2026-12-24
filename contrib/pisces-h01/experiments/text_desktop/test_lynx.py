"""Trust-controlled test of the unchanged text desktop against real Lynx."""
import asyncio, json, pathlib, tempfile, time
from desktop import Application, Desktop

HERE=pathlib.Path(__file__).resolve().parent
LYNX=HERE/'lynx-deb/root/usr/bin/lynx'
PAGES={
 "/": "<html><title>Text Web Study</title><h1>Text Web Study</h1><p>Open the reference page.</p><a href='/reference'>Reference link</a><p><a href='/js'>Dynamic page</a></p></html>",
 "/reference": "<html><title>Reference</title><h1>Reference result</h1><p>Unique observed code: FISH-473.</p><a href='/'>Return to index</a></html>",
 "/js": "<html><title>Modern page</title><h1>Static heading</h1><div id='dyn'></div><script>document.getElementById('dyn').textContent='JS-ONLY-927';</script></html>"
}

async def main():
  hits=[]
  async def serve(reader, writer):
    try:
      first=await asyncio.wait_for(reader.readline(),2)
      parts=first.decode(errors='ignore').split()
      path=parts[1] if len(parts)>1 else '/'
      for _ in range(60):
        line=await asyncio.wait_for(reader.readline(),2)
        if not line.strip(): break
      hits.append(path)
      body=PAGES.get(path,'not found').encode()
      status='200 OK' if path in PAGES else '404 Not Found'
      writer.write(f"HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()+body)
      await writer.drain()
    finally:
      writer.close()
      await writer.wait_closed()
  server=await asyncio.start_server(serve,'127.0.0.1',0)
  url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
  try:
    with tempfile.TemporaryDirectory(prefix='pisces-lynx-') as tmp:
      async with Desktop(pathlib.Path(tmp),[
       Application('browser',(str(LYNX),'-cfg=/dev/null','-lss=/dev/null','-noreferer','-restrictions=exec,download',url)),
       Application('terminal',('/bin/bash','--noprofile','--norc','-i'))
      ]) as desk:
        async def wait_for(phrase):
          end=time.monotonic()+8
          while time.monotonic()<end:
            obs=desk.observe()
            if phrase in '\n'.join(obs['screen']['rows']): return obs
            await asyncio.sleep(.04)
          raise RuntimeError("missing "+phrase+" screen "+repr(obs))
        async def key(k):
          o=desk.observe()
          result=desk.input(generation=o['generation'],window=o['focus'],revision=o['screen']['revision'],focus_epoch=o['focus_epoch'],key=k)
          assert result['status']=='sent'
          await asyncio.sleep(.15)
        def log(step,obs):
          print(json.dumps({'step':step,'screen':obs['screen']['rows']},ensure_ascii=False),flush=True)
        w=desk.open('browser')
        log('real HTTP start',await wait_for('Reference link'))
        await key('RIGHT')
        log('follow link',await wait_for('FISH-473'))
        desk.open('terminal')
        await wait_for('pisces$')
        desk.switch(w)
        log('browser continuity after focus change',await wait_for('FISH-473'))
        await key('LEFT')
        await wait_for('Dynamic page')
        # keyboard moves to the next link, then follows it
        await key('DOWN')
        await key('RIGHT')
        obs=await wait_for('Static heading')
        log('modern HTML in Lynx',obs)
        assert 'JS-ONLY-927' not in '\n'.join(obs['screen']['rows'])
        assert {'/','/reference','/js'} <= set(hits)
        print(json.dumps({'pass':True,'actual_http_requests':hits,'js_capability':False}))
  finally:
    server.close()
    await server.wait_closed()

if __name__=='__main__':
 asyncio.run(main())
