import asyncio, json, pathlib, tempfile, time, sys
from desktop import Application, Desktop
HERE=pathlib.Path(__file__).resolve().parent
async def main():
    with tempfile.TemporaryDirectory(prefix='pisces-public-web-') as tmp:
       async with Desktop(pathlib.Path(tmp),[Application('browser',(sys.executable,str(HERE/'web_tui.py'),'--url','https://www.iana.org/help/example-domains','--public-readonly','--chromium',str(HERE/'chromium-deb/root/usr/lib/chromium/chromium-headless-shell'),'--screenshot',str(HERE/'evidence/iana.png')))]) as desk:
          w=desk.open('browser')
          end=time.monotonic()+20
          while time.monotonic()<end:
            o=desk.observe()
            t='\n'.join(o["screen"]["rows"])
            if "Example Domains" in t and ("example.com" in t or "example.org" in t):
              print(json.dumps({"pass":True,"screen":o["screen"]["rows"]},ensure_ascii=False));return
            if o["screen"]["exited"]:break
            await asyncio.sleep(.1)
          print(json.dumps({"pass":False,"screen":o["screen"]["rows"],"exited":o["screen"]["exited"]},ensure_ascii=False))
          raise SystemExit(1)
if __name__=='__main__':asyncio.run(main())
