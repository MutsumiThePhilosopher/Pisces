"""Trusted lab worker on private stdio pipes. Not a production OS sandbox."""
import asyncio, json, pathlib, sys
from desktop import Application, Desktop, KEYS
KEYS["F8"]=b"\x1b[19~"
async def main():
    cfg=json.loads(pathlib.Path(sys.argv[1]).read_text())
    base=pathlib.Path(cfg["directory"])
    apps=[Application(x["label"],tuple(x["argv"])) for x in cfg["apps"]]
    loop=asyncio.get_running_loop()
    reader=asyncio.StreamReader(limit=16384)
    transport,_=await loop.connect_read_pipe(lambda:asyncio.StreamReaderProtocol(reader),sys.stdin.buffer)
    try:
        async with Desktop(base,apps) as d:
            print(json.dumps({"ready":True}),flush=True)
            while True:
                line=await reader.readline()
                if not line:break
                op=None
                try:
                    if len(line)>16384:raise ValueError("request_too_large")
                    q=json.loads(line);op=q.pop("method")
                    if op not in ("observe","open","switch","close_window","input","shutdown"):
                        raise ValueError("method")
                    result=True if op=="shutdown" else getattr(d,op)(**q)
                    response={"result":result}
                except (ValueError,TypeError,KeyError) as e:
                    response={"refused":type(e).__name__};op=None
                except Exception:
                    response={"unknown":True};op=None
                print(json.dumps(response,ensure_ascii=False),flush=True)
                if op=="shutdown":break
    finally:transport.close()
if __name__=="__main__":asyncio.run(main())
