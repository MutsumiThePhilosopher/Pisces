"""Installable, one-shot stdio devices for a separately confined Linux seat.

The private operator pins the endpoint, its local session and its exact
transport argv at installation. The transport runs outside the desktop's
authority. Do not mount the owner's directory, keys or control sockets in
the guest. Neither the model nor any field in a request chooses a program.
No account login, automatic provisioning, retry or persistent process here.
"""
from hashlib import sha256
import json
from pathlib import Path
import re

from . import desktop_input as inputs, desktop_pointer


HEADER = "# private Pisces input relay 2\n"
ENV = {"DISPLAY","XAUTHORITY","XDG_RUNTIME_DIR","DBUS_SESSION_BUS_ADDRESS",
       "LANG","LC_ALL","NO_AT_BRIDGE","GTK_A11Y"}


def endpoint(grants,environment):
    """Render a trusted endpoint. Install outside the application's reach."""
    if (set(environment)-ENV or
            not re.fullmatch(r":[0-9]+(?:\.[0-9]+)?",environment.get("DISPLAY","")) or
            any(type(v)!=str or "\0" in v for v in environment.values())):
        raise ValueError("fixed local display required")
    if (grants.get("boundary")!="isolated" or not grants.get("session") or
            grants.get("keyboard") is not True or grants.get("location")!="at-spi" or
            not grants.get("clients") or "checkpoint" in grants or "cancel" in grants):
        raise ValueError("dedicated grant required")
    for item in grants["clients"]:
        if (item.get("role") not in {"editor","browser","terminal","files","viewer"} or
                not item.get("class") or not Path(item["exe"]).is_absolute() or
                item["role"]=="terminal" and not grants.get("confined_shell") or
                item["role"]=="browser" and not grants.get("confined_browser")):
            raise ValueError("unconfined or unbound application")
    data = json.dumps([grants,environment],allow_nan=False,sort_keys=True)
    return (desktop_pointer.bundle(keyboard=True)+"\nCONFIG = "+repr(data)+"\n"+SERVER).encode()


def relay(command,endpoint_id):
    """Render the owner's private bridge. command must reach exactly that endpoint."""
    if (not re.fullmatch("[0-9a-f]{64}",endpoint_id) or not command or
            any(type(x)!=str or "\x00" in x or "\n" in x for x in command) or
            not Path(command[0]).is_absolute()):
        raise ValueError("a pinned endpoint and fixed transport are required")
    config = json.dumps([list(command),endpoint_id,inputs.WIRE])
    return (HEADER+"CONFIG = "+repr(config)+"\n"+OWNER).encode()


def verify(path):
    """Compare the whole private program, without importing or executing it."""
    import ast
    from .operations import public_scope
    digest = public_scope(path)
    if not digest:
        raise ValueError("N04 needs the prefix-capable desktop bridge")
    raw = path.read_bytes()
    if not raw.startswith(HEADER.encode()):
        raise ValueError("old device cannot deliver input receipts")
    line = raw.decode().splitlines()[1]
    command,pin,wire = json.loads(ast.literal_eval(line.removeprefix("CONFIG = ")))
    if (wire!=inputs.WIRE or relay(command,pin)!=raw or sha256(raw).hexdigest()!=digest):
        raise ValueError("incompatible input bridge")
    return dict(scope=digest,endpoint=pin,wire=wire)


# Read only the fixed request and ACKs on stdin. The relay closes the pipe
# on cancellation, timeout or lost transport. Endpoint reads are unbuffered.
SERVER = r'''
def serve():
    import sys
    from pathlib import Path
    def report(item):
        print(json.dumps(item,ensure_ascii=True,separators=(",",":")),flush=True)
    report(dict(device=sha256(Path(__file__).read_bytes()).hexdigest(),wire=WIRE))
    grants,env = json.loads(CONFIG)
    os.environ.update(env)
    inbox = sys.stdin.buffer
    line = inbox.readline(32769)
    if not line.endswith(b"\n"):
        return
    spec = json.loads(line)
    if (spec.get("contract")!=WIRE or spec.get("tool") not in ("look","keys","mouse")
            or time.time()>=grants.get("expires",float("inf"))):
        report(dict(reply=dict(id=spec.get("id"),status="failed",reason="not_granted")))
        return
    def checkpoint(item):
        report(dict(step=item))
        if inbox.readline(5)!=b"ok\n":
            raise ValueError("cancelled")
    grants["checkpoint"] = checkpoint
    grants["cancel"] = lambda: bool(select.select([0],[],[],0)[0])
    result = handle_desktop(spec,grants)
    report(dict(reply=result))

if __name__=="__main__":
    serve()
'''


OWNER = r'''
import json,os,selectors,subprocess,sys,time

def transfer():
    argv,pin,wire = json.loads(CONFIG)
    data = sys.stdin.buffer.read(32769)
    spec = json.loads(data)
    if len(data)>32768 or b"\n" in data or spec["contract"]!=wire:
        raise ValueError("bad specification")
    acting = spec["tool"] in ("keys","mouse")
    selected = selectors.DefaultSelector()
    if acting:
        halt = int(os.environ["PISCES_CANCEL_FD"])
        progress = int(os.environ["PISCES_PREFIX_FD"])
        selected.register(halt,selectors.EVENT_READ,"halt")
    end = time.monotonic()+24
    env = {k:v for k,v in os.environ.items() if not k.startswith("PISCES_")}
    p = subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0,env=env,
                         stderr=subprocess.DEVNULL,close_fds=True)
    try:
        selected.register(p.stdout,selectors.EVENT_READ,"wire")
        buf,ready = bytearray(),False
        def send(b):
            if not p.stdin.closed:
                if p.stdin.write(b)!=len(b):
                    raise OSError("wire unavailable")
        while True:
            left = end-time.monotonic()
            if left<=0:
                raise TimeoutError("lost desktop")
            available = selected.select(left)
            if any(k.data=="halt" for k,m in available):
                selected.unregister(halt)
                p.stdin.close()
                if not ready:
                    print(json.dumps(dict(id=spec["id"],status="failed",reason="cancelled")))
                    return
            if not any(k.data=="wire" for k,m in available):
                continue
            block = os.read(p.stdout.fileno(),65536)
            if not block:
                raise OSError("lost device reply")
            buf.extend(block)
            if len(buf)>8400000:
                raise ValueError("response too large")
            while b"\n" in buf:
                line,_,buf = buf.partition(b"\n")
                value = json.loads(line)
                if not ready:
                    if value!=dict(device=pin,wire=wire):
                        raise ValueError("wrong endpoint")
                    ready = True
                    send(data+b"\n")
                elif "step" in value and acting:
                    row = json.dumps(value["step"],ensure_ascii=False,separators=(",",":")).encode()+b"\n"
                    if len(row)>32768 or os.write(progress,row)!=len(row):
                        raise OSError("failed to journal")
                    os.fsync(progress)
                    send(b"ok\n")
                else:
                    print(json.dumps(value["reply"],ensure_ascii=False,separators=(",",":")))
                    return
    finally:
        selected.close()
        if not p.stdin.closed:
            p.stdin.close()
        p.stdout.close()
        try:
            p.wait(timeout=.5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()

if __name__=="__main__":
    transfer()
'''


def render(config,destination):
    """Build private deployment files only. Does not connect or execute.

    The operator supplies a private config with grants, environment and an
    absolute transport argv. That fixed argv must invoke the endpoint as
    an isolated Python program on the confined guest display. Authorization
    and reachability of the guest are independent of this renderer.
    """
    import os
    from .release import private,sync
    options = json.loads(private(config).read_bytes())
    if set(options)!={"grants","environment","transport"} or not isinstance(options["transport"],list):
        raise ValueError("unexpected deployment options")
    body = endpoint(options["grants"],options["environment"])
    link = relay(options["transport"],sha256(body).hexdigest())
    if len(link)>65536:
        raise ValueError("transport specification too long")
    destination.mkdir(mode=0o700)
    for name,value in (("endpoint.py",body),("input-device.py",link)):
        compile(value,name,"exec")
        with os.fdopen(os.open(destination/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"wb") as file:
            file.write(value)
            file.flush()
            os.fsync(file.fileno())
    sync(destination)
    return verify(destination/"input-device.py")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare an offline deployment, without connecting")
    parser.add_argument("--config",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    options = parser.parse_args()
    print(json.dumps(render(options.config,options.output),sort_keys=True))
