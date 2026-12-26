"""Read-only dashboard behind the operator's TLS gateway or Tailscale Serve."""
from collections import OrderedDict
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import selectors
import socket
import socketserver
import struct
import threading
import time

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils

STATIC = Path(__file__).resolve().parent/"static"
ASSETS = {"/": ("index.html","text/html"), "/eye.css":("eye.css","text/css"),
          "/eye.js":("eye.js","text/javascript"), "/fish.svg":("fish.svg","image/svg+xml"),
          "/autonomy.js":("autonomy.js","text/javascript")}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; object-src 'none'")
PREFIX = b"pisces-pulse/v1\n"
CAP = 1024*1024


def typed_hex(value, n):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{%s}"%n, value):
        raise ValueError("hex")
    return bytes.fromhex(value)


class Gate:
    """One pinned device, one proof for each individual read. No session cookie."""
    def __init__(self, public, tailnet, owner, allow, clock=time.monotonic):
        self.public = str(ipaddress.IPv4Address(public))
        ip,port = tailnet.split(":")
        if ipaddress.IPv4Address(ip) not in ipaddress.ip_network("100.64.0.0/10") or int(port)!=8771:
            raise ValueError("private route")
        self.tailnet = tailnet
        self.owner = typed_hex(owner,64)
        self.allow = Path(allow)
        self.clock = clock
        self.guard = threading.Lock()
        self.pending = OrderedDict()

    def issue(self):
        nonce = secrets.token_hex(32)
        now = self.clock()
        with self.guard:
            while self.pending and (len(self.pending) >= 256 or next(iter(self.pending.values())) <= now):
                self.pending.popitem(last=False)
            self.pending[nonce] = now+30
        return nonce

    def check(self, body, *, entry=None):
        try:
            obj = json.loads(body)
            expected_keys={"nonce","key","proof"}
            if entry is not None:
                typed_hex(entry,64)
                expected_keys.add("entry")
                if obj.get("entry")!=entry:
                    return False
            if not isinstance(obj,dict) or set(obj) != expected_keys:
                return False
            nonce = obj["nonce"]
            typed_hex(nonce,64)
            point = typed_hex(obj["key"],130)
            proof = typed_hex(obj["proof"],128)
            if point[0] != 4:
                return False
            with self.guard:
                expires = self.pending.pop(nonce, None)
            if expires is None or self.clock() >= expires:
                return False
            expected = typed_hex(self.allow.read_text("ascii").strip(),32)
            if not hmac.compare_digest(hashlib.sha256(point).digest()[:16],expected):
                return False
            key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(),point)
            sig = utils.encode_dss_signature(int.from_bytes(proof[:32],"big"),int.from_bytes(proof[32:],"big"))
            scope=b"" if entry is None else b"\nprovider-entry/"+entry.encode()
            key.verify(sig,PREFIX+self.public.encode()+b"\n"+nonce.encode()+scope,ec.ECDSA(hashes.SHA256()))
            return True
        except Exception:
            return False

    def private(self,peer,users):
        if peer != 0 or len(users)!=1 or not users[0].strip():
            return False
        return hmac.compare_digest(hashlib.sha256(users[0].strip().encode()).digest(),self.owner)


def snapshot():
    with socket.socket(socket.AF_UNIX) as channel:
        channel.settimeout(15)
        channel.connect("/run/pisces-eye-data.sock")
        with channel.makefile("rb") as f:
            raw=f.readline(CAP+1)
    if not (1 < len(raw) < CAP and isinstance(json.loads(raw),dict)):
        raise ValueError("unavailable")
    return raw.rstrip(b"\n")


def entry_snapshot(ident,target):
    """Select one device-bound item locally. Send no input, path or index to root."""
    with socket.socket(socket.AF_UNIX) as channel:
        channel.settimeout(5)
        channel.connect("/run/pisces-eye-data.sock")
        with channel.makefile("rb") as stream:
            if not stream.readline(CAP+1).endswith(b"\n"):
                raise ValueError("missing snapshot")
            # One active grant plus up to four verified predecessors.
            for _ in range(5*180):
                raw=stream.readline(CAP+1)
                if not raw:
                    break
                if len(raw)>CAP or not raw.endswith(b"\n"):
                    raise ValueError("attachment")
                row=json.loads(raw)
                if row["entry"]==ident and hmac.compare_digest(row["target"],target):
                    return {k:row[k] for k in ("state","text","final","n","mask") if k in row}
    return None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def log_message(self,*args):
        pass

    def send_error(self,code,*args,**kwargs):
        self.reply(code)

    def reply(self,code,raw=b"{}",mime="application/json"):
        self.close_connection = True
        self.send_response_only(code)
        for name,v in (
            ("Content-Type",mime+"; charset=utf-8"),("Content-Length",str(len(raw))),
            ("Content-Security-Policy",CSP),("Cache-Control","private, no-store, max-age=0"),
            ("Referrer-Policy","no-referrer"),("X-Content-Type-Options","nosniff"),
            ("Cross-Origin-Resource-Policy","same-origin"),("X-Frame-Options","DENY"),
            ("Permissions-Policy","microphone=(), camera=(), geolocation=(), payment=()"),
            ("Connection","close")):
            self.send_header(name,v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(raw)

    def allowed(self):
        gate = self.server.gate
        host = gate.tailnet if self.server.tail else gate.public
        if self.headers.get_all("Host",[]) != [host] or self.headers.get("Transfer-Encoding"):
            return False
        if (self.headers.get("Sec-Fetch-Site","none") not in ("none","same-origin") and
                not (self.command=="GET" and self.path=="/" and
                     self.headers.get("Sec-Fetch-Mode")=="navigate")):
            return False
        if self.server.tail:
            _,peer,_ = struct.unpack("3i",self.request.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
            if not gate.private(peer,self.headers.get_all("Tailscale-User-Login",[])):
                return False
        origin = ("http://" if self.server.tail else "https://")+host
        return self.headers.get_all("Origin",[]) in ([],[origin])

    def emit_data(self):
        try:
            raw = self.server.readout()
        except Exception:
            return self.reply(503)
        return self.reply(200,raw)

    def do_GET(self):
        if not self.allowed():
            return self.reply(403)
        if self.path in ASSETS:
            name,mime = ASSETS[self.path]
            return self.reply(200,(STATIC/name).read_bytes(),mime)
        if self.path == "/api/challenge":
            if self.server.tail:
                return self.reply(200,b'{"route":"tailnet"}')
            nonce = self.server.gate.issue()
            return self.reply(200,json.dumps(dict(route="device",nonce=nonce)).encode())
        if self.path == "/api/pulse":
            return self.emit_data() if self.server.tail else self.reply(401)
        return self.reply(404)

    def provider_material(self,raw):
        gate=self.server.gate
        try:
            obj=json.loads(raw)
            ident=obj["entry"]
            typed_hex(ident,64)
            if not gate.check(raw,entry=ident):
                return self.reply(401)
            pub=typed_hex(obj["key"],130)
            device=hashlib.sha256(pub).digest()[:16]
            target=hashlib.sha256(device).hexdigest()
        except Exception:
            return self.reply(401)
        if not self.server.streams.acquire(False):
            return self.reply(429)
        try:
            self.close_connection=True
            self.send_response_only(200)
            for name,v in (("Content-Type","application/x-ndjson; charset=utf-8"),
                    ("Cache-Control","private, no-store, max-age=0"),("X-Accel-Buffering","no"),
                    ("Content-Security-Policy",CSP),("Referrer-Policy","no-referrer"),
                    ("Cross-Origin-Resource-Policy","same-origin"),("X-Content-Type-Options","nosniff"),
                    ("Connection","close")):
                self.send_header(name,v)
            self.end_headers()
            deadline=time.monotonic()+14
            while time.monotonic()<deadline:
                def valid():
                    return hmac.compare_digest(device,typed_hex(gate.allow.read_text("ascii").strip(),32))
                if not valid():
                    return
                entry=self.server.entry_readout(ident,target)
                if not valid():
                    return
                if entry is None:
                    entry=dict(state="waiting",text="",final=False)
                self.wfile.write(json.dumps(entry,ensure_ascii=False,separators=(",",":")).encode()+b"\n")
                self.wfile.flush()
                if entry["final"]:
                    return
                time.sleep(.85)
        except Exception:
            return
        finally:
            self.server.streams.release()

    def do_POST(self):
        if (self.server.tail or not self.allowed() or self.path not in ("/api/pulse","/api/entry") or
                self.headers.get_all("Origin",[]) != ["https://"+self.server.gate.public] or
                self.headers.get_all("Content-Type",[]) != ["application/json"]):
            return self.reply(403)
        sizes = self.headers.get_all("Content-Length",[])
        if len(sizes)!=1 or not re.fullmatch(r"[1-9][0-9]{0,2}",sizes[0]):
            return self.reply(400)
        raw = self.rfile.read(int(sizes[0]))
        if len(raw)!=int(sizes[0]):
            return self.reply(401)
        if self.path=="/api/entry":
            return self.provider_material(raw)
        if not self.server.gate.check(raw):
            return self.reply(401)
        return self.emit_data()


class Web(socketserver.ThreadingMixIn,socketserver.UnixStreamServer):
    daemon_threads = True
    def __init__(self,listener,gate,tail,readout=snapshot):
        socketserver.BaseServer.__init__(self,listener.getsockname(),Handler)
        self.socket = listener
        self.gate,self.tail,self.readout = gate,tail,readout
        self.slots = threading.BoundedSemaphore(10)
        self.entry_readout=entry_snapshot
        self.streams=threading.BoundedSemaphore(3)

    def process_request(self,request,address):
        if self.slots.acquire(False):
            try:
                return super().process_request(request,address)
            except Exception:
                self.slots.release()
                raise
        request.close()

    def process_request_thread(self,*args):
        try:
            super().process_request_thread(*args)
        finally:
            self.slots.release()

    def handle_error(self,*args):
        pass


def main():
    if not os.getuid() or os.getenv("LISTEN_PID")!=str(os.getpid()) or os.getenv("LISTEN_FDS")!="2":
        raise RuntimeError("socket activation required")
    config = Path("/etc/pisces-eye")
    gate = Gate(*[ (config/x).read_text("ascii").strip() for x in ("public","tailnet","owner")],
                config/"device")
    with selectors.DefaultSelector() as sel:
        for fd in (3,4):
            s = socket.socket(fileno=fd)
            path = s.getsockname()
            if path not in ("/run/pisces-eye-tail.sock","/run/pisces-eye-public.sock"):
                raise RuntimeError("unexpected socket")
            server = Web(s,gate,path.endswith("-tail.sock"))
            sel.register(s,selectors.EVENT_READ,server)
        while True:
            for key,_ in sel.select():
                key.data._handle_request_noblock()


if __name__=="__main__":
    main()
