"""Binary framing and single-use HTTPS worker. No env credential, redirect or generic endpoint."""
from __future__ import annotations

import asyncio
import http.client
import os
from pathlib import Path
import pwd
import re
import ssl
import stat
import struct

from ...codec import canonical, fields, flag, one, parse, require, uid
from ..journal import digest, integer
from .deep_history import inspect
from .deep_wire import HOST, ROUTE, WIRE, LONG_WIRE, PAIRED_WIRE
from ..policy import FLASH_LONG, FLASH_OUTPUT, PAIRED_OUTPUT
from ...meter import INPUT_FRAME
from .deepseek import HTTPResult
from .tariff import quoted

HEADER=struct.Struct("!cI")
LIMIT=65536
INPUT=65536
OUTPUT=FLASH_OUTPUT
PAIRED_LONG="paired_tools_15000"
PAIRED_NATIVE="paired_native_15000"
PAIRED_STANDARD="paired_native_4096"
PAIRED_50K="paired_native_50000"
NATIVE=(PAIRED_STANDARD,PAIRED_NATIVE,PAIRED_50K)
LONG=(PAIRED_LONG,PAIRED_NATIVE,PAIRED_50K)
MODEL="deepseek-flash"
SERVICE_USER="ph01-deepseek"
BINARY=Path(__file__).resolve().parents[3]/"deploy/deepseek-unit"
CREDENTIAL=Path("/etc/pisces-h01/deepseek.credential")


def encode(tag,data):
    raw=data if type(data) is bytes else canonical(data).encode()
    return HEADER.pack(tag,integer(len(raw),1,INPUT_FRAME if tag==b'N' else LIMIT))+raw


def header(raw):
    require(len(raw)==HEADER.size,"pipe_closed")
    tag,n=HEADER.unpack(raw)
    return tag,integer(n,1,INPUT_FRAME if tag==b'N' else LIMIT)


def read(file):
    tag,n=header(file.read(HEADER.size))
    value=file.read(n)
    require(len(value)==n,"truncated")
    return tag,value


def emit(file,tag,data):
    file.write(encode(tag,data))
    file.flush()


async def receive(reader):
    tag,n=header(await reader.readexactly(HEADER.size))
    return tag,await reader.readexactly(n)


async def transmit(writer,tag,data):
    writer.write(encode(tag,data))
    await writer.drain()


def options(meta):
    opts=fields(meta["options"],("stream","enabled","max_tokens","effort"))
    flag(opts["stream"])
    flag(opts["enabled"])
    if meta.get("profile") in LONG:
        require(opts["enabled"] and opts["stream"] and opts["effort"]=="max","extended_flash_scope")
        if meta["profile"]==PAIRED_50K:
            integer(opts["max_tokens"],PAIRED_OUTPUT,PAIRED_OUTPUT)
        else:
            integer(opts["max_tokens"],OUTPUT+1,FLASH_LONG)
    else:
        integer(opts["max_tokens"],1,OUTPUT)
    one(opts["effort"],("high","max"))
    return opts


def verify(meta,body,*,live):
    fields(meta,("unit","wire","options","profile","grant"),("context_target_tokens",))
    uid(meta["unit"])
    digest(meta["grant"])
    opts=options(meta)
    extended=meta["profile"] in LONG
    native=meta["profile"] in NATIVE
    require(("context_target_tokens" in meta)==native and
            (not native or meta["context_target_tokens"] is not None),"context_profile")
    mode="tools" if extended or native else one(meta["profile"],("tools","text"))
    require(mode==("tools" if opts["enabled"] else "text"),"mode")
    if extended or native:
        from .tariff import companion
        maximum=PAIRED_OUTPUT if meta["profile"]==PAIRED_50K else FLASH_LONG if extended else OUTPUT
        p=companion(1,"private",money=True,extended=True,live=live,output=maximum,
                    target=meta.get("context_target_tokens"))
    else:
        p=quoted(MODEL,mode,5,cap=1000000,live=live,buffer_seconds=450)
    require(digest(meta["wire"])==inspect(body,p,**opts),"unit_body")
    return p


def material():
    require(os.geteuid()!=0 and pwd.getpwuid(os.geteuid()).pw_name==SERVICE_USER
            and not any(v in os.environ for v in ("REQUESTS_CA_BUNDLE","SSL_CERT_FILE",
                                                   "SSL_CERT_DIR","PYTHONPATH","OPENAI_API_KEY")),
            "credential_scope")
    directory=Path(os.environ["CREDENTIALS_DIRECTORY"])
    require(directory.is_absolute() and directory.resolve(strict=True)==directory and
            directory.is_relative_to("/run/credentials"),"credential_mount")
    with os.fdopen(os.open(directory/"deepseek",os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW),"rb") as file:
        st=os.fstat(file.fileno())
        require(stat.S_ISREG(st.st_mode) and not st.st_mode&0o007,"credential_file")
        raw=file.read(258).removesuffix(b"\n")
    require(re.fullmatch(b"sk-[a-zA-Z0-9_-]{17,253}",raw),"credential_format")
    return raw.decode("ascii")


def worker(source,sink):
    tag,raw=read(source)
    kind,body=read(source)
    m=parse(raw,4096)
    require(tag==b"M" and kind==(b"N" if m.get("profile") in NATIVE else b"B"),"sequence")
    verify(m,body,live=True)
    # Only the restricted transient service receives the systemd credential.
    key=material()
    conn=http.client.HTTPSConnection(HOST,443,context=ssl.create_default_context(),timeout=12)
    try:
        conn.connect()
        conn.sock.settimeout(300)
        emit(sink,b"R",m["unit"].encode())
        require(read(source)==(b"S",m["unit"].encode()),"no_release")
        conn.request("POST",ROUTE,body=body,headers={"Authorization":"Bearer "+key,
                    "Content-Type":"application/json","Accept":"text/event-stream" if
                    m["options"]["stream"] else "application/json","Accept-Encoding":"identity",
                    "Connection":"close","User-Agent":"Pisces-H01/1.1"})
        result=conn.getresponse()
        retry=result.getheader("retry-after","")
        retry=int(retry) if re.fullmatch("[0-9]{1,5}",retry) and int(retry)<=86400 else None
        if result.status==200:
            mime=result.getheader("content-type","").split(";")[0].strip().lower()
            require(mime==("text/event-stream" if m["options"]["stream"] else "application/json")
                    and result.getheader("content-encoding","identity").lower()=="identity","mime")
            count=0
            ceiling=PAIRED_WIRE if m["profile"]==PAIRED_50K else LONG_WIRE if m["profile"] in LONG else WIRE
            while chunk:=result.read1(8192):
                count+=len(chunk)
                require(count<=ceiling,"response_limit")
                emit(sink,b"D",chunk)
            require(result.length in (0,None),"truncated_http")
        # No headers, error text, redirects or vendor messages cross this boundary.
        emit(sink,b"E",dict(status=result.status,retry_after=retry))
    finally:
        conn.close()


def unit_command(seconds):
    """Restricted transient process. No model, sandbox or untrusted command runs under this UID."""
    duration=integer(seconds,1,1000)
    props=["DynamicUser=yes","User="+SERVICE_USER,"NoNewPrivileges=yes","PrivateTmp=yes",
           "ProtectHome=yes","ProtectSystem=strict","PrivateDevices=yes","LimitCORE=0",
           "RestrictSUIDSGID=yes","PrivateIPC=yes","SystemCallArchitectures=native",
           "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6","CapabilityBoundingSet=",
           "ProtectProc=invisible","ProtectKernelModules=yes","ProtectKernelTunables=yes",
           "ProtectControlGroups=yes","UMask=0077","RuntimeMaxSec="+str(duration),
           "LockPersonality=yes","RestrictNamespaces=yes","TasksMax=8","MemoryMax=128M",
           "LoadCredential=deepseek:"+str(CREDENTIAL)]
    return ["/usr/bin/systemd-run","--quiet","--collect","--pipe","--wait","--expand-environment=no",
            *[v for prop in props for v in ("-p",prop)],"--",str(BINARY)]


class Pipe:
    """The isolated control process has a paired binary pipe, not sockets to an API or login."""
    def __init__(self,source,sink,grant,*,live,paired_opening=None):
        self.source,self.sink=source,sink
        self.bound=grant.fingerprint
        self.external=live
        self.paired_opening=digest(paired_opening) if paired_opening is not None else None
        self.closed=False
        self.units=0
        self.limit=grant.calls

    def approved(self,grant):
        eligible = (not self.closed and grant.fingerprint==self.bound and grant.purpose=="synthetic"
                and grant.primary=="deepseek" and set(grant.backends)=={"deepseek"}
                and not grant.web_reads and not grant.auxiliary)
        if not eligible:
            return False
        if self.paired_opening is None:
            return not grant.paired_dm
        # The standalone sealed controller supplies this digest only after
        # validating the frozen opening and the exact synthetic B9 grant.
        profile = grant.backends["deepseek"]
        return (grant.paired_dm and grant.event_dm and not grant.followups and grant.initiative_limit==1
                and profile.model==MODEL and profile.mode=="tools"
                and profile.domains==("synthetic",) and profile.roles==("monolith",))

    async def exchange(self,request,body,profile,opts,fence,sent,feed):
        require(not self.closed and self.units<self.limit,"pipe_closed")
        m=dict(unit=uid(request),wire=inspect(body,profile,**opts),options=opts,
               grant=self.bound,profile=profile.mode)
        verify(m,body,live=self.external)
        fence()
        self.units+=1
        emit(self.sink,b"M",m)
        emit(self.sink,b"B",body)
        unit=m["unit"].encode()
        require(await asyncio.to_thread(read,self.source)==(b"R",unit),"worker_not_ready")
        fence()
        emit(self.sink,b"S",unit)
        await sent()
        size=0
        while True:
            tag,raw=await asyncio.to_thread(read,self.source)
            if tag==b"E":
                end=fields(parse(raw),("status","retry_after"))
                return HTTPResult(**end)
            size+=len(raw)
            require(size<=WIRE and tag==b"D","response_pipe")
            feed(raw)

    async def close(self):
        self.closed=True
