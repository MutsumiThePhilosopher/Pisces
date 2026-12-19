"""Private operator pairing. No OAuth server, incoming port, shell token or raw-token prompt."""
from __future__ import annotations

import base64
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import re
import time
import uuid

from pisces_h01.codec import Fault, Rejected, canonical, fields, parse, require
from pisces_h01.config import private, write_private
from . import slack_api as api
from .vault import sync_dir

ROOT=Path("/etc/pisces-h01/slack")
LIFETIME=7*24*3600
LABEL=b"Pisces-H01 Slack bot pairing v1"
ENVELOPE=re.compile(r"PH1\.([a-f0-9]{20})\.([a-zA-Z0-9+/]{512})")


def atomic(path,raw):
    if os.path.lexists(path):
        private(path)
    tmp=path.with_name(".new-"+uuid.uuid4().hex)
    write_private(tmp,raw)
    os.replace(tmp,path)
    sync_dir(path.parent)


def _public(key):
    from cryptography.hazmat.primitives import serialization
    raw=key.public_key().public_bytes(serialization.Encoding.DER,serialization.PublicFormat.SubjectPublicKeyInfo)
    return dict(key=base64.b64encode(raw).decode(), fingerprint=hashlib.sha256(raw).hexdigest()[:20])


def new_key():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key=rsa.generate_private_key(public_exponent=65537,key_size=3072)
    return key.private_bytes(serialization.Encoding.DER,serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


def read_challenge(path, now):
    from cryptography.hazmat.primitives import serialization
    path=private(path)
    born=int(path.stat().st_mtime)
    require(born<=now<born+LIFETIME,"pairing_expired")
    key=serialization.load_der_private_key(path.read_bytes(),password=None)
    require(key.key_size==3072,"pairing_key")
    return key,dict(**_public(key),expiry=born+LIFETIME)


def unseal(key, packet):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    match=ENVELOPE.fullmatch(packet)
    require(match and match[1]==_public(key)["fingerprint"], "encrypted_packet_required")
    try:
        raw=base64.b64decode(match[2],validate=True)
        token=key.decrypt(raw,padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),
                                           algorithm=hashes.SHA256(),label=LABEL)).decode("ascii")
    except (ValueError,TypeError):
        raise Rejected("encrypted_packet_required") from None
    return api.token_syntax(token)


class Store:
    """Trusted, single-writer control directory. Receipts contain only opaque references and counters."""
    def __init__(self,root=ROOT,*,rpc=api.https,clock=time.time):
        self.root,self.rpc,self.clock=root,rpc,clock
        self.owner=root/"recipient"
        self.key=root/"pairing.der"
        self.creds=root/"bot"
        self.disabled=root/"disabled"
        self.active=False

    def validate(self):
        require(self.root.resolve()==self.root, "unsafe_location")
        private(self.root,True)
        return self

    @contextmanager
    def locked(self, *, creating=False):
        if creating:
            require(self.root.resolve()==self.root, "unsafe_location")
            private(self.root.parent,True)
            self.root.mkdir(mode=0o700,exist_ok=True)
            sync_dir(self.root.parent)
        self.validate()
        fd=os.open(self.root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                raise Fault("slack_busy") from None
            self.active=True
            yield self
        finally:
            self.active=False
            os.close(fd)

    def allowed(self):
        require(self.active and not os.path.lexists(self.disabled),"slack_disabled")

    def read(self,path):
        return parse(private(path).read_bytes(),8192)

    def prepare(self,owner):
        self.allowed()
        api.recipient(owner)
        if os.path.lexists(self.owner):
            require(self.read(self.owner)==owner,"recipient_already_fixed")
        else:
            atomic(self.owner,canonical(owner).encode())
        require(not os.path.lexists(self.creds),"already_paired")
        now=self.clock()
        if not os.path.lexists(self.key) or private(self.key).stat().st_mtime+LIFETIME<=now:
            atomic(self.key,new_key())
        return self.challenge()

    def challenge(self):
        self.allowed()
        require(not os.path.lexists(self.creds) and self.key.is_file(),"no_open_pairing")
        api.recipient(self.read(self.owner))
        return read_challenge(self.key,self.clock())[1]

    def pair(self,packet):
        self.allowed()
        require(not os.path.lexists(self.creds),"already_paired")
        key,_=read_challenge(self.key,self.clock())
        token=unseal(key,packet)
        res=api.bind(token,self.read(self.owner),rpc=self.rpc)
        self.allowed()
        # A completed pairing is authoritative even if unlink is interrupted.
        first=api.timestamp(f"{self.clock():.6f}")
        write_private(self.creds,canonical(dict(binding=res,token=token,after=first)).encode())
        sync_dir(self.root)
        private(self.key).unlink()
        sync_dir(self.root)
        return self.status()

    def verify(self):
        self.allowed()
        require(self.creds.is_file(),"pairing_required")
        record=fields(self.read(self.creds),("binding","token","after"))
        api.timestamp(record["after"])
        current=api.bind(record["token"],self.read(self.owner),rpc=self.rpc)
        require(record["binding"]==current,"binding_changed")
        self.allowed()
        return record

    def status(self):
        present=os.path.lexists(self.root)
        if present:
            self.validate()
        configured=present and self.owner.is_file()
        paired=configured and self.creds.is_file()
        if configured:
            private(self.owner)
        if paired:
            private(self.creds)
        pending=configured and not paired and self.key.is_file()
        expires=int(private(self.key).stat().st_mtime)+LIFETIME if pending else None
        outcomes=dict.fromkeys(("delivered","unconfirmed","failed","reserved","simulated"),0)
        if present:
            for path in self.root.glob("reserved-*"):
                label=fields(self.read(path),("at","state"))["state"]
                require(label in outcomes,"bad_reservation")
                outcomes[label]+=1
        return dict(recipient_fixed=configured, paired=paired, pending=bool(pending and self.clock()<expires),
                    expires=expires, disabled=bool(present and os.path.lexists(self.disabled)),
                    automatic_delivery=False, listener=False,attempts=outcomes)

    def disable(self):
        # Intentionally independent of the writer lock. Rechecked before each effect.
        self.validate()
        if not os.path.lexists(self.disabled):
            try:
                write_private(self.disabled,b"disabled\n")
                sync_dir(self.root)
            except FileExistsError:
                pass
        private(self.disabled)
        return self.status()

    def enable(self):
        require(self.active,"slack_busy")
        private(self.disabled).unlink()
        sync_dir(self.root)
        return self.status()

    def forget(self):
        require(self.active and self.disabled.is_file(),"disable_first")
        for path in (self.key,self.creds):
            if os.path.lexists(path):
                private(path).unlink()
        sync_dir(self.root)
        return self.status()
