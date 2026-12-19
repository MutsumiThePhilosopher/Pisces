"""One authorized Slack exchange. This runs outside both namespaces.

Keep recipient information and transport secrets in the operator's directory.
There is no listener, link callback, generic send tool or re-delivery queue.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
import uuid

from pisces_h01.codec import (Fault, Rejected, canonical, fields, key, number, one, require, uid)
from pisces_h01.config import write_private
from . import slack_api as api, slack_pair, vault
from .slack_pair import atomic

MIN_POLL=60
MIN_SEND=30
REPEAT=300
OUTCOMES=("delivered","unconfirmed","failed","skipped","simulated","no-reply")


def address(seed, binding):
    # Per installation pseudonyms. The real Slack address is never passed to
    # the model, the trajectory, an exception or a shell argument.
    digest=hmac.new(seed,canonical(binding).encode(),"sha256").hexdigest().upper()
    label=digest.translate(str.maketrans("0123456789","GHIJKLMNOP"))
    return "slack-U"+label[:15]+"-D"+label[15:30]


def ticket(data, live):
    import re
    fields(data,("address","instance","real","kind"))
    require(data["real"] is live and type(live) is bool and type(data["address"]) is str
            and re.fullmatch(r"slack-U[A-P]{15}-D[A-P]{15}",data["address"]),"slack_grant")
    uid(data["instance"])
    one(data["kind"],("reply","note"))
    return data


def envelope(data, grant):
    fields(data,("instance","out","incoming","body"))
    require(data["instance"]==grant["instance"],"not_this_exchange")
    uid(data["out"])
    if grant["kind"]=="reply":
        require(uid(data["incoming"])!=data["out"],"reply_id")
    else:
        require(data["incoming"] is None,"reply_id")
    api.safe_text(data["body"],sending=True)
    return data


class Exchange:
    """Consume one inbound envelope or one separate initiative grant.

    A short-lived lease and pre-effect reservations supplement (never replace)
    the native log. The cursor advances before inference, including on crash.
    """
    def __init__(self, store, instance, permitted, *, real, elapsed=time.monotonic):
        self.store=store
        self.instance=instance
        self.permitted=permitted
        self.real=real
        self.elapsed=elapsed
        self.start=elapsed()
        self.used=False
        self.claimed=False
        self.result=None
        self.root=store.root if store is not None else None

    def check(self):
        self.store.allowed()
        self.permitted()
        require(0<=self.elapsed()-self.start<270,"slack_deadline")

    def rate(self,name,seconds,additional=None):
        path=self.root/name
        now=self.store.clock()
        if os.path.lexists(path):
            last=self.store.read(path)
            if now-number(last["at"])<seconds:
                raise Rejected("cooldown")
        atomic(path,canonical(dict(at=now,**(additional or {}))).encode())

    def begin(self,kind,*,period_start=None):
        self.check()
        require(kind in ("reply","note") and not self.claimed,"one_exchange")
        self.claimed=True
        pairing=self.store.verify()
        self.binding=pairing["binding"]
        origin=self.root/"identity"
        if not os.path.lexists(origin):
            write_private(origin,canonical(dict(instance=self.instance,salt=secrets.token_hex(32))).encode())
            vault.sync_dir(self.root)
        identity=fields(self.store.read(origin),("instance","salt"))
        require(identity["instance"]==self.instance,"different_identity")
        self.seed=bytes.fromhex(identity["salt"])
        require(len(self.seed)==32,"binding_corrupt")
        text=None
        if kind=="reply":
            path=self.root/"cursor"
            oldest=pairing["after"]
            if os.path.lexists(path):
                oldest=max(oldest,api.timestamp(self.store.read(path)["after"]))
            self.check()
            self.rate("poll",MIN_POLL)
            self.last_poll=self.elapsed()
            msg=api.next_message(pairing["token"],self.binding,oldest,self.store.clock(),
                                 rpc=self.store.rpc,period_start=period_start)
            if msg is None:
                return None
            ts,text=msg
            self.check()
            atomic(path,canonical(dict(after=ts)).encode())
            nonce=api.exchange_id(self.binding,ts)
        else:
            self.rate("initiative",REPEAT)
            nonce=str(uuid.uuid4())
        self.grant=ticket(dict(address=address(self.seed,self.binding),instance=nonce,
                               kind=kind,real=self.real),self.real)
        self.check()
        return (self.grant,text)

    def submit(self,data):
        """Only the sealed controller can reach this interface. It cannot set a destination."""
        require(self.claimed and not self.used,"already_reserved")
        self.used=True
        packet=envelope(data,self.grant)
        self.receipt=packet
        self.result="skipped"
        try:
            self.check()
            require(self.elapsed()-self.start<=240,"slack_deadline")
            binding=self.store.verify()
            require(binding["binding"]==self.binding,"binding_changed")
            digest=hmac.new(self.seed,packet["body"].encode(),"sha256").hexdigest()
            # All one-recipient grants, including initiative, share a rate
            # limit and deduplication map. It stores no private text.
            recent=self.root/"recent"
            t=self.store.clock()
            prior=self.store.read(recent) if os.path.lexists(recent) else {}
            keep={d:stamp for d,stamp in prior.items() if t-stamp<REPEAT}
            require(digest not in keep,"repeat")
            self.rate("outbound",MIN_SEND)
            keep[digest]=t
            atomic(recent,canonical(keep).encode())
            reservation=key("slack.out",packet["instance"])
            path=self.root/("reserved-"+reservation)
            require(not os.path.lexists(path),"already_reserved")
            write_private(path,canonical(dict(at=t,state="reserved")).encode())
            vault.sync_dir(self.root)
            self.check()
            require(self.elapsed()-self.start<=260,"slack_deadline")
            if self.real:
                require(os.geteuid()==0 and self.store.root==slack_pair.ROOT and self.store.rpc is api.https,
                        "operator_only")
                self.result=api.post(binding["token"],self.binding,packet["body"],reservation)
            else:
                self.result="simulated"
            atomic(path,canonical(dict(at=t,state=self.result)).encode())
        except (OSError,KeyError,Fault,Rejected):
            # Reservation remains spent. An uncertain send is not a safe retry.
            pass
        return self.result

    def expect(self,report):
        outcome=one(report["slack"],OUTCOMES)
        if self.used:
            require(outcome==self.result and outcome!="no-reply","delivery_mismatch")
            if self.grant["kind"]=="reply":
                require(report["incoming"]==self.receipt["incoming"] and
                        report["reply"]==self.receipt["out"],"delivery_mismatch")
        else:
            require(outcome in ("no-reply","skipped"),"unconfirmed_send")
        require(report["sent_external"] is (outcome=="delivered")
                and (self.real or outcome in ("simulated","skipped","no-reply")),"delivery_status")
        return outcome
