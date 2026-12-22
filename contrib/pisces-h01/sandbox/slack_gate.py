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
INTERNAL_POLL=2
MIN_SEND=30
REPEAT=300
OUTCOMES=("delivered","unconfirmed","failed","skipped","simulated","no-reply")


def link_test(store):
    """One fixed operator test per verified pairing, separate from the native mind."""
    store.allowed()
    if store.rpc is api.https:
        require(os.geteuid()==0 and store.root==slack_pair.ROOT,"operator_only")
    p=store.verify()
    rid=key("slack.link-test",p["binding"],p["after"])
    path=store.root/("reserved-"+rid)
    require(not os.path.lexists(path),"link_test_already_spent")
    body=api.safe_text("Pisces · Slack 连接测试\n这是服务器发出的单次测试消息，未调用模型。"
                       "收到这条私信就说明发送链路已接通。",sending=True)
    now=store.clock()
    store.allowed()
    Exchange(store,None,store.allowed,real=True).rate("outbound",MIN_SEND)
    write_private(path,canonical(dict(at=now,state="reserved")).encode())
    vault.sync_dir(store.root)
    store.allowed()
    outcome=api.post(p["token"],p["binding"],body,rid,rpc=store.rpc)
    atomic(path,canonical(dict(at=now,state=outcome)).encode())
    return dict(decision=outcome,confirmed=outcome=="delivered",kind="operator-link-test",
                read_history=False,submitted=0,listener=False)


def address(seed, binding):
    # Per installation pseudonyms. The real Slack address is never passed to
    # the model, the trajectory, an exception or a shell argument.
    digest=hmac.new(seed,canonical(binding).encode(),"sha256").hexdigest().upper()
    label=digest.translate(str.maketrans("0123456789","GHIJKLMNOP"))
    return "slack-U"+label[:15]+"-D"+label[15:30]


class Inbox:
    """Short-lived verification for one internal Slack application.

    Revalidate the app, scopes and DM after at most 60 seconds, before every
    claim and again before posting. Keep only a digest between idle reads.
    """
    def __init__(self):
        self.stamp=None
        self.checked=None
        self.last_attempt=None

    def current(self,store,*,fresh=False):
        store.allowed()
        record=store.read(store.creds)
        stamp=hashlib.sha256(canonical(record).encode()).digest()
        require(self.stamp is None or hmac.compare_digest(self.stamp,stamp),"binding_changed")
        now=store.clock()
        if fresh or self.checked is None or not 0<=now-self.checked<60:
            require(store.verify()==record,"binding_changed")
            self.stamp,self.checked=stamp,now
        return record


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
        self.priority=False
        self.initiative=False
        self.result=None
        self.root=store.root if store is not None else None

    def check(self):
        self.store.allowed()
        self.permitted()
        require(0<=self.elapsed()-self.start<270,"slack_deadline")

    def check_rate(self,name,seconds):
        path=self.root/name
        now=self.store.clock()
        if os.path.lexists(path):
            last=self.store.read(path)
            if now-number(last["at"])<seconds:
                raise Rejected("cooldown")
        return now

    def rate(self,name,seconds,additional=None):
        now=self.check_rate(name,seconds)
        atomic(self.root/name,canonical(dict(at=now,**(additional or {}))).encode())

    def begin(self,kind,*,period_start=None,inbox=None,before_claim=None,durable=None,
              revisions=False,active_start=None):
        self.check()
        require(kind in ("reply","note") and not self.claimed,"one_exchange")
        self.claimed=True
        self.priority=inbox is not None
        require(durable is None or (self.priority and kind=="reply" and callable(durable)),
                "durable_inbox")
        require(not self.priority or (kind=="reply" and period_start is not None and
                type(inbox) is Inbox and callable(before_claim)), "internal_dm")
        pairing=inbox.current(self.store) if self.priority else self.store.verify()
        self.binding=pairing["binding"]
        origin=self.root/"identity"
        if not os.path.lexists(origin):
            write_private(origin,canonical(dict(instance=self.instance,salt=secrets.token_hex(32))).encode())
            vault.sync_dir(self.root)
        identity=fields(self.store.read(origin),("instance","salt"))
        require(identity["instance"]==self.instance,"different_identity")
        self.seed=bytes.fromhex(identity["salt"])
        require(len(self.seed)==32,"binding_corrupt")
        require(active_start is None or revisions,"observation_scope")
        if revisions:
            from .slack_changes import observe
            require(self.priority and kind=="reply" and callable(durable),"observation_scope")
            return observe(self,pairing,period_start,inbox,before_claim,durable,active=active_start)
        text=None
        if kind=="reply":
            path=self.root/"cursor"
            oldest=pairing["after"]
            if os.path.lexists(path):
                oldest=max(oldest,api.timestamp(self.store.read(path)["after"]))
            self.check()
            if os.path.lexists(self.root/"retry-after"):
                require(self.store.clock()>=number(self.store.read(self.root/"retry-after")["until"]),
                        "cooldown")
            self.rate("poll",INTERNAL_POLL if self.priority else MIN_POLL)
            if self.priority:
                inbox.last_attempt=self.elapsed()
            try:
                msg=api.next_message(pairing["token"],self.binding,oldest,self.store.clock(),
                                     rpc=self.store.rpc,period_start=period_start)
            except api.RateLimited as error:
                atomic(self.root/"retry-after",canonical(dict(until=self.store.clock()+error.delay)).encode())
                raise
            if msg is None:
                return None
            ts,text=msg
            if self.priority:
                inbox.current(self.store,fresh=True)
                before_claim()
            self.wait_ms=max(0,round((self.store.clock()-float(ts))*1000))
            self.check()
            nonce=api.exchange_id(self.binding,ts)
            if durable is not None:
                # The opaque id is deterministic across the crash gap. A successful
                # callback guarantees both the signed receive and durable job.
                pending=ticket(dict(address=address(self.seed,self.binding),instance=nonce,
                                    kind="reply",real=self.real),self.real)
                durable(pending,text,int(ts.split(".")[0])*1000+int(ts.split(".")[1][:3]))
                self.check()
            atomic(path,canonical(dict(after=ts)).encode())
        else:
            self.rate("initiative",REPEAT)
            nonce=str(uuid.uuid4())
        self.grant=ticket(dict(address=address(self.seed,self.binding),instance=nonce,
                               kind=kind,real=self.real),self.real)
        self.check()
        return (self.grant,text)

    def compose(self,grant,inbox):
        """Start a short post lease at actual admission, never at enqueue time."""
        self.check()
        require(type(inbox) is Inbox and not self.claimed and grant["kind"]=="reply",
                "already_claimed")
        self.grant=ticket(grant,self.real)
        self.binding=inbox.current(self.store,fresh=True)["binding"]
        origin=fields(self.store.read(self.root/"identity"),("instance","salt"))
        self.seed=bytes.fromhex(origin["salt"])
        require(self.instance==origin["instance"] and len(self.seed)==32 and
                address(self.seed,self.binding)==grant["address"] and not os.path.lexists(
                self.root/("reserved-"+key("slack.out",grant["instance"]))), "binding_changed")
        self.priority=self.claimed=True

    def extra(self,ident,inbox,*,initiative):
        """Issue a new single-use ticket. Operator-side only, with no destination argument."""
        self.check()
        require(type(inbox) is Inbox and not self.claimed and type(initiative) is bool,
                "already_claimed")
        self.binding=inbox.current(self.store,fresh=True)["binding"]
        origin=fields(self.store.read(self.root/"identity"),("instance","salt"))
        self.seed=bytes.fromhex(origin["salt"])
        require(self.instance==origin["instance"] and len(self.seed)==32 and
                not os.path.lexists(self.root/("reserved-"+key("slack.out",uid(ident)))),
                "binding_changed")
        if initiative:
            # A controller can abandon a ticket before it submits the first
            # part. Check for an existing group here without starting another.
            self.check_rate("initiative",REPEAT)
        self.initiative=initiative
        self.priority=self.claimed=True
        self.grant=ticket(dict(real=self.real,kind="note",instance=ident,
                               address=address(self.seed,self.binding)),self.real)
        return self.grant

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
            if self.initiative:
                self.check_rate("initiative",REPEAT)
            self.rate("outbound",3 if self.priority else MIN_SEND)
            keep[digest]=t
            atomic(recent,canonical(keep).encode())
            reservation=key("slack.out",packet["instance"])
            path=self.root/("reserved-"+reservation)
            require(not os.path.lexists(path),"already_reserved")
            write_private(path,canonical(dict(at=t,state="reserved")).encode())
            vault.sync_dir(self.root)
            self.check()
            require(self.elapsed()-self.start<=260,"slack_deadline")
            if self.initiative:
                # The operator holds the shared store lock. Reserve before
                # the irreversible call, including calls with a lost ACK.
                self.rate("initiative",REPEAT)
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
