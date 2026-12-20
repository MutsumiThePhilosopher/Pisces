"""One direct conversation in the actual Headlong root, without Slack credentials.

The isolated controller receives an opaque address and a grant nonce. The
operator alone knows the workspace, actual DM and credential. Native chat
and upstream Slack outbound own the message step and the delivery notice.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import uuid

from pisces_h01 import budget, experience, library
from pisces_h01.adapter import append
from pisces_h01.codec import (Rejected, canonical, fields, key, one, parse, require, uid)
from pisces_h01.config import Control
from pisces_h01.runtime import describe, replay, session
from pisces_h01.store import state_digest, value
from . import slack_api, slack_gate
from .native import BASE
from .public_io import fingerprint

# Upstream is part of the verified release. No Slack SDK, local installation,
# user's PATH or plugin lookup is present in this namespace.
sys.path.insert(0,str(BASE.parents[1]/"slack/src"))
from headlong_slack import mindlog, naming, outbound, slackfmt
from headlong_slack.state import ActiveThreads
sys.path.pop(0)


def transport(g):
    return "slack" if g["real"] else "slack-sim"


def account(g):
    return experience.account_id(transport(g),g["address"])


def at_root(r, grant):
    r.drain()
    require(r.cfg["identity_scope"]=="single_user" and r.control.identity.name=="pisces" and
            not experience.quarantined(r.db) and naming.is_slack_name(grant["address"]),
            "slack_denied")
    require(not value(r.db,"SELECT 1 FROM observed_instances WHERE instance=?",
                      (grant["instance"],)), "repeated_exchange")
    if grant["kind"]=="note":
        require(value(r.db,"SELECT visible FROM accounts WHERE id=? AND NOT contact",(account(grant),)),
                "first_private_message_required")
    return r.signal(transport(grant)+"."+grant["kind"],grant["address"],"reserved",
                    instance=grant["instance"])


def propose_draft(row,c,run,repo):
    """Only a current, dedicated note grant enables this single proposal."""
    fields(row,("type","content"))
    require(c.identity.name=="pisces" and c.cfg["identity_scope"]=="single_user" and
            not c.cfg["external_delivery_enabled"],"no_note_grant")
    text=slack_api.safe_text(row["content"],sending=True)
    with session(c,timeout=.5) as r:
        require(r.sync() and not experience.quarantined(r.db),"slack_denied")
        offer=r.db.execute("SELECT id,seq FROM events WHERE kind='library.offered' "
                           "ORDER BY seq DESC LIMIT 1").fetchone()
        require(offer and r.store.adapter.original(r.db,offer["id"])["payload"].get("slack")=="note"
            and value(r.db,"SELECT 1 FROM steps WHERE id=? AND branch=? AND seq>? AND kind='shellm-run'",
                      (uid(run),c.root,offer["seq"]))
            and not value(r.db,"SELECT 1 FROM steps WHERE kind='slack-draft' AND seq>?",(offer["seq"],)),
            "no_note_grant")
        return append(c.trajectories,c.root,dict(type="slack-draft",source="monolith",content=text,
                      step_id=str(uuid.uuid4()),run_id=run),binary=repo/"bin/traj")


def verified_body(text):
    body=slack_api.safe_text(text,sending=True)
    rendered=slackfmt.to_mrkdwn(slackfmt.strip_leaked_command(text)).strip()
    require(body==rendered and slackfmt.chunk(rendered)==[body],"plain_text_only")
    return body


def protect(c,body):
    """Refuse long verbatim quotations. This does not detect all paraphrases."""
    normalized=fingerprint(body)
    width=10 if re.search("[一-龥]",body) else 24
    if len(normalized)<width:
        return
    parts=[normalized[i:i+width] for i in range(0,len(normalized)-width+1,max(1,width//2))]
    def compare(text):
        source=fingerprint(text)
        require(not any(segment in source for segment in parts),"private_excerpt")
    compare(library.checked(c.identity/"library/draft.md",library.MAX_DRAFT))
    size=0
    for f in c.work.iterdir():
        if library.NOTE.fullmatch(f.name):
            size+=f.lstat().st_size
            require(size<=2*1024*1024 and f.is_file() and not f.is_symlink(),"private_notes")
            compare(library.checked(f,2*1024*1024))


def check_reply(row, grant, incoming):
    require(row["type"]=="message" and row["source"]=="chat" and row["from"]=="pisces"
            and row["to"]==grant["address"] and row.get("reply_to")==incoming
            and not set(row).intersection(("follow_up","filename","file","reaction","content_b64",
                                           "source_url","thread_ts","key","simulated")), "not_approved_text")
    uid(row["step_id"])
    if grant["kind"]=="reply":
        uid(incoming)
    else:
        require(incoming is None,"note_only")


class Declined(BaseException):
    """Exit the upstream loop without fabricating either success or failure.

    Its general transport exception handler records a failure. A simulated
    post, a local veto and an ambiguous timeout need distinct receipts.
    """


class SinglePost:
    def __init__(self,row,g,incoming,submit=None):
        self.submit=submit
        self.row,self.grant,self.incoming=row,g,incoming
        self.polls=0
        self.result=None

    def is_set(self):
        # The upstream follower makes exactly one pass over a frozen suffix.
        self.polls+=1
        return self.polls>1

    def chat_postMessage(self, *, channel,thread_ts,text,unfurl_links):
        require(self.result is None and thread_ts is None and unfurl_links is False
                and channel==naming.decode(self.grant["address"]).channel
                and text==self.row["content"], "changed_destination")
        item=dict(out=self.row["step_id"],incoming=self.incoming,body=text,
                  instance=self.grant["instance"])
        if self.submit is not None:
            ack={"post":self.submit(slack_gate.envelope(item,self.grant))}
        else:
            print(canonical(dict(private_dm=slack_gate.envelope(item,self.grant))),flush=True)
            ack=fields(parse(sys.stdin.buffer.readline(257),256),("post",))
        self.result=one(ack["post"],slack_gate.OUTCOMES[:-1])
        require(self.grant["real"] or self.result in ("skipped","simulated"),"simulated_only")
        if self.result!="delivered":
            raise Declined()
        return {}


def bridge(n,g,row,incoming,permit,*,submit=None,conversation=False):
    check_reply(row,g,incoming)
    with tempfile.TemporaryDirectory(dir=n.home/"tmp") as folder:
        cfg=SimpleNamespace(serve_root=n.repo,identity_dir=n.id,identity=n.name,state_dir=Path(folder))
        trail=mindlog.find_trajectory(n.id)
        require(trail==n.log,"wrong_trajectory")
        # Pass only this newly authorized step and its already drained suffix
        # to the stock bridge. No historical sends or generic catch-up.
        with trail.open("rb") as f:
            offset=None
            while (raw:=f.readline()):
                if parse(raw,len(raw)).get("step_id")==row["step_id"]:
                    require(offset is None,"duplicate_native_step")
                    offset=f.tell()-len(raw)
        require(offset is not None,"missing_outbound")
        tail,_=mindlog.read_new(trail,offset)
        require([m for m in tail if m["type"]=="message"]==[row],"new_messages")
        client=SinglePost(row,g,incoming,submit)
        if permit:
            try:
                body=verified_body(row["content"])
                if not conversation:
                    protect(Control(n.home/"private"),body)
            except (Rejected,OSError,UnicodeError):
                permit=False
        if permit:
            (cfg.state_dir/"cursor").write_text(str(offset)+" "+str(trail.resolve()))
            try:
                outbound.run(cfg,client,ActiveThreads(cfg.state_dir/"threads"),client)
            except Declined:
                pass
        result=client.result or "skipped"
        if result in ("skipped","simulated"):
            outbound._notice(cfg,trail,row,"skipped",reason=result)
        elif result=="failed":
            outbound._notice(cfg,trail,row,"failed",reason="slack_rejected")
        elif result=="unconfirmed":
            # Never tell the identity to retry a message Slack may have accepted.
            n.append("delivery",source=outbound.SOURCE,transport=outbound.TRANSPORT,to=g["address"],
                     status="unconfirmed",trigger_step=row["step_id"],
                     content="Slack delivery unconfirmed. Do not resend.")
        return result


def finish(n,c,g,prior,anchor,*,incoming=None,out=None):
    """Separate initiative grants still require all workers to have stopped."""
    cap=budget.snapshot(c.directory)
    require(cap and cap["paused"] and not (n.run/"dispatcher.token").exists() and
            not (n.run/"step_pids").exists() and not c.cfg["external_delivery_enabled"],"not_stopped")
    if g["kind"]=="note":
        new=n.rows()[prior:]
        drafts=[s for s in new if s["type"]=="slack-draft"]
        runs=[s["step_id"] for s in new if s["type"]=="shellm-run"]
        require(len(drafts)<=1 and len(runs)==1,"extra_drafts")
        if drafts:
            draft=drafts[0]
            require(draft["source"]=="monolith" and draft["run_id"]==runs[0],"draft_origin")
            body=slack_api.safe_text(draft["content"],sending=True)
            n.call("chat","send","--to",g["address"],data=body)
            out,=[s for s in n.rows()[prior:] if s["type"]=="message"]
            require(out["content"]==body,"changed_message")
    if out is None:
        return "no-reply"
    return dispatch(n,c,g,prior,anchor,incoming,out,early=False)


def ready_reply(n,c,g,prior,anchor,incoming,*,allow_failed=False):
    """Freeze exactly one original responder decision, before the notes request."""
    steps=n.rows()[prior:]
    decisions=[s for s in steps if s["type"]=="observation" and
               s.get("trigger_step")==incoming and s.get("source")=="responder"
               and s.get("decision") in ("replied","no-reply","reply-failed")]
    if not decisions:
        return None
    require(len(decisions)==1 and (allow_failed or decisions[0]["decision"]!="reply-failed") and
            g["kind"]=="reply" and not any(s["type"] in ("delivery","slack-draft")
                                          for s in steps),"reply_boundary")
    msgs=[s for s in steps if s["type"]=="message"]
    require(msgs and msgs[0]["step_id"]==incoming and msgs[0]["source"]=="chat" and
            msgs[0]["key"]=="slack."+anchor and msgs[0]["from"]==g["address"] and
            msgs[0]["to"]==n.name,"reply_source")
    if decisions[0]["decision"] in ("no-reply","reply-failed"):
        require(len(msgs)==1,"unexpected_outbound")
        return decisions[0]["decision"]
    require(len(msgs)==2 and steps.index(msgs[1])<steps.index(decisions[0]),"reply_order")
    return dispatch(n,c,g,prior,anchor,incoming,msgs[1],early=True)


def dispatch(n,c,g,prior,anchor,incoming,out,*,early,submit=None,extra=None,conversation=False):
    """This one-use ticket has no generic send capability in any worker."""
    check_reply(out,g,incoming)
    cap=budget.snapshot(c.directory)
    if conversation:
        require(early and cap and cap["mode"]=="continuity" and callable(submit) and
                c.identity.name=="pisces" and (incoming and g["kind"]=="reply"
                     or callable(extra) and g["kind"]=="note"),"pair_scope")
    if extra is not None:
        require(early and not incoming and g["kind"]=="note" and cap and
                cap["mode"]=="continuity" and callable(extra) and callable(submit),"part_scope")
        extra()
    require(cap and cap["calls_used"] and not c.cfg["external_delivery_enabled"] and
            c.cfg["identity_scope"]=="single_user" and
            ((early and (extra is not None or incoming and g["kind"]=="reply") and not cap["paused"] and not cap["expired"])
             or (not early and cap["paused"])),"reply_authority")
    # A foreground reply uses its narrower, operator-issued ticket. Never
    # toggle the general delivery flag in the setting shared with live workers.
    enabled=c if early else c.configure({"external_delivery_enabled":g["real"]})
    try:
        with session(enabled) as r:
            r.drain()
            require(not experience.quarantined(r.db) and r.store.ref(out["step_id"])["branch"]==c.root,
                    "untrusted_outbound")
            if incoming:
                require(value(r.db,"SELECT 1 FROM messages WHERE step=? AND account=?",
                              (incoming,account(g))),"unverified_sender")
            grant=r.authority(dict(account=account(g),visible=True,contact=True,
                                      reason="One operator-authorized private "+g["kind"]))
            receipt=r.signal(transport(g)+".out",g["address"],"reserved",[anchor,out["step_id"],grant],
                             instance=key("slack.out",g["instance"]))
            require(value(r.db,"SELECT contact FROM accounts WHERE visible AND id=?",(account(g),)),
                    "contact_refused")
        latest=budget.snapshot(c.directory)
        if extra is not None:
            extra()
        permit=not latest["expired"] and ((early and not latest["paused"] and
                       (g["kind"]=="reply" or extra is not None))
                       or (not early and (enabled.cfg["external_delivery_enabled"] or not g["real"])))
        outcome=bridge(n,g,out,incoming,permit,submit=submit,conversation=conversation)
        deliveries=[s for s in n.rows()[prior:] if s["type"]=="delivery" and
                    (extra is None or s.get("trigger_step")==out["step_id"])]
        require(len(deliveries)==1,"missing_delivery_notice")
        actual=deliveries[0]
        expected="skipped" if outcome=="simulated" else outcome
        require(actual["trigger_step"]==out["step_id"] and actual["to"]==g["address"] and
                actual["source"]=="slack-bridge" and actual["transport"]=="slack" and
                actual["status"]==expected,"delivery_mismatch")
        with session(enabled) as r:
            r.signal(transport(g)+".result",g["address"],outcome,[receipt,actual["step_id"]])
            r.authority(dict(account=account(g),visible=True,contact=False,reason="Single permission spent"))
    finally:
        if not early:
            enabled.configure({"external_delivery_enabled":False})
    if early:
        return outcome
    with session(c) as r:
        r.drain()
        require(state_digest(r.db)==replay(c)["digest"] and not describe(r.db)["faults"]
                and not value(r.db,"SELECT contact FROM accounts WHERE id=?",(account(g),)),
                "slack_replay")
    return outcome
