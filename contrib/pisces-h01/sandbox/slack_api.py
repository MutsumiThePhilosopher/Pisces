"""A narrow, one-workspace, one-operator Slack Web API capability.

Only the operator process imports this module. Neither the provider, the
native controller, nor code inside a shell block sees the bot token.
"""
from __future__ import annotations

import email.utils
import hashlib
import http.client
import re
import ssl
import time
import uuid

from pisces_h01.codec import Fault, Rejected, canonical, fields, parse, public_data, require
from .vault import message

SCOPES = frozenset(("chat:write", "im:write", "im:history"))
MAX_RESPONSE = 256 * 1024
URL = re.compile(r"https://[a-z0-9][a-z0-9-]{0,79}\.slack\.com/")
TS = re.compile(r"[1-9][0-9]{9}\.[0-9]{6}")
ACTIONS = ("auth.test", "conversations.open", "conversations.history", "chat.postMessage")
SLACK_FAILURES = frozenset(("invalid_auth", "not_authed", "account_inactive", "token_expired",
    "token_revoked", "not_allowed_token_type", "missing_scope", "invalid_user", "user_not_found",
    "channel_not_found", "is_archived", "not_in_channel", "restricted_action", "ratelimited",
    "enterprise_is_restricted", "access_denied", "ekm_access_denied"))


class RateLimited(Rejected):
    """No Slack error body is forwarded. Only a validated minimum wait is used."""
    def __init__(self,header):
        super().__init__("slack_ratelimited")
        value=str(header or "")
        self.delay=(max(2,int(value)) if re.fullmatch(r"[0-9]{1,9}",value) else 60)


def token_syntax(value):
    require(type(value) is str and re.fullmatch(r"xoxb-[a-zA-Z0-9_-]{20,238}", value), "bot_token_required")
    return value


def principal(value, prefix):
    require(type(value) is str and re.fullmatch("["+prefix+"][A-Z0-9]{7,20}",value), "slack_id")
    return value


def recipient(value):
    fields(value, ("workspace","user"))
    principal(value["user"],"UW")
    require(type(value["workspace"]) is str and URL.fullmatch(value["workspace"]), "workspace")
    return value


def timestamp(value):
    require(type(value) is str and TS.fullmatch(value), "slack_time")
    return value


def paired_words(value):
    from pisces_h01.library import prepare
    from pisces_h01.codec import ordinary_words
    import unicodedata
    checked=ordinary_words(public_data(unicodedata.normalize("NFKC",value)))
    return prepare(checked.encode())==(checked,0)


def safe_text(value, *, sending=False):
    """No rich messages, commands, links, notifications, attachments or secrets.

    Keep ordinary code punctuation inert. Also block Slack's angle-bracket
    syntax, which the client may interpret even if link_names is disabled.
    """
    value = message(value)
    require(len(value) <= 1600 and len(value.encode()) <= 3900 and
            not re.search(r"(?i)<[!@#]|<[^>]*\||(?:https?|ftp|file|slack|data)[:：]|"
                          r"(?:^|\s)www\.|@(here|everyone|channel)\b|\b(?:xox[a-z]-|xapp-)", value),
            "plain_text_only")
    if sending:
        require(value == value.strip() and paired_words(value)
                and not re.search(r"[<>]|(?i:\b(?:BEGIN|END) (?:PRIVATE|RSA) KEY\b|"
                                  r"(?:\w[.\w-]*@[\w-]+[.]\w+))", value), "outbound_filter")
    return value


def https(token, method, body):
    """Direct pinned-host TLS. No redirects, proxy env, retries or provider diagnostics."""
    token_syntax(token)
    require(method in ACTIONS and type(body) is dict, "slack_method")
    request=canonical(public_data(body)).encode()
    require(len(request) < 8192,"slack_body")
    context=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version=ssl.TLSVersion.TLSv1_2
    context.load_verify_locations("/etc/ssl/certs/ca-certificates.crt")
    conn=http.client.HTTPSConnection("slack.com",timeout=8,context=context)
    try:
        conn.request("POST", "/api/"+method, body=request,
                     headers={"Authorization":"Bearer "+token,"Content-Type":"application/json; charset=utf-8",
                              "Accept":"application/json","User-Agent":"Pisces-H01-private-DM/1"})
        response=conn.getresponse()
        if response.status==429:
            raise RateLimited(response.getheader("Retry-After"))
        require(response.status==200 and response.getheader("Content-Type","").split(";")[0]=="application/json",
                "slack_unconfirmed")
        result=parse(response.read(MAX_RESPONSE+1),MAX_RESPONSE)
        require(type(result) is dict and type(result.get("ok")) is bool, "slack_unconfirmed")
        if not result["ok"]:
            e=result.get("error")
            raise Rejected("slack_"+e if type(e) is str and e in SLACK_FAILURES else "slack_unconfirmed")
        date=email.utils.parsedate_to_datetime(response.getheader("Date"))
        require(date.tzinfo and abs(time.time()-date.timestamp())<=90, "slack_clock")
        scopes=frozenset(s.strip() for s in response.getheader("X-OAuth-Scopes","").split(",") if s.strip())
        return result,scopes
    except (Rejected,Fault):
        raise
    except Exception:
        raise Fault("slack_unconfirmed") from None
    finally:
        conn.close()


def bind(token, owner, *, rpc=https):
    """Resolve only the operator's DM with return_im and bind its user, team and bot."""
    recipient(owner)
    token_syntax(token)
    identity,scopes=rpc(token,"auth.test",{})
    require(identity.get("ok") is True and scopes==SCOPES, "scope_mismatch")
    require(identity.get("url")==owner["workspace"] and not identity.get("is_enterprise_install"),
            "different_workspace")
    binding=dict(team=principal(identity.get("team_id"),"T"), bot=principal(identity.get("bot_id"),"B"),
                 actor=principal(identity.get("user_id"),"UW"), peer=owner["user"])
    require(binding["actor"]!=binding["peer"],"self_loop")
    lookup,_=rpc(token,"conversations.open",dict(users=binding["peer"], return_im=True))
    room=lookup.get("channel")
    require(lookup.get("ok") is True and type(room) is dict and room.get("user")==binding["peer"]
            and room.get("is_im") is True and room.get("team",binding["team"])==binding["team"]
            and not any(room.get(k) for k in ("is_mpim","is_channel","is_ext_shared","is_archived",
                                               "is_shared","is_org_shared","is_user_deleted")), "not_operator_dm")
    return dict(binding, channel=principal(room.get("id"),"D"))


def next_message(token, binding, after, now, *, rpc=https, period_start=None):
    """One fresh post from this DM. Refuse gaps instead of paging over lost messages."""
    timestamp(after)
    room=binding["channel"]
    floor=int(now)-3600
    if period_start is not None:
        # Separate consent for the current fixed session. Never use this to
        # collect history before pairing or before the original grant.
        require(type(period_start) is int and 0<=now-period_start<10800,"period_stopped")
        floor=period_start
    oldest=max(after, f"{floor}.000000")
    data,_=rpc(token,"conversations.history",dict(channel=room,oldest=oldest,
                inclusive=False, limit=15,include_all_metadata=False))
    require(data.get("ok") is True and not data.get("has_more") and
            not (data.get("response_metadata") or {}).get("next_cursor"), "history_gap")
    items=data.get("messages")
    require(type(items) is list and len(items)<=15,"history_page")
    eligible=[]
    for row in items:
        require(type(row) is dict, "history_row")
        if row.get("user")!=binding["peer"]:
            continue
        if row.get("type")!="message" or row.get("channel",room)!=room or any(
                k in row for k in ("bot_id","app_id","bot_profile","thread_ts","subtype","edited",
                                 "files","attachments","hidden","is_ephemeral","message","reply_broadcast",
                                 "metadata","icons","username","parent_user_id")):
            continue
        if row.get("team",binding["team"])!=binding["team"] or row.get("channel_type","im")!="im":
            continue
        ts=timestamp(row.get("ts"))
        if ts<=oldest or float(ts)>now+2:
            continue
        try:
            text=safe_text(row.get("text"))
        except Rejected:
            continue
        eligible.append((ts,text))
    require(len({t for t,_ in eligible})==len(eligible), "duplicate_identity")
    return min(eligible) if eligible else None


def exchange_id(binding, key):
    """Transport deduplication only. No content, Slack ID or timestamp in the controller."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "urn:pisces:dm:"+hashlib.sha256(
           canonical([binding,key]).encode()).hexdigest()))


def post(token, binding, text, receipt, *, rpc=https):
    """At most one attempt per durable reservation. A timeout has unknown delivery."""
    from pisces_h01.codec import uid
    channel=principal(binding["channel"],"D")
    body=dict(channel=channel,text=safe_text(text,sending=True),client_msg_id=uid(receipt),
              unfurl_links=False,unfurl_media=False,link_names=False,mrkdwn=False,parse="none")
    try:
        data,_=rpc(token,"chat.postMessage",body)
        if data.get("ok") is True and data.get("channel")==channel and timestamp(data.get("ts")):
            return "delivered"
    except Rejected as exc:
        if str(exc).removeprefix("slack_") in SLACK_FAILURES:
            return "failed"
    except Exception:
        pass
    return "unconfirmed"
