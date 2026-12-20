"""Explicit outbound products. No address, grant, status or kind supplied by a message."""
from __future__ import annotations

from ..codec import require
from .threads import prose

CONVERSATION = "paired.conversation"
NEXT = "[[next]]"
ACK = ("sent","simulated")


def initiative_used(j):
    return len({x.data["group"] for x in j.items("part").values() if
                x.data["purpose"]=="share" and x.data["grant"]==j.grant})


def offer(g, j, inv, remaining, version):
    """A description of options. Never an authority."""
    if not g.paired_dm:
        return None
    entry = j.get("followup", inv.thread)
    parts = g.reply_parts
    if inv.role=="responder":
        text = ("Write the reply itself. Or NO_REPLY. A straightforward answer may be complete. ")
        if g.followups and remaining>=3:
            text += ("When the question would benefit from more reflection or checking, you may "
                     "give a useful initial answer now and hand off the deeper question. In that "
                     "case write DEFER: followed by the work on one line, then a newline and only "
                     "the first message. The handoff stays private. You can give a provisional "
                     "answer without claiming you checked anything. No automatic filler. ")
        else:
            text += "Further work is unavailable in this reply. Do not defer. "
        op = "reply"
    elif inv.role=="monolith":
        if entry:
            if not (g.followups and entry.data["state"]=="running" and
                    entry.data["grant"]==j.grant and entry.data["version"]==version
                    and not any(r.data["purpose"]=="answer" and r.data["thread"]==inv.thread
                                for r in j.items("part").values())):
                return None
            op = "answer"
            text = ("The first message has already been handled. The original question and "
                    "initial response are in the focus. You may investigate further and offer "
                    "a distinct follow-up to that question. ")
        elif initiative_used(j)<g.initiative_limit:
            op = "share"
            text = ("You can start a conversation with the paired person if you want. "
                    "This is optional. Respect quiet and do not duplicate a reply. ")
        else:
            return None
        text += ("To propose a finished message use a standalone Bash block consisting only of "
                 "continuity "+op+" <<'MESSAGE' on its own first line, literal plain text on "
                 "the following lines, then MESSAGE alone on the last line. No variables, "
                 "files, or commands. Check the receipt before assuming delivery. ")
    else:
        return None
    if parts>1:
        text += ("If distinct parts read more naturally, separate them with an exact [[next]] "
                 "line, at most "+str(parts)+" messages. An initial deferred answer is one message.")
    text += " Each message is plain text, up to 1600 characters and 3900 UTF-8 bytes."
    return dict(operation=op, version=version, owner="responder", options=text)


def parse_product(text, count, *, defer=False, reply=False):
    from sandbox.slack_native import verified_body
    text = prose(text, 12800).strip()
    if text=="NO_REPLY" and reply:
        return (), None
    work = None
    if text.startswith("DEFER:"):
        first, nl, text = text.partition("\n")
        require(reply and defer and nl and text and text==text.strip() and
                text.count("\n")==0, "defer_not_authorized")
        work = prose(first[6:].strip(), 1024)
        count = 1
    parts = text.split("\n"+NEXT+"\n")
    require(1<=len(parts)<=count and len(parts)==len(set(parts)) and
            all(NEXT not in s and "DEFER:" not in s and "NO_REPLY" not in s
                and not s.lstrip().startswith('{"action"') for s in parts), "message_parts")
    return tuple(verified_body(s) for s in parts), work


def literal(op, text):
    require(op in ("answer","share") and text and text==text.strip()
            and "MESSAGE" not in text.splitlines(), "literal_message")
    return "continuity "+op+" <<'MESSAGE'\n"+text+"\nMESSAGE"


def protect(c, parts, *, conversation=False):
    # A paired conversation can refer to the owner's book and the identity's
    # own notes. Still inspect split credentials as one unit. Other channels
    # keep their own policies, including independent unsolicited posts.
    from ..codec import public_data
    if conversation:
        require(c.cfg["identity_scope"]=="single_user" and c.identity.name=="pisces","pair_scope")
        from sandbox.slack_api import paired_words
        together="".join(parts)
        public_data(together)
        require(paired_words(together),"outbound_filter")
        return
    from sandbox.slack_native import protect as check
    for p in parts:
        check(c,p)
    if len(parts)>1:
        check(c,"".join(parts))
