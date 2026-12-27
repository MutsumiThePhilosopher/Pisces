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


def pending(j, thread, version):
    from .feedback import live
    rows=[r for r in j.items("reply").values() if r.data["grant"]==j.grant
          and r.data["epoch"]==j.epoch and r.data["state"]=="queued"
          and r.data["version"]==version and r.data.get("author")==thread]
    if len(rows)==1 and live(j,rows[0].data):
        return rows[0]


def offer(g, j, inv, remaining, version, *, tools=False):
    """A description of options. Never an authority."""
    if not g.paired_dm:
        return None
    entry = j.get("followup", inv.thread)
    if g.event_dm and (inv.role != "monolith" or entry):
        return None
    parts = g.reply_parts
    if inv.role=="responder":
        text = "Reply text or NO_REPLY. "
        if g.followups and remaining>=3:
            text += ("DEFER: <private work> on one line (up to 1024 UTF-8 bytes), then one "
                     "newline and one line of initial reply text requests a follow-up. ")
        op = "reply"
    elif inv.role=="monolith":
        if g.scheduling.unified_agency and pending(j,inv.thread,version):
            op = "reply"
            text = ("First reply to the current paired message. You may use tools before replying. "
                    "A literal body of NO_REPLY declines without delivery. ")
        elif entry:
            if not (g.followups and entry.data["state"]=="running" and
                    entry.data["grant"]==j.grant and entry.data["version"]==version
                    and not any(r.data["purpose"]=="answer" and r.data["thread"]==inv.thread
                                for r in j.items("part").values())):
                return None
            op = "answer"
            text = "Follow-up for the question and initial reply in focus. "
        elif g.permits_initiative(initiative_used(j)):
            if g.scheduling.unified_agency and any(
                    r.data["grant"]==j.grant and r.data["state"] in ("queued","composing","composed","delivering")
                    for r in j.items("reply").values()):
                return None
            op = "share"
            from sandbox.slack_gate import REPEAT
            text = ("Sharing is optional. This offer does not mean a message is awaiting reply. "
                    "Initiative subject to a "+str(REPEAT)+" second interval between groups. ")
            if g.event_dm:
                text += ("Use current evidence to decide whether contacting the person would help. "
                         "Ask one focused question if a missing fact blocks useful help. "
                         "Verify the effect before reporting completed work. "
                         "Stay silent if there is no concrete benefit, the matter is resolved, "
                         "or the person declined help. ")
        else:
            return None
        text += ("One sandbox_job.code without fences or other calls, or a standalone fenced Bash block. "
                 if tools else "Standalone Bash block. ")
        text += ("First line exactly continuity "+op+" <<'MESSAGE' then newline, literal message text, "
                 "then MESSAGE alone on the last line. No substitutions or other commands. ")
    else:
        return None
    if parts>1:
        text += "Separate up to "+str(parts)+" distinct parts with [[next]] alone on a line. "
    text += ("Paired DM only. Plain text up to 1600 characters and 3900 UTF-8 bytes per message. "
             "No links, addresses, angle brackets, commands, mentions or credentials.")
    return dict(operation=op, version=version, owner="monolith" if g.scheduling.unified_agency or g.event_dm else "responder", options=text)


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
    require(op in ("answer","share","reply") and text and text==text.strip()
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
