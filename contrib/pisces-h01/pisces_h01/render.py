"""H01-specific text formatting at the native prompt boundary.

No command interpretation, filesystem access, context grants or model calls here.
Large fields travel over stdin. None are taken from environment variables.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys

from .codec import canonical, fields, parse, require
from .meter import Meter, OUTER_FRAME, TARGETS

NOTES = """Private person notes v2. Update from the supplied conversation where warranted.
Preserve supported material and distinguish dated reports, corrections and uncertain interpretations by source.
No invented facts, secrets, keys or credentials. Return the complete notes, or UNCHANGED to retain the previous version."""


def parts(data, n):
    fields=data.split("\0")
    require(len(fields)==n, "render_fields")
    return fields


def notes(data):
    history,previous=parts(data,2)
    rows=json.loads(history)
    require(type(rows) is list and rows,"notes_history")
    messages=[dict(role="user",content=canonical(
        {k:row[k] for k in ("step_id","ts","from","to","content","reply_to") if k in row}))
        for row in rows]
    messages.append(dict(role="user",content=canonical(dict(previous_notes=previous,
        version=hashlib.sha256(previous.encode()).hexdigest() if previous else None))))
    import os
    sid=os.environ.get("HEADLONG_H01_NOTE_SOURCE","")
    if sid and os.environ.get("HEADLONG_H01_NATIVE_HISTORY")=="1":
        from .codec import uid
        messages[-1].update(note_from=uid(sid))
    return canonical(messages)


def reply(data,managed,structured):
    base,peer=parts(data,2)
    system=f"{base}\nConversation with {peer}. Respond to the latest message using the available protocol."
    if not managed:
        system+=("\nJSON fields action (reply, defer, no_reply), message (empty for no_reply) and request "
                 "(one line for defer, otherwise empty)." if structured else
                 "\nReply text, NO_REPLY, or DEFER: <work> followed on the next line by the initial reply.")
    return system


SUMMARIES={
    "rollup":"""Trajectory rollup v2. Summarize the dated records or child summaries.
Attribute interpretations and uncertainty. When the supplied evidence corrects a child,
quote its supplied [id,...] prefix verbatim. Use only supplied references.
JSON only: {"summary":string,"themes":[string],"step_ids":[step ID]}.""",
    "episode":"""Trajectory episode v2. Summarize the supplied records with source attribution.
Keep interpretations and uncertainty distinct. Cite only supplied step IDs.
JSON only: {"title":string,"summary":string,"themes":[string],"notable_steps":[{"step":ID,"note":string}]}.""",
    "overview":"""Trajectory overview v2. Synthesize the supplied chronological episodes.
Preserve attribution and uncertainty. Cite only the supplied episode indices and their notable steps.
JSON only: {"arc":string,"themes":[{"name":string,"description":string,"episodes":[index],"key_steps":[{"step":ID,"note":string}]}]}."""
}

# References come from the renderer's left column, never from the body.
# Older immutable summaries use 8-character references. New renders keep the
# full UUID so distinct source events with the same prefix remain resolvable.
_ID=r"[a-f0-9]{8}(?:(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})?"
_IDS=rf"\[({_ID}(?:,{_ID})*)\]"
REFS=re.compile("^"+_IDS+" ",re.M)
CITATION=re.compile(_IDS)


def validate_summary(kind,source,answer):
    def strings(values):
        require(type(values) is list and all(type(x) is str for x in values),"summary_text")
    def links(items,allowed):
        require(type(items) is list,"summary_links")
        for obj in items:
            fields(obj,("step","note"))
            require(type(obj["step"]) is str and obj["step"] in allowed and
                    type(obj["note"]) is str,"summary_reference")
    data=parse(answer,OUTER_FRAME)
    if kind=="overview":
        fields(data,("arc","themes"))
        require(type(data["arc"]) is str and type(data["themes"]) is list,"overview")
        numbered={x["idx"]:{s["step"] for s in x["notable_steps"]} for x in json.loads(source)}
        for row in data["themes"]:
            fields(row,("name","description","episodes","key_steps"))
            strings([row["name"],row["description"]])
            require(type(row["episodes"]) is list and
                    all(type(k) is int and k in numbered for k in row["episodes"]),"overview_index")
            links(row["key_steps"],set().union(*(numbered[k] for k in row["episodes"])))
    else:
        rollup=kind=="rollup"
        fields(data,("summary","themes","step_ids") if rollup else
                    ("title","summary","themes","notable_steps"))
        strings(data["themes"])
        strings([data["summary"]])
        prefixes=set(REFS.findall(source))
        ids={x for ref in prefixes for x in ref.split(",")}
        require(ids and all(x in prefixes for x in CITATION.findall(data["summary"])),"summary_source")
        if rollup:
            strings(data["step_ids"])
            require(set(data["step_ids"])<=ids,"summary_reference")
        else:
            strings([data["title"]])
            links(data["notable_steps"],ids)
    return canonical(data)


def raw_tail(target,stream):
    """Whole newest TSV records by token cost. Root data stays in the native cache."""
    from collections import deque
    target=int(target)
    require(0<target<=max(TARGETS),"render_target")
    count=Meter("codex").text
    used=0
    queue=deque()
    for line in stream:
        size=count(line.split("\t",4)[3]+"\n")
        queue.append(size)
        used+=size
        while used>target:
            used-=queue.popleft()
    return len(queue)


def render(args,managed):
    if len(args)==2 and args[0]=="raw-tail":
        return print(raw_tail(args[1],sys.stdin))
    data=sys.stdin.buffer.read(OUTER_FRAME+1)
    require(len(data)<=OUTER_FRAME,"render_transport")
    body=data.decode()
    if len(args)==2 and args[1] in SUMMARIES and args[0]=="summary":
        result=SUMMARIES[args[1]]
    elif len(args)==2 and args[1] in SUMMARIES and args[0]=="validate":
        result=validate_summary(args[1],*parts(body,2))
    elif args==["notes-system"]:
        result=NOTES
    elif args==["notes"]:
        result=notes(body)
    elif args in (["reply","0"],["reply","1"]):
        result=reply(body,managed,args[1]=="1")
    else:
        require(False,"render_task")
    print(result)
