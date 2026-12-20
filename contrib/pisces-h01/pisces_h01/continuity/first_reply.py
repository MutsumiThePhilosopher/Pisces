"""H03-alpha.2 offline first-reply proof; no dispatch, egress or route changes."""
from __future__ import annotations

from dataclasses import dataclass
import re

from ..codec import fields, hashed, key, require
from .communication import CONVERSATION, NEXT, parse_product, protect
from .feedback import live
from .journal import change

OPEN="continuity reply <<'MESSAGE'\n"
CLOSE="\nMESSAGE"


@dataclass(frozen=True)
class Product:
    request: str
    reply: str
    reply_ref: str
    observation_ref: str
    source: str
    segment: str
    version: int
    provider: str
    call: str|None
    parts: tuple
    result_hash: str
    digest: str


def _prove(gate, e, ident):
    j=gate.j
    require(gate.grant.purpose=="synthetic" and gate.grant.paired_dm and
            gate.cfg.shared_mind and not gate.cfg.unified_agency and
            e["role"]=="monolith" and gate.valid(e),
            "first_reply_offline_scope")
    unit=j.get("unit",e["request"],required=True)
    reply=j.get("reply",ident,required=True)
    ob=j.get("inbox",reply.data["source"],required=True)
    value=reply.data
    v=e["readset"].get(CONVERSATION)
    require(unit.data["state"]=="completed" and unit.data["accounting"]=="known"
            and unit.data.get("presented") and unit.data["receipt"].get("remote_end")
            and unit.data["receipt"].get("harness_end"),"first_reply_receipt")
    require(value["state"]=="queued" and value["grant"]==e["grant"]==j.grant and
            value["epoch"]==e["epoch"]==j.epoch and live(j,value) and
            ob.data["observation"]["source"]=="paired.dm" and
            value["incoming"] in ob.data["observation"]["refs"] and
            e["thread"] in ob.data["observation"]["threads"] and
            set(ob.domains+reply.domains)<=set(unit.data["manifest"]["domains"]),
            "first_reply_ticket")
    require(v is not None and value["version"]==v and gate.inbox.deps.valid({CONVERSATION:v})
            and value["source"] in unit.data["manifest"]["shown"] and
            any(m["kind"]=="delta" and ob.ref in m["refs"] and m["id"]==value["source"]
                for m in unit.data["manifest"]["included"]),
            "first_reply_unshown")
    return unit.data,reply,ob,v


def prepare(gate,e,ident,*,response=None,tools=()):
    """Check the full response envelope; only one verbatim reply product is allowed."""
    with gate.j._mutex:
        unit,reply,ob,v=_prove(gate,e,ident)
        result=hashed([response,tools])
        require(result==unit["receipt"]["result_hash"],"first_reply_result")
        call=None
        if e["provider"]=="deepseek":
            require(e["mode"]=="tools" and response is None and len(tools)==1,"literal_first_reply")
            item=fields(tools[0],("id","name","value"))
            require(item["name"]=="sandbox_job" and
                    re.fullmatch("[A-Za-z0-9_-]{1,128}",item["id"]),"literal_first_reply")
            code,call=item["value"],item["id"]
        else:
            require(e["provider"]=="codex" and not tools and type(response) is str
                    and response.startswith("```bash\n")
                    and response.removesuffix("\n").endswith("\n```"),"literal_first_reply")
            code=response.removesuffix("\n")[8:-4]
        require(type(code) is str and len(code.encode())<=12900 and code.startswith(OPEN)
                and code.removesuffix("\n").endswith(CLOSE),"literal_first_reply")
        body=code.removesuffix("\n")[len(OPEN):-len(CLOSE)]
        require(body==body.strip() and "MESSAGE" not in body.splitlines(),"literal_first_reply")
        parts, _=parse_product(body,gate.grant.reply_parts,reply=True)
        require(body==("\n"+NEXT+"\n").join(parts) if parts else body=="NO_REPLY",
                "literal_first_reply")
        if parts:
            protect(gate.j.control,parts,conversation=True)
        return Product(e["request"],ident,reply.ref,ob.ref,reply.data["source"],
                       reply.data["segment"],v,e["provider"],call,parts,result,hashed(parts))


def identify(gate, product):
    """Stable recognition across grants; never resolved by matching a string body."""
    return slot(gate.j,product.segment)


def slot(j, segment):
    return key("first-reply-h03-experiment",j.control.root,j.instance,segment)


def _receipt_matches(product, expected):
    body=("\n"+NEXT+"\n").join(product.parts) if product.parts else "NO_REPLY"
    code=OPEN+body+CLOSE
    if product.provider=="deepseek":
        if not product.call:
            return False
        return any(hashed([None,(dict(id=product.call,name="sandbox_job",value=code+tail),)])==expected
                   for tail in ("","\n"))
    if product.provider=="codex" and product.call is None:
        response="```bash\n"+code+"\n```"
        return any(hashed([response+tail,()])==expected for tail in ("","\n"))
    return False


def claim(gate,e,product):
    """Synthetic single-use validation ledger: no actual send capability is granted."""
    j=gate.j
    with j._mutex:
        unit,reply,ob,v=_prove(gate,e,product.reply)
        require((e["request"],reply.ref,ob.ref,reply.data["source"],reply.data["segment"],
                 v,e["provider"],unit["receipt"]["result_hash"],hashed(product.parts))==
                (product.request,product.reply_ref,product.observation_ref,product.source,
                 product.segment,product.version,product.provider,product.result_hash,product.digest),
                "first_reply_changed")
        require(type(product.parts) is tuple and all(type(x) is str for x in product.parts) and
                _receipt_matches(product,unit["receipt"]["result_hash"]),
                "first_reply_changed")
        k=identify(gate,product)
        require(not j.get("cursor",k),"first_reply_claimed")
        row=dict(request=product.request,reply=product.reply,source=product.source,
                 version=v,grant=e["grant"],epoch=e["epoch"],provider=product.provider,
                 digest=product.digest,result=product.result_hash,
                 state="proof_only" if product.parts else "no_reply")
        return j.emit("workspace.consumed",[change("cursor",k,None,row)],
                      [j.get("unit",e["request"],required=True).ref,reply.ref,ob.ref],
                      facts=dict(first_reply_synthetic=True,state=row["state"]))
