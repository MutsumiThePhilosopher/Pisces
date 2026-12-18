"""Read-only comparisons over adjacent, operator-fetched public editions.

The only fact measured here is whether normalized digital reports differ.
No statement about the world described by a report is verified. The
retrieval clock, source name and URL cannot by themselves cause a change.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

from . import web
from .codec import canonical, hashed, key, number, one, parse, require

TOPIC="web.snapshot.v1"


def describe(item):
    web.validated([item])
    values="articles" if item["source"]=="science" else "samples"
    return dict(source=item["source"],fetched_ms=item["fetched_ms"],
                digest=hashed(item), content_hash=hashed({values:item[values]}))


def comparison(before, after, source):
    """Missing, stale, mixed-schema or non-adjacent data provide no comparison."""
    output=dict(edition=after["edition"], source=one(source,web.SOURCES), topic=TOPIC,
                status="unobserved", subject="normalized_report_only")
    if not before or before["edition"]+1!=after["edition"]:
        return output
    def locate(offer):
        return next((s for s in offer["sources"] if s["source"]==source),None)
    a,b=locate(before),locate(after)
    if not a or not b or not a.get("content_hash") or not b.get("content_hash"):
        return output
    if b["fetched_ms"]<=a["fetched_ms"]:
        return output
    output.update(previous=before["edition"], earlier_ms=a["fetched_ms"], acquired_ms=b["fetched_ms"],
                  status="same" if b["content_hash"]==a["content_hash"] else "changed")
    return output


def transitions(prior, current):
    if not prior:
        return
    before,after=prior["payload"],current["payload"]
    for s in after["sources"]:
        item=comparison(before,after,s["source"])
        if item["status"]=="unobserved":
            continue
        instance=key(TOPIC,prior["step_id"],current["step_id"],item["source"])
        yield (item["source"],item["status"],item["acquired_ms"],instance)


def record(r, previous, current):
    if previous is None:
        return
    read=r.store.adapter.original
    for source,status,at,instance in transitions(read(r.db,previous),read(r.db,current)):
        r.signal(TOPIC,source,status,[previous,current],occurred_at=at,instance=instance)


def edition(folder,index):
    from .library import checked, validate_meta
    report=parse(checked(folder/f"{index}.json",4096))
    validate_meta(report)
    require(report["edition"]==index,"edition")
    return report


def checked_data(folder,meta,source):
    from .library import checked
    source=one(source,web.SOURCES)
    descriptor=next((x for x in meta["sources"] if x["source"]==source),None)
    if descriptor is None:
        return None
    raw=checked(folder/f'{meta["edition"]}-{source}.json',8192)
    require(hashlib.sha256(raw.encode()).hexdigest()==descriptor["digest"],"changed_source")
    data,=web.validated([parse(raw)])
    require(data["source"]==source and data["fetched_ms"]==descriptor["fetched_ms"],"source")
    if "content_hash" in descriptor:
        require(describe(data)==descriptor,"changed_source")
    return data


def search(folder,latest,needle):
    """Local only. No requests to a search provider and no private draft or notes."""
    require(isinstance(needle,str) and needle.isprintable() and 1<=len(needle.strip())<=64
            and len(needle)<=64,"search")
    term=unicodedata.normalize("NFKC",needle).casefold().strip()
    require(term,"search")
    seen=set()
    found=[]
    covered=0
    for n in range(latest,0,-1):
        content=checked_data(folder,edition(folder,n),"science")
        if not content:
            continue
        covered+=1
        for row in content["articles"]:
            token=hashed(row)
            if token in seen:
                continue
            seen.add(token)
            if len(found)<8 and any(term in row[k].casefold() for k in ("headline","summary")):
                found.append(dict(edition=n,headline=row["headline"],published_ms=row["published_ms"]))
    return dict(scope="local_science_excerpts",untrusted=True,available_editions=covered,
                status="unverified_public_report" if covered else "unobserved",matches=found)


def query(folder,meta,verb,args):
    latest=meta["edition"]
    if verb=="web find" and len(args)==1:
        return search(folder,latest,args[0])
    if verb=="web list" and not args:
        return dict(edition=latest,trust="unverified_public_reports",network="offline",
                    available=[x["source"] for x in meta["sources"]],
                    compare=dict(topic=TOPIC,matcher="event/v1",outcomes=["changed","same"],
                                 meaning="First new comparison in the forecast window. "
                                         "Only the report data, not physical events. Missing pairs do not count."))
    require(verb in ("web read","web compare") and len(args) in (1,2),"usage")
    source=one(args[0],web.SOURCES)
    if len(args)==2:
        require(re.fullmatch(r"[1-9][0-9]{0,2}",args[1]),"edition")
        meta=edition(folder,number(int(args[1]),1,latest,integer=True))
    now=meta["edition"]
    data=checked_data(folder,meta,source)
    if verb=="web compare":
        previous=edition(folder,now-1) if now>1 else None
        if previous:
            checked_data(folder,previous,source)
        return comparison(previous,meta,source)
    if data is None:
        return dict(edition=now,source=source,status="unobserved")
    return dict(status="unverified_public_report",edition=now,data=data)
