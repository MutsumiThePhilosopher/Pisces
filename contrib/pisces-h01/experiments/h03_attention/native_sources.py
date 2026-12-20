"""Read-only bridge for synthetic native Journal evidence, not a runtime hook."""
from dataclasses import dataclass

from pisces_h01.codec import key


@dataclass(frozen=True)
class Source:
    root: str
    revision: int
    input_id: str
    input_ref: str
    domains: tuple
    phase: str


def _source(view, ident):
    row=view.get("inbox",ident)
    if not row or set(row.domains)!={"synthetic"}:
        return None
    ob=row.data["observation"]
    return Source(key("segment",ob["source"],ob["segment"]),ob["revision"],ident,
                  row.ref,tuple(row.domains),ob["phase"])


def snapshot(view, input_ids):
    """Project authorized current synthetic inputs from actual stream heads."""
    active={}
    for ident in input_ids:
        source=_source(view,ident)
        if not source:
            continue
        head=view.get("stream",source.root)
        if (not head or head.data["id"]!=ident or head.data["revision"]!=source.revision
                or source.phase not in ("final","edited") or head.data["phase"]!=source.phase):
            continue
        active[source.root]=source
    return active


def observed(view, request, sources):
    """Return proof of exact sources observed by the adapter at the recorded presentation.

    Intentionally do not check current validity here: historical measurement
    survives later revisions. Rendering/projection checks snapshot separately.
    """
    row=view.get("unit",request)
    if not row or set(row.domains)!={"synthetic"} or row.data["presented"] is None:
        return None
    unit=row.data
    deltas={m["id"]:m for m in unit["manifest"]["included"] if m["kind"]=="delta"}
    source_refs={s.input_ref for s in sources}
    for s in sources:
        delta=deltas.get(s.input_id)
        if (_source(view,s.input_id)!=s or not delta or s.input_ref not in delta["refs"] or s.input_id not in unit["manifest"]["shown"]
                or not set(s.domains)<=set(delta["domains"])):
            return None
    if not source_refs:
        return None
    matches=[]
    for ref in view.order:
        if view.events[ref]["kind"]!="input.presented":
            continue
        facts=view.detail(ref)["facts"]
        if (facts["request"]==request and facts["hash"]==unit["wire_hash"]
                and facts["received_by_adapter"]==unit["presented"]
                and {s.input_id for s in sources}<=set(facts["inputs"])):
            matches.append(ref)
    return matches[0] if len(matches)==1 else None


def shown_groups(view, request, projected, sources):
    """Count complete groups that the native adapter actually received."""
    result=[]
    credited=set()
    for group in projected:
        roots=group["roots"]
        if group["parent"] and group["parent"] not in credited:
            continue
        if not all(root in sources and sources[root].revision==rev for root,rev in roots):
            continue
        event=observed(view,request,tuple(sources[root] for root,_ in roots))
        if event:
            credited.add(group["id"])
            result.append((group["id"],event))
    return tuple(result)


def fixture_cards(view, sources):
    """Build claims from version-bound synthetic structured input; no NLP inference."""
    import json
    eligible=snapshot(view,[s.input_id for s in sources.values()])
    cards=[]
    for root,source in sources.items():
        if eligible.get(root)!=source:
            continue
        content=view.get("inbox",source.input_id,required=True).data["observation"]["content"]
        try:
            body=json.loads(content)
        except (ValueError,TypeError):
            continue
        if (type(body) is not dict or set(body)!={"variable","value"}
                or type(body["variable"]) is not str or not body["variable"]
                or type(body["value"]) is not int):
            continue
        cards.append(dict(id=source.input_id,scope=list(source.domains),refs=[root],body=body))
    return cards
