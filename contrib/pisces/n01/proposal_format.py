"""A single sampled desktop input alongside optional mental updates.

The grammar only names syntactically available fields, keys and references.
It does not know the screen contents, choose an action or authorize effects.
The normal owner validates every complete result independently.
"""
import json

from . import desktop_input, theory_graph
from .decoding import FREE, format_binding as binding


def obj(fields,required=()):
    return dict(type="object",properties=fields,required=list(required),additionalProperties=False)


def choice(values):
    return dict(enum=sorted(set(values)))


def build(snap):
    names = set(snap["refs"]) | set(snap.get("figure_refs",{}))
    item = {"$ref":"#/$defs/name"}
    text = dict(type="string")
    flag = dict(type="boolean")
    common = dict(activity=text,goal=text,next=text,commitment=text)
    if names:
        common["refs"] = dict(type="array",items=item)
    common.update(finding=text,question=text,idea=text,alternative=text)
    if names:
        common["attend"] = item
    common.update(interruptible=flag,resume_when=text,reason=text)
    result = dict(why=text,expect=text)
    stream = dict(type="string",pattern=desktop_input.pattern(snap))
    # A direct input may start the answer. A reflection need not lead to
    # any input. No proposal is forced when the model closes the object.
    modes = [obj(dict(**common,**result,done=flag)),
             obj(dict(**common,revisit_s=dict(type="number"),**result)),
             obj(dict(**common,input=stream,**result),("input",))]
    pending = snap.get("delta_refs",{})
    if pending:
        dispositions = choice(["adopted","contested","deferred","irrelevant"])
        modes.append(obj(dict(**common,uptake=obj({k:dispositions for k in pending})),("uptake",)))
    if snap.get("middle"):
        from .knowledge import grammar
        modes.extend(grammar(snap,common,obj,choice))
    reviews = [k for k,d in snap.get("reviews",{}).items() if not d["visible"].get("只显示开头")]
    if names and reviews:
        modes.append(obj(dict(**common,corrects=dict(type="array",items=choice(reviews),minItems=1)),
                         ("refs","corrects")))
    prior = snap.get("theories",{})
    concepts = [k for k,v in prior.items() if v["类型"]=="concept"]
    if not snap.get("implicit") and names and "theories" in snap:
        for kind,keys in theory_graph.FORMS.items():
            if kind=="bridge" and len(concepts)<2:
                continue
            fields = {k:choice(concepts) if k in ("left","right") else text for k in keys}
            fields["against"] = dict(type="array",items=item)
            if prior:
                fields["needs"] = dict(type="array",items=choice(prior))
            old = [k for k,v in prior.items() if v["类型"]==kind]
            if old:
                fields.update(replaces=choice(old),migration=text)
            modes.append(obj({**common,kind:obj(fields,keys),**result},("refs",kind)))
    shape = dict(anyOf=modes)
    if names:
        shape["$defs"] = dict(name=choice(names))
    # Preserve property order through the canonical JSON transport.
    schema = json.dumps(shape,ensure_ascii=False,separators=(",",":"))
    return (FREE if snap.get("implicit") else "")+schema
