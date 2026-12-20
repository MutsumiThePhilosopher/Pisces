"""Reversible, one-provider deltas. The only reference store is the active prefix."""
from __future__ import annotations

from ... import meter
from ...codec import canonical, fields, hashed, parse, require
from ..journal import integer
from ..parts import SEP,slices

HEADER="[Pisces continuity data]\n"
TABLES=(("current_wake","recent"),("paired_feedback","recent"),("recent_activity","recent"),
        ("broadcast",None),("deltas",None),("shared_working_memory",None),
        ("shared_workspace",None),("shared_focus",None))


def read(item):
    fields(item,("role","content"))
    text=item["content"]
    require(item["role"]=="user" and text.startswith(HEADER),"continuity_marker")
    obj=parse(text[len(HEADER):],meter.INPUT_FRAME)
    require(type(obj) is dict and obj.get("schema")=="pisces.input/2","continuity_schema")
    return obj


def write(data):
    return dict(role="user",content=HEADER+canonical(data))


def table(item,child):
    if child is None:
        return item
    return item.get(child) if type(item) is dict else None


def replace(data,k,child,rows):
    data[k]=rows if child is None else {**data[k],child:rows}


# Only static descriptions can inherit at this level. Always transmit live
# permissions, balances and public request counters when available changes.
DESCRIPTIONS = ("private_files", "public_https", "originals")


def capabilities(state):
    orientation=state.get("orientation")
    value=orientation.get("available") if type(orientation) is dict else None
    return value if type(value) is dict else {}


def compact_capabilities(before,delta):
    current=capabilities(delta)
    old=capabilities(before)
    require("unchanged" not in current,"nested_reference")
    same=[k for k in DESCRIPTIONS if k in old and k in current
          and canonical(current[k])==canonical(old[k])]
    if same:
        kept={k:v for k,v in current.items() if k not in same}
        delta["orientation"]=dict(delta["orientation"],available=dict(kept,unchanged=same))


def restore_capabilities(previous,state):
    current=capabilities(state)
    if "unchanged" not in current:
        return
    old=capabilities(previous)
    same=current.pop("unchanged")
    require(type(same) is list and same and
            same==[k for k in DESCRIPTIONS if k in same and k in old and k not in current],
            "missing_capability_reference")
    current.update({k:old[k] for k in same})


def state_delta(before,after):
    # The changed fields, plus the retained ones, are the entire new state.
    # If a field disappeared (e.g. an expired offer), it cannot be inherited.
    delta={k:v for k,v in after.items() if k=="schema" or k not in before or before[k]!=v}
    delta["unchanged"]=sorted(after.keys()-delta.keys())
    compact_capabilities(before,delta)
    for k,child in TABLES:
        old,new=table(before.get(k),child),table(delta.get(k),child)
        if type(old) is not list or type(new) is not list:
            continue
        positions={hashed(row):i for i,row in enumerate(old)}
        result=[]
        for row in new:
            require(type(row) is dict and "prior_index" not in row,"delta_row")
            index=positions.get(hashed(row))
            result.append(row if index is None else {"prior_index":index})
        replace(delta,k,child,result)
    # The previous frame may have carried a paired utterance in deltas
    # (plus its answer in the receipt). A new orientation need not copy the
    # answer or the utterance just because that input cursor has moved.
    prior=before.get("paired_feedback",{}).get("recent",[])
    entries=delta.get("paired_feedback",{}).get("recent",[])
    if prior and entries:
        inputs={x["id"]:x for x in before.get("deltas",[])}
        for i,row in enumerate(entries):
            if "received" not in row or row.get("source") not in inputs:
                continue
            for n,old in enumerate(prior):
                if old.get("received_in_deltas") and old.get("source")==row["source"]:
                    item={k:v for k,v in old.items() if k!="received_in_deltas"}
                    item["received"]=inputs[old["source"]]["content"]
                    if item==row:
                        entries[i]=dict(prior_exchange=n)
                    break
    return delta


def state_apply(previous,item):
    state=read(item)
    if "unchanged" not in state:
        require("unchanged" not in capabilities(state),"orphaned_capability_reference")
        return state
    same=state.pop("unchanged")
    require(previous is not None and type(same) is list and
            all(type(k) is str for k in same) and len(set(same))==len(same) and
            set(same)<=previous.keys() and set(same).isdisjoint(state),"missing_reference")
    restore_capabilities(previous,state)
    for k,child in TABLES:
        rows=table(state.get(k),child)
        if type(rows) is not list:
            continue
        old=table(previous.get(k),child)
        full=[]
        for row in rows:
            if type(row) is dict and "prior_index" in row:
                fields(row,("prior_index",))
                require(type(old) is list and old,"missing_reference")
                row=old[integer(row["prior_index"],0,len(old)-1)]
            elif k=="paired_feedback" and "prior_exchange" in row:
                fields(row,("prior_exchange",))
                indexed=old[integer(row["prior_exchange"],0,len(old)-1)]
                require(indexed["received_in_deltas"],"missing_reference")
                entry=next((x for x in previous["deltas"] if x["id"]==indexed["source"]),None)
                require(entry,"missing_reference")
                row={name:v for name,v in indexed.items() if name!="received_in_deltas"}
                row.update(received=entry["content"])
            full.append(row)
        replace(state,k,child,full)
    return {**state,**{k:previous[k] for k in same}}


def confirmed(messages):
    """Resolve the actual submitted bytes, not a local 'ever presented' flag."""
    state=None
    through=0
    for row in messages:
        if row["role"]=="user":
            frame=fields(parse(row["content"],meter.INPUT_FRAME),
                         ("segment","after","through","input"))
            require(frame["after"]==through and through<=frame["through"],"delta_cursor")
            through=frame["through"]
            state=state_apply(state,frame["input"][-1])
    require(state is not None,"missing_state")
    return write(state)


def native_delta(entries,groups,committed,tools):
    require(len(entries)==len(groups),"source_groups")
    updated=dict(committed)
    fresh=[]
    stats=dict(rows=0,kept=0,via_tool=0,revised=0)
    for item,group in zip(entries,groups,strict=True):
        current=[]
        for key,body in slices(item,group):
            sid,v=key["source"],key["version"]
            stats["rows"]+=1
            if sid is not None:
                updated[sid]=v
                if committed.get(sid)==v:
                    stats["kept"]+=1
                    continue
                proof=key.get("receipt")
                if proof and tools.get((proof[0],item["role"]))==proof[1]:
                    stats["via_tool"]+=1
                    continue
                if sid in committed:
                    # A replacement is never a silent in-place edit of the prefix.
                    prior=committed[sid]
                    current.append("[Revised native entry "+sid+" supersedes version "+prior[:12]+"]")
                    stats["revised"]+=1
            current.append(body)
        if current:
            fresh.append(dict(role=item["role"],content=SEP.join(current)))
    return fresh,updated,stats
