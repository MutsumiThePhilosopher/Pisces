"""Bounded owner dashboard. Never read a private HOME from the privileged reader."""
from pisces_h01.codec import hashed, one, require, uid
from pisces_h01.continuity.journal import integer
from .period_status import FINISH, safe_card


def cards(path,g):
    from .managed_period import read
    result={}
    for f in path.glob("display-???"):
        try:
            obj=read(f,32768)
            i=integer(obj["index"],1,g.rounds)
            require(obj.pop("proof")==hashed(obj) and obj["grant"]==g.id and
                    f.name==f"display-{i:03}","card_binding")
            result[uid(obj["segment"])]=(i,integer(obj["at"]),one(obj["finish"],FINISH),
                                         safe_card(obj["card"]))
        except Exception:
            # An obsolete, partial or malformed cache is never widened into raw access.
            continue
    return result


def subtotal(items):
    out=dict(calls=len(items),efforts=sorted({i["effort"] for i in items}))
    for k in ("in_tok","out_tok","think_tok"):
        nums=[s[k] for s in items if s[k] is not None]
        out[k]=sum(nums) if nums and (k!="think_tok" or len(nums)==len(items)) else None
    return out


def decorate(state,path,g,entries,posts,working,now):
    displays=cards(path,g)
    groups={}
    for entry in entries:
        groups.setdefault(entry["segment"],[]).append(entry)
    rows=[]
    current=None
    for seg,items in groups.items():
        x,y=items[0],items[-1]
        samples=[v["sample"] for v in items]
        operations=[op for v in items for op in posts.get(v["id"],[])]
        detail=seg in displays
        reply=any(q["role"] in ("notes","responder") for q in samples)
        if working and seg==working["segment"] and state["active"]:
            current=dict(kind="dialog" if reply else "wake",start=x["start"]//1000,
                         times=[m["start"]//1000 for m in items])
        # A non-ordinary monolith segment is reserved for a requested follow-up.
        # Never show its draft, a Slack quote, or its tool output as an ordinary card.
        if detail:
            require(not reply,"card_role")
            index,end,reason,card=displays[seg]
            if state["active"] and index>state["completed"]:
                continue
        else:
            if y["end"] is None and state["active"]:
                continue
            if not reply and not any(op=="answer" for op,status in operations) and state["active"]:
                continue
            index,end,reason=0,y["end"] or y["start"],samples[-1]["state"]
            if operations:
                states=[s for op,s in operations]
                reason=next((k for k in ("unconfirmed","failed","skipped","delivered","simulated")
                             if k in states),reason)
        row=dict(kind="wake" if detail else "dialog" if reply or any(
                 op=="answer" for op,status in operations) else "segment",num=index,
                 checkpoint=x["ordinal"],start=x["start"]//1000,finished=end//1000,
                 result=reason,complete=all(z["resolved"] and z["sample"]["state"]=="completed"
                 for z in items) and reason not in ("unconfirmed","failed","unknown","rejected","revoked"),
                 samples=samples,native=subtotal([z for z in samples if z["group"]=="native"]),
                 auxiliary=subtotal([z for z in samples if z["group"]=="auxiliary"]),
                 unmetered=any(q["out_tok"] is None for q in samples),cap=y["cap"],
                 wait=y["idle"]//1000,idle_clock=True,posts=[list(z) for z in operations],
                 **subtotal(samples))
        if detail:
            row.update(card)
            row["web"]=card["signals"].get("web.requested",0)
            row["web_ok"]=sum(z["kind"]=="web" for z in card["notes"])
        rows.append(row)
    rows.sort(key=lambda row:(row["finished"],row["checkpoint"]))
    state.update(rows=rows,work=current,checked=True,between=True)
