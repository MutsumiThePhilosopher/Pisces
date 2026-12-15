"""Native image changes following real operations, with spatial and temporal bounds.

A global pixel change need not intersect the area under scrutiny. Time
spent, cursor displacement, and local visual changes remain independent.
A blink cannot establish an effect. Even a large change is not a label.
"""
from PIL import ImageChops

from . import visual_memory as memory


def difference(previous,current,offset=(0,0),rect=None):
    """Count exact RGB disagreements, never average a tiny change away."""
    if previous.size!=current.size or previous.mode!="RGB" or current.mode!="RGB":
        raise ValueError("unaligned observation")
    left,top = offset
    delta = ImageChops.difference(previous,current)
    red,green,blue = delta.split()
    mask = ImageChops.lighter(red,ImageChops.lighter(green,blue))
    extent = mask.getbbox()
    changed = mask.width*mask.height-mask.histogram()[0]
    summary = dict(变动像素=changed,总像素=mask.width*mask.height)
    if extent:
        x,y,r,b = extent
        summary["变化外框"] = [left+x,top+y,r-x,b-y]
    if rect:
        a,b,w,h = rect
        x,y = a-left,b-top
        if 0<=x<x+w<=mask.width and 0<=y<y+h<=mask.height:
            patch = mask.crop((x,y,x+w,y+h))
            summary["原关注区内变动像素"] = w*h-patch.histogram()[0]
            summary["原关注区像素"] = w*h
    return summary


def comparable(row):
    return (row["tool"] in ("mouse","look") and row.get("status")=="confirmed"
            and row.get("picture") and row["result"].get("current_at_capture"))


def sample(log,uid,last,image,previous,area,now,name):
    if not comparable(last):
        return None
    current = last["result"]
    for other in reversed(previous[-12:]):
        if other==uid:
            continue
        prior = log.read(other)
        if not comparable(prior):
            continue
        recorded = prior["result"]
        dt = current["observed"]-recorded["observed"]
        if dt<=0 or dt>600 or current["shape"]!=recorded["shape"]:
            return None
        if current["box"]!=recorded["box"] or not log.history.available(other,now):
            continue
        before = memory.retrieve(log.db,prior["picture"])
        diff = difference(before,image,current["box"][:2],area)
        diff.update(较早回执=name(other),当前回执=name(uid),实拍间隔秒=round(dt,2))
        return diff
    return None


def position(log,results,now,name):
    """Current body evidence has an age, even if no cursor was drawn."""
    for uid in reversed(results[-16:]):
        row = log.read(uid)
        if row.get("tool")=="mouse" and row.get("status")=="unknown":
            return None
        if not comparable(row):
            continue
        result = row["result"]
        cursor = result.get("cursor")
        age = now/1e6-result["observed"]
        if not cursor or not -2<=age<=300 or not log.history.available(uid,now):
            return None
        return dict(最近实测指针=cursor,当时屏幕宽高=result["shape"],距实测秒=round(age,1),依据=name(uid))
    return None
