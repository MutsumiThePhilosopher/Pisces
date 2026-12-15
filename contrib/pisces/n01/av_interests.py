"""Bind a voluntary attention reference to the evidence as it was shown.

A stored position is a request to look at a region in a later sample.
It never authorizes a pointer command or establishes object identity.
"""
import unicodedata

from . import activities as a


def bind(request,snap):
    if not request.get("attend"):
        return None
    label = request["attend"]
    uid = a.reference(label,snap)
    item = dict(source=uid,at=snap["when"])
    caption = "".join(unicodedata.normalize("NFKC",label).split())
    refs = snap.get("figure_refs",{})
    if caption in refs:
        shown = snap.get("shown",[])
        numbering = a.figures([{"ref":i} for i in range(1,len(shown)+1)])
        i = numbering.get(caption)
        if i:
            frame = shown[i-1]
            if snap["refs"][frame["ref"]]!=uid:
                raise ValueError("注意引用与附图来源不符")
            item.update(image=i,view=frame["view"])
            location = (snap.get("positions") or {}).get(str(i))
            if location:
                item["rect"] = location["rect"]
                item["shape"] = location["shape"]
    return item


def region(attention,log,now,shape=None):
    if not attention or not attention.get("rect") or attention["at"]>now:
        return None
    if shape and attention["shape"]!=shape:
        return None
    if log is not None and not all(log.history.available(x,now)
                                   for x in (attention["source"],attention["author"])):
        return None
    return attention
