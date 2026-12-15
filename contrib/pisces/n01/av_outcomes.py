"""Learn what followed earlier visual actions in one ordinary trajectory.

Use the last *shown* native region, its immediate surroundings and the
returned screenshot. Do not compare an old memory to a new click. The
pointer layer is measured independently. An appearance change may have
other causes and neither change nor stability measures understanding.
"""
from collections import deque
from hashlib import sha256
import json
import math
from types import SimpleNamespace

from PIL import Image

from . import activities as a,av_consequence,sensory,visual_memory
from .perceptual_stream import measured_at
from .trajectory import materialize


VERSION = "visual-consequence/1"
SOURCE = "x-root/v1"


def neighborhood(rect,shape):
    """Separate the center from the immediate surrounding field."""
    x,y,w,h = rect
    left,top = max(0,x-w//2),max(0,y-h//2)
    right,bottom = min(shape[0],x+w+w//2),min(shape[1],y+h+h//2)
    return [left,top,right-left,bottom-top]


def native(db,uid,receipt=None):
    """Read only the area actually covered by this capture."""
    if uid.startswith("sense:"):
        packet = sensory.locate(SimpleNamespace(db=db),uid)
        if not packet.get("canvas"):
            return None
        shape = packet["shape"]
        image = Image.frombytes("RGB",tuple(shape),sensory.native_field(packet))
        return image,[0,0,*shape],shape,measured_at(packet),(packet.get("camera") or {}).get("format")
    if receipt and av_consequence.comparable(receipt):
        result = receipt["result"]
        image = visual_memory.retrieve(db,receipt["picture"])
        return image,result["box"],result["shape"],result["observed"],result.get("raster_source")
    return None


def covered(observation,rect):
    image,box = observation[:2]
    x,y,w,h = rect
    a,b,c,d = box
    if not (a<=x<x+w<=a+c and b<=y<y+h<=b+d):
        return None
    return image.crop((x-a,y-b,x+w-a,y+h-b))


def properties(view):
    return dict(seal=sha256(view.tobytes()).hexdigest(),size=list(view.size))


def reference(snapshot):
    """The targeted crop can be new or located in a fresh reply."""
    if snapshot.get("images"):
        zone = (snapshot.get("investigating") or {}).get("早先范围")
        if zone:
            return snapshot["images"][0],zone
        return None
    region = snapshot.get("detail")
    if region:
        return region["ref"],region["rect"]
    return None


def action(request):
    if request["tool"]=="mouse":
        return request["tool"]+"/"+request["args"]["action"]
    return request["tool"]


def visible(snap,frames):
    """Identify the local image actually presented on this turn.

    Its digest is a cue for retrieval, not a substitute for the native pixels.
    A matching area in working memory can have lost the competition for a slot.
    """
    ref = reference(snap)
    if not ref:
        return None
    origin,rect = ref
    for i,(frame,shown) in enumerate(zip(frames,snap.get("shown",()),strict=True)):
        region = frame.get("area") or frame.get("context") or {}
        if ((region.get("rect")==rect or frame["key"].startswith("now/") and snap.get("overlap"))
                and frame["source"]==origin and snap["refs"][shown["ref"]]==origin
                and shown["view"]==frame["view"] and shown["shape"]==frame["shape"]):
            return dict(index=i,view=frame["view"],size=frame["shape"],rect=rect,source=origin,
                        enlarged=frame["key"].startswith(("check/","region/")))
    return None


def validate(snap):
    cue = snap["local_trace"]
    figure = snap["shown"][cue["index"]]
    if (reference(snap)!=(cue["source"],cue["rect"]) or
            snap["refs"][figure["ref"]]!=cue["source"] or figure["view"]!=cue["view"]
            or figure["shape"]!=cue["size"]):
        raise ValueError("outcome refers to an undisplayed region")
    return cue


def prepare(db,snap,receipts,request):
    ref = reference(snap)
    if not ref or request["tool"] not in ("look","mouse"):
        return None
    origin,zone = ref
    earlier = native(db,origin,receipts.get(origin))
    if earlier is None:
        return None
    patch = covered(earlier,zone)
    if patch is None:
        return None
    bounds = neighborhood(zone,earlier[2])
    larger = covered(earlier,bounds)
    preview = dict(version=VERSION,operation=action(request),origin=origin,source=earlier[4],
                   captured=earlier[3],rect=zone,shape=earlier[2],center=properties(patch),
                   surround=properties(larger) if larger else None,bounds=bounds)
    if "local_trace" in snap:
        cue = preview["cue"] = validate(snap)
        from .av_regions import magnify
        image = visual_memory.encoding(magnify(patch) if cue["enlarged"] else patch,origin,"verify")
        if image["view"]!=cue["view"] or image["shape"]!=cue["size"]:
            raise ValueError("the area differs from what was actually shown")
    return preview,patch,larger


def measure(before,after):
    change = av_consequence.difference(before,after)
    return dict(**properties(after),changed=change["变动像素"],total=change["总像素"])


def settle(db,prepared,ref,receipt,*,diagnostic=False):
    """A refusal, partial capture, or missing return cannot teach stability."""
    if not prepared or not av_consequence.comparable(receipt):
        return None
    expected,center,larger = prepared
    if (receipt["tool"]=="mouse" and not receipt["result"].get("action") or
            expected["operation"]!=action(dict(tool=receipt["tool"],args=receipt["result"]))):
        return None
    after = native(db,ref,receipt)
    if not after or after[2]!=expected["shape"] or after[3]<=expected["captured"]:
        return None
    aligned = expected["source"]==after[4]==SOURCE
    if not diagnostic and not aligned:
        return None
    fresh = covered(after,expected["rect"])
    if fresh is None:
        return None
    core = measure(center,fresh)
    area = covered(after,expected["bounds"]) if larger else None
    ring = None
    if area is not None:
        context = measure(larger,area)
        ring = dict(changed=context["changed"]-core["changed"],total=context["total"]-core["total"],
                    including_center=context["seal"])
    return dict(before=expected,receipt=ref,time=after[3],center=core,ring=ring,aligned=aligned,
                delivered=receipt["arrived"],proposal=receipt["order"])


def events(db,*,diagnostic=False):
    """Iterate only accepted model actions paired with a real tool return.

    Preparing an offline example does not register a prospective prediction.
    """
    shots = {}
    active = {}
    work = None
    q = """SELECT body FROM audit WHERE kind='neural'
               AND json_extract(body,'$.operation')='intake'
               AND json_extract(body,'$.exhibit.source') IN (?,?,?) ORDER BY seq"""
    for (body,) in db.execute(q,(a.ACTOR,a.LANGUAGE,a.REPORT)):
        entry = json.loads(body)
        e = entry["exhibit"]
        if e["source"]==a.LANGUAGE and not e["id"].startswith("working:"):
            continue
        payload = entry["payload"]
        item = json.loads(materialize(db,payload))[1]
        row = json.loads(item["content"])
        uid = item["uid"]
        if item["speaker"]==a.LANGUAGE:
            work = (row["turn"],row["request"])
        elif item["speaker"]==a.ACTOR and row["request"]["tool"] in ("look","mouse"):
            if not work or work[0]!=row["turn"]:
                raise ValueError("an observation was not bound to the most recent work")
            snap = json.loads(materialize(db,work[1]))["context"]
            prepared = prepare(db,snap,shots,row["request"])
            if prepared:
                active[uid] = row,snap,prepared
        elif item["speaker"]==a.REPORT:
            if av_consequence.comparable(row):
                shots[uid] = row
                if len(shots)>12:
                    del shots[next(iter(shots))]
            result = active.pop(row["order"],None)
            if result:
                original,snap,prepared = result
                outcome = settle(db,prepared,uid,row,diagnostic=diagnostic)
                if outcome:
                    yield original,snap,prepared,outcome


def neighborhood_of_action(rect,request,args):
    """Pointing outside a crop and inspecting it are different conditions."""
    if request["tool"]!="mouse":
        return None
    x,y,w,h = rect
    return x<=args["x"]<x+w and y<=args["y"]<y+h


def rate(rows,key):
    samples = [r[key]["changed"]>0 for r in rows if r.get(key) and r[key]["total"]]
    if not samples:
        return None
    n = len(samples)
    # Jeffreys prior. A single trial cannot give certainty in either direction.
    return dict(n=n,changed=sum(samples),probability=round((sum(samples)+.5)/(n+1),7))


def grade(estimate,measurement):
    if not estimate or not measurement or not measurement["total"]:
        return None
    changed = measurement["changed"]>0
    p = estimate["probability"]
    return dict(brier=round((p-int(changed))**2,7),
                surprise_bits=round(-math.log2(p if changed else 1-p),6))


def same_cue(left,right):
    return all(left[k]==right[k] for k in ("view","size","rect"))


def trial(db,prepared,key,receipt):
    outcome = settle(db,prepared,key,receipt)
    if not outcome:
        return None
    forecast = outcome["before"]["prediction"]
    outcome["scores"] = {k:grade(forecast[k],outcome[k]) for k in ("center","ring")}
    outcome["kind"] = "measured"
    return outcome


def feedback(measured):
    previous = measured["before"]
    contents = dict(此次操作=previous["operation"],范围=previous["rect"],
                    两次采样间隔秒=round(measured["time"]-previous["captured"],2))
    for k,label in (("center","观察范围内"),("ring","邻近区域不含中心")):
        y = measured[k]
        if not y or not y["total"]:
            continue
        row = contents[label] = dict(不同像素=y["changed"],像素总数=y["total"])
        earlier = previous["prediction"][k]
        if earlier:
            row["此前同类操作样本数"] = earlier["n"]
            row["其中有变化次数"] = earlier["changed"]
    return contents


def forecast(before,at,examples):
    eligible = [row for row in examples
                if all(row["before"][k]==before[k] for k in ("operation","inside","shape"))]
    local = [row for row in eligible if same_cue(row["before"]["cue"],before["cue"])]
    selected = local or eligible
    return dict(condition="same_view" if local else "operation" if eligible else "untried",
                as_of=at,center=rate(selected,"center"),ring=rate(selected,"ring"),
                count=len(selected),last=selected[-1]["receipt"] if selected else None)


def distinct(items,at):
    used = set()
    for row in items:
        v = row["before"]
        key = v["origin"],v["operation"],v["inside"],tuple(v["rect"])
        if key in used or row["delivered"]>at:
            continue
        used.add(key)
        yield row


class Practice:
    """Condition on a shown view and chosen action, never choose for the actor.

    A camera frame can be reused by several turns. Count its first exposure
    only once per action condition. Rebuild from derived, still valid records
    on the single trajectory. Do not retrospectively invent predictions.
    """
    def __init__(self,log):
        self.log = log
        self.recent = deque(maxlen=384)
        self.pending = None

    def remember(self,uid,row):
        if (not row["aligned"] or row["before"].get("source")!=SOURCE or
                row["before"]["version"]!=VERSION or uid!="seen:"+row["receipt"]):
            raise ValueError("inconsistent observation sources")
        self.recent.append((uid,row))

    def earlier(self,at):
        return distinct((r for uid,r in self.recent if self.log.history.available(uid,at)),at)

    def offer(self,snap,frames):
        cue = visible(snap,frames)
        if cue:
            snap["local_trace"] = cue
        if snap.get("images") and self.recent:
            uid,row = self.recent[-1]
            if (row["receipt"]==snap["images"][0] and
                    self.log.history.available(uid,snap["when"])):
                snap["data"]["本次操作前后实拍"] = feedback(row)
        if not cue:
            return
        grouped = {}
        for r in self.earlier(snap["when"]):
            b = r["before"]
            if same_cue(cue,b["cue"]):
                grouped.setdefault((b["operation"],b["inside"]),[]).append(r)
        if grouped:
            history = []
            for (operation,inside),items in grouped.items():
                post = dict(操作=operation,次数=len(items),局部有像素差异次数=rate(items,"center")["changed"])
                if inside is not None:
                    post["指向此范围内"] = inside
                surrounding = rate(items,"ring")
                if surrounding:
                    post.update(周边可比次数=surrounding["n"],周边有像素差异次数=surrounding["changed"])
                history.append(post)
            snap["action_history"] = dict(范围=cue["rect"],图号=cue["index"]+1,实测=history)

    def plan(self,snap,request,args,at):
        self.pending = None
        if not snap.get("local_trace") or request["tool"] not in ("look","mouse"):
            return None
        origin,_ = reference(snap)
        if not self.log.history.available(origin,at):
            return None
        prior = {} if origin.startswith("sense:") else {origin:self.log.read(origin)}
        prepared = prepare(self.log.db,snap,prior,request)
        if not prepared or prepared[0]["source"]!=SOURCE:
            return None
        before = prepared[0]
        before["inside"] = neighborhood_of_action(before["rect"],request,args)
        before["prediction"] = forecast(before,at,self.earlier(at))
        self.pending = prepared
        return before

    def deliver(self,order,key,receipt):
        pending,self.pending = self.pending,None
        if not pending or pending[0]!=order.get("vision") or not av_consequence.comparable(receipt):
            return None
        if not self.log.history.available(pending[0]["origin"],receipt["arrived"]):
            return None
        event = trial(self.log.db,pending,key,receipt)
        if event:
            self.log.record("seen:"+key,VERSION,event,[event["before"]["origin"],key])
        return event
