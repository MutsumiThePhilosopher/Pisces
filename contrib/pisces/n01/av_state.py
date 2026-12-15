"""AV01 on the same official Headlong trajectory and transaction as N01.

Low-level samples have ordinary audit entries. Only a useful observation
or an interpretation gets an evidence reference in the semantic workspace.
A waveform is never copied here. Hearing the same samples through two
encoders leads back to the same set of source chunks.
"""
from collections import Counter,deque
from hashlib import sha256
import json
import math
import re
import time

from . import sensory,av_dynamics
from .av_assets import RATE,VISION,SOUND,VOICE,REVIEW
from .av_core import VCore,ACore
from .av_features import decode
from .basis import Cut
from .conjecture import canonical,digest
from .trajectory import attachment,materialize,stamp,transaction


VERSION = "av01/1"
DERIVED = "perception/1"
CAPTURE = "output-tap/1"
REVISION = "utterance-update/1"
DETAIL = ("vector","local","strips","candidates")


def payload(db,entry):
    value = json.loads(materialize(db,entry["packet"]))
    if entry.get("features"):
        value["data"].update(json.loads(materialize(db,entry["features"])))
    if digest(value)!=entry["digest"]:
        raise ValueError("perception payload has changed")
    return value


def real(x):
    return type(x) in (int,float) and math.isfinite(x)


def sample(x):
    return type(x)==int and 0<=x<2**43


def check(packet):
    if (not isinstance(packet,dict) or packet.get("av")!=1 or not sample(packet.get("index"))
            or not real(packet.get("computed")) or not 0<packet["computed"]<8.e9
            or not isinstance(packet.get("data"),dict) or len(canonical(packet).encode())>65536):
        raise ValueError("invalid AV stream entry")
    e = packet["data"]
    kind = e.get("kind")
    if kind not in ("audio","vision","acoustic","transcript","inspection","skipped","unavailable","loss"):
        raise ValueError("unknown perception channel")
    if "pcm" in e or "wave" in e:
        raise ValueError("raw sound is transient")
    if kind in ("skipped","unavailable"):
        if e.get("worker") not in ("speech","acoustic","vision","review"):
            raise ValueError("unknown job")
        return
    if not real(e.get("captured")) or not 0<e["captured"]<8.e9:
        raise ValueError("invalid sample time")
    if kind=="vision":
        if (e.get("encoder")!=VISION or not sample(e.get("sample")) or not sample(e.get("frame"))
                or e.get("view") not in ("detail","periphery","scene")
                or not 0<e["edge"]<=e["coverage"]<=1 or not 1<=len(e["local"])<=4):
            raise ValueError("bad visual update")
        decode(e["vector"],384)
        for f in e["local"]:
            if not sample(f["cell"]) or f["cell"]>=4:
                raise ValueError("unregistered patches")
            decode(f["vector"],384)
        return
    if not re.fullmatch(r"[\w.\-]{1,60}\.monitor/\d{1,6}",e.get("channel",""),re.ASCII):
        raise ValueError("unknown audio tap")
    if kind=="loss":
        return
    if not (sample(e["start"]) and sample(e["end"]) and 0<e["end"]-e["start"]<=25*RATE):
        raise ValueError("bad sound interval")
    if kind=="audio":
        if (e["detector"]!=VOICE or e["native_samples"]!=[e["start"]*3,e["end"]*3]
                or e["end"]-e["start"]!=1280*e["blocks"] or not 1<=e["blocks"]<=64
                or e["source_shape"]!=[48000,2] or not 0<=e["peak"]<=32768
                or not re.fullmatch("[0-9a-f]{64}",e["commitment"])):
            raise ValueError("unbound audio coverage")
    if kind=="acoustic":
        if (e["encoder"]!=SOUND or not 1<=len(e["strips"])<=8
                or e["patch_grid"]!=[len(e["strips"]),8,768]
                or e["end"]-e["start"]!=2560*len(e["strips"])+240 or len(e["candidates"])>4):
            raise ValueError("invalid audio encoding")
        for item in e["candidates"]:
            if (not real(item["score"]) or not 0<=item["score"]<=1
                    or not isinstance(item["label"],str) or len(item["label"])>200):
                raise ValueError("invalid acoustic candidate")
        for vector in [e["vector"],*e["strips"]]:
            decode(vector,768)
    if kind=="transcript":
        review = e.get("reason")=="review"
        if (e["encoder"]!=(REVIEW if review else VOICE) or not sample(e["version"]) or not e["version"]
                or review and (not e["final"] or not e["text"] or type(e["changed"])!=bool)
                or type(e["final"])!=bool or type(e["text"])!=str or len(e["text"])>768):
            raise ValueError("invalid speech update")
    if kind=="inspection":
        if (e["encoder"]!=REVIEW or not re.fullmatch("effect:[0-9a-f]{64}",e.get("effect",""))
                or type(e["text"])!=str or len(e["text"])>768):
            raise ValueError("invalid speech inspection")


def image_parent(log,stream,entry):
    origin = sensory.root_key(stream,entry["sample"])
    p = sensory.locate(log,origin)
    if (p["camera"]["frame"]!=entry["frame"] or p["acquired"]!=entry["captured"]
            or p["shape"]!=entry["native"] or p["sha256"]!=entry["screen"]):
        raise ValueError("unbound frame")
    w,h = p["shape"]
    if entry["view"]=="detail":
        detail = p["native"]
        seal = sha256(sensory.temporal_detail.focus(detail,p["shape"])).hexdigest()
        expected = detail["rect"]
    else:
        seal = p["canvas"]["sha256"] if entry["view"]=="scene" else p["sha256"]
        expected = [0,0,w,h]
    if entry["pixels"]!=seal or entry["rect"]!=expected:
        raise ValueError("unbound region")
    return origin


class Percepts:
    def __init__(self,log,temporal=None):
        self.log = log
        self.db = log.db
        self.counters = Counter()
        self.v = VCore()
        self.a = ACore()
        self.temporal = av_dynamics.Recurrence(temporal)
        self.ranges = {}
        self.next = {}
        self.voice = {}
        self.views = {}
        self.last = {}
        self.gaps = {}
        self.links = deque(maxlen=16)
        self.tail = "0"*64
        self.recent = deque(maxlen=256)
        if not log.readonly:
            self.db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS percept_entry ON audit(
                                 json_extract(body,'$.uid')) WHERE kind='percept'""")
        for (body,) in self.db.execute("SELECT body FROM audit WHERE kind='percept' ORDER BY seq"):
            record = json.loads(body)
            if record["format"]!=VERSION or self.tail!=record["previous"]:
                raise ValueError("incompatible AV history")
            packet = payload(self.db,record)
            if record["index"]!=self.next.get(record["stream"],0):
                raise ValueError("missing AV entry")
            self.advance(record,packet["data"])

    def status(self):
        return dict(schema=VERSION,counters=dict(self.counters),visual=len(self.v.tracks.traces),
                    acoustic=len(self.a.tracks.traces),utterances=len(self.a.voices),
                    latest=self.last,tail=self.tail,missing=dict(self.gaps),
                    temporal=self.temporal.status())

    def advance(self,r,e):
        uid,stream = r["uid"],r["stream"]
        kind = e["kind"]
        self.next[stream] = r["index"]+1
        self.tail = digest(r)
        self.counters[kind] += 1
        source = stream+"/"+e.get("channel","") if e.get("channel") else stream
        if kind in ("skipped","unavailable","loss"):
            self.gaps[e.get("worker",source)] = r["at"]
            if e.get("worker")=="vision":
                self.temporal.clear(stream)
            if kind=="loss":
                self.a.update(uid,source,e)
            return {}
        self.last[kind] = max(self.last.get(kind,0.),round(e["captured"],5))
        self.recent.append((kind,e["captured"],r["at"],r["computed"]))
        if kind=="inspection":
            return {}
        if kind=="vision":
            self.counters["reuse" if e["cached"] else "dino"] += 1
            if self.v.source!=stream:
                self.views.clear()
            state = self.v.update(uid,stream,e)
            score = self.temporal.advance(av_dynamics.observed(stream,uid,e),r.get("forecast"))
            if score is not None and not state.get("historical"):
                state["learned"] = score
            if r["published"] and not state.get("historical"):
                self.views[e["view"]] = (uid,e["captured"],state)
            return state
        if kind=="audio":
            self.counters["received_samples"] += e["end"]-e["start"]
            self.counters["vad"] += e["steps"]
            self.counters["discontinuities"] += int(e["gap"])
            self.ranges.setdefault(source,deque(maxlen=384)).append((uid,e))
        if kind=="transcript":
            self.voice[source,e["start"]] = (uid,e["version"],e["final"])
            if e["encoder"]==REVIEW:
                self.counters["reviewed"] += 1
                self.counters["disagreed"] += int(e["changed"])
            if len(self.voice)>256:
                del self.voice[next(iter(self.voice))]
        state = self.a.update(uid,source,e)
        if kind=="acoustic" and not state.get("historical"):
            self.counters["encoded_samples"] += state["new_samples"]
            low,high = e["captured"]-(e["end"]-e["start"])/RATE-.15,e["captured"]+.15
            if stream==self.v.source:
                for region,at,rect in self.v.changed:
                    if low<=at<=high:
                        self.links.append((uid,region,rect,round(at-e["captured"],4)))
        return state

    def coverage(self,source,start,end):
        contacts = []
        mark = start
        for uid,chunk in self.ranges.get(source,()):
            if chunk["end"]<=mark:
                continue
            if chunk["start"]>mark or contacts and chunk["gap"]:
                break
            contacts.append((uid,chunk))
            mark = min(end,chunk["end"])
            if mark>=end:
                return contacts
        raise ValueError("interpretation crosses missing samples")

    def accept(self,stream,packet,arrived):
        sensory.stream_key(stream)
        check(packet)
        if type(arrived)!=int or not 0<=time.time()-arrived/1e6<=1800:
            raise ValueError("invalid relay time")
        i = packet["index"]
        uid = "av:"+stream+":"+str(i)
        seal = digest(packet)
        if i!=self.next.get(stream,0):
            old = self.db.execute("""SELECT body FROM audit WHERE kind='percept'
                    AND json_extract(body,'$.uid')=?""",(uid,)).fetchone()
            if old is None or json.loads(old[0])["digest"]!=seal:
                raise ValueError("reordered perception input")
            return dict(status="accepted",duplicate=True,uid=uid)
        e = packet["data"]
        kind = e["kind"]
        source = stream+"/"+str(e.get("channel",""))
        parents = []
        contacts = []
        replaced = None
        if kind=="vision":
            origin = image_parent(self.log,stream,e)
            if self.log.history.read(origin):
                parents = [origin]
        if kind=="audio":
            prior = self.ranges.get(source)
            if prior and (e["start"]<prior[-1][1]["end"] or
                          e["start"]>prior[-1][1]["end"] and not e["gap"]):
                raise ValueError("overlap or unknown device break")
        if kind in ("acoustic","transcript","inspection"):
            contacts = self.coverage(source,e["start"],e["end"])
            parents = [key for key,_ in contacts]
            if kind=="transcript":
                old,version,closed = self.voice.get((source,e["start"]),(None,0,False))
                review = e["encoder"]==REVIEW
                if closed!=review or e["version"]!=version+1:
                    raise ValueError("unexpected interpretation version")
                if review:
                    prior = self.log.read(old)
                    if (prior["encoder"]!=VOICE or prior["end"]!=e["end"]
                            or prior["captured"]!=e["captured"]
                            or prior.get("reason") not in ("endpoint","limit")
                            or e["changed"]!=(e["text"]!=prior["text"])):
                        raise ValueError("review must use the identical final segment")
                replaced = old
        detail = {k:v for k,v in e.items() if k in DETAIL}
        reduced = {k:v for k,v in e.items() if k not in DETAIL}
        r = dict(uid=uid,format=VERSION,stream=stream,index=i,digest=seal,previous=self.tail,
                 stage=kind,at=stamp(),relay=arrived,computed=packet["computed"],
                 captured=e.get("captured"),base=self.log.history.version,published=bool(parents))
        if kind=="vision":
            forecast = self.temporal.predict(av_dynamics.observed(stream,uid,e))
            if forecast is not None:
                r["forecast"] = dict(forecast,issued_us=stamp())
        with self.db:
            transaction(self.db)
            r["packet"] = attachment(self.db,canonical(dict(packet,data=reduced)).encode())
            if detail:
                r["features"] = attachment(self.db,canonical(detail).encode())
            self.log.ledger.audit("percept",**r)
            for ref,chunk in contacts:
                if self.log.history.read(ref) is None:
                    self.log.record(ref,CAPTURE,chunk,at=round(chunk["captured"]*1.e6))
            if replaced and (e.get("encoder")!=REVIEW or e["changed"]):
                self.log.record("update:"+uid,REVISION,dict(replaced=replaced,by=uid),
                                kind="receipt",cuts=(Cut(replaced),))
            elif replaced:
                replaced = None
            if e.get("encoder")==REVIEW and kind=="transcript":
                reduced["review_of"] = old
            if parents:
                self.log.record(uid,DERIVED,dict(**reduced,features=r.get("features"),
                                capture_source=stream,computed=r["computed"],audit=seal),parents,
                                exhibit=dict(percept=kind))
        self.advance(r,e)
        return dict(status="accepted",uid=uid,published=r["published"],retired=replaced,
                    attention=kind in ("acoustic","transcript") and not e.get("cached",False)
                              and (e.get("encoder")!=REVIEW or e["changed"]))
