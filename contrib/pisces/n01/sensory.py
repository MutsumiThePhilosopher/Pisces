"""Input of the ordinary controller. No access to a device or to application state.

Samples, presampled playback and interruptions use the same history. Only
the issuer of a device feed can mark its source, never the language model.
"""
import base64
from collections import deque
from hashlib import sha256
import json
import re
import time

from . import av_coverage,homeostasis,m01_live,perceptual_stream,physiology,regulation,temporal_detail
from .conjecture import canonical,digest
from .trajectory import attachment,materialize,transaction,unpack
from .x_foreground import check_window,window_key


VERSION = "sensory-stream/1"
# Up to 2 million RGB sites, DEFLATE overhead, base64 and bounded metadata.
# A busy screen must not disappear just because it compresses poorly.
FIELD_LIMIT = 9*1024*1024


def packet_at(db,key):
    return json.loads(materialize(db,key,limit=FIELD_LIMIT))


def native_field(packet):
    field = packet["canvas"]
    w,h = packet["shape"]
    if (not packet["sha256"] or w*h>2000000 or not isinstance(field,dict)
            or not isinstance(field.get("rgb"),str) or len(field["rgb"])>4*((w*h*3+8192+2)//3)):
        raise ValueError("invalid high-resolution field")
    raw = unpack(base64.b64decode(field["rgb"],validate=True),w*h*3)
    if len(raw)!=3*w*h or sha256(raw).hexdigest()!=field.get("sha256"):
        raise ValueError("unbound high-resolution field")
    return raw


def validate(item):
    if (not isinstance(item,dict) or item.get("detail") is not True
            or len(canonical(item).encode())>(FIELD_LIMIT if item.get("canvas") else perceptual_stream.LINE_LIMIT)):
        raise ValueError("a bounded native observation is required")
    if item.get("canvas") and len(canonical(dict(item,canvas=None)).encode())>perceptual_stream.LINE_LIMIT:
        raise ValueError("a bounded native observation is required")
    if (any(type(item.get(k)) is not int or not 0<=item[k]<2**40
            for k in ("seq","frames","blocks","failures"))
            or any(not physiology.amount(item.get(k)) for k in ("utc","t","gap","process","reaped"))
            or not 0<item["utc"]<8.e9 or not 0<item["t"]<=86400
            or type(item.get("terminal")) is not bool or type(item.get("monitor")) is not bool
            or type(item.get("features")) is not list or len(item["features"])>512
            or type(item.get("shape")) is not list or len(item["shape"])!=2
            or not all(type(n) is int and 100<=n<=4096 for n in item["shape"])
            or not physiology.amount(item.get("timestamp")) or item["timestamp"]>item["t"]+.01
            or not physiology.amount(perceptual_stream.measured_at(item))
            or item["native"] is not None and type(item["native"]) is not dict):
        raise ValueError("invalid sample format")
    for entry in item["features"]:
        if (type(entry) is not list or len(entry)!=3 or not physiology.amount(entry[0])
                or not physiology.amount(entry[1]) or type(entry[2]) is not list):
            raise ValueError("invalid audio summary")
    if item.get("camera"):
        from .av_pointer_view import validate_camera
        validate_camera(item)
        foreground = item["camera"].get("foreground")
        if foreground is not None:
            check_window(foreground,item.get("acquired"))


def root_key(stream,n):
    return "sense:"+stream+":"+str(n)


def pointer_samples(seen,start_us,at_us):
    """Distinct consecutive device samples, including between model updates.

    No interpolation, no attribution to a motor command. Keep only the
    latest uninterrupted coordinate system. Sequence numbers refer back
    to the same camera packets as the rest of this interval summary.
    """
    positions = deque(maxlen=8)
    shape = None
    for row in seen:
        point = row.get("pointer")
        if not point or row["gap"] or row["shape"]!=shape:
            positions.clear()
        if not point:
            continue
        shape = row["shape"]
        sampled = round(point["sampled"]*1e6)
        if not start_us<sampled<=at_us:
            continue
        xy = point["point"]
        if not positions or xy!=positions[-1][2:]:
            positions.append([row["seq"],round((at_us-sampled)/1000),*xy])
    if len(positions)>1:
        return dict(屏幕宽高=shape,采样包号_距今毫秒_横纵像素=list(positions))


def stream_key(stream):
    if not isinstance(stream,str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}",stream):
        raise ValueError("invalid source reference")
    return stream


def locate(journal,source):
    """Resolve a changed area by observation ID. Input cannot supply a path."""
    row = journal.db.execute(
        "SELECT body FROM audit WHERE kind='sensory' AND json_extract(body,'$.uid')=?",
        (source,)).fetchone()
    if row is None:
        raise ValueError("no such observation")
    item = json.loads(row[0])
    return packet_at(journal.db,item["blob"])


def resolve(journal,point):
    packet = locate(journal,point["uid"])
    d = packet["native"]
    if d is None:
        raise ValueError("no native patch")
    c = [d,*d.get("extra",())][point["view"]]
    raw = temporal_detail.focus(c,packet["shape"])
    from hashlib import sha256
    if c["rect"]!=point["rect"] or sha256(raw).hexdigest()!=point["key"]:
        raise ValueError("view is no longer bound to this observation")
    return c


class Field:
    def __init__(self,journal,root):
        self.log = journal
        self.root = root
        self.db = journal.db
        if not journal.readonly:
            self.db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS sensory_source
                ON audit(json_extract(body,'$.uid')) WHERE kind='sensory'""")
        self.policy = homeostasis.Situation()
        self.feedback = regulation.Feedback()
        self.counters = dict(frames=0,changes=0,batches=0,live=0,signals=0)
        self.stream = self.last = self.previous = self.image = self.motion = None
        self.recent = {}
        self.head = "0"*64
        self.recorded = True
        self.since = 0
        self.last_condition = None
        self.measurements = []
        self.level = perceptual_stream.Aggregate()
        self.clock = None
        self.last_dynamics = self.last_measurement = None
        self.live_for = None
        self.restored = False
        self.interrupted = False
        self.receptions = {}
        self.recent_samples = deque(maxlen=256)
        self.freshness = av_coverage.Freshness()
        self.regions = {}
        self.canvas = None
        self.pointer = self.layer = self.foreground = None
        for row in self.db.execute("SELECT body FROM audit WHERE kind='sensory' ORDER BY seq"):
            evidence = json.loads(row[0])
            packet = packet_at(self.db,evidence["blob"])
            out = self.consume(evidence["stream"],packet,evidence["recorded"],replay=evidence)
            if out["ready"]:
                self.restored = True
        self.restored = self.stream is not None

    def consume(self,stream,packet,recorded,replay=None,*,relay_at=None):
        stream_key(stream)
        validate(packet)
        if type(recorded) is not bool:
            raise ValueError("unknown acquisition mode")
        n = packet["seq"]
        uid = root_key(stream,n)
        if replay is not None:
            relay_at = replay.get("relay_at")
        if relay_at is not None:
            if (recorded or type(relay_at)!=int or not 0<relay_at<8*10**15 or
                    not -2<=relay_at/1e6-packet["utc"]<=30):
                raise ValueError("invalid relay acquisition time")
            if replay is None and not 0<=time.time()-relay_at/1e6<=1800:
                raise ValueError("expired live observation")
        if replay is None:
            prior = self.db.execute("""SELECT body FROM audit
                WHERE kind='sensory' AND json_extract(body,'$.uid')=?""",(uid,)).fetchone()
            if prior:
                prior = json.loads(prior[0])
                if prior["blob"]!=digest(packet) or prior["recorded"]!=recorded:
                    raise ValueError("source ID reused")
                return dict(ready=False,duplicate=True,uid=uid)
            if not recorded and relay_at is None and not -2<=time.time()-packet["utc"]<=30:
                raise ValueError("historical input must be declared")
        if self.stream!=stream:
            if n:
                raise ValueError("a new camera sequence needs its first frame")
            self.stream = stream
            self.recorded = recorded
            self.motion = temporal_detail.Temporal()
            self.level = perceptual_stream.Aggregate()
            self.previous = self.last = self.image = self.clock = None
            self.recent.clear()
            self.regions.clear()
            self.recent_samples.clear()
            self.canvas = None
            self.pointer = self.layer = self.foreground = None
            self.since = 0
            self.measurements = []
        if (recorded!=self.recorded or (self.last and self.last["terminal"])
                or n!=self.motion.index or self.last and packet["t"]<=self.last["t"]):
            raise ValueError("discontinuous sensor stream")
        field = m01_live.decode(packet,self.image)
        m01_live.read_senses(packet,self.last)
        measured = temporal_detail.measure(packet)
        dynamics = self.motion.update(packet,measured)
        self.last_dynamics,self.last_measurement = dynamics,measured
        self.interrupted |= dynamics["gap"]
        row = dict(seq=n,measurement=measured,dynamics=dynamics,utc=packet["utc"],live=not recorded,ahead=[])
        first = self.last is None
        if field is not None:
            self.image = field
        self.counters["frames"] += packet["frames"]-(self.last["frames"] if self.last else 0)
        self.counters["changes"] += int(measured["changed"])
        self.counters["live"] += int(not recorded)
        self.last = packet
        for hit in dynamics["changes"]:
            if hit["view"] is None:
                continue
            k = hit["track"]
            ref = dict(uid=uid,view=hit["view"],when=packet["utc"],seq=n,
                       track=stream+"/"+str(k),**measured["views"][hit["view"]])
            self.recent.setdefault(k,deque(maxlen=4)).append(ref)
        self.recent = {k:v for k,v in self.recent.items() if k in self.motion.tracks}
        salient = self.level.add(row,packet)
        age = packet["t"]-self.since
        canvas = None
        if packet.get("canvas") is not None:
            picture = native_field(packet)
            canvas = dict(uid=uid,when=perceptual_stream.measured_at(packet),
                          shape=packet["shape"],seal=packet["canvas"]["sha256"])
            self.canvas = (canvas,picture)
            self.layer = (packet.get("camera") or {}).get("layer")
        elif field is None or dynamics["gap"]:
            self.canvas = None
            self.layer = None
        camera = (packet.get("camera") or {}) if field is not None else {}
        hints = camera.get("foreground")
        cursor = camera.get("cursor") or camera.get("position")
        # A focus transition can be real even if the root pixels stayed still.
        # Mark a new observation, without counting it as a pixel change.
        transition = window_key(hints)!=window_key(self.foreground)
        if camera.get("pointer_version")=="x11-pointer/2":
            transition |= (cursor or {}).get("point")!=(self.pointer or {}).get("point")
        ready = (first or transition or packet["terminal"] or field is None or canvas is not None or age>=10.
                 or salient and age>=.35 or len(self.level.active)>=100)
        data = dict(uid=uid,stream=stream,recorded=recorded,blob=digest(packet),
                    previous=self.head,detail=digest([measured,dynamics]),ready=ready)
        if replay is None or "received" in replay:
            data["received"] = time.time_ns()//1000 if replay is None else replay["received"]
        if relay_at is not None:
            data["relay_at"] = relay_at
            if data["received"]<relay_at:
                raise ValueError("arrival after delivery")
        self.receptions[uid] = data.get("received")
        if replay is not None:
            if data!=replay:
                raise ValueError("sensor replay diverged")
        else:
            transaction(self.db)
            attachment(self.db,canonical(packet).encode(),limit=FIELD_LIMIT)
            self.log.ledger.audit("sensory",**data)
        self.head = digest(data)
        if not recorded:
            self.freshness.accept(stream,packet,data.get("received"))
            # A 5s revisit can precede the next low-rate aggregate. Accumulate
            # the observations already received, without generating a frame or
            # making an extra update to the recurrent model.
            self.recent_samples.append(dict(seq=n,at=perceptual_stream.measured_at(packet),
                 sampled=dynamics["sampled"],gap=dynamics["gap"],active=len(packet["features"]),
                 monitor=packet["monitor"],changed=measured["changed"],
                 novel=perceptual_stream.surprise(row) in ("unfamiliar_region","unfamiliar_view"),
                 view=packet["sha256"],shape=packet["shape"],pointer=cursor))
        if not ready:
            return dict(ready=False,uid=uid)
        self.pointer = dict(cursor,uid=uid,shape=packet["shape"]) if cursor else None
        self.foreground = dict(hints,uid=uid) if hints else None
        i = self.counters["batches"]
        self.counters["batches"] += 1
        all_senses,_ = self.level.finish(i,packet,self.head)
        self.level = perceptual_stream.Aggregate()
        self.since = packet["t"]
        sensed,vitals = m01_live.read_senses(all_senses,self.previous)
        self.previous = all_senses
        # A disconnected monitor provides no acoustic information. Its
        # absence does not erase the coverage of the visual field.
        sensed["audio_covered"] = (sensed["covered"] if sensed["monitor"] else None)
        if not sensed["monitor"]:
            sensed["covered"] = sensed["visual_covered"]
        f = sensed["fine"]
        selected = f.get("focus")
        perception = tuple(self.recent.get(selected["track"],())) if selected else ()
        refs = [v["uid"] for v in perception]
        reads = "vitals:"+uid
        context = "situation:"+uid
        if replay is not None:
            condition = self.log.read(context)
            saved = self.log.read(uid)
            if (saved["head"]!=self.head or saved["screen"]!=packet["sha256"] or
                    saved.get("foreground")!=hints or
                    saved.get("canvas")!=canvas or
                    saved["summary"]["fine"]!=f or condition["focus"]!=list(perception)):
                raise ValueError("misaligned sensory history")
            actual = [physiology.InteroceptionEvent(**v) for v in self.log.read(reads)]
            self.policy.update(reads,actual[0].observed_us/1e6,actual,saved["summary"],None,
                               sensed["interval"],recorded,uid)
            self.feedback.observe(condition,field,actual,replay=True)
            self.last_condition = condition
            self.index_area(condition)
            self.counters["signals"] += int(condition["signal"])
            self.clock = packet["timestamp"] if field is not None else None
            self.interrupted = False
            return dict(ready=True,uid=uid)
        new_frame = self.clock is None or packet["timestamp"]>self.clock
        clock = time.time()
        visual = self.advance(uid,packet,field,new_frame,recorded,clock)
        self.restored = False
        event = dict(head=self.head,summary=sensed,screen=packet["sha256"],
                     recorded=recorded,metrics=physiology.encoded(vitals),visual=visual)
        if hints:
            event["foreground"] = hints
        if canvas is not None:
            event["canvas"] = canvas
        self.log.record(uid,VERSION,event,
                        at=round(packet["utc"]*1e6),exhibit=dict(recorded=recorded))
        body = physiology.resources(self.root)
        self.log.record(reads,physiology.VERSION,physiology.encoded(body))
        # Archived imagery does not stand in for the present machine's physiology.
        condition = self.policy.update(reads,clock,body,sensed,None,sensed["interval"],recorded,uid)
        signal = bool(first or f["counts"]["novel"] or sensed["active"] or
                      f["reasons"].get("nonreturn") or sensed["errors"] or
                      sensed["view_missing"] or packet["terminal"])
        condition.update(signal=signal,focus=list(perception),snapshot=visual,uid=uid,
                         recorded=recorded,observations=refs)
        assessment = self.feedback.observe(condition,field,body)
        if assessment:
            condition["feedback"] = assessment
        self.last_condition = condition
        self.index_area(condition)
        self.log.record(context,"sensory-inference/1",condition,[uid,*self.policy.readings],
                        exhibit=dict(signal=signal))
        self.counters["signals"] += int(signal)
        return dict(ready=True,uid=uid,ref=context,signal=signal,ended=packet["terminal"])

    def index_area(self,condition):
        # A track is a location with a change history, not an object class.
        if condition["recorded"] or not condition["focus"]:
            return
        point = condition["focus"][-1]
        track = point["track"]
        key = track,tuple(point["rect"])
        self.regions = {k:q for k,q in self.regions.items()
                        if int(k[0].rsplit("/",1)[1]) in self.motion.tracks}
        states = self.regions.setdefault(key,deque(maxlen=4))
        if not states or states[-1][1]["uid"]!=point["uid"]:
            states.append(("situation:"+condition["uid"],point))
        if len(self.regions)>96:
            del self.regions[min(self.regions,key=lambda k:self.regions[k][-1][1]["seq"])]

    def sampled_since(self,start_us,at_us):
        seen = [r for r in self.recent_samples if start_us<r["at"]*1e6<=at_us]
        if not seen:
            return dict(采样包数=0,覆盖="该时段没有可核对的已收采样")
        first,last = seen[0],seen[-1]
        summary = dict(采样包数=len(seen),区间=[self.stream,first["seq"],last["seq"]],
                    首包距起始秒=round(first["at"]-start_us/1e6,2),
                    末包距今秒=round(at_us/1e6-last["at"],2),
                    采到新帧=sum(r["sampled"] and r["view"] is not None for r in seen),
                    像素变动包数=sum(r["changed"] for r in seen),
                    有陌生局部包数=sum(r["novel"] for r in seen),
                    不同缩略图数=len({r["view"] for r in seen if r["sampled"] and r["view"]}),
                    缺口包数=sum(r["gap"] for r in seen),监音包数=sum(r["monitor"] for r in seen),
                    声学活动片数=sum(r["active"] for r in seen))
        points = pointer_samples(seen,start_us,at_us)
        if points:
            summary["最近实测指针位置_连续相同位置只列首次"] = points
        return summary

    def advance(self,uid,packet,field,new_frame,recorded,clock):
        dt = None if self.clock is None else packet["timestamp"]-self.clock
        gap = ((self.restored and not recorded) or self.clock is None or dt>3600 or not field
               or self.last_dynamics["gap"] or self.interrupted)
        out = dict(gap=gap,live=False)
        if field is None:
            out["censored"] = self.clock is not None
            self.clock = None
            return out
        if new_frame or gap:
            view = base64.b64encode(field).decode("ascii")
            event = self.log.invoke("observe","scene:"+uid,round(1e6*packet["utc"]),view,
                                    None if gap else dt,gap,10.,
                                    exhibit=dict(id="scene:"+uid,source="external-observation/1",
                                                 recorded=recorded))
            out.update(event)
            out["live"] = bool(not recorded and event["prior"] is not None and
                               self.live_for is not None and
                               self.live_for<perceptual_stream.measured_at(packet))
            self.clock = packet["timestamp"]
            self.live_for = time.time()
        self.interrupted = False
        return out
