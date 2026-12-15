"""Concurrent preprocessing in the existing private live relay.

One sensor invokes this optional mode. The relay only has the ordinary
'sense' capability. It never sees the GPU endpoint or issues an action.
Jobs are bounded by frames or by source time. Overload gaps go in the
same stream as results. A second pass cannot supply samples.
"""
from collections import deque
import base64
from hashlib import sha256
import zlib
import json
from pathlib import Path
import queue
import threading
import time


class Latest:
    """Reserve the first accumulated change and newest keyframe when possible."""
    def __init__(self,maximum):
        self.maximum = maximum
        self.items = deque()
        self.cv = threading.Condition()
        self.done = False
        self.high = 0

    def add(self,item):
        dropped = None
        with self.cv:
            if len(self.items)>=self.maximum:
                index = next((i for i,x in enumerate(self.items) if not x.get("canvas")),0)
                dropped = self.items[index]
                del self.items[index]
            self.items.append(item)
            self.high = max(self.high,len(self.items))
            self.cv.notify()
        return dropped

    def take(self):
        with self.cv:
            while not self.items and not self.done:
                self.cv.wait()
            return self.items.popleft() if self.items else None

    def finish(self):
        with self.cv:
            self.done = True
            self.cv.notify_all()


def wire(packet):
    return json.dumps(packet,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()+b"\n"


def restore_canvas(row,reference):
    from .trajectory import unpack
    field = row.get("canvas")
    if not field:
        return reference
    w,h = row["shape"]
    size = w*h*3
    if type(size)!=int or not 0<size<=6_000_000:
        raise ValueError("invalid full-field size")
    if "base" in field:
        if not reference or field["base"]!=reference["sha256"]:
            raise ValueError("missing frame base")
        if field["delta"]:
            old,delta = [unpack(base64.b64decode(item,validate=True),size)
                         for item in (reference["rgb"],field["delta"])]
            if len(old)!=size or len(delta)!=size:
                raise ValueError("partial delta")
            value = (int.from_bytes(old,"little")^int.from_bytes(delta,"little")).to_bytes(size,"little")
            if sha256(value).hexdigest()!=field["sha256"]:
                raise ValueError("delta verification failed")
            row["canvas"] = dict(sha256=field["sha256"],
                                 rgb=base64.b64encode(zlib.compress(value,2)).decode("ascii"))
        elif field["base"]==field["sha256"]:
            row["canvas"] = reference
        else:
            raise ValueError("unexplained keyframe change")
    return row["canvas"]


class Source:
    def __init__(self,assets):
        from .av_review import Review
        self.assets = Path(assets).resolve(strict=True)
        self.review = Review(self.assets,self.publish)
        self.guard = threading.Lock()
        self.serial = 0
        self.video = Latest(12)
        self.voice = queue.Queue(maxsize=375)
        self.sounds = Latest(5)
        self.channels = {}
        self.invalid = set()
        self.base = None
        self.base_field = None

    def publish(self,proposal):
        with self.guard:
            item = dict(av=1,index=self.serial,computed=time.time(),data=proposal)
            data = wire(item)
            if len(data)>65536:
                raise ValueError("oversized feature summary")
            self.out.put(data)
            self.serial += 1

    def missing(self,kind,row):
        if row is None:
            return
        key = (kind,row.get("channel"))
        start,end = ((row["seq"],row["seq"]+1) if kind=="vision" else (row["start"],row["end"]))
        self.publish(dict(kind="skipped",worker=kind,channel=key[1],start=start,end=end,
                          reason="queue",captured=row.get("acquired",row.get("captured"))))

    def transform(self,name,pending,make):
        try:
            model = make(self.assets)
            if name=="vision":
                pending.maximum = 4
            while (job:=pending.take()) is not None:
                start = time.time()
                try:
                    result = model(job)
                    result.update(arrived=job["enqueued"],queue_s=round(start-job["enqueued"],5),
                                  service_s=round(time.time()-start,5),high=pending.high)
                    self.publish(result)
                except (ValueError,RuntimeError,KeyError,TypeError,OverflowError) as error:
                    self.publish(dict(kind="unavailable",worker=name,reason=type(error).__name__,
                                      sample=job.get("seq"),channel=job.get("channel")))
        except Exception as error:
            self.invalid.add(name)
            self.publish(dict(kind="unavailable",worker=name,reason=type(error).__name__))

    def speech(self):
        from .av_audio import Hearing
        from .av_hearing import Engines
        def add(job):
            if "acoustic" not in self.invalid:
                self.missing("acoustic",self.sounds.add(job))
        try:
            models = Engines(self.assets)
            listeners = {}
            while (block:=self.voice.get()) is not None:
                key = block["channel"]
                if block.get("lost"):
                    if key in listeners:
                        listeners.pop(key).finish("disconnect")
                    self.publish(dict(kind="loss",channel=key,captured=block["captured"],
                                      reason=block["lost"]))
                    continue
                if key not in listeners:
                    if len(listeners)>=3:
                        raise ValueError("too many monitors")
                    listeners[key] = Hearing(models,self.publish,add,self.review)
                listeners[key].push(block)
                self.review.dispatch(listeners)
            for lane in listeners.values():
                lane.finish("disconnect")
        except Exception as error:
            self.invalid.add("speech")
            self.publish(dict(kind="unavailable",worker="speech",reason=type(error).__name__))

    def run(self,stream,limit):
        from .av_audio import Mixer,LegacyAudio,channel
        from .av_features import Acoustic,Visual,frame_item
        from . import sensory
        legacy = LegacyAudio()
        primary = None
        self.workers = [
            threading.Thread(target=self.transform,args=("vision",self.video,Visual),daemon=True),
            threading.Thread(target=self.transform,args=("acoustic",self.sounds,Acoustic),daemon=True),
            threading.Thread(target=self.speech,daemon=True)]
        self.review.worker.start()
        for w in self.workers:
            w.start()
        while True:
            line = stream.readline(limit+1)
            if not line:
                break
            if len(line)>limit or not line.endswith(b"\n"):
                raise ValueError("invalid AV device frame")
            arrived = time.time()
            row = json.loads(line)
            if row.get("lane") in ("pcm","audio_gap"):
                key = channel(row)
                if row["lane"]=="pcm":
                    if key not in self.channels:
                        if len(self.channels)>=3:
                            raise ValueError("too many physical sources")
                        self.channels[key] = Mixer()
                    b = self.channels[key].receive(row,arrived)
                    if primary is None:
                        primary = row["device"]
                    if row["device"]==primary:
                        legacy.update(b)
                else:
                    self.channels.pop(key,None)
                    b = dict(lost=row["reason"],channel=key,captured=row["end_ns"]/1.e9)
                if "speech" not in self.invalid:
                    try:
                        self.voice.put_nowait(b)
                    except queue.Full:
                        if b.get("lost"):
                            self.publish(dict(kind="loss",channel=key,captured=b["captured"],
                                              reason="queue"))
                        else:
                            self.missing("speech",b)
                continue
            if "camera" not in row or "av" in row:
                raise ValueError("unexpected device payload")
            legacy.publish(row,arrived)
            self.base_field = restore_canvas(row,self.base_field)
            sensory.validate(row)
            frame,self.base = frame_item(row,self.base)
            self.out.put(wire(row))
            if frame is not None and "vision" not in self.invalid:
                self.missing("vision",self.video.add(frame))
        self.video.finish()
        if "speech" not in self.invalid:
            self.voice.put(None,timeout=5.)
        self.workers[2].join(35.)
        self.review.finish()
        self.sounds.finish()
        for w in self.workers[:2]:
            w.join(15.)
        if any(t.is_alive() for t in self.workers):
            raise ValueError("unfinished sensor workers")

    def read(self,out,stream,limit):
        self.out = out
        try:
            self.run(stream,limit)
        except Exception as error:
            out.error = ValueError("AV capture ended: "+type(error).__name__)
        finally:
            with out.cv:
                out.closed = True
                out.cv.notify_all()
