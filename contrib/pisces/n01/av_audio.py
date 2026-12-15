"""Device clock and audio intake for AV01. No model calls on the input thread."""
import base64
from collections import deque
from hashlib import sha256
import math
import re
import time
import zlib

import numpy as np

from .av_assets import RATE,VOICE
from .av_hearing import Listener,Windows
from .passive_source import sound
from .trajectory import unpack


def channel(row):
    name = row.get("device")
    if (not isinstance(name,str) or not re.fullmatch(r"[\w.\-]{1,60}\.monitor",name,re.ASCII)
            or type(row.get("epoch"))!=int or not 0<row["epoch"]<1000000):
        raise ValueError("invalid system output")
    return name+"/"+str(row["epoch"])


class Clock:
    """Track read jitter and sample drift in the device's own time domain.

    Offset to the receiving machine and unreported hardware latency remain
    unknown. They are not estimated from the arrival time of network packets.
    """
    def __init__(self):
        self.points = deque(maxlen=750)
        self.at = self.mono = self.expected = None

    def register(self,row):
        ticks = row["ticks"]
        if (len(ticks)!=4 or any(type(k)!=int or k<0 for k in ticks)
                or sorted(ticks)!=ticks or type(row["end_ns"])!=int
                or type(row["first"])!=int or row["first"]%3840
                or not 0<=row["first"]<2**40):
            raise ValueError("invalid capture time")
        first = row["first"]//3
        end = first+1280
        mono = ticks[-1]/1.e9
        wall = row["end_ns"]/1.e9
        if self.expected is not None and (first<self.expected or mono<self.mono):
            raise ValueError("device sequence went backwards")
        gap = (first!=self.expected if self.expected is not None else first!=0)
        gap |= bool(row["stalled"] or any(b-a>300_000_000 for a,b in zip(ticks,ticks[1:])))
        if self.mono is not None:
            gap |= mono-self.mono>.4 or abs((wall-self.at)-(mono-self.mono))>.4
        if gap:
            self.points.clear()
        self.expected,self.at,self.mono = end,wall,mono
        self.points.append((end,mono))
        start,origin = self.points[0]
        elapsed = (end-start)/RATE
        # Counted samples define the timeline. Host reads only map their
        # origin and constrain the measured error/drift.
        residual = mono-origin-elapsed
        drift = round(1.e6*residual/elapsed,2) if elapsed>=10. else None
        return dict(start=first,end=end,clock_end=round(origin+elapsed,6),
                    capture_end=round(wall-residual,6),read_at=wall,gap=bool(gap),
                    phase_s=round(residual,6),drift_ppm=drift,clock_error_s=None)


class Mixer:
    """Preserve the native tap in a bounded RAM ring. Derive mono by an
    explicit causal 3:1 low-pass decimator (30 input samples group delay).
    """
    def __init__(self):
        self.clock = Clock()
        self.raw = deque(maxlen=375)
        k = np.arange(-30,31)
        taps = np.sinc(.31*k)*np.hamming(61)
        self.filter = (taps/taps.sum()).astype(np.float32)
        self.history = np.zeros(60,np.float32)

    def receive(self,row,arrived):
        if (row.get("format")!="s16le" or row.get("channels")!=2 or row.get("rate")!=48000
                or row.get("frames")!=3840 or not isinstance(row.get("pcm"),str)
                or len(row["pcm"])>22000):
            raise ValueError("unsupported PCM shape")
        buf = unpack(base64.b64decode(row["pcm"],validate=True),15360)
        if len(buf)!=15360:
            raise ValueError("truncated PCM")
        stamp = self.clock.register(row)
        if stamp["gap"]:
            self.history.fill(0)
        self.raw.append((stamp["start"],buf))
        x = np.frombuffer(buf,"<i2").reshape(-1,2).astype(np.float32)
        peak = np.max(np.abs(x),axis=0)
        if not peak.any() and not self.history.any():
            mono = np.zeros(1280,np.int16)
        else:
            src = np.concatenate([self.history,x.mean(1)])
            filtered = np.convolve(src,self.filter,mode="valid")[::3]
            self.history = src[-60:].copy()
            mono = np.rint(filtered).clip(-32768,32767).astype(np.int16)
        return dict(**stamp,channel=channel(row),arrived=arrived,
                    peak=[int(k) for k in peak],clipped=int(np.count_nonzero(np.abs(x)>=32767)),
                    muted=row.get("muted"),digest=sha256(buf).digest(),wave=mono)


class LegacyAudio:
    """Compatibility projection for M01, computed on received samples only."""
    def __init__(self):
        self.count = self.peak = 0
        self.active = deque(maxlen=256)
        self.last = 0.

    def update(self,block):
        self.last = block["arrived"]
        chunks = block["wave"].reshape(-1,320)
        if not any(block["peak"]):
            self.count += len(chunks)
            return
        for chunk in chunks:
            level,texture = sound(chunk.astype("<i2",copy=False).tobytes())
            self.count += 1
            self.peak = max(level,self.peak)
            if texture:
                self.active.append([self.count,round(level,5),texture])

    def publish(self,row,now):
        row.update(monitor=now-self.last<.7,blocks=self.count,features=list(self.active),
                   peak=round(self.peak,6) if self.count else None)
        self.active.clear()
        self.peak = 0


class Hearing:
    """One source epoch. Commits sample coverage before any derivations."""
    def __init__(self,engines,publish,encode,review=None):
        self.listener = Listener(engines)
        self.review = review
        self.windows = Windows()
        self.publish = publish
        self.encode = encode
        self.channel = None
        self.batch = []
        self.buffered = []
        self.began = None
        self.previous_steps = 0

    def interval(self):
        if not self.batch:
            return
        entries,self.batch = self.batch,[]
        a,b = entries[0],entries[-1]
        seen = sum(x["end"]-x["start"] for x in entries)
        if seen!=b["end"]-a["start"]:
            raise ValueError("unmarked audio gap")
        level = max(max(x["peak"]) for x in entries)
        metadata = dict(kind="audio",channel=self.channel,start=a["start"],end=b["end"],
            capture_start=a["capture_end"]-.08,captured=b["capture_end"],mono=b["clock_end"],
            read=b["read_at"],clock_error_s=b["clock_error_s"],drift_ppm=b["drift_ppm"],
            phase_max_s=round(max(abs(x["phase_s"]) for x in entries),6),
            first_arrived=a["arrived"],arrived=b["arrived"],gap=a["gap"],
            peak=level,clipped=sum(x["clipped"] for x in entries),
            stereo_peaks=[max(x["peak"][i] for x in entries) for i in range(2)],
            muted=b["muted"],native_samples=[3*a["start"],3*b["end"]],
            source_shape=[48000,2],transform="s16le/fir61-delay30/mono16k",
            commitment=sha256(b"".join(x["digest"] for x in entries)).hexdigest(),
            detector=VOICE,steps=self.listener.vad_steps-self.previous_steps,
            vad_max=round(max(x["probability"] or 0. for x in entries),5),
            service_s=round(sum(x["service"] for x in entries),5),
            late_blocks=sum(x["age"]>.25 for x in entries),blocks=len(entries),
            max_age_s=round(max(x["age"] for x in entries),5))
        self.previous_steps = self.listener.vad_steps
        self.publish(metadata)
        for row in self.buffered:
            self.result(row,b)
        self.buffered.clear()

    def result(self,event,block):
        event.update(channel=self.channel,
                     captured=block["capture_end"]-(block["end"]-event["end"])/RATE,
                     arrived=block["arrived"])
        self.publish(event)
        if self.review is not None:
            self.review.endpoint(self.listener.ring,event)

    def push(self,b):
        self.channel = b["channel"]
        if b["start"]!=self.listener.ring.end or b["gap"]:
            self.finish("gap")
            b["gap"] = True
        begin = time.monotonic()
        events,peak = self.listener.push(b["start"],b["wave"],gap=b["gap"])
        window = self.windows.push(b["start"],b["wave"],gap=b["gap"])
        b["service"] = time.monotonic()-begin
        b["age"] = time.time()-b["arrived"]
        b["probability"] = peak
        for row in events:
            if row["kind"]!="gap":
                self.buffered.append(row)
        self.batch.append(b)
        self.last = b
        if events or window or len(self.batch)>=64 or (any(b["peak"]) and len(self.batch)>=8):
            self.interval()
        if window:
            start,end,_,wave = window
            self.encode(dict(channel=self.channel,start=start,end=end,wave=wave,
                             captured=b["capture_end"],enqueued=time.time()))

    def finish(self,reason):
        self.interval()
        for row in self.listener.finish(reason):
            self.result(row,self.last)
