"""Ordered 16 kHz listening. One instance per physical source and epoch.

Offsets are half-open sample ranges. Endpoint padding, contextual overlap
and second passes never extend those ranges. The caller owns the bounded
PCM ring. Nothing here can write an observation or dispatch an effect.
"""
from collections import deque

import numpy as np

from .av_assets import RATE,VOICE,files


class Ring:
    def __init__(self,seconds=45):
        if not 1<=seconds<=60:
            raise ValueError("unbounded audio history")
        self.data = np.empty(RATE*seconds,dtype=np.int16)
        self.first = self.end = 0

    def clear(self,at):
        self.first = self.end = at

    def append(self,at,x):
        if (at!=self.end or x.dtype!=np.int16 or x.ndim!=1
                or not 0<len(x)<=len(self.data)):
            raise ValueError("expected a contiguous audio block")
        k = at%len(self.data)
        n = min(len(x),len(self.data)-k)
        self.data[k:k+n] = x[:n]
        self.data[:len(x)-n] = x[n:]
        self.end += len(x)
        self.first = max(self.first,self.end-len(self.data))

    def read(self,a,b):
        if not self.first<=a<b<=self.end:
            raise ValueError("audio unavailable")
        k = a%len(self.data)
        n = min(b-a,len(self.data)-k)
        return np.concatenate((self.data[k:k+n],self.data[:b-a-n]))


class Engines:
    """Models may be shared. Decoder and VAD history must never be shared."""
    def __init__(self,root):
        import onnxruntime as ort
        import sherpa_onnx
        ort.disable_telemetry_events()
        assets = files(root,{"silero","sform"})
        opt = ort.SessionOptions()
        opt.inter_op_num_threads = opt.intra_op_num_threads = 1
        self.vad = ort.InferenceSession(str(assets["silero_vad.onnx"]),sess_options=opt,
                                        providers=["CPUExecutionProvider"])
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
            tokens=str(assets["tokens.txt"]),encoder=str(assets["encoder.int8.onnx"]),
            decoder=str(assets["decoder.int8.onnx"]),num_threads=1,sample_rate=RATE,
            enable_endpoint_detection=False,provider="cpu")

    def decode(self,cache,wave,final=False):
        engine = self.recognizer
        if len(wave):
            cache.accept_waveform(RATE,wave.astype(np.float32)/32768)
        if final:
            # Drain Paraformer's right context. This is not captured audio.
            cache.accept_waveform(RATE,np.zeros(12800,np.float32))
            cache.input_finished()
        while engine.is_ready(cache):
            engine.decode_stream(cache)
        return engine.get_result(cache).strip()[:768]


class Listener:
    """Continuous Silero and an endpointed online Paraformer stream."""
    def __init__(self,engines):
        self.models = engines
        self.ring = Ring()
        self.cache = None
        self.samples = self.vad_steps = 0
        self.last_boundary = self.next = 0
        self.recent = deque(maxlen=16)
        self.reset(0)

    def reset(self,first):
        self.cache = None
        self.state = np.zeros((2,1,128),np.float32)
        self.context = np.zeros(64,np.float32)
        self.next = self.last_boundary = first
        self.ring.clear(first)
        self.previous = None

    def _open(self,start):
        self.cache = self.models.recognizer.create_stream()
        self.start = self.fed = self.last_voice = start
        self.text = ""
        self.version = 0

    def _read(self,through,reason=None):
        final = reason is not None
        new = self.ring.read(self.fed,through) if through>self.fed else np.empty(0,np.int16)
        text = self.models.decode(self.cache,new,final)
        self.fed = through
        if text==self.text and not final:
            return []
        self.version += 1
        result = dict(kind="transcript",encoder=VOICE,start=self.start,end=through,
                      version=self.version,final=final,reason=reason,text=text,
                      previous=self.previous,changed=bool(self.text and not text.startswith(self.text)))
        self.text = text
        if final:
            self.previous = self.start
            self.last_boundary = through
            self.recent.append((self.start,through,self.version))
            self.cache = None
        return [result]

    def finish(self,reason):
        return self._read(self.ring.end,reason) if self.cache is not None else []

    def push(self,first,wave,*,gap=False):
        if first<self.ring.end:
            raise ValueError("out of order audio")
        events = []
        if first!=self.ring.end or gap:
            events.extend(self.finish("gap"))
            events.append(dict(kind="gap",start=self.ring.end,end=first))
            self.reset(first)
        self.ring.append(first,wave)
        self.samples += len(wave)
        peak = None
        while self.next+512<=self.ring.end:
            block = self.ring.read(self.next,self.next+512).astype(np.float32)/32768
            inputs = np.concatenate((self.context,block))[None,:]
            p,self.state = self.models.vad.run(None,dict(input=inputs,state=self.state,
                                                        sr=np.array(RATE,dtype=np.int64)))
            self.context = block[-64:].copy()
            self.vad_steps += 1
            probability = float(p[0,0])
            peak = max(peak or 0.,probability)
            self.next += 512
            if probability>=.45 and self.cache is None:
                self._open(max(self.ring.first,self.last_boundary,self.next-7680))
            if self.cache is None:
                continue
            if probability>=.30:
                self.last_voice = self.next
            why = None
            if self.next-self.last_voice>=11200:
                why = "endpoint"
            elif self.next-self.start>=24*RATE:
                why = "limit"
            events.extend(self._read(self.next,why))
            if why=="limit":
                self._open(self.next)
        return events,peak

    def revisit(self,start,end):
        """An explicit second interpretation, even if VAD missed the speech."""
        if not 0<end-start<=24*RATE:
            raise ValueError("unbounded recheck")
        wave = self.ring.read(start,end)
        cache = self.models.recognizer.create_stream()
        return self.models.decode(cache,wave,True)


class Windows:
    """Bounded acoustic input, independent of speech probability.

    Output windows have exactly 128 complete filter-bank frames at full
    length. A transient also schedules trailing context. Quiet still has
    continuous sampling, energy, clipping and speech coverage.
    """
    HOP = 10240
    WIDTH = 20720

    def __init__(self):
        self.ring = Ring(4)
        self.due = self.active_until = self.bound = 0

    def push(self,first,wave,*,gap=False):
        if first!=self.ring.end or gap:
            self.ring.clear(first)
            self.due = self.active_until = self.bound = first
        self.ring.append(first,wave)
        # Digital zero can be identified exactly. Don't suppress a quiet
        # recording permanently just because it has small amplitude.
        if np.any(wave):
            self.active_until = self.ring.end+self.HOP
        if self.ring.end<self.due or self.active_until<=first:
            return None
        # Snap to a full time patch so the last 0-15 fbank frames in a
        # partial window never masquerade as encoded evidence.
        length = min(self.WIDTH,self.ring.end-self.ring.first)
        valid = ((length-240)//2560)*2560+240
        if valid<2800:
            return None
        end = self.ring.end
        start = end-valid
        new = max(self.bound,start)
        self.due = end+self.HOP
        self.bound = end
        return start,end,new,self.ring.read(start,end)
