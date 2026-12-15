"""Revisit original samples in RAM. No file paths or audio are returned.

A bounded local worker loads a full-utterance decoder only while in use.
It has no sensor channel of its own. Even if the two decoding methods
agree, there is still only one evidentiary observation of these samples.
"""
from collections import deque
import queue
import threading
import time

import numpy as np

from .av_assets import RATE,REVIEW,files


class Decoder:
    def __init__(self,root):
        import sherpa_onnx
        data = files(root,{"review"})
        self.net = sherpa_onnx.OfflineRecognizer.from_paraformer(
             paraformer=str(data["model.int8.onnx"]),tokens=str(data["tokens.txt"]),
             num_threads=1,provider="cpu",sample_rate=RATE)

    def __call__(self,samples):
        stream = self.net.create_stream()
        stream.accept_waveform(RATE,samples.astype(np.float32)/32768.)
        self.net.decode_stream(stream)
        return stream.result.text.strip()[:768]


class Review:
    """All ring reads happen on the speech thread, not in the decoder."""
    def __init__(self,root,publish,loader=Decoder):
        self.root,self.publish,self.load = root,publish,loader
        self.jobs = queue.Queue(maxsize=3)
        self.ids = deque(maxlen=32)
        self.requests = queue.Queue(maxsize=2)
        self.worker = threading.Thread(target=self.run,daemon=True)

    def ask(self,request):
        if request["effect"] in self.ids:
            return
        try:
            self.requests.put_nowait(request)
            self.ids.append(request["effect"])
        except queue.Full:
            self.failed(request,"queue")

    def dispatch(self,listeners):
        while True:
            try:
                req = self.requests.get_nowait()
            except queue.Empty:
                return
            lane = listeners.get(req["channel"])
            if lane is None:
                self.failed(req,"disconnected")
            else:
                self.submit(lane.listener.ring,req)

    def failed(self,row,reason):
        self.publish(dict(kind="skipped",worker="review",channel=row["channel"],
                          start=row["start"],end=row["end"],captured=row["captured"],
                          effect=row.get("effect"),reason=reason))

    def endpoint(self,ring,row):
        if row["final"] and row["reason"] in ("endpoint","limit"):
            self.submit(ring,row)

    def submit(self,ring,row):
        if not RATE//5<=row["end"]-row["start"]<=24*RATE:
            self.failed(row,"duration")
            return
        try:
            data = ring.read(row["start"],row["end"])
            self.jobs.put_nowait((dict(row),data,time.time()))
        except ValueError:
            self.failed(row,"expired")
        except queue.Full:
            self.failed(row,"queue")

    def run(self):
        decoder = None
        while True:
            try:
                job = self.jobs.get(timeout=45. if decoder else None)
            except queue.Empty:
                decoder = None
                continue
            if job is None:
                return
            row,data,at = job
            start = time.time()
            try:
                if decoder is None:
                    decoder = self.load(self.root)
                text = decoder(data)
                result = {k:row[k] for k in ("channel","start","end","captured")}
                result.update(encoder=REVIEW,text=text,arrived=at,
                              queue_s=round(start-at,5),service_s=round(time.time()-start,5))
                if row.get("effect"):
                    result.update(kind="inspection",effect=row["effect"])
                elif text:
                    # Even a correction is a hypothesis. Let the owner bind
                    # it to the exact segment and compute the disagreement.
                    result.update(kind="transcript",reason="review",final=True,
                                  previous=row.get("previous"),version=row["version"]+1,
                                  changed=text!=row["text"])
                else:
                    self.failed(row,"no_hypothesis")
                    continue
                self.publish(result)
            except (OSError,ValueError,ImportError,RuntimeError,KeyError,TypeError) as exc:
                self.failed(row,type(exc).__name__)
                decoder = None
            finally:
                del data,job

    def finish(self):
        self.jobs.put(None,timeout=10.)
        self.worker.join(25.)
        if self.worker.is_alive():
            raise ValueError("unfinished speech review")
