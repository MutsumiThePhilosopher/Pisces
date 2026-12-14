"""One anonymous wave, one reference word stream, OR an independent query batch."""
import base64
from pathlib import Path
import json
import resource
import socket
import sys
import time

import numpy as np
import torch

from chapter_memory import BYTES, Memory, WIDTH, WINDOW, STEP, words
from .hearing import FrozenEar, digest
from .hearing_cell import restore


MODES = ("bound","untrained","semantic","lexical","without_words","original")


class Online:
    def __init__(self,ear,binding):
        self.ear = ear
        self.binding = binding
        self.pending = []
        self.n = self.count = 0
        self.banks = {m:Memory() for m in MODES}
        self.banks["recent"] = Memory(recent=True)

    def update(self,text):
        fresh = words(text)
        self.pending.extend(fresh)
        self.n += len(fresh)
        while len(self.pending)>=WINDOW:
            self.write(self.pending[:WINDOW])
            del self.pending[:STEP]

    def write(self,tokens):
        x = self.ear.encode([" ".join(tokens)])
        for mode in MODES:
            vec = x[0,:WIDTH] if mode=="original" else self.binding.representation(x,False,mode)[0]
            self.banks[mode].add(vec.numpy())
            if mode=="bound":
                self.banks["recent"].add(vec.numpy())
        self.count += 1

    def finish(self):
        if self.pending and (not self.count or len(self.pending)>WINDOW-STEP):
            self.write(self.pending)
        self.pending.clear()
        return {k:base64.b64encode(b.export()).decode("ascii") for k,b in self.banks.items()}


def encode_questions(ear,binding,entries):
    if not 1<=len(entries)<=24:
        raise ValueError("one book per batch")
    rows = []
    for kind,topic,options in entries:
        if kind not in ("order","content") or len(options)!=(2 if kind=="order" else 3):
            raise ValueError("no labels")
        x = ear.encode([" ".join(words(v)) for v in (topic,*options)])
        cues = {}
        for mode in MODES:
            data = x[:,:WIDTH] if mode=="original" else binding.representation(x,True,mode)
            wire = data.numpy().astype("<f4",copy=False).tobytes()
            cues[mode] = base64.b64encode(wire).decode("ascii")
        rows.append(dict(order=kind=="order",cues=cues))
    return rows


@torch.inference_mode()
def main(mode):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(987)
    interfaces = [s for _,s in socket.if_nameindex()]
    denied = ["/workspace","/answers","/questions","/audio","/transcript","/reference","/chapters"]
    if mode!="audio":
        denied.extend(["/speech","/worker/chapter_listener.py"])
    if interfaces!=["lo"] or any(Path(p).exists() for p in denied):
        raise ValueError("unexpected scope")
    ear = FrozenEar("/semantic","/static/words","/static/tokenizer")
    cell = restore("/static/params",ear.manifest)
    proof = dict(interfaces=interfaces,visible=[],encoder=ear.manifest,params=digest("/static/params"),
                 variant=mode,budget=BYTES)
    if mode=="audio":
        from chapter_listener import Speech,pieces
        speech = Speech()
        proof["speech"] = digest("/speech/model.safetensors")
    ready = time.monotonic()
    if mode=="questions":
        result = dict(queries=encode_questions(ear,cell,json.load(sys.stdin)))
    else:
        live = Online(ear,cell)
        frames = blocks = 0
        if mode=="audio":
            for clip in pieces(sys.stdin.buffer):
                frames += len(clip)
                blocks += 1
                transcript = speech(clip)
                clip.fill(0)
                live.update(transcript)
                del clip,transcript
        elif mode=="reference":
            for line in sys.stdin:
                live.update(line)
        else:
            raise ValueError("unknown input")
        states = live.finish()
        result = dict(states=states,frames=frames,blocks=blocks,windows=live.count,words=live.n)
    print(json.dumps(dict(**proof,**result,setup_s=ready-start,wall_s=time.monotonic()-ready,
                          cpu_s=time.process_time(),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     separators=(",",":"),allow_nan=False))
